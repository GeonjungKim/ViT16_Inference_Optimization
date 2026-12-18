// row = b*197 + t, t=0은 class token

// 모델 크기
#define NTOK   197
#define NPATCH 196
#define EMB    768
#define QKV_W  2304
#define NHEAD  12
#define HDIM   64
#define NCLASS 1000
#define IMG    224

float gelu_f(float x) { return 0.5f * x * (1.0f + erf(x * M_SQRT1_2_F)); }

// weight를 half로 변환
__kernel void to_half(__global const float* src, __global half* dst, int n)
{
    int i = get_global_id(0);
    if (i < n) vstore_half(src[i], i, dst);
}

// 이미지를 patch별로 펴기 (im2col)
__kernel void patchify(__global const float* IMGS, __global half* P, int nb)
{
    int k = get_global_id(0);
    int row = get_global_id(1);
    if (k >= EMB || row >= nb * NPATCH) return;
    int b = row / NPATCH, p = row % NPATCH;
    int oh = p / 14, ow = p % 14;
    int ic = k / 256, kh = (k / 16) % 16, kw = k % 16;
    float v = IMGS[b * (3 * IMG * IMG) + (ic * IMG + oh * 16 + kh) * IMG + ow * 16 + kw];
    vstore_half(v, row * EMB + k, P);
}

// GEMM: C = A * W^T + bias
// work-group당 128x128, work-item당 8x8
// local buffer 2개 번갈아 사용, 다음 tile 미리 읽기
// act: 0 float, 1 GELU(half), 2 residual, 3 half
// N은 128, K는 16의 배수
#define BM 128
#define BN 128
#define BK 16

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void gemm_f32(__global const half* A, __global const half* W, __global const float* bias,
              __global float* Cf, __global half* Ch, const int M, const int K, const int N, const int act)
{
    __local float4 As[2 * BK * (BM / 4)];
    __local float4 Ws[2 * BK * (BN / 4)];
    __local float* Asf = (__local float*)As;
    __local float* Wsf = (__local float*)Ws;

    const int tid = get_local_id(0);
    const int tx = tid & 15, ty = tid >> 4;
    const int row0 = get_group_id(1) * BM, col0 = get_group_id(0) * BN;

    const int lr = tid >> 1, lk = (tid & 1) * 8;
    // bank conflict 방지
    const int lsw = lr ^ ((tid & 1) << 4);
    // M 넘는 행은 마지막 행을 읽음
    int ar = row0 + lr;
    if (ar > M - 1) ar = M - 1;
    __global const half* pa = A + (size_t)ar * K + lk;
    __global const half* pw = W + (size_t)(col0 + lr) * K + lk;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

    uint4 qa = *(__global const uint4*)pa;
    uint4 qw = *(__global const uint4*)pw;
    {
        float8 ra = vload_half8(0, (const __private half*)&qa);
        float8 rw = vload_half8(0, (const __private half*)&qw);
        __local float* a = Asf + lk * BM + lsw;
        __local float* w = Wsf + lk * BN + lsw;
        a[0 * BM] = ra.s0; a[1 * BM] = ra.s1; a[2 * BM] = ra.s2; a[3 * BM] = ra.s3;
        a[4 * BM] = ra.s4; a[5 * BM] = ra.s5; a[6 * BM] = ra.s6; a[7 * BM] = ra.s7;
        w[0 * BN] = rw.s0; w[1 * BN] = rw.s1; w[2 * BN] = rw.s2; w[3 * BN] = rw.s3;
        w[4 * BN] = rw.s4; w[5 * BN] = rw.s5; w[6 * BN] = rw.s6; w[7 * BN] = rw.s7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int nt = K / BK;
    // k 8~15는 뒤집힌 위치
    const int ty4 = ty ^ 4, tx4 = tx ^ 4;
    for (int t = 0; t < nt; t++) {
        const int cur = t & 1;
        if (t + 1 < nt) {
            qa = *(__global const uint4*)(pa + (t + 1) * BK);
            qw = *(__global const uint4*)(pw + (t + 1) * BK);
        }
        __local const float4* a4 = As + cur * (BK * BM / 4);
        __local const float4* w4 = Ws + cur * (BK * BN / 4);
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            const int ya = (k < 8) ? ty : ty4;
            const int xb = (k < 8) ? tx : tx4;
            float4 a0 = a4[k * 32 + ya];
            float4 a1 = a4[k * 32 + 16 + ya];
            float4 b0 = w4[k * 32 + xb];
            float4 b1 = w4[k * 32 + 16 + xb];
            float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            float bv[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        if (t + 1 < nt) {
            float8 ra = vload_half8(0, (const __private half*)&qa);
            float8 rw = vload_half8(0, (const __private half*)&qw);
            __local float* a = Asf + (cur ^ 1) * (BK * BM) + lk * BM + lsw;
            __local float* w = Wsf + (cur ^ 1) * (BK * BN) + lk * BN + lsw;
            a[0 * BM] = ra.s0; a[1 * BM] = ra.s1; a[2 * BM] = ra.s2; a[3 * BM] = ra.s3;
            a[4 * BM] = ra.s4; a[5 * BM] = ra.s5; a[6 * BM] = ra.s6; a[7 * BM] = ra.s7;
            w[0 * BN] = rw.s0; w[1 * BN] = rw.s1; w[2 * BN] = rw.s2; w[3 * BN] = rw.s3;
            w[4 * BN] = rw.s4; w[5 * BN] = rw.s5; w[6 * BN] = rw.s6; w[7 * BN] = rw.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int row = row0 + (i >> 2) * 64 + ty * 4 + (i & 3);
        if (row < M) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int col = col0 + h * 64 + tx * 4;
                float4 v = (float4)(acc[i][4 * h], acc[i][4 * h + 1], acc[i][4 * h + 2], acc[i][4 * h + 3])
                         + *(__global const float4*)(bias + col);
                size_t o = (size_t)row * N + col;
                if (act == 0) *(__global float4*)(Cf + o) = v;
                else if (act == 2) *(__global float4*)(Cf + o) = v + *(__global float4*)(Cf + o);
                else {
                    if (act == 1) { v.x = gelu_f(v.x); v.y = gelu_f(v.y); v.z = gelu_f(v.z); v.w = gelu_f(v.w); }
                    vstorea_half4(v, 0, Ch + o);
                }
            }
        }
    }
}

// class token, patch, position embedding 합치기
__kernel void embed_tokens(__global const float* E, __global const float* cls, __global const float* pos, __global float* X, int nb)
{
    int c = get_global_id(0);
    int row = get_global_id(1);
    if (c >= EMB || row >= nb * NTOK) return;
    int b = row / NTOK, t = row % NTOK;
    float v = (t == 0) ? cls[c] : E[(b * NPATCH + t - 1) * EMB + c];
    X[row * EMB + c] = v + pos[t * EMB + c];
}

// LayerNorm (work-group당 8행)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void layer_norm(__global const float* X, __global float* Yf, __global half* Yh,
                __global const float* gamma, __global const float* beta, int rows, int in_step, int out_half)
{
    __local float ra[256], rq[256];
    int tid = get_local_id(0);
    int lane = tid & 31;
    int r = get_group_id(0) * 8 + (tid >> 5);
    int rr = (r < rows) ? r : rows - 1;
    __global const float4* x = (__global const float4*)(X + (size_t)rr * in_step * EMB);
    float4 v[6];
    float a = 0.0f, q = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; j++) {
        v[j] = x[lane + 32 * j];
        a += v[j].x + v[j].y + v[j].z + v[j].w;
        q += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
    }
    ra[tid] = a;
    rq[tid] = q;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) {
            ra[tid] += ra[tid + s];
            rq[tid] += rq[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mean = ra[tid - lane] / EMB;
    float var = rq[tid - lane] / EMB - mean * mean;
    float inv_std = 1.0f / sqrt(var + 1e-6f);
    if (r >= rows) return;
    __global const float4* g4 = (__global const float4*)gamma;
    __global const float4* b4 = (__global const float4*)beta;
    #pragma unroll
    for (int j = 0; j < 6; j++) {
        int c4 = lane + 32 * j;
        float4 y = (v[j] - mean) * inv_std * g4[c4] + b4[c4];
        if (out_half) vstore_half4(y, (size_t)r * (EMB / 4) + c4, Yh);
        else ((__global float4*)Yf)[(size_t)r * (EMB / 4) + c4] = y;
    }
}

// attention: QK^T, softmax, PV
// work-group당 query 32행, score는 local에만
// Q에 1/8 * log2(e) 곱해두고 exp2, cls_only면 class token만
#define AQ   32
#define AKC  32
#define QS4  17
#define SST  200

// global에서 32x64 tile 읽기
uint4 fetch_rows(__global const half* src, int row0, int tid)
{
    int row = row0 + (tid >> 3), c = (tid & 7) * 8;
    return (row < NTOK) ? *(__global const uint4*)(src + (size_t)row * QKV_W + c) : (uint4)(0);
}
// float로 바꿔 local에 저장
void put_rows(__local float4* dst, uint4 raw, int tid, float scale)
{
    int r = tid >> 3, c4 = (tid & 7) * 2;
    float8 v = vload_half8(0, (const __private half*)&raw) * scale;
    dst[r * QS4 + c4] = v.lo;
    dst[r * QS4 + c4 + 1] = v.hi;
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attention(__global const half* QKV, __global half* O, int cls_only)
{
    __local float4 Qs[AQ * QS4];
    __local float4 KV[AKC * QS4];
    __local float S[AQ * SST];
    __local float red[AQ * 8];
    __local float inv[AQ];

    int tid = get_local_id(0);
    int lane = tid & 31, wp = tid >> 5;
    int bh = get_group_id(1);
    int b = bh / NHEAD, h = bh - b * NHEAD;
    int q0 = get_group_id(0) * AQ;
    __global const half* qb = QKV + (size_t)b * NTOK * QKV_W + h * HDIM;
    __global const half* kb = qb + EMB;
    __global const half* vb = qb + 2 * EMB;
    const int NCH = (NTOK + AKC - 1) / AKC;

    // Q 읽기
    uint4 nx = fetch_rows(kb, 0, tid);
    put_rows(Qs, fetch_rows(qb, q0, tid), tid, 0.125f * M_LOG2E_F);

    // S = Q K^T
    int qa = (wp & 3) * 4 + (lane & 3), ka = (wp >> 2) * 8 + (lane >> 2);
    for (int c = 0; c < NCH; c++) {
        barrier(CLK_LOCAL_MEM_FENCE);
        put_rows(KV, nx, tid, 1.0f);
        nx = (c + 1 < NCH) ? fetch_rows(kb, (c + 1) * AKC, tid) : fetch_rows(vb, 0, tid);
        barrier(CLK_LOCAL_MEM_FENCE);
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            float4 x0 = Qs[qa * QS4 + j], x1 = Qs[(qa + 16) * QS4 + j];
            float4 y0 = KV[ka * QS4 + j], y1 = KV[(ka + 16) * QS4 + j];
            s00 = fma(x0.x, y0.x, s00); s00 = fma(x0.y, y0.y, s00); s00 = fma(x0.z, y0.z, s00); s00 = fma(x0.w, y0.w, s00);
            s01 = fma(x0.x, y1.x, s01); s01 = fma(x0.y, y1.y, s01); s01 = fma(x0.z, y1.z, s01); s01 = fma(x0.w, y1.w, s01);
            s10 = fma(x1.x, y0.x, s10); s10 = fma(x1.y, y0.y, s10); s10 = fma(x1.z, y0.z, s10); s10 = fma(x1.w, y0.w, s10);
            s11 = fma(x1.x, y1.x, s11); s11 = fma(x1.y, y1.y, s11); s11 = fma(x1.z, y1.z, s11); s11 = fma(x1.w, y1.w, s11);
        }
        int k0 = c * AKC + ka, k1 = k0 + 16;
        if (k0 < SST) { S[qa * SST + k0] = s00; S[(qa + 16) * SST + k0] = s10; }
        if (k1 < SST) { S[qa * SST + k1] = s01; S[(qa + 16) * SST + k1] = s11; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        // softmax
        int r = tid >> 3, sub = tid & 7;
        __local float* row = S + r * SST;
        float m = -INFINITY;
        for (int j = sub; j < NTOK; j += 8) m = fmax(m, row[j]);
        red[tid] = m;
        barrier(CLK_LOCAL_MEM_FENCE);
        m = red[r * 8];
        #pragma unroll
        for (int i = 1; i < 8; i++) m = fmax(m, red[r * 8 + i]);
        barrier(CLK_LOCAL_MEM_FENCE);
        float l = 0.0f;
        for (int j = sub; j < SST; j += 8) {
            float e = (j < NTOK) ? exp2(row[j] - m) : 0.0f;
            row[j] = e;
            l += e;
        }
        red[tid] = l;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sub == 0) {
            float s = red[r * 8];
            #pragma unroll
            for (int i = 1; i < 8; i++) s += red[r * 8 + i];
            inv[r] = 1.0f / s;
        }
    }

    // O = P V
    int dq = (wp & 1) * 8 + (lane & 7), qp = (wp >> 1) * 4 + (lane >> 3);
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f);
    for (int c = 0; c < NCH; c++) {
        barrier(CLK_LOCAL_MEM_FENCE);
        put_rows(KV, nx, tid, 1.0f);
        if (c + 1 < NCH) nx = fetch_rows(vb, (c + 1) * AKC, tid);
        barrier(CLK_LOCAL_MEM_FENCE);
        __local const float* p0 = S + qp * SST + c * AKC;
        __local const float* p1 = S + (qp + 16) * SST + c * AKC;
        if (c + 1 < NCH) {
            #pragma unroll
            for (int k = 0; k < AKC; k++) {
                float4 v = KV[k * QS4 + dq];
                o0 = fma((float4)(p0[k]), v, o0);
                o1 = fma((float4)(p1[k]), v, o1);
            }
        } else {
            for (int k = 0; k < NTOK - c * AKC; k++) {
                float4 v = KV[k * QS4 + dq];
                o0 = fma((float4)(p0[k]), v, o0);
                o1 = fma((float4)(p1[k]), v, o1);
            }
        }
    }

    int r0 = q0 + qp, r1 = q0 + qp + 16;
    __global half* out = O + h * HDIM + dq * 4;
    if (cls_only) {
        if (r0 == 0) vstorea_half4(o0 * inv[qp], 0, out + (size_t)b * EMB);
    } else {
        if (r0 < NTOK) vstorea_half4(o0 * inv[qp], 0, out + (size_t)(b * NTOK + r0) * EMB);
        if (r1 < NTOK) vstorea_half4(o1 * inv[qp + 16], 0, out + (size_t)(b * NTOK + r1) * EMB);
    }
}

// class token 행만 모으기
__kernel void gather_cls(__global const float* src, __global float* dst, int nb)
{
    int c = get_global_id(0);
    int b = get_global_id(1);
    if (c >= EMB || b >= nb) return;
    dst[b * EMB + c] = src[b * NTOK * EMB + c];
}

// head: logits = cls * W^T + b
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void head_linear(__global const float* Z, __global const float* Wh, __global const float* bh, __global float* L, int nb)
{
    __local float red[4][256];
    int tid = get_local_id(0);
    int lane = tid & 31;
    int o = get_group_id(0) * 8 + (tid >> 5);
    int b0 = get_group_id(1) * 4;
    __global const float4* w4 = (__global const float4*)(Wh + (size_t)o * EMB);
    float4 w[6];
    #pragma unroll
    for (int j = 0; j < 6; j++) w[j] = w4[lane + 32 * j];
    #pragma unroll
    for (int bi = 0; bi < 4; bi++) {
        int b = b0 + bi;
        float s = 0.0f;
        if (b < nb) {
            __global const float4* z4 = (__global const float4*)(Z + (size_t)b * EMB);
            #pragma unroll
            for (int j = 0; j < 6; j++) {
                float4 z = z4[lane + 32 * j];
                s += w[j].x * z.x + w[j].y * z.y + w[j].z * z.z + w[j].w * z.w;
            }
        }
        red[bi][tid] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) {
            #pragma unroll
            for (int bi = 0; bi < 4; bi++) red[bi][tid] += red[bi][tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane < 4 && b0 + lane < nb)
        L[(b0 + lane) * NCLASS + o] = red[lane][tid - lane] + bh[o];
}

// softmax
#define SM_WG 256
__kernel __attribute__((reqd_work_group_size(SM_WG, 1, 1)))
void softmax_rows(__global const float* L, __global float* P)
{
    int b = get_group_id(0);
    int t = get_local_id(0);
    __global const float* x = L + b * NCLASS;
    __global float* y = P + b * NCLASS;
    __local float red[SM_WG];

    float m = -INFINITY;
    for (int j = t; j < NCLASS; j += SM_WG)
        m = fmax(m, x[j]);
    red[t] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = SM_WG / 2; p > 0; p >>= 1) {
        if (t < p) red[t] = fmax(red[t], red[t + p]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    m = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float s = 0.0f;
    for (int j = t; j < NCLASS; j += SM_WG) {
        float e = exp(x[j] - m);
        y[j] = e;
        s += e;
    }
    red[t] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = SM_WG / 2; p > 0; p >>= 1) {
        if (t < p) red[t] += red[t + p];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / red[0];
    for (int j = t; j < NCLASS; j += SM_WG)
        y[j] *= inv;
}
