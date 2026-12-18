float gelu_f(float x) { return 0.5f * x * (1.0f + erf(x * 0.70710678118654752f)); }

#define BM 128
#define BN 128
#define BK 16

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void gemm_f32(__global const half* A, __global const half* W, __global const float* bias,
              __global float* Cf, __global half* Ch, const int M, const int K, const int N, const int act)
{
    __local float4 As[2 * BK * (BM / 4)];                  // [벌][k][행] : 2 x 16 x 128 float (16 KB)
    __local float4 Ws[2 * BK * (BN / 4)];                  // [벌][k][열]
    __local float* Asf = (__local float*)As;
    __local float* Wsf = (__local float*)Ws;

    const int tid = get_local_id(0);
    const int tx = tid & 15, ty = tid >> 4;
    const int row0 = get_group_id(1) * BM, col0 = get_group_id(0) * BN;

    // 옮겨 담기 담당: work-item 둘이 한 행을 나눠 k 8칸씩 (16 byte 한 번에 읽기)
    // k 8~15 칸은 열 번호의 bit 4 를 뒤집어 쓴다 (lr ^ 16). 같은 warp 의 두 무리가 서로 다른 bank 에 써서 충돌이 없다
    const int lr = tid >> 1, lk = (tid & 1) * 8;
    const int lsw = lr ^ ((tid & 1) << 4);
    int ar = row0 + lr;
    if (ar > M - 1) ar = M - 1;                            // M 을 넘는 행은 아무 행이나 읽는다 (결과를 쓰지 않는다)
    __global const half* pa = A + (size_t)ar * K + lk;
    __global const half* pw = W + (size_t)(col0 + lr) * K + lk;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

    uint4 qa = *(__global const uint4*)pa;                 // 첫 조각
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
    const int ty4 = ty ^ 4, tx4 = tx ^ 4;                  // k 8~15 칸에서 읽을 자리 (쓸 때 뒤집은 bit 4 = float4 번호의 bit 2)
    for (int t = 0; t < nt; t++) {
        const int cur = t & 1;
        if (t + 1 < nt) {                                  // 다음 조각을 register 로 (곱하는 동안 도착한다)
            qa = *(__global const uint4*)(pa + (t + 1) * BK);
            qw = *(__global const uint4*)(pw + (t + 1) * BK);
        }
        __local const float4* a4 = As + cur * (BK * BM / 4);
        __local const float4* w4 = Ws + cur * (BK * BN / 4);
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            const int ya = (k < 8) ? ty : ty4;
            const int xb = (k < 8) ? tx : tx4;
            float4 a0 = a4[k * 32 + ya];                   // 행 ty*4 ~ +3
            float4 a1 = a4[k * 32 + 16 + ya];              // 행 64 + ty*4 ~ +3
            float4 b0 = w4[k * 32 + xb];                   // 열 tx*4 ~ +3
            float4 b1 = w4[k * 32 + 16 + xb];              // 열 64 + tx*4 ~ +3
            float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            float bv[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        if (t + 1 < nt) {                                  // 미리 읽은 조각을 다른 벌에 쓴다
            float8 ra = vload_half8(0, (const __private half*)&qa);
            float8 rw = vload_half8(0, (const __private half*)&qw);
            __local float* a = Asf + (cur ^ 1) * (BK * BM) + lk * BM + lsw;
            __local float* w = Wsf + (cur ^ 1) * (BK * BN) + lk * BN + lsw;
            a[0 * BM] = ra.s0; a[1 * BM] = ra.s1; a[2 * BM] = ra.s2; a[3 * BM] = ra.s3;
            a[4 * BM] = ra.s4; a[5 * BM] = ra.s5; a[6 * BM] = ra.s6; a[7 * BM] = ra.s7;
            w[0 * BN] = rw.s0; w[1 * BN] = rw.s1; w[2 * BN] = rw.s2; w[3 * BN] = rw.s3;
            w[4 * BN] = rw.s4; w[5 * BN] = rw.s5; w[6 * BN] = rw.s6; w[7 * BN] = rw.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);                      // 두 벌을 번갈아 쓰므로 조각마다 한 번이면 된다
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

