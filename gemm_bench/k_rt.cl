#define BM 128
#define BN 128
#define BK 32
#define TM 8
#define TN 8
#define LX (BN / TN)                            // work-group 의 가로 work-item 수 (16)
#define LY (BM / TM)                            // 세로 work-item 수 (16)
#define NT (LX * LY)                            // work-group 의 work-item 수 (256)
#define ASTR (BM + 4)                           // local memory 한 줄 길이. 4칸을 더 두어 bank 충돌을 줄인다
#define BSTR (BN + 4)
#define LD4(p) (*(__local float4*)(p))          // local memory 에서 float4 하나
float gelu_f(float x) { return 0.5f * x * (1.0f + erf(x * 0.70710678118654752f)); }
__kernel __attribute__((reqd_work_group_size(LX, LY, 1)))
void gemm_rt(__global const float* A, __global const float* B, __global const float* bias,
             __global float* C, const int M, const int K, const int N, const int act)
{
    int tx = get_local_id(0), ty = get_local_id(1), tid = ty * LX + tx;          // 1 내 자리
    int row0 = get_group_id(1) * BM, col0 = get_group_id(0) * BN;
    __local float As[BK * ASTR] __attribute__((aligned(16)));                     // local memory 둘, A 조각과 B 조각
    __local float Bs[BK * BSTR] __attribute__((aligned(16)));
    float acc[TM][TN];                                                            // 2 register 에 쌓을 합
    #pragma unroll
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
    for (int kt = 0; kt < K; kt += BK) {                                          // 3 조각 올리기
        for (int it = 0; it < BM * (BK / 4) / NT; it++) {                         // A 조각, 행과 열을 바꿔 As[k][행]
            int idx = it * NT + tid, r = idx / (BK / 4), c4 = idx % (BK / 4);
            float4 v = (row0 + r < M) ? vload4(0, A + (row0 + r) * K + kt + c4 * 4) : (float4)(0.0f);
            As[(c4 * 4) * ASTR + r] = v.x;      As[(c4 * 4 + 1) * ASTR + r] = v.y;
            As[(c4 * 4 + 2) * ASTR + r] = v.z;  As[(c4 * 4 + 3) * ASTR + r] = v.w;
        }
        for (int it = 0; it < BK * (BN / 4) / NT; it++) {                         // B 조각 Bs[k][열]
            int idx = it * NT + tid, k = idx / (BN / 4), n4 = idx % (BN / 4);
            LD4(Bs + k * BSTR + n4 * 4) = vload4(0, B + (kt + k) * N + col0 + n4 * 4);
        }
        barrier(CLK_LOCAL_MEM_FENCE);                                             // 4 조각 계산, 모두 올린 뒤에 읽는다
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
            for (int q = 0; q < TM / 4; q++) vstore4(LD4(As + k * ASTR + ty * TM + q * 4), q, a);
            for (int q = 0; q < TN / 4; q++) vstore4(LD4(Bs + k * BSTR + q * LX * 4 + tx * 4), q, b);
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);                                             // 모두 다 읽은 뒤에 다음 조각을 올린다
    }
    #pragma unroll                                                                // 5 마무리, bias 와 GELU 또는 residual
    for (int i = 0; i < TM; i++) {
        int row = row0 + ty * TM + i;
        if (row < M)
            for (int q = 0; q < TN / 4; q++) {
                int col = col0 + q * LX * 4 + tx * 4;                             // B 를 읽은 열 식과 같아야 한다
                float4 v = vload4(q, acc[i]) + vload4(0, bias + col);
                if (act == 1) { v.x = gelu_f(v.x); v.y = gelu_f(v.y); v.z = gelu_f(v.z); v.w = gelu_f(v.w); }
                if (act == 2) v = v + vload4(0, C + row * N + col);              // residual: 원래 C 에 더한다
                vstore4(v, 0, C + row * N + col);
            }
    }
}

