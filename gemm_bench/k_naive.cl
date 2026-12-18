// Naive: 출력 한 칸을 work-item 하나가 맡는다.
// 합은 private 변수(sum)에 쌓고, A 와 W 는 모두 global memory 에서 바로 읽는다.
// W 는 host 가 [in][out] 으로 뒤집어 둔 것이라 이웃 work-item 이 이웃 주소를 읽는다 (coalesced).
// 인자 8개의 순서와 act 의 뜻은 제출본 RB4, RT 와 같다 (0 그대로, 1 GELU, 2 residual 더하기)
// global (out_dim, M 을 16 의 배수로 올린 수), local (16, 16)
__kernel void gemm_naive(__global const float* X, __global const float* W, __global const float* bias,
                         __global float* Y, int M, int in_dim, int out_dim, int act)
{
    int col = get_global_id(0), row = get_global_id(1);
    if (col >= out_dim || row >= M) return;
    float sum = 0.0f;
    for (int k = 0; k < in_dim; k++)
        sum += X[row * in_dim + k] * W[k * out_dim + col];
    sum += bias[col];
    if (act == 1) sum = 0.5f * sum * (1.0f + erf(sum * 0.70710678118654752f));
    if (act == 2) sum = sum + Y[row * out_dim + col];
    Y[row * out_dim + col] = sum;
}
