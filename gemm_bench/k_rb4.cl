#define ROWS 4
__kernel void gemm_rb4(__global const float *X, __global const float *W, __global const float *bias, __global float* Y, int M, int in_dim, int out_dim, int act){
	int col = get_global_id(0)*4, row = get_global_id(1)*ROWS;
	if(col>=out_dim || row >= M) return;

	float4 sum[ROWS];
#pragma unroll
	for(int i=0;i<ROWS; i++){
		sum[i]=0.0f;
	}

	for(int k=0;k<in_dim;k+=4){
		float4 w0 = vload4(0, W + (k+0)*out_dim+ col);
		float4 w1 = vload4(0, W + (k+1)*out_dim+ col);
		float4 w2 = vload4(0, W + (k+2)*out_dim+ col);
		float4 w3 = vload4(0, W + (k+3)*out_dim+ col);

#pragma unroll
		for(int r=0;r<ROWS;r++){
			float4 x = vload4(0, X + (row+r)* in_dim + k);
			sum[r] = fma((float4)(x.x), w0, sum[r]);
			sum[r] = fma((float4)(x.y), w1, sum[r]);
			sum[r] = fma((float4)(x.z), w2, sum[r]);
			sum[r] = fma((float4)(x.w), w3, sum[r]);
		}
	}

	float4 b = vload4(0, bias + col);

#pragma unroll
	for(int r=0; r<ROWS;r++){
		if( row +r < M ){
			float4 y = sum[r] + b;
			if(act == 1)                                   // GELU (erf)
				y = 0.5f * y * (1.0f + erf(y*0.70710678118654752f));
			if(act == 2)                                   // residual: 원래 Y 에 더한다
				y = y + vload4(0, Y + (row+r)*out_dim + col);
			vstore4(y,0, Y + (row+r)*out_dim + col);
		}
	}
}

