// fp16 small-batch GEMM, vectorized: 1 row per warp, each lane 8 halfs (16 B) per step. Requires K % 256 == 0.
template <int MAXB>
__global__ void __launch_bounds__(256) fp16_gemm_batch_v_kernel(
    int B, int M, int K, const half* __restrict__ W, const half* __restrict__ x_all, float* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    const int4* wr = (const int4*)(W + (size_t)row * K);
    int n8 = K >> 3;
    float acc[MAXB];
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        int4 wv = __ldg(wr + i);
        const half2* wh = (const half2*)&wv;
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]), w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        #pragma unroll
        for (int b = 0; b < MAXB; ++b) if (b < B) {
            int4 xv = __ldg((const int4*)(x_all + (size_t)b * K) + i);
            const half2* xh = (const half2*)&xv;
            float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]), x2 = __half22float2(xh[2]), x3 = __half22float2(xh[3]);
            float a = acc[b];
            a = fmaf(w0.x, x0.x, a); a = fmaf(w0.y, x0.y, a); a = fmaf(w1.x, x1.x, a); a = fmaf(w1.y, x1.y, a);
            a = fmaf(w2.x, x2.x, a); a = fmaf(w2.y, x2.y, a); a = fmaf(w3.x, x3.x, a); a = fmaf(w3.y, x3.y, a);
            acc[b] = a;
        }
    }
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) if (b < B) {
        float a = acc[b];
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) out_all[(size_t)b * M + row] = a;
    }
}

// Small-M variant: 1 row per CTA, K split across the 8 warps (K % 256 == 0), smem reduce.
template <int MAXB>
__global__ void __launch_bounds__(256) fp16_gemm_batch_ks_kernel(
    int B, int M, int K, const half* __restrict__ W, const half* __restrict__ x_all, float* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x;
    const int4* wr = (const int4*)(W + (size_t)row * K);
    int n8 = K >> 3;
    __shared__ float red[8][MAXB];
    float acc[MAXB];
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;
    for (int i = threadIdx.x; i < n8; i += 256) {
        int4 wv = __ldg(wr + i);
        const half2* wh = (const half2*)&wv;
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]), w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        #pragma unroll
        for (int b = 0; b < MAXB; ++b) if (b < B) {
            int4 xv = __ldg((const int4*)(x_all + (size_t)b * K) + i);
            const half2* xh = (const half2*)&xv;
            float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]), x2 = __half22float2(xh[2]), x3 = __half22float2(xh[3]);
            float a = acc[b];
            a = fmaf(w0.x, x0.x, a); a = fmaf(w0.y, x0.y, a); a = fmaf(w1.x, x1.x, a); a = fmaf(w1.y, x1.y, a);
            a = fmaf(w2.x, x2.x, a); a = fmaf(w2.y, x2.y, a); a = fmaf(w3.x, x3.x, a); a = fmaf(w3.y, x3.y, a);
            acc[b] = a;
        }
    }
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) if (b < B) {
        float a = acc[b];
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) red[warp][b] = a;
    }
    __syncthreads();
    if (threadIdx.x < B) {
        float a = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) a += red[w][threadIdx.x];
        out_all[(size_t)threadIdx.x * M + row] = a;
    }
}

// dispatch: B <= 16, K % 256 == 0
static inline void launch_fp16_gemm_small(int B, int M, int K, const half* W, const half* x, float* out, cudaStream_t st) {
    if (M <= 64) { if (B <= 4) fp16_gemm_batch_ks_kernel<4><<<M, 256, 0, st>>>(B, M, K, W, x, out); else fp16_gemm_batch_ks_kernel<16><<<M, 256, 0, st>>>(B, M, K, W, x, out); }
    else { if (B <= 4) fp16_gemm_batch_v_kernel<4><<<(M + 7) / 8, 256, 0, st>>>(B, M, K, W, x, out); else fp16_gemm_batch_v_kernel<16><<<(M + 7) / 8, 256, 0, st>>>(B, M, K, W, x, out); }
}
