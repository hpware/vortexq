// VQ4 dp4a GEMV v2: LPR lanes per row, RPL rows per lane group, KS warps split K (smem reduce). 256 threads.
template <typename OutT, int LPR, int RPL, int KS>
__global__ void __launch_bounds__(256) vq4_gemv2_kernel(
    int M, int K,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_u32, const uint32_t* __restrict__ i1_u32,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales, OutT* __restrict__ out) {
    constexpr int G = 32 / LPR, RW = 8 / KS, RPB = RW * G * RPL;
    __shared__ int sm_cb[256];
    __shared__ float red[KS > 1 ? KS : 1][RPB];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    __syncthreads();
    int warp = tid >> 5, lane = tid & 31, kw = warp % KS, rw = warp / KS, grp = lane / LPR, sub = lane % LPR;
    int rloc = (rw * G + grp) * RPL;
    int row0 = blockIdx.x * RPB + rloc;
    int n_u32 = K >> 4, n_groups = K >> 7;
    float acc[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) acc[r] = 0.0f;
    if (row0 < M) {
        #pragma unroll 4
        for (int idx = kw * LPR + sub; idx < n_u32; idx += KS * LPR) {
            int4 xv = __ldg(x_i8_4 + idx);
            float xsc = __ldg(x_scales + (idx >> 4));
            int g = idx >> 3;
            #pragma unroll
            for (int r = 0; r < RPL; ++r) {
                size_t rr = (size_t)min(row0 + r, M - 1);
                uint32_t q0 = __ldg(i0_u32 + rr * n_u32 + idx), q1 = __ldg(i1_u32 + rr * n_u32 + idx);
                float s0 = __half2float(__ldg(s0_all + rr * n_groups + g)) * xsc, s1 = __half2float(__ldg(s1_all + rr * n_groups + g)) * xsc;
                int d0 = dp4a(sm_cb[q0 & 255], xv.x, dp4a(sm_cb[(q0 >> 8) & 255], xv.y, dp4a(sm_cb[(q0 >> 16) & 255], xv.z, dp4a(sm_cb[q0 >> 24], xv.w, 0))));
                int d1 = dp4a(sm_cb[q1 & 255], xv.x, dp4a(sm_cb[(q1 >> 8) & 255], xv.y, dp4a(sm_cb[(q1 >> 16) & 255], xv.z, dp4a(sm_cb[q1 >> 24], xv.w, 0))));
                acc[r] = fmaf(s0, (float)d0, fmaf(s1, (float)d1, acc[r]));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
        #pragma unroll
        for (int m = LPR / 2; m > 0; m >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], m);
    }
    if constexpr (KS > 1) {
        if (sub == 0) {
            #pragma unroll
            for (int r = 0; r < RPL; ++r) red[kw][rloc + r] = acc[r];
        }
        __syncthreads();
        if (kw != 0 || sub != 0) return;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) { float a = 0.0f;
            #pragma unroll
            for (int k = 0; k < KS; ++k) a += red[k][rloc + r];
            acc[r] = a; }
    } else {
        if (sub != 0) return;
    }
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
        int row = row0 + r;
        if (row < M) out[row] = (OutT)(acc[r] * cb4_scale);
    }
}
template <typename OutT, int LPR, int RPL, int KS>
static inline void launch_gemv2(int M, int K, const half* s0, const half* s1, const uint32_t* i0, const uint32_t* i1, const int* cb, float sc, const int4* x, const float* xs, OutT* out, cudaStream_t st) {
    constexpr int RPB = (8 / KS) * (32 / LPR) * RPL;
    vq4_gemv2_kernel<OutT, LPR, RPL, KS><<<(M + RPB - 1) / RPB, 256, 0, st>>>(M, K, s0, s1, i0, i1, cb, sc, x, xs, out);
}
