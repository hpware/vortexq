// Small-batch VQ4 dense GEMM on int8 tensor cores (sm_80+): out[b*M+row] = W[row,:] . x[b,:], B <= 16.
// One warp = 16 weight rows x all K; tokens are the N dim (two n8 tiles). Per k32 step each thread expands
// its codebook bytes straight into the A fragment (m16n8k32 s8 row.col), so B = 16 costs about one GEMV.
__device__ __forceinline__ void sfx_mma_s8(int (&c)[4], const int (&a)[4], int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();   // host disables the mma path below sm_80
#endif
}
template <typename OutT, int NT, int KS>   // NT = n8 token tiles (1: B <= 8, 2: B <= 16); KS = warps splitting K
__global__ void __launch_bounds__(32 * KS) vq4_mma_batch_kernel(
    int B, int M, int K,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint32_t* __restrict__ i0_u32, const uint32_t* __restrict__ i1_u32,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_all, const float* __restrict__ x_sc_all,
    OutT* __restrict__ out_all) {
    __shared__ int sm_cb[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sm_cb[i] = cb4_i1[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int row0 = blockIdx.x * 16;
    const int n_u32 = K >> 4, n_groups = K >> 7, n_blks = K >> 8;
    const int ra = min(row0 + gid, M - 1), rb = min(row0 + gid + 8, M - 1);
    const uint32_t* a0p = i0_u32 + (size_t)ra * n_u32; const uint32_t* b0p = i0_u32 + (size_t)rb * n_u32;
    const uint32_t* a1p = i1_u32 + (size_t)ra * n_u32; const uint32_t* b1p = i1_u32 + (size_t)rb * n_u32;
    float accf[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { accf[t][0] = accf[t][1] = accf[t][2] = accf[t][3] = 0.f; }
    for (int g = warp; g < n_groups; g += KS) {
        int c0[NT][4], c1[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0; c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0; }
        // k is permuted inside each k64 chunk (same order in A and B): thread tig owns word (wb + tig) of its two
        // rows, so every loaded index word is used whole; bytes 0,1 feed step 0 and bytes 2,3 feed step 1.
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int wq = g * 8 + h * 4 + tig;
            const uint32_t qa = __ldg(a0p + wq), qb = __ldg(b0p + wq), pa = __ldg(a1p + wq), pb = __ldg(b1p + wq);
            const int A0s0[4] = {sm_cb[qa & 255], sm_cb[qb & 255], sm_cb[(qa >> 8) & 255], sm_cb[(qb >> 8) & 255]};
            const int A1s0[4] = {sm_cb[pa & 255], sm_cb[pb & 255], sm_cb[(pa >> 8) & 255], sm_cb[(pb >> 8) & 255]};
            const int A0s1[4] = {sm_cb[(qa >> 16) & 255], sm_cb[(qb >> 16) & 255], sm_cb[qa >> 24], sm_cb[qb >> 24]};
            const int A1s1[4] = {sm_cb[(pa >> 16) & 255], sm_cb[(pb >> 16) & 255], sm_cb[pa >> 24], sm_cb[pb >> 24]};
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int tok = t * 8 + gid;
                int4 xv = make_int4(0, 0, 0, 0);
                if (tok < B) xv = __ldg(x_i8_all + (size_t)tok * n_u32 + wq);
                sfx_mma_s8(c0[t], A0s0, xv.x, xv.y);
                sfx_mma_s8(c1[t], A1s0, xv.x, xv.y);
                sfx_mma_s8(c0[t], A0s1, xv.z, xv.w);
                sfx_mma_s8(c1[t], A1s1, xv.z, xv.w);
            }
        }
        const float sa0 = __half2float(__ldg(s0_all + (size_t)ra * n_groups + g)), sa1 = __half2float(__ldg(s1_all + (size_t)ra * n_groups + g));
        const float sb0 = __half2float(__ldg(s0_all + (size_t)rb * n_groups + g)), sb1 = __half2float(__ldg(s1_all + (size_t)rb * n_groups + g));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tk0 = t * 8 + tig * 2, tk1 = tk0 + 1;
            const float x0s = tk0 < B ? __ldg(x_sc_all + (size_t)tk0 * n_blks + (g >> 1)) : 0.f;
            const float x1s = tk1 < B ? __ldg(x_sc_all + (size_t)tk1 * n_blks + (g >> 1)) : 0.f;
            accf[t][0] += x0s * (sa0 * (float)c0[t][0] + sa1 * (float)c1[t][0]);
            accf[t][1] += x1s * (sa0 * (float)c0[t][1] + sa1 * (float)c1[t][1]);
            accf[t][2] += x0s * (sb0 * (float)c0[t][2] + sb1 * (float)c1[t][2]);
            accf[t][3] += x1s * (sb0 * (float)c0[t][3] + sb1 * (float)c1[t][3]);
        }
    }
    __shared__ float red[KS > 1 ? KS - 1 : 1][NT * 4][32];
    if (KS > 1) {
        if (warp > 0) {
            #pragma unroll
            for (int t = 0; t < NT; ++t)
                #pragma unroll
                for (int j = 0; j < 4; ++j) red[warp - 1][t * 4 + j][lane] = accf[t][j];
        }
        __syncthreads();
        if (warp > 0) return;
        #pragma unroll
        for (int w = 0; w < KS - 1; ++w)
            #pragma unroll
            for (int t = 0; t < NT; ++t)
                #pragma unroll
                for (int j = 0; j < 4; ++j) accf[t][j] += red[w][t * 4 + j][lane];
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int tk0 = t * 8 + tig * 2, tk1 = tk0 + 1, r0 = row0 + gid, r1 = row0 + gid + 8;
        if (tk0 < B && r0 < M) out_all[(size_t)tk0 * M + r0] = (OutT)(accf[t][0] * cb4_scale);
        if (tk1 < B && r0 < M) out_all[(size_t)tk1 * M + r0] = (OutT)(accf[t][1] * cb4_scale);
        if (tk0 < B && r1 < M) out_all[(size_t)tk0 * M + r1] = (OutT)(accf[t][2] * cb4_scale);
        if (tk1 < B && r1 < M) out_all[(size_t)tk1 * M + r1] = (OutT)(accf[t][3] * cb4_scale);
    }
}
template <typename OutT>
static void launch_vq4_mma(int B, int M, int K, const half* s0, const half* s1, const uint32_t* i0, const uint32_t* i1,
                           const int* cb, float cbs, const int4* x, const float* xs, OutT* out, cudaStream_t st) {
    dim3 grid((M + 15) / 16);
    if (K >= 4096 || M <= 1024) {   // few rows or long K: more warps per row tile
        if (B <= 8) vq4_mma_batch_kernel<OutT, 1, 8><<<grid, 256, 0, st>>>(B, M, K, s0, s1, i0, i1, cb, cbs, x, xs, out);
        else vq4_mma_batch_kernel<OutT, 2, 8><<<grid, 256, 0, st>>>(B, M, K, s0, s1, i0, i1, cb, cbs, x, xs, out);
    } else {
        if (B <= 8) vq4_mma_batch_kernel<OutT, 1, 4><<<grid, 128, 0, st>>>(B, M, K, s0, s1, i0, i1, cb, cbs, x, xs, out);
        else vq4_mma_batch_kernel<OutT, 2, 4><<<grid, 128, 0, st>>>(B, M, K, s0, s1, i0, i1, cb, cbs, x, xs, out);
    }
}
