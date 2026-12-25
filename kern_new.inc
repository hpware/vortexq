// New grouped MoE VQ2 kernel: multi-row warps, compile-time K, all weight loads issued before math.
// LPR lanes per row, RPL rows per lane-group; rows per warp = (32/LPR)*RPL, 8 warps per block.
template <bool U8S, int MAXB, int K, int LPR, int RPL>
__global__ void __launch_bounds__(256) moe_vq2_grp2_kernel(
    ExpAlt alt, int M, bool per_bs_x,
    const int* __restrict__ d_n_unique,
    const int* __restrict__ u_exp, const int* __restrict__ u_off, const int* __restrict__ u_cnt,
    const int* __restrict__ g_bs,
    const half* __restrict__ scales_all, const uint32_t* __restrict__ idx_all,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x_i8_all, const float* __restrict__ x_sc_all,
    half* __restrict__ out_all, const uint8_t* __restrict__ s0_u8_all) {
    constexpr int NU = K / 16, NG = K / 128, NB = K / 256, IT = NU / LPR, G = 32 / LPR, RPW = G * RPL;
    int uid = blockIdx.y;
    if (uid >= *d_n_unique) return;
    __shared__ int sm_cb[256];
    int tid = threadIdx.x;
    sm_cb[tid] = cb4_i1[tid];
    int warp = tid >> 5, lane = tid & 31, grp = lane / LPR, sub = lane % LPR;
    int row0 = (blockIdx.x * 8 + warp) * RPW + grp * RPL;
    int expert = u_exp[uid], off = u_off[uid], cnt = min(MAXB, u_cnt[uid]);
    if (alt.remap) { int c_ = __ldg(alt.remap + expert); if (c_ < 0) { if (c_ <= -VQ6_DCOFF) { expert = -VQ6_DCOFF - c_; scales_all = alt.ds0; idx_all = (const uint32_t*)alt.di0; s0_u8_all = alt.ds0u8; } else { expert = -1 - c_; scales_all = alt.s0; idx_all = (const uint32_t*)alt.i0; s0_u8_all = alt.s0u8; } } else expert = c_; }
    // issue all weight loads first
    uint32_t q[RPL][IT];
    float s[RPL][IT];
    bool ok = row0 < M;
    if (ok) {
        #pragma unroll
        for (int r = 0; r < RPL; ++r) {
            size_t g_row = (size_t)expert * M + row0 + r;
            const uint32_t* ri = idx_all + g_row * NU;
            #pragma unroll
            for (int it = 0; it < IT; ++it) {
                int idx = sub + it * LPR;
                q[r][it] = __ldg(ri + idx);
                s[r][it] = U8S ? (float)__ldg(s0_u8_all + g_row * NG + (idx >> 3)) : __half2float(__ldg(scales_all + g_row * NG + (idx >> 3)));
            }
        }
    }
    __syncthreads();
    if (!ok) return;
    float osc[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) {
        size_t g_row = (size_t)expert * M + row0 + r;
        osc[r] = U8S ? (cb4_scale * __half2float(__ldg(scales_all + (g_row >> 4))) * (1.0f / 255.0f)) : cb4_scale;
    }
    // tokens in chunks of 4 (weights stay in registers) -> low register pressure for any cnt
    for (int j0 = 0; j0 < cnt; j0 += 4) {
        int nj = min(4, cnt - j0);
        int bs_list[4];
        float acc[RPL][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { bs_list[j] = j < nj ? g_bs[off + j0 + j] : 0;
            #pragma unroll
            for (int r = 0; r < RPL; ++r) acc[r][j] = 0.0f; }
        #pragma unroll
        for (int it = 0; it < IT; ++it) {
            int idx = sub + it * LPR;
            int c[RPL][4];
            #pragma unroll
            for (int r = 0; r < RPL; ++r) { uint32_t w = q[r][it]; c[r][0] = sm_cb[w & 255]; c[r][1] = sm_cb[(w >> 8) & 255]; c[r][2] = sm_cb[(w >> 16) & 255]; c[r][3] = sm_cb[w >> 24]; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) if (j < nj) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * NU + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * NB + (idx >> 4));
                #pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    int d = dp4a(c[r][0], xv.x, dp4a(c[r][1], xv.y, dp4a(c[r][2], xv.z, dp4a(c[r][3], xv.w, 0))));
                    acc[r][j] = fmaf(s[r][it] * xsc, (float)d, acc[r][j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (j < nj) {
            #pragma unroll
            for (int r = 0; r < RPL; ++r) {
                float a = acc[r][j];
                #pragma unroll
                for (int m = LPR / 2; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
                if (sub == 0) out_all[(size_t)bs_list[j] * M + row0 + r] = __float2half(a * osc[r]);
            }
        }
    }
}

