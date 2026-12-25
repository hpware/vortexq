#pragma once
// Large-chunk prefill ("--pf-batch N", N up to a few thousand tokens per chunk).
//
// Every kernel here reproduces the per-token floating-point operation order of the B<=32 prefill kernels
// (vortexq_prefill.cuh / the per-token attention + PLE kernels), so a prompt prefilled in big chunks leaves
// bit-identical KV caches, DeltaNet/conv states and hidden states (verified with --pf-check).
//
// * VQ GEMMs (dense VQ4, grouped MoE VQ2/VQ4/VQ15): the integer dot products run on int8 tensor cores
//   (mma.m16n8k16 / m16n8k32, one MMA per 16- or 32-element index word, exact in int32). The fp32 epilogue then
//   replays the dp4a kernels' accumulation: lane L of the old warp accumulated index words L, L+32, L+64, ...
//   and the 32 lane sums were combined by an xor butterfly. Here each thread walks the 32 lane chains in
//   bit-reversed order, which visits the butterfly tree's leaves left to right, and folds them with a 5-entry
//   stack: same additions, same order. int32 -> fp32 conversion uses the exact 1.5*2^23 trick (accumulator
//   pre-loaded with the magic bits). The CTA's weight rows (full K, still compressed) sit in shared memory in
//   chain order; activations come from L1/L2.
// * Full attention: one CTA per (KV head, split, 4 queries) reproduces the split-K online softmax chains of
//   qwen4_flash_decode_split_kernel (8 threads per (query, head), each owning 32 dims = one old warp), then the
//   old reduce kernel combines the 32 splits.
// * Everything else (norms, RoPE/KV store, PLE, embedding, conv/DeltaNet recurrences) is the old per-token code
//   with a token index on blockIdx.y, or a sequential loop over the chunk.

#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>

namespace bpf {

constexpr int MAGIC_I = 0x4B400000;      // bits of 1.5 * 2^23
constexpr float MAGIC_F = 12582912.0f;   // int32 d in (-2^22, 2^22): as_float(MAGIC_I + d) - MAGIC_F == (float)d exactly
constexpr int ATT_QB = 4;                // queries per attention CTA
constexpr int ATT_TK = 16;               // keys per shared-memory tile
constexpr int ATT_PAD = 36;              // floats per 32 dims in the K/V tile (bank-conflict padding)

__host__ __device__ constexpr int brev5(int k) {
    return ((k & 1) << 4) | ((k & 2) << 2) | (k & 4) | ((k & 8) >> 2) | ((k & 16) >> 4);
}

__device__ __forceinline__ float magic_f(int v) { return __int_as_float(v) - MAGIC_F; }

__device__ __forceinline__ void mma_k16(int (&c)[4], int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#endif
}
__device__ __forceinline__ void mma_k32(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// ------------------------------------------------------------------------------------------------
// Exact VQ GEMM on tensor cores
// ------------------------------------------------------------------------------------------------
struct XG {
    int M = 0, K = 0, B = 0, tpb = 0;          // rows, cols, dense: tokens and tokens per CTA (blockIdx.y)
    const half* s0 = nullptr; const half* s1 = nullptr;
    const uint8_t* s0u8 = nullptr; const uint8_t* s1u8 = nullptr;
    const uint8_t* i0 = nullptr; const uint8_t* i1 = nullptr;
    const int* cb = nullptr; float cbs = 0.0f;  // int[256] (cb4) or int2[256] (cb8)
    const int8_t* x = nullptr; const float* xsc = nullptr;
    half* out = nullptr;
    // grouped MoE (blockIdx.y = unique expert)
    ExpAlt alt; const int* n_unique = nullptr; const int* u_exp = nullptr; const int* u_off = nullptr;
    const int* u_cnt = nullptr; const int* g_bs = nullptr; int per_bs_x = 0;
};

template <int QT> struct QTr {
    static constexpr int NARR = (QT == TYPE_VQ2) ? 1 : 2;   // smem word arrays (VQ4: i0,i1; VQ15: base,sym)
    static constexpr int NSC = (QT == TYPE_VQ4) ? 2 : 1;    // scale arrays
    static constexpr int ESH = (QT == TYPE_VQ15) ? 5 : 4;   // log2 elements per index word
};


// Index words per row -> chain length NJ (compile-time variants)
// (chains must be full: n_u < 32 or a multiple of 32; anything else gets no kernel)
static inline int xg_nj(int qt, int K) { int n_u = K >> ((qt == TYPE_VQ15) ? 5 : 4); return (n_u > 32 && (n_u & 31)) ? -1 : (n_u + 31) >> 5; }

// Shared memory bytes for a CTA with RS row slices (RT = 16 * RS rows) and TG token groups.
// Dense VQ4 with long rows (NJ >= 16) reads its weight words straight from global memory (L1-cached and shared by the
// CTA's warps) instead of staging 16 full rows, which would leave room for only one CTA per SM.
__host__ __device__ constexpr bool xg_wgl(int qt, bool moe, int nj) { return !moe && qt == TYPE_VQ4 && nj >= 16; }
static inline size_t xg_smem(int qt, int K, int RS, int TG, bool moe) {
    int RT = 16 * RS;
    int esh = (qt == TYPE_VQ15) ? 5 : 4;
    int n_u = K >> esh, NJ = (n_u + 31) >> 5, WS = 32 * NJ + 1, GS = (K >> 7) + 1, n_blks = K >> 8;
    int narr = (qt == TYPE_VQ2) ? 1 : 2, nsc = (qt == TYPE_VQ4) ? 2 : 1;
    if (xg_wgl(qt, moe, NJ)) narr = 0;
    return 2048 + (size_t)narr * RT * WS * 4 + (size_t)nsc * RT * GS * 4 + (size_t)RT * 4 +
           (size_t)TG * 16 * (n_blks + 1) * 4;
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gsrc) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gsrc));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

// CTA = RS row slices x TG token groups (one warp each). Weight rows sit in shared memory; each thread loads its
// mma B fragments (activations) directly from global memory, XG_PD units ahead, so the main loop has no barriers.
template <int QT, bool U8S, bool MOE, int RS, int TG, int NJ>
__global__ void __launch_bounds__(32 * RS * TG) xg_kernel(const XG a) {
#if __CUDA_ARCH__ >= 800
    using T = QTr<QT>;
    constexpr int RT = 16 * RS;
    constexpr int NT = 32 * RS * TG, GT = 32 * RS;
    constexpr int EB = (QT == TYPE_VQ15) ? 32 : 16;          // activation bytes per index word
    constexpr int JB = NJ < 4 ? NJ : 4, NJB = NJ / JB;       // index words per unit, units per chain
    constexpr int NU = 32 * NJB;                             // units (leaf, word block) per n-group
    constexpr int XG_PD = JB >= 4 ? 2 : 8 / JB;              // B-fragment prefetch distance in units
    constexpr int WS = 32 * NJ + 1;
    constexpr bool WGL = xg_wgl(QT, MOE, NJ);
    extern __shared__ __align__(16) unsigned char xg_sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int M = a.M, K = a.K;
    const int n_u = K >> T::ESH;
    const int n_g = K >> 7, GS = n_g + 1, n_blks = K >> 8, XS = n_blks + 1;

    const half* s0 = a.s0; const half* s1 = a.s1;
    const uint8_t* s0u = a.s0u8; const uint8_t* s1u = a.s1u8;
    const uint8_t* i0 = a.i0; const uint8_t* i1 = a.i1;
    int expert = 0, off = 0, cnt, tok0 = 0;
    if constexpr (MOE) {
        int uid = blockIdx.y;
        if (uid >= *a.n_unique) return;
        expert = a.u_exp[uid]; off = a.u_off[uid]; cnt = a.u_cnt[uid];
        if (a.alt.remap) {
            int c_ = __ldg(a.alt.remap + expert);
            if (c_ < 0) {
                if (c_ <= -VQ6_DCOFF) {
                    expert = -VQ6_DCOFF - c_;
                    s0 = a.alt.ds0; s1 = a.alt.ds1; s0u = a.alt.ds0u8; s1u = a.alt.ds1u8; i0 = a.alt.di0; i1 = a.alt.di1;
                } else {
                    expert = -1 - c_;
                    s0 = a.alt.s0; s1 = a.alt.s1; s0u = a.alt.s0u8; s1u = a.alt.s1u8; i0 = a.alt.i0; i1 = a.alt.i1;
                }
            } else expert = c_;
        }
    } else {
        tok0 = blockIdx.y * a.tpb;
        cnt = min(a.tpb, a.B - tok0);
    }
    const int r0 = blockIdx.x * RT;
    const size_t grow0 = (size_t)expert * M + r0;

    int* sm_cb = (int*)xg_sm;
    uint32_t* sw = (uint32_t*)(xg_sm + 2048);
    float* ssc = (float*)(sw + (WGL ? 0 : T::NARR * RT * WS));
    float* sos = ssc + T::NSC * RT * GS;
    float* sxs_all = sos + RT;

    // ---- stage codebook, weight rows (chain order), scales ----
    if (QT == TYPE_VQ15) { for (int i = tid; i < 512; i += NT) sm_cb[i] = a.cb[i]; }
    else { for (int i = tid; i < 256; i += NT) sm_cb[i] = a.cb[i]; }
    {
        // 16-byte loads, unrolled so many are in flight (n_u is a multiple of 4 for every supported K)
        auto stage4 = [&](const uint32_t* src, uint32_t* dst) {
            if (((uintptr_t)src & 15) || (n_u & 3)) {
                for (int w = tid; w < RT * n_u; w += NT) {
                    int r = w / n_u, idx = w - r * n_u;
                    dst[r * WS + (idx & 31) * NJ + (idx >> 5)] = __ldg(src + w);
                }
                return;
            }
            const uint4* s4 = (const uint4*)src;
            const int n4 = RT * n_u / 4;
            #pragma unroll 4
            for (int w4 = tid; w4 < n4; w4 += NT) {
                uint4 v = __ldg(s4 + w4);
                int w = w4 * 4, r = w / n_u, idx = w - r * n_u;
                uint32_t* d = dst + r * WS + (idx >> 5);
                d[(idx & 31) * NJ] = v.x; d[((idx + 1) & 31) * NJ] = v.y;
                d[((idx + 2) & 31) * NJ] = v.z; d[((idx + 3) & 31) * NJ] = v.w;
            }
        };
        if (!WGL) stage4((const uint32_t*)i0 + grow0 * n_u, sw);
        if (WGL) {
        } else if (QT == TYPE_VQ4) {
            stage4((const uint32_t*)i1 + grow0 * n_u, sw + RT * WS);
        } else if (QT == TYPE_VQ15) {
            const uint16_t* src1 = (const uint16_t*)i1 + grow0 * n_u;
            for (int w = tid; w < RT * n_u; w += NT) {
                int r = w / n_u, idx = w - r * n_u;
                sw[RT * WS + r * WS + (idx & 31) * NJ + (idx >> 5)] = (uint32_t)__ldg(src1 + w);
            }
        }
    }
    for (int w = tid; w < RT * n_g; w += NT) {
        int r = w / n_g, gi = w - r * n_g;
        size_t grow = grow0 + r;
        if (QT == TYPE_VQ4) {
            if (U8S) {
                float bm0 = __half2float(__ldg(s0 + (grow >> 4))) * (1.0f / 255.0f);
                float bm1 = __half2float(__ldg(s1 + (grow >> 4))) * (1.0f / 255.0f);
                ssc[r * GS + gi] = (float)__ldg(s0u + grow * n_g + gi) * bm0;
                ssc[RT * GS + r * GS + gi] = (float)__ldg(s1u + grow * n_g + gi) * bm1;
            } else {
                ssc[r * GS + gi] = __half2float(__ldg(s0 + grow * n_g + gi));
                ssc[RT * GS + r * GS + gi] = __half2float(__ldg(s1 + grow * n_g + gi));
            }
        } else {
            ssc[r * GS + gi] = U8S ? (float)__ldg(s0u + grow * n_g + gi) : __half2float(__ldg(s0 + grow * n_g + gi));
        }
    }
    for (int r = tid; r < RT; r += NT) {
        float os = a.cbs;
        if (U8S && QT != TYPE_VQ4) os = a.cbs * __half2float(__ldg(s0 + ((grow0 + r) >> 4))) * (1.0f / 255.0f);
        sos[r] = os;
    }
    __syncthreads();

    // ---- per warp: 16 rows x 16 tokens per n-group ----
    const int rs = warp % RS, tg = warp / RS, gtid = tid - tg * GT, bar_id = 1 + tg;
    float* sxs = sxs_all + tg * 16 * XS;
    const int ra = rs * 16 + g, rb = ra + 8;
    const float osa = sos[ra], osb = sos[rb];
    const uint32_t* wa0 = sw + ra * WS; const uint32_t* wb0 = sw + rb * WS;
    const uint32_t* wa1 = sw + RT * WS + ra * WS; const uint32_t* wb1 = sw + RT * WS + rb * WS;
    const float* sa0p = ssc + ra * GS; const float* sb0p = ssc + rb * GS;
    const float* sa1p = ssc + RT * GS + ra * GS; const float* sb1p = ssc + RT * GS + rb * GS;
    const int2* cb8 = (const int2*)sm_cb;
    const uint32_t* gwa0 = (const uint32_t*)i0 + (grow0 + ra) * n_u; const uint32_t* gwb0 = (const uint32_t*)i0 + (grow0 + rb) * n_u;
    const uint32_t* gwa1 = (const uint32_t*)i1 + (grow0 + ra) * n_u; const uint32_t* gwb1 = (const uint32_t*)i1 + (grow0 + rb) * n_u;
    const int n_ng = (cnt + 15) >> 4;
    constexpr int NBW = (QT == TYPE_VQ15) ? 2 : 1;           // B-fragment registers per mma

    for (int ng = tg; ng < n_ng; ng += TG) {
        // activation row of a column of this n-group
        auto xrow_of = [&](int col) -> int {
            int e = ng * 16 + col;
            int ev = e < cnt ? e : 0;
            if (MOE) { int bs = __ldg(a.g_bs + off + ev); return a.per_bs_x ? bs : bs / Q4_TOPK; }
            return tok0 + ev;
        };
        int oc[2][2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int e2 = ng * 16 + nt * 8 + 2 * t + c;
                int orow = -1;
                if (e2 < cnt) orow = MOE ? __ldg(a.g_bs + off + e2) : tok0 + e2;
                oc[nt][c] = orow;
            }
        // B fragments come straight from global memory (L1/L2), prefetched XG_PD units ahead in registers.
        const int8_t* xb[2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) xb[nt] = a.x + (size_t)xrow_of(nt * 8 + g) * K + 4 * t;
        if (RS > 1) bar_sync(bar_id, GT);            // previous n-group is done with sxs
        else __syncwarp();
        for (int e = gtid; e < 16 * n_blks; e += GT) {
            int col = e / n_blks, blk = e - col * n_blks;
            sxs[col * XS + blk] = __ldg(a.xsc + (size_t)xrow_of(col) * n_blks + blk);
        }
        if (RS > 1) bar_sync(bar_id, GT);
        else __syncwarp();
        int bq[XG_PD + 1][JB][2][NBW];
        auto issue = [&](int u, int (&dst)[JB][2][NBW]) {
            if (u < NU) {
                const int ks = u / NJB, jb = u - ks * NJB, L = brev5(ks);
                #pragma unroll
                for (int jj = 0; jj < JB; ++jj)
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        #pragma unroll
                        for (int h = 0; h < NBW; ++h)
                            dst[jj][nt][h] = (L < n_u) ? __ldg((const int*)(xb[nt] + (L + 32 * (jb * JB + jj)) * EB + 16 * h)) : 0;
            }
        };
        #pragma unroll
        for (int u = 0; u < XG_PD; ++u) issue(u, bq[u]);

        float st0[8], st1[8], st2[8], st3[8], st4[8], root[8];
        #pragma unroll
        for (int ks = 0; ks < 32; ++ks) {
            const int L = brev5(ks);
            float ch[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) ch[i] = 0.0f;
            #pragma unroll
            for (int jb = 0; jb < NJB; ++jb) {
                const int u = ks * NJB + jb;
                issue(u + XG_PD, bq[(u + XG_PD) % (XG_PD + 1)]);
                const int (&bc)[JB][2][NBW] = bq[u % (XG_PD + 1)];
                if (L < n_u) {   // (a runtime test on purpose: it keeps ptxas from hoisting loads across units)
                    #pragma unroll
                    for (int jj = 0; jj < JB; ++jj) {
                        const int idx = L + 32 * (jb * JB + jj);
                        const int p = L * NJ + jb * JB + jj;
                        if constexpr (QT == TYPE_VQ15) {
                            uint32_t ba = wa0[p], bb = wb0[p], ya = wa1[p], yb = wb1[p];
                            const int kk = t >> 1; const bool hi = (t & 1) != 0;
                            uint32_t fl, fh;
                            int2 c;
                            c = cb8[(ba >> (8 * kk)) & 255u];       h8_flips((ya >> (4 * kk)) & 15u, fl, fh);       int A0 = hi ? (int)((uint32_t)c.y ^ fh) : (int)((uint32_t)c.x ^ fl);
                            c = cb8[(bb >> (8 * kk)) & 255u];       h8_flips((yb >> (4 * kk)) & 15u, fl, fh);       int A1 = hi ? (int)((uint32_t)c.y ^ fh) : (int)((uint32_t)c.x ^ fl);
                            c = cb8[(ba >> (8 * (kk + 2))) & 255u]; h8_flips((ya >> (4 * (kk + 2))) & 15u, fl, fh); int A2 = hi ? (int)((uint32_t)c.y ^ fh) : (int)((uint32_t)c.x ^ fl);
                            c = cb8[(bb >> (8 * (kk + 2))) & 255u]; h8_flips((yb >> (4 * (kk + 2))) & 15u, fl, fh); int A3 = hi ? (int)((uint32_t)c.y ^ fh) : (int)((uint32_t)c.x ^ fl);
                            const float sa = sa0p[idx >> 2], sb = sb0p[idx >> 2];
                            const int blk = idx >> 3;
                            #pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                int b0 = bc[jj][nt][0], b1 = bc[jj][nt][NBW - 1];
                                int c4[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};
                                mma_k32(c4, A0, A1, A2, A3, b0, b1);
                                float x0 = sxs[(nt * 8 + 2 * t) * XS + blk], x1 = sxs[(nt * 8 + 2 * t + 1) * XS + blk];
                                ch[nt * 4 + 0] = fmaf(sa * x0, magic_f(c4[0]), ch[nt * 4 + 0]);
                                ch[nt * 4 + 1] = fmaf(sa * x1, magic_f(c4[1]), ch[nt * 4 + 1]);
                                ch[nt * 4 + 2] = fmaf(sb * x0, magic_f(c4[2]), ch[nt * 4 + 2]);
                                ch[nt * 4 + 3] = fmaf(sb * x1, magic_f(c4[3]), ch[nt * 4 + 3]);
                            }
                        } else {
                            uint32_t qa0, qb0;
                            if constexpr (WGL) { qa0 = __ldg(gwa0 + idx); qb0 = __ldg(gwb0 + idx); }
                            else { qa0 = wa0[p]; qb0 = wb0[p]; }
                            int A0a = sm_cb[(qa0 >> (8 * t)) & 255u], A0b = sm_cb[(qb0 >> (8 * t)) & 255u];
                            const float sa0 = sa0p[idx >> 3], sb0 = sb0p[idx >> 3];
                            int A1a = 0, A1b = 0; float sa1 = 0.0f, sb1 = 0.0f;
                            if constexpr (QT == TYPE_VQ4) {
                                uint32_t qa1, qb1;
                                if constexpr (WGL) { qa1 = __ldg(gwa1 + idx); qb1 = __ldg(gwb1 + idx); }
                                else { qa1 = wa1[p]; qb1 = wb1[p]; }
                                A1a = sm_cb[(qa1 >> (8 * t)) & 255u]; A1b = sm_cb[(qb1 >> (8 * t)) & 255u];
                                sa1 = sa1p[idx >> 3]; sb1 = sb1p[idx >> 3];
                            }
                            const int blk = idx >> 4;
                            #pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                int b0 = bc[jj][nt][0];
                                int c0[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};
                                mma_k16(c0, A0a, A0b, b0);
                                float x0 = sxs[(nt * 8 + 2 * t) * XS + blk], x1 = sxs[(nt * 8 + 2 * t + 1) * XS + blk];
                                if constexpr (QT == TYPE_VQ4) {
                                    int c1[4] = {MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I};
                                    mma_k16(c1, A1a, A1b, b0);
                                    ch[nt * 4 + 0] = fmaf(sa0 * x0, magic_f(c0[0]), fmaf(sa1 * x0, magic_f(c1[0]), ch[nt * 4 + 0]));
                                    ch[nt * 4 + 1] = fmaf(sa0 * x1, magic_f(c0[1]), fmaf(sa1 * x1, magic_f(c1[1]), ch[nt * 4 + 1]));
                                    ch[nt * 4 + 2] = fmaf(sb0 * x0, magic_f(c0[2]), fmaf(sb1 * x0, magic_f(c1[2]), ch[nt * 4 + 2]));
                                    ch[nt * 4 + 3] = fmaf(sb0 * x1, magic_f(c0[3]), fmaf(sb1 * x1, magic_f(c1[3]), ch[nt * 4 + 3]));
                                } else {
                                    ch[nt * 4 + 0] = fmaf(sa0 * x0, magic_f(c0[0]), ch[nt * 4 + 0]);
                                    ch[nt * 4 + 1] = fmaf(sa0 * x1, magic_f(c0[1]), ch[nt * 4 + 1]);
                                    ch[nt * 4 + 2] = fmaf(sb0 * x0, magic_f(c0[2]), ch[nt * 4 + 2]);
                                    ch[nt * 4 + 3] = fmaf(sb0 * x1, magic_f(c0[3]), ch[nt * 4 + 3]);
                                }
                            }
                        }
                    }
                }
            }
            // Fold leaf ks into the butterfly tree (leaves arrive left to right).
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = ch[i];
                if ((ks & 1) == 0) st0[i] = v;
                else {
                    v = st0[i] + v;
                    if ((ks & 2) == 0) st1[i] = v;
                    else {
                        v = st1[i] + v;
                        if ((ks & 4) == 0) st2[i] = v;
                        else {
                            v = st2[i] + v;
                            if ((ks & 8) == 0) st3[i] = v;
                            else {
                                v = st3[i] + v;
                                if ((ks & 16) == 0) st4[i] = v;
                                else root[i] = st4[i] + v;
                            }
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                if (oc[nt][c] < 0) continue;
                half* o = a.out + (size_t)oc[nt][c] * M + r0;
                o[ra] = __float2half(root[nt * 4 + c] * osa);
                o[rb] = __float2half(root[nt * 4 + 2 + c] * osb);
            }
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// fp16 GEMM (router, sh_gate, DeltaNet a/b): fp16_gemm_batch_kernel's math, 8 tokens per CTA row block.
// grid = ((M+7)/8, ceil(B/8)), block = 256
// ------------------------------------------------------------------------------------------------
// Warp = R rows x T tokens; per (row, token) the lane chains and butterfly are exactly fp16_gemm_batch_kernel's.
// grid = (ceil(M / (8 * R)), ceil(B / T)), block = 256
template <int R, int T>
__global__ void __launch_bounds__(256) fp16_gemm_rt_kernel(int B, int M, int K, const half* __restrict__ W, const half* __restrict__ x_all, float* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= M) return;
    int b0 = blockIdx.y * T;
    int nb = min(T, B - b0);
    const half* xb = x_all + (size_t)b0 * K;
    float acc[R][T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int b = 0; b < T; ++b) acc[r][b] = 0.0f;
    for (int i = lane; i < K; i += 32) {
        float wv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = (row0 + r < M) ? __half2float(__ldg(W + (size_t)(row0 + r) * K + i)) : 0.0f;
        #pragma unroll
        for (int b = 0; b < T; ++b) {
            if (b < nb) {
                float xv = __half2float(__ldg(xb + (size_t)b * K + i));
                #pragma unroll
                for (int r = 0; r < R; ++r) acc[r][b] = fmaf(wv[r], xv, acc[r][b]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int b = 0; b < T; ++b) {
            float v = acc[r][b];
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0 && b < nb && row0 + r < M) out_all[(size_t)(b0 + b) * M + row0 + r] = v;
        }
}

// ------------------------------------------------------------------------------------------------
// MoE grouping: (token, slot) pairs by expert. Experts ascending; order inside an expert is arbitrary
// (each pair's output is computed independently). 1 CTA, 1024 threads.
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(1024) group_experts_kernel(
    int B, const int* __restrict__ topk, int* __restrict__ u_exp, int* __restrict__ u_off, int* __restrict__ u_cnt,
    int* __restrict__ g_bs, int* __restrict__ n_unique) {
    __shared__ int cnt[256], pos[256];
    int tid = threadIdx.x, total = B * Q4_TOPK;
    if (tid < 256) cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total; i += 1024) atomicAdd(&cnt[topk[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int nu = 0, off = 0;
        for (int e = 0; e < 256; ++e) {
            pos[e] = off;
            if (cnt[e] > 0) { u_exp[nu] = e; u_off[nu] = off; u_cnt[nu] = cnt[e]; nu++; off += cnt[e]; }
        }
        *n_unique = nu;
    }
    __syncthreads();
    for (int i = tid; i < total; i += 1024) g_bs[atomicAdd(&pos[topk[i]], 1)] = i;
}

// ------------------------------------------------------------------------------------------------
// Per-token kernels with a token index (bodies identical to the single-token versions)
// ------------------------------------------------------------------------------------------------
// embed_vq2_hc4_kernel; ids[b] < 0 = skip (vision token). grid = (Q4_H/256, B), block = 32
__global__ void embed_vq2_hc4_tok_kernel(
    const int* __restrict__ ids, const half* __restrict__ s0_all, const uint8_t* __restrict__ i0_all,
    const half2* __restrict__ cb4_h2, const float* __restrict__ signs, half* __restrict__ hc_all) {
    int token_id = ids[blockIdx.y];
    if (token_id < 0) return;
    half* hc_out = hc_all + (size_t)blockIdx.y * Q4_HCH;
    int blk = blockIdx.x, lane = threadIdx.x;
    int n_groups = Q4_H >> 7;
    int g = blk * 2 + (lane >> 4), v_in_g = (lane & 15) * 2;
    size_t s_off = (size_t)token_id * n_groups + g;
    float s0 = __half2float(s0_all[s_off]);
    size_t i_off = s_off * 32 + v_in_g;
    uint8_t ia = i0_all[i_off], ib = i0_all[i_off + 1];
    float2 a0 = __half22float2(cb4_h2[ia*2]), a1 = __half22float2(cb4_h2[ia*2+1]);
    float2 b0 = __half22float2(cb4_h2[ib*2]), b1 = __half22float2(cb4_h2[ib*2+1]);
    float v[8] = {s0*a0.x, s0*a0.y, s0*a1.x, s0*a1.y, s0*b0.x, s0*b0.y, s0*b1.x, s0*b1.y};
    fwht256_warp(v, lane);
    int base_col = blk * 256 + lane * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        half hv = __float2half(v[r] * signs[lane * 8 + r]);
        hc_out[0 * Q4_H + base_col + r] = hv;
        hc_out[1 * Q4_H + base_col + r] = hv;
        hc_out[2 * Q4_H + base_col + r] = hv;
        hc_out[3 * Q4_H + base_col + r] = hv;
    }
}

// Raw INT4 n-gram rows [B][16][68] -> PLE embedding [B][2048] (same math as the host decode).
// grid = (16, B), block = 64
__global__ void ple_rows_decode_kernel(const uint8_t* __restrict__ rows, half* __restrict__ out) {
    int h = blockIdx.x, b = blockIdx.y, j = threadIdx.x;
    const uint8_t* rp = rows + ((size_t)b * 16 + h) * 68;
    float sc = __half2float(__ushort_as_half((unsigned short)(rp[64] | (rp[65] << 8))));
    uint8_t byte = rp[j];
    half* dst = out + (size_t)b * Q4_H + h * 128;
    dst[2 * j] = __float2half(((float)(byte & 0xF) - 7.5f) * sc);
    dst[2 * j + 1] = __float2half(((float)(byte >> 4) - 7.5f) * sc);
}

// qwen4_group_rmsnorm_kernel per token. grid = (num_groups, B), block = 256; per-token stride = gstride elements
__global__ void group_rmsnorm_tok_kernel(
    const half* __restrict__ x_all, const float* __restrict__ weight, int group_dim, float eps, half* __restrict__ out_all, int tstride) {
    __shared__ float smem[8];
    int grp = blockIdx.x, tid = threadIdx.x;
    const half* x = x_all + (size_t)blockIdx.y * tstride;
    half* out = out_all + (size_t)blockIdx.y * tstride;
    const half* xg = x + grp * group_dim;
    const float* wg = weight + grp * group_dim;
    half* og = out + grp * group_dim;
    float sq = 0.0f;
    for (int i = tid; i < group_dim; i += 256) { float v = __half2float(xg[i]); sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)group_dim + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < group_dim; i += 256) {
        og[i] = __float2half(__half2float(xg[i]) * inv * (1.0f + wg[i]));
    }
}

// ple_gate_kernel per token. grid = (Q4_HC, B), block = 256
__global__ void ple_gate_tok_kernel(
    const half* __restrict__ key_n_all, const half* __restrict__ q_n_all, const half* __restrict__ val_all,
    half* __restrict__ gv_all) {
    __shared__ float smem[8];
    int s = blockIdx.x, tid = threadIdx.x;
    size_t b = blockIdx.y;
    const half* key_n = key_n_all + b * Q4_HCH;
    const half* q_n = q_n_all + b * Q4_HCH;
    const half* val = val_all + b * Q4_H;
    half* gv_out = gv_all + b * Q4_HCH;
    float acc = 0.0f;
    for (int i = tid; i < Q4_H; i += 256) {
        acc = fmaf(__half2float(key_n[s * Q4_H + i]), __half2float(q_n[s * Q4_H + i]), acc);
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float g = (smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]) * 0.0220970869f;  // / sqrt(2048)
        float sg = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
        smem[0] = 1.0f / (1.0f + __expf(-sg));
    }
    __syncthreads();
    float gate = smem[0];
    for (int i = tid; i < Q4_H; i += 256) {
        gv_out[s * Q4_H + i] = __float2half(gate * __half2float(val[i]));
    }
}

// ple_dilated_conv_add_kernel stepped over B tokens with the 9-token state in registers. grid = Q4_HCH/256, block = 256
__global__ void ple_conv_seq_kernel(
    int B, half* __restrict__ hc_all, const half* __restrict__ gv_all, const half* __restrict__ gvn_all,
    const float* __restrict__ conv_w, float* __restrict__ conv_state) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Q4_HCH) return;
    const float* w = conv_w + c * 4;
    float st[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) st[t] = conv_state[t * Q4_HCH + c];
    for (int b = 0; b < B; ++b) {
        float x = __half2float(gvn_all[(size_t)b * Q4_HCH + c]);
        float y = st[0] * w[0]
                + st[3] * w[1]
                + st[6] * w[2]
                + x * w[3];
        #pragma unroll
        for (int t = 0; t < 8; ++t) st[t] = st[t + 1];
        st[8] = x;
        float cy = y / (1.0f + __expf(-y));
        half* hc = hc_all + (size_t)b * Q4_HCH;
        hc[c] = __float2half(__half2float(hc[c]) + __half2float(gv_all[(size_t)b * Q4_HCH + c]) + cy);
    }
    #pragma unroll
    for (int t = 0; t < 9; ++t) conv_state[t * Q4_HCH + c] = st[t];
}

// split_q_gate_kernel per token. grid = (Q4_SA_NH, B), block = 256
__global__ void split_q_gate_tok_kernel(const half* __restrict__ qg_all, half* __restrict__ q_all, half* __restrict__ gate_all) {
    size_t b = blockIdx.y;
    const half* qg = qg_all + b * Q4_SA_NH * 512;
    half* q = q_all + b * Q4_SA_NH * 256;
    half* gate = gate_all + b * Q4_SA_NH * 256;
    int h = blockIdx.x, d = threadIdx.x;
    q[h * 256 + d] = qg[h * 512 + d];
    gate[h * 256 + d] = qg[h * 512 + 256 + d];
}

// qwen4_head_rmsnorm_kernel per token. grid = (nheads, B), block = 256
__global__ void head_rmsnorm_tok_kernel(half* __restrict__ x_all, const float* __restrict__ weight, int head_dim, float eps, int tstride) {
    __shared__ float smem[8];
    half* x = x_all + (size_t)blockIdx.y * tstride;
    int h = blockIdx.x, tid = threadIdx.x;
    half* xh = x + h * head_dim;
    float v = __half2float(xh[tid]);
    float sq = v * v;
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    xh[tid] = __float2half(v * smem[0] * (1.0f + weight[tid]));
}

// qwen4_rope_kv_store_i4_kernel per token. grid = (Q4_SA_NH + Q4_SA_NKV, B), block = 256
__global__ void rope_kv_store_tok_kernel(
    half* __restrict__ q_all, half* __restrict__ k_all, const half* __restrict__ v_all,
    uint8_t* __restrict__ k_q_cache, half* __restrict__ k_s_cache,
    uint8_t* __restrict__ v_q_cache, half* __restrict__ v_s_cache,
    const int* __restrict__ pos_all, float rope_theta) {
    size_t b = blockIdx.y;
    half* q = q_all + b * Q4_SA_NH * 256;
    half* k = k_all + b * Q4_SA_NKV * 256;
    const half* v = v_all + b * Q4_SA_NKV * 256;
    int pos = pos_all[b];
    int h = blockIdx.x, d = threadIdx.x;
    if (d < 32) {
        float freq = 1.0f / powf(rope_theta, (float)(2 * d) / (float)Q4_SA_ROPE_D);
        float ang = (float)pos * freq;
        float cs = cosf(ang), sn = sinf(ang);
        half* ptr = (h < Q4_SA_NH) ? (q + h * 256) : (k + (h - Q4_SA_NH) * 256);
        float x0 = __half2float(ptr[d]), x1 = __half2float(ptr[d + 32]);
        ptr[d] = __float2half(x0 * cs - x1 * sn);
        ptr[d + 32] = __float2half(x1 * cs + x0 * sn);
    }
    __syncthreads();
    if (h >= Q4_SA_NH) {
        int kvh = h - Q4_SA_NH;
        int warp = d >> 5, lane = d & 31;
        __shared__ float s_k[256], s_v[256], red_k[8], red_v[8];
        float kv = __half2float(k[kvh * 256 + d]);
        float vv = __half2float(v[kvh * 256 + d]);
        s_k[d] = kv; s_v[d] = vv;
        float mk = fabsf(kv), mv = fabsf(vv);
        for (int m = 16; m > 0; m >>= 1) {
            mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, m));
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, m));
        }
        if (lane == 0) { red_k[warp] = mk; red_v[warp] = mv; }
        __syncthreads();
        float k_max = fmaxf(fmaxf(fmaxf(red_k[0], red_k[1]), fmaxf(red_k[2], red_k[3])),
                            fmaxf(fmaxf(red_k[4], red_k[5]), fmaxf(red_k[6], red_k[7])));
        float v_max = fmaxf(fmaxf(fmaxf(red_v[0], red_v[1]), fmaxf(red_v[2], red_v[3])),
                            fmaxf(fmaxf(red_v[4], red_v[5]), fmaxf(red_v[6], red_v[7])));
        float ks = fmaxf(k_max, 1e-6f) / 7.5f;
        float vs = fmaxf(v_max, 1e-6f) / 7.5f;
        size_t vec_idx = (size_t)pos * Q4_SA_NKV + kvh;
        if (d == 0) {
            k_s_cache[vec_idx] = __float2half(ks);
            v_s_cache[vec_idx] = __float2half(vs);
        }
        if (d < 128) {
            float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
            int k0 = max(0, min(15, __float2int_rn(s_k[2 * d] * inv_ks + 7.5f)));
            int k1 = max(0, min(15, __float2int_rn(s_k[2 * d + 1] * inv_ks + 7.5f)));
            int v0 = max(0, min(15, __float2int_rn(s_v[2 * d] * inv_vs + 7.5f)));
            int v1 = max(0, min(15, __float2int_rn(s_v[2 * d + 1] * inv_vs + 7.5f)));
            k_q_cache[vec_idx * 128 + d] = (uint8_t)(k0 | (k1 << 4));
            v_q_cache[vec_idx * 128 + d] = (uint8_t)(v0 | (v1 << 4));
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Batched causal attention, exact replay of qwen4_flash_decode_split_kernel for every query.
// grid = (Q4_SA_NKV, FLASH_SPLITS, ceil(nq / ATT_QB)), block = 128
// Thread (query pair qp, head hh of this KV head, w) owns dims 32w..32w+31 (the old kernel's warp w) for 2 queries.
// The 32 products of a dim slice are folded in butterfly-tree order (leaves in bit-reversed order, 5-entry stack).
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128) attn_split_exact_kernel(
    int nq, const half* __restrict__ q_all, const int* __restrict__ pos_all,
    const uint8_t* __restrict__ k_q_cache, const half* __restrict__ k_s_cache,
    const uint8_t* __restrict__ v_q_cache, const half* __restrict__ v_s_cache,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l) {
    __shared__ __align__(16) float sk[ATT_TK][8 * ATT_PAD], sv[ATT_TK][8 * ATT_PAD];
    const int kvh = blockIdx.x, s = blockIdx.y, qb0 = blockIdx.z * ATT_QB;
    const int tid = threadIdx.x, w = tid & 7, hh = (tid >> 3) & 7, qp = tid >> 6;
    const int h = kvh * (Q4_SA_NH / Q4_SA_NKV) + hh;
    int my_pos[2];
    float qr[2][32], acc[2][32], m_max[2], l_sum[2];
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        int qg = qb0 + 2 * qp + qi;
        bool v = qg < nq;
        my_pos[qi] = v ? pos_all[qg] : -1;
        const half* qptr = q_all + ((size_t)(v ? qg : 0) * Q4_SA_NH + h) * 256 + 32 * w;
        #pragma unroll
        for (int i = 0; i < 32; ++i) { qr[qi][i] = __half2float(qptr[i]); acc[qi][i] = 0.0f; }
        m_max[qi] = -1e30f; l_sum[qi] = 0.0f;
    }
    int maxpos = -1;
    for (int i = 0; i < ATT_QB; ++i) if (qb0 + i < nq) maxpos = max(maxpos, pos_all[qb0 + i]);
    const int nkeys = (maxpos >= s) ? ((maxpos - s) / FLASH_SPLITS + 1) : 0;
    const int lane = threadIdx.x & 31, gbase = lane & ~7;

    for (int kt0 = 0; kt0 < nkeys; kt0 += ATT_TK) {
        const int nk = min(ATT_TK, nkeys - kt0);
        __syncthreads();
        for (int e = tid; e < nk * 256; e += 128) {
            int kk = e >> 8, d = e & 255;
            int tpos = s + FLASH_SPLITS * (kt0 + kk);
            size_t vec_idx = (size_t)tpos * Q4_SA_NKV + kvh;
            int byte_i = d >> 1, shift = (d & 1) << 2;
            uint8_t kb = __ldg(k_q_cache + vec_idx * 128 + byte_i);
            float ks = __half2float(__ldg(k_s_cache + vec_idx));
            float kval = ((float)((kb >> shift) & 0xF) - 7.5f) * ks;
            uint8_t vb = __ldg(v_q_cache + vec_idx * 128 + byte_i);
            float vs = __half2float(__ldg(v_s_cache + vec_idx));
            float vval = ((float)((vb >> shift) & 0xF) - 7.5f) * vs;
            sk[kk][(d >> 5) * ATT_PAD + (d & 31)] = kval;
            sv[kk][(d >> 5) * ATT_PAD + (d & 31)] = vval;
        }
        __syncthreads();
        for (int kk = 0; kk < nk; ++kk) {
            const int tpos = s + FLASH_SPLITS * (kt0 + kk);
            const float* kr = &sk[kk][w * ATT_PAD];
            float kv[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) kv[i] = kr[i];
            float wsum[2];
            #pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                // lane-tree of the old warp: ((p0+p16)+(p8+p24)) + ... ; leaves in bit-reversed order
                float st0 = 0.0f, st1 = 0.0f, st2 = 0.0f, st3 = 0.0f, st4 = 0.0f, root = 0.0f;
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    const int i = brev5(k);
                    float v = __fmul_rn(qr[qi][i], kv[i]);
                    if ((k & 1) == 0) st0 = v;
                    else {
                        v = st0 + v;
                        if ((k & 2) == 0) st1 = v;
                        else {
                            v = st1 + v;
                            if ((k & 4) == 0) st2 = v;
                            else {
                                v = st2 + v;
                                if ((k & 8) == 0) st3 = v;
                                else { v = st3 + v; if ((k & 16) == 0) st4 = v; else root = st4 + v; }
                            }
                        }
                    }
                }
                wsum[qi] = root;
            }
            float sc[2];
            #pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                float r0 = __shfl_sync(0xffffffffu, wsum[qi], gbase + 0), r1 = __shfl_sync(0xffffffffu, wsum[qi], gbase + 1);
                float r2 = __shfl_sync(0xffffffffu, wsum[qi], gbase + 2), r3 = __shfl_sync(0xffffffffu, wsum[qi], gbase + 3);
                float r4 = __shfl_sync(0xffffffffu, wsum[qi], gbase + 4), r5 = __shfl_sync(0xffffffffu, wsum[qi], gbase + 5);
                float r6 = __shfl_sync(0xffffffffu, wsum[qi], gbase + 6), r7 = __shfl_sync(0xffffffffu, wsum[qi], gbase + 7);
                sc[qi] = (r0+r1+r2+r3+r4+r5+r6+r7) * 0.0625f;
            }
            const float* vr = &sv[kk][w * ATT_PAD];
            #pragma unroll
            for (int i = 0; i < 32; ++i) kv[i] = vr[i];
            #pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                if (tpos <= my_pos[qi]) {
                    float nm = fmaxf(m_max[qi], sc[qi]);
                    float alpha = __expf(m_max[qi] - nm);
                    float pp = __expf(sc[qi] - nm);
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) acc[qi][i] = fmaf(acc[qi][i], alpha, pp * kv[i]);
                    l_sum[qi] = fmaf(l_sum[qi], alpha, pp);
                    m_max[qi] = nm;
                }
            }
        }
    }
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        int qg = qb0 + 2 * qp + qi;
        if (qg >= nq) continue;
        const size_t hs = ((size_t)qg * Q4_SA_NH + h) * FLASH_SPLITS + s;
        float* pa = part_acc + hs * 256 + 32 * w;
        #pragma unroll
        for (int i = 0; i < 32; ++i) pa[i] = acc[qi][i];
        if (w == 0) { part_m[hs] = m_max[qi]; part_l[hs] = l_sum[qi]; }
    }
}

// qwen4_flash_decode_reduce_kernel per query. grid = (Q4_SA_NH, nq), block = 256
__global__ void attn_reduce_tok_kernel(
    const half* __restrict__ gate_all,
    const float* __restrict__ part_acc_all, const float* __restrict__ part_m_all, const float* __restrict__ part_l_all,
    half* __restrict__ out_all) {
    size_t b = blockIdx.y;
    const half* gate = gate_all + b * Q4_SA_NH * 256;
    const float* part_acc = part_acc_all + b * Q4_SA_NH * FLASH_SPLITS * 256;
    const float* part_m = part_m_all + b * Q4_SA_NH * FLASH_SPLITS;
    const float* part_l = part_l_all + b * Q4_SA_NH * FLASH_SPLITS;
    half* out = out_all + b * Q4_SA_NH * 256;
    int h = blockIdx.x, d = threadIdx.x;
    __shared__ float sm_m[FLASH_SPLITS], sm_l[FLASH_SPLITS];
    if (d < FLASH_SPLITS) {
        sm_m[d] = part_m[h * FLASH_SPLITS + d];
        sm_l[d] = part_l[h * FLASH_SPLITS + d];
    }
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < FLASH_SPLITS; ++s) g_max = fmaxf(g_max, sm_m[s]);

    float acc = 0.0f, l_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < FLASH_SPLITS; ++s) {
        if (sm_l[s] > 0.0f) {
            float w = __expf(sm_m[s] - g_max);
            l_tot = fmaf(sm_l[s], w, l_tot);
            acc = fmaf(part_acc[(size_t)(h * FLASH_SPLITS + s) * 256 + d], w, acc);
        }
    }
    float gv = __half2float(gate[h * 256 + d]);
    float sig_g = 1.0f / (1.0f + __expf(-gv));
    out[h * 256 + d] = __float2half((acc / fmaxf(l_tot, 1e-6f)) * sig_g);
}

// ------------------------------------------------------------------------------------------------
// Host: parallel n-gram row reads (random 68-byte preads on an 11 GB file are I/O latency bound).
// ------------------------------------------------------------------------------------------------
struct RowReader {
    int fd = -1;
    std::vector<std::thread> th;
    std::mutex mu; std::condition_variable cv, done_cv;
    const int64_t* rows = nullptr; uint8_t* dst = nullptr; size_t n = 0;
    std::atomic<size_t> next{0};
    int active = 0; unsigned gen = 0; bool quit = false;

    void start(int fd_, int nthreads) {
        fd = fd_;
        for (int i = 0; i < nthreads; ++i) th.emplace_back([this] { worker(); });
    }
    ~RowReader() {
        { std::lock_guard<std::mutex> lk(mu); quit = true; gen++; }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
    void worker() {
        unsigned seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return gen != seen; });
                seen = gen;
                if (quit) return;
                active++;
            }
            for (size_t i; (i = next.fetch_add(1)) < n;) {
                if (pread(fd, dst + i * 68, 68, (off_t)(20 + (size_t)rows[i] * 68)) != 68) memset(dst + i * 68, 0, 68);
            }
            { std::lock_guard<std::mutex> lk(mu); if (--active == 0) done_cv.notify_all(); }
        }
    }
    // Start reading rows[0..n) into dst (68 bytes each); returns immediately.
    void submit(const int64_t* r, uint8_t* d, size_t cnt) {
        std::lock_guard<std::mutex> lk(mu);
        rows = r; dst = d; n = cnt; next = 0; gen++;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return active == 0 && next.load() >= n; });
    }
};

}  // namespace bpf
