// VortexQ v7/v8: Per-Expert Mixed Precision (TYPE_MOE_MIXED = 20) + VQ6 (6) + Q8 (7) + BF16 (8) CUDA kernels
// Supports VQ15+u8, VQ2+u8, VQ4+u8, VQ6+u8, Q8 (group128 INT8 dp4a), and BF16 per expert ID with zero warp divergence.

struct ExpMeta {
    uint64_t byte_off;
    uint32_t qtype;
    uint32_t pad;
};

__device__ __forceinline__ float vq8_bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float vq8_bf16_dot4(const uint2* w4, int x_packed) {
    uint2 u = __ldg(w4);
    float w0 = vq8_bf16_to_f32((uint16_t)(u.x & 0xFFFFu));
    float w1 = vq8_bf16_to_f32((uint16_t)(u.x >> 16));
    float w2 = vq8_bf16_to_f32((uint16_t)(u.y & 0xFFFFu));
    float w3 = vq8_bf16_to_f32((uint16_t)(u.y >> 16));
    float x0 = (float)((int8_t)(x_packed & 0xFF));
    float x1 = (float)((int8_t)((x_packed >> 8) & 0xFF));
    float x2 = (float)((int8_t)((x_packed >> 16) & 0xFF));
    float x3 = (float)((int8_t)((x_packed >> 24) & 0xFF));
    return fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
}

__device__ __forceinline__ float vq8_bf16_dot16(const uint2* w16, int4 xv) {
    return vq8_bf16_dot4(w16 + 0, xv.x) + vq8_bf16_dot4(w16 + 1, xv.y)
         + vq8_bf16_dot4(w16 + 2, xv.z) + vq8_bf16_dot4(w16 + 3, xv.w);
}

// Single-token top-8 MoE decode kernel for TYPE_MOE_MIXED (2 rows/warp, 16 rows/CTA, 32-lane coalesced dp4a)
__global__ void __launch_bounds__(256) moe_mixed_dp4a_kernel(
    int M, int K, bool per_slot_x,
    const int* __restrict__ topk_ids,
    const uint8_t* __restrict__ raw_base,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int2* __restrict__ cb8_i2, float cb8_scale,
    const int4* __restrict__ x_i8_4, const float* __restrict__ x_scales,
    half* __restrict__ out_all) {
    int tid = threadIdx.x;
    int slot = blockIdx.y;
    int expert = topk_ids[slot];
    ExpMeta meta = ((const ExpMeta*)raw_base)[expert];
    const uint8_t* ep = raw_base + meta.byte_off;
    bool prog_symm = (meta.qtype & vxq_prog::TYPE_PROG_SYMM_BIT) != 0;
    int bqt = (int)(meta.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT));

    __shared__ int sm_cb4[256];
    __shared__ int2 sm_cb8[256];
    if (bqt == TYPE_VQ15) {
        sm_cb8[tid] = cb8_i2[tid];
        __syncthreads();
    } else if (bqt != TYPE_Q8 && bqt != TYPE_BF16 && !vxq_prog::is_prog_qtype(bqt)) {
        sm_cb4[tid] = cb4_i1[tid];
        __syncthreads();
    }

    int warp = tid >> 5, lane = tid & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;

    int n_groups = K >> 7;
    size_t bmax_bytes = ((size_t)M >> 4) * sizeof(half);
    size_t su8_bytes  = (size_t)M * n_groups;
    const int4* x4 = per_slot_x ? (x_i8_4 + (size_t)slot * (K >> 4)) : x_i8_4;
    const float* xsc_p = per_slot_x ? (x_scales + (size_t)slot * (K >> 8)) : x_scales;

    float acc0 = 0.0f, acc1 = 0.0f;
    float out_scale = cb4_scale;

    if (bqt == TYPE_VQ15) {
        out_scale = cb8_scale;
        int n_u32 = K >> 5;
        const half* bmax = (const half*)ep;
        const uint8_t* su8 = ep + bmax_bytes;
        const uint32_t* base_p = (const uint32_t*)(su8 + su8_bytes);
        const uint16_t* sym_p  = (const uint16_t*)((const uint8_t*)base_p + (size_t)M * n_groups * 16);
        float bm = __half2float(__ldg(bmax + (row0 >> 4))) * (1.0f / 255.0f);
        out_scale *= bm;
        const uint8_t* rsu0 = su8 + (size_t)row0 * n_groups;
        const uint32_t* rb0 = base_p + (size_t)row0 * n_u32;
        const uint16_t* ry0 = sym_p  + (size_t)row0 * n_u32;

        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xa = __ldg(x4 + idx * 2 + 0);
            int4 xb = __ldg(x4 + idx * 2 + 1);
            int xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float xsc = __ldg(xsc_p + (idx >> 3));
            uint32_t b4_0 = __ldg(rb0 + idx), b4_1 = __ldg(rb0 + n_u32 + idx);
            uint16_t y4_0 = __ldg(ry0 + idx), y4_1 = __ldg(ry0 + n_u32 + idx);
            float s0 = (float)__ldg(rsu0 + (idx >> 2)) * xsc;
            float s1 = (float)__ldg(rsu0 + n_groups + (idx >> 2)) * xsc;
            int i0 = 0, i1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t fl0, fh0, fl1, fh1;
                int2 c0 = sm_cb8[(b4_0 >> (k * 8)) & 255u];
                h8_flips((y4_0 >> (k * 4)) & 15u, fl0, fh0);
                i0 = dp4a((int)((uint32_t)c0.x ^ fl0), xs[2*k], i0);
                i0 = dp4a((int)((uint32_t)c0.y ^ fh0), xs[2*k+1], i0);
                int2 c1 = sm_cb8[(b4_1 >> (k * 8)) & 255u];
                h8_flips((y4_1 >> (k * 4)) & 15u, fl1, fh1);
                i1 = dp4a((int)((uint32_t)c1.x ^ fl1), xs[2*k], i1);
                i1 = dp4a((int)((uint32_t)c1.y ^ fh1), xs[2*k+1], i1);
            }
            acc0 = fmaf(s0, (float)i0, acc0);
            acc1 = fmaf(s1, (float)i1, acc1);
        }
    } else if (bqt == TYPE_VQ2) {
        int n_u32 = K >> 4;
        const half* bmax = (const half*)ep;
        const uint8_t* su8 = ep + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(su8 + su8_bytes);
        out_scale *= __half2float(__ldg(bmax + (row0 >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su8 + (size_t)row0 * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row0 * n_u32;

        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            uint32_t q0 = __ldg(ri0 + idx), q1 = __ldg(ri0 + n_u32 + idx);
            float s0 = (float)__ldg(rsu0 + (idx >> 3)) * xsc;
            float s1 = (float)__ldg(rsu0 + n_groups + (idx >> 3)) * xsc;
            int d0 = dp4a(sm_cb4[q0 & 255], xv.x, dp4a(sm_cb4[(q0 >> 8) & 255], xv.y,
                     dp4a(sm_cb4[(q0 >> 16) & 255], xv.z, dp4a(sm_cb4[q0 >> 24], xv.w, 0))));
            int d1 = dp4a(sm_cb4[q1 & 255], xv.x, dp4a(sm_cb4[(q1 >> 8) & 255], xv.y,
                     dp4a(sm_cb4[(q1 >> 16) & 255], xv.z, dp4a(sm_cb4[q1 >> 24], xv.w, 0))));
            acc0 = fmaf(s0, (float)d0, acc0);
            acc1 = fmaf(s1, (float)d1, acc1);
        }
    } else if (bqt == TYPE_VQ4) {
        int n_u32 = K >> 4;
        size_t i_bytes = (size_t)M * n_groups * 32;
        const half* bm0_p = (const half*)ep;
        const uint8_t* su0_p = ep + bmax_bytes;
        const half* bm1_p = (const half*)(su0_p + su8_bytes);
        const uint8_t* su1_p = (const uint8_t*)bm1_p + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(su1_p + su8_bytes);
        const uint32_t* i1_p = (const uint32_t*)((const uint8_t*)i0_p + i_bytes);
        float bm0 = __half2float(__ldg(bm0_p + (row0 >> 4))) * (1.0f / 255.0f);
        float bm1 = __half2float(__ldg(bm1_p + (row0 >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su0_p + (size_t)row0 * n_groups;
        const uint8_t* rsu1 = su1_p + (size_t)row0 * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row0 * n_u32;
        const uint32_t* ri1 = i1_p + (size_t)row0 * n_u32;

        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            uint32_t a0 = __ldg(ri0 + idx), b0 = __ldg(ri1 + idx);
            uint32_t a1 = __ldg(ri0 + n_u32 + idx), b1 = __ldg(ri1 + n_u32 + idx);
            int d0a = dp4a(sm_cb4[a0 & 255], xv.x, dp4a(sm_cb4[(a0 >> 8) & 255], xv.y,
                      dp4a(sm_cb4[(a0 >> 16) & 255], xv.z, dp4a(sm_cb4[a0 >> 24], xv.w, 0))));
            int d0b = dp4a(sm_cb4[b0 & 255], xv.x, dp4a(sm_cb4[(b0 >> 8) & 255], xv.y,
                      dp4a(sm_cb4[(b0 >> 16) & 255], xv.z, dp4a(sm_cb4[b0 >> 24], xv.w, 0))));
            int d1a = dp4a(sm_cb4[a1 & 255], xv.x, dp4a(sm_cb4[(a1 >> 8) & 255], xv.y,
                      dp4a(sm_cb4[(a1 >> 16) & 255], xv.z, dp4a(sm_cb4[a1 >> 24], xv.w, 0))));
            int d1b = dp4a(sm_cb4[b1 & 255], xv.x, dp4a(sm_cb4[(b1 >> 8) & 255], xv.y,
                      dp4a(sm_cb4[(b1 >> 16) & 255], xv.z, dp4a(sm_cb4[b1 >> 24], xv.w, 0))));
            float s0a = (float)__ldg(rsu0 + (idx >> 3)) * bm0 * xsc;
            float s0b = (float)__ldg(rsu1 + (idx >> 3)) * bm1 * xsc;
            float s1a = (float)__ldg(rsu0 + n_groups + (idx >> 3)) * bm0 * xsc;
            float s1b = (float)__ldg(rsu1 + n_groups + (idx >> 3)) * bm1 * xsc;
            acc0 = fmaf(s0a, (float)d0a, fmaf(s0b, (float)d0b, acc0));
            acc1 = fmaf(s1a, (float)d1a, fmaf(s1b, (float)d1b, acc1));
        }
    } else if (bqt == TYPE_VQ6) {
        int n_u32 = K >> 4;
        size_t i_bytes = (size_t)M * n_groups * 32;
        const half* bm0_p = (const half*)ep;
        const uint8_t* su0_p = ep + bmax_bytes;
        const half* bm1_p = (const half*)(su0_p + su8_bytes);
        const uint8_t* su1_p = (const uint8_t*)bm1_p + bmax_bytes;
        const half* bm2_p = (const half*)(su1_p + su8_bytes);
        const uint8_t* su2_p = (const uint8_t*)bm2_p + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(su2_p + su8_bytes);
        const uint32_t* i1_p = (const uint32_t*)((const uint8_t*)i0_p + i_bytes);
        const uint32_t* i2_p = (const uint32_t*)((const uint8_t*)i1_p + i_bytes);
        float bm0 = __half2float(__ldg(bm0_p + (row0 >> 4))) * (1.0f / 255.0f);
        float bm1 = __half2float(__ldg(bm1_p + (row0 >> 4))) * (1.0f / 255.0f);
        float bm2 = __half2float(__ldg(bm2_p + (row0 >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su0_p + (size_t)row0 * n_groups;
        const uint8_t* rsu1 = su1_p + (size_t)row0 * n_groups;
        const uint8_t* rsu2 = su2_p + (size_t)row0 * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row0 * n_u32;
        const uint32_t* ri1 = i1_p + (size_t)row0 * n_u32;
        const uint32_t* ri2 = i2_p + (size_t)row0 * n_u32;

        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            uint32_t a0 = __ldg(ri0 + idx), b0 = __ldg(ri1 + idx), c0 = __ldg(ri2 + idx);
            uint32_t a1 = __ldg(ri0 + n_u32 + idx), b1 = __ldg(ri1 + n_u32 + idx), c1 = __ldg(ri2 + n_u32 + idx);
            int d0a = dp4a(sm_cb4[a0 & 255], xv.x, dp4a(sm_cb4[(a0 >> 8) & 255], xv.y, dp4a(sm_cb4[(a0 >> 16) & 255], xv.z, dp4a(sm_cb4[a0 >> 24], xv.w, 0))));
            int d0b = dp4a(sm_cb4[b0 & 255], xv.x, dp4a(sm_cb4[(b0 >> 8) & 255], xv.y, dp4a(sm_cb4[(b0 >> 16) & 255], xv.z, dp4a(sm_cb4[b0 >> 24], xv.w, 0))));
            int d0c = dp4a(sm_cb4[c0 & 255], xv.x, dp4a(sm_cb4[(c0 >> 8) & 255], xv.y, dp4a(sm_cb4[(c0 >> 16) & 255], xv.z, dp4a(sm_cb4[c0 >> 24], xv.w, 0))));
            int d1a = dp4a(sm_cb4[a1 & 255], xv.x, dp4a(sm_cb4[(a1 >> 8) & 255], xv.y, dp4a(sm_cb4[(a1 >> 16) & 255], xv.z, dp4a(sm_cb4[a1 >> 24], xv.w, 0))));
            int d1b = dp4a(sm_cb4[b1 & 255], xv.x, dp4a(sm_cb4[(b1 >> 8) & 255], xv.y, dp4a(sm_cb4[(b1 >> 16) & 255], xv.z, dp4a(sm_cb4[b1 >> 24], xv.w, 0))));
            int d1c = dp4a(sm_cb4[c1 & 255], xv.x, dp4a(sm_cb4[(c1 >> 8) & 255], xv.y, dp4a(sm_cb4[(c1 >> 16) & 255], xv.z, dp4a(sm_cb4[c1 >> 24], xv.w, 0))));
            acc0 = fmaf((float)__ldg(rsu0 + (idx >> 3)) * bm0 * xsc, (float)d0a,
                   fmaf((float)__ldg(rsu1 + (idx >> 3)) * bm1 * xsc, (float)d0b,
                   fmaf((float)__ldg(rsu2 + (idx >> 3)) * bm2 * xsc, (float)d0c, acc0)));
            acc1 = fmaf((float)__ldg(rsu0 + n_groups + (idx >> 3)) * bm0 * xsc, (float)d1a,
                   fmaf((float)__ldg(rsu1 + n_groups + (idx >> 3)) * bm1 * xsc, (float)d1b,
                   fmaf((float)__ldg(rsu2 + n_groups + (idx >> 3)) * bm2 * xsc, (float)d1c, acc1)));
        }
    } else if (bqt == TYPE_Q8) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        const half* s0_p = (const half*)ep;
        const int4* q_p = (const int4*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int4* rq0 = q_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            int4 w0 = __ldg(rq0 + idx);
            int4 w1 = __ldg(rq0 + n_u32 + idx);
            int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
            int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
            float s0 = __half2float(__ldg(rs0 + (idx >> 3))) * xsc;
            float s1 = __half2float(__ldg(rs0 + n_groups + (idx >> 3))) * xsc;
            acc0 = fmaf(s0, (float)d0, acc0);
            acc1 = fmaf(s1, (float)d1, acc1);
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q3) {
        out_scale = 1.0f;
        int n32 = K >> 5;
        float neg_bias = prog_symm ? -112.5f : -112.0f;
        const half* s0_p = (const half*)ep;
        const uint32_t* p0_p = (const uint32_t*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const uint32_t* rp0 = p0_p + (size_t)row0 * (size_t)n32 * 3;
        const uint32_t* rp1 = rp0 + (size_t)n32 * 3;
        for (int i32 = lane; i32 < n32; i32 += 32) {
            int4 xa = __ldg(x4 + i32 * 2 + 0), xb = __ldg(x4 + i32 * 2 + 1);
            float xsc = __ldg(xsc_p + (i32 >> 3));
            uint32_t v0, v1, v2, v3, v4, v5, v6, v7, w0, w1, w2, w3, w4, w5, w6, w7;
            vxq_prog::unpack_p0_32(__ldg(rp0 + i32 * 3 + 0), __ldg(rp0 + i32 * 3 + 1), __ldg(rp0 + i32 * 3 + 2),
                                   v0, v1, v2, v3, v4, v5, v6, v7);
            vxq_prog::unpack_p0_32(__ldg(rp1 + i32 * 3 + 0), __ldg(rp1 + i32 * 3 + 1), __ldg(rp1 + i32 * 3 + 2),
                                   w0, w1, w2, w3, w4, w5, w6, w7);
            int xsum = dp4a(0x01010101, xa.x, dp4a(0x01010101, xa.y, dp4a(0x01010101, xa.z, dp4a(0x01010101, xa.w,
                       dp4a(0x01010101, xb.x, dp4a(0x01010101, xb.y, dp4a(0x01010101, xb.z, dp4a(0x01010101, xb.w, 0))))))));
            int d0 = dp4a((int)v0, xa.x, dp4a((int)v1, xa.y, dp4a((int)v2, xa.z, dp4a((int)v3, xa.w,
                     dp4a((int)v4, xb.x, dp4a((int)v5, xb.y, dp4a((int)v6, xb.z, dp4a((int)v7, xb.w, 0))))))));
            int d1 = dp4a((int)w0, xa.x, dp4a((int)w1, xa.y, dp4a((int)w2, xa.z, dp4a((int)w3, xa.w,
                     dp4a((int)w4, xb.x, dp4a((int)w5, xb.y, dp4a((int)w6, xb.z, dp4a((int)w7, xb.w, 0))))))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (i32 >> 2))) * xsc, fmaf(32.0f, (float)d0, neg_bias * (float)xsum), acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (i32 >> 2))) * xsc, fmaf(32.0f, (float)d1, neg_bias * (float)xsum), acc1);
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q4) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float neg_bias = prog_symm ? -120.5f : -120.0f;
        const half* s0_p = (const half*)ep;
        const int2* q4_p = (const int2*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int2* rq0 = q4_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            int2 p0v = __ldg(rq0 + idx), p1v = __ldg(rq0 + n_u32 + idx);
            uint32_t u0a = (uint32_t)p0v.x & 0x0F0F0F0Fu, u0b = ((uint32_t)p0v.x >> 4) & 0x0F0F0F0Fu;
            uint32_t u0c = (uint32_t)p0v.y & 0x0F0F0F0Fu, u0d = ((uint32_t)p0v.y >> 4) & 0x0F0F0F0Fu;
            uint32_t u1a = (uint32_t)p1v.x & 0x0F0F0F0Fu, u1b = ((uint32_t)p1v.x >> 4) & 0x0F0F0F0Fu;
            uint32_t u1c = (uint32_t)p1v.y & 0x0F0F0F0Fu, u1d = ((uint32_t)p1v.y >> 4) & 0x0F0F0F0Fu;
            int xsum = dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
            int d0 = dp4a((int)u0a, xv.x, dp4a((int)u0b, xv.y, dp4a((int)u0c, xv.z, dp4a((int)u0d, xv.w, 0))));
            int d1 = dp4a((int)u1a, xv.x, dp4a((int)u1b, xv.y, dp4a((int)u1c, xv.z, dp4a((int)u1d, xv.w, 0))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xsc, fmaf(16.0f, (float)d0, neg_bias * (float)xsum), acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (idx >> 3))) * xsc, fmaf(16.0f, (float)d1, neg_bias * (float)xsum), acc1);
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q6) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float neg_bias = prog_symm ? -126.5f : -126.0f;
        const half* s0_p = (const half*)ep;
        const int2* q4_p = (const int2*)(ep + (size_t)M * n_groups * sizeof(half));
        const uint32_t* p2_p = (const uint32_t*)((const uint8_t*)q4_p + (size_t)M * (K >> 1));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int2* rq0 = q4_p + (size_t)row0 * n_u32;
        const uint32_t* rp2 = p2_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            int2 p0v = __ldg(rq0 + idx), p1v = __ldg(rq0 + n_u32 + idx);
            uint32_t w2_0 = __ldg(rp2 + idx), w2_1 = __ldg(rp2 + n_u32 + idx);
            uint32_t u0a, u0b, u0c, u0d, u1a, u1b, u1c, u1d;
            vxq_prog::unpack_q6_16((uint32_t)p0v.x, (uint32_t)p0v.y, w2_0, u0a, u0b, u0c, u0d);
            vxq_prog::unpack_q6_16((uint32_t)p1v.x, (uint32_t)p1v.y, w2_1, u1a, u1b, u1c, u1d);
            int xsum = dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
            int d0 = dp4a((int)u0a, xv.x, dp4a((int)u0b, xv.y, dp4a((int)u0c, xv.z, dp4a((int)u0d, xv.w, 0))));
            int d1 = dp4a((int)u1a, xv.x, dp4a((int)u1b, xv.y, dp4a((int)u1c, xv.z, dp4a((int)u1d, xv.w, 0))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xsc, fmaf(4.0f, (float)d0, neg_bias * (float)xsum), acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (idx >> 3))) * xsc, fmaf(4.0f, (float)d1, neg_bias * (float)xsum), acc1);
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q8) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float bias = prog_symm ? 0.0f : 0.5f;
        const half* s0_p = (const half*)ep;
        const int4* q_p = (const int4*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs0 = s0_p + (size_t)row0 * n_groups;
        const int4* rq0 = q_p + (size_t)row0 * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            int4 w0 = __ldg(rq0 + idx), w1 = __ldg(rq0 + n_u32 + idx);
            int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
            int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
            int xsum = prog_symm ? 0 : dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xsc, fmaf(bias, (float)xsum, (float)d0), acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + n_groups + (idx >> 3))) * xsc, fmaf(bias, (float)xsum, (float)d1), acc1);
        }
    } else if (bqt == TYPE_BF16) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        const uint2* w_p = (const uint2*)ep;  // 4 bf16 per uint2 => 4 uint2 per 16 elements
        const uint2* rw0 = w_p + (size_t)row0 * (K >> 2);
        const uint2* rw1 = rw0 + (K >> 2);
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xsc = __ldg(xsc_p + (idx >> 4));
            acc0 = fmaf(xsc, vq8_bf16_dot16(rw0 + idx * 4, xv), acc0);
            acc1 = fmaf(xsc, vq8_bf16_dot16(rw1 + idx * 4, xv), acc1);
        }
    }

    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        half* dst = out_all + (size_t)slot * M;
        dst[row0] = __float2half(acc0 * out_scale);
        if (row0 + 1 < M) dst[row0 + 1] = __float2half(acc1 * out_scale);
    }
}

// Batched prefill / suffix-spec-verify grouped MoE kernel for TYPE_MOE_MIXED
template <int MAXB>
__global__ void __launch_bounds__(256) moe_mixed_dp4a_grouped_kernel(
    int M, int K, bool per_bs_x,
    const int* __restrict__ d_n_unique,
    const int* __restrict__ u_exp, const int* __restrict__ u_off, const int* __restrict__ u_cnt,
    const int* __restrict__ g_bs,
    const uint8_t* __restrict__ raw_base,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int2* __restrict__ cb8_i2, float cb8_scale,
    const int4* __restrict__ x_i8_all, const float* __restrict__ x_sc_all,
    half* __restrict__ out_all) {
    int uid = blockIdx.y;
    if (uid >= *d_n_unique) return;
    int tid = threadIdx.x;
    int expert = u_exp[uid], off0 = u_off[uid], total_cnt = u_cnt[uid];
    ExpMeta meta = ((const ExpMeta*)raw_base)[expert];
    const uint8_t* ep = raw_base + meta.byte_off;
    bool prog_symm = (meta.qtype & vxq_prog::TYPE_PROG_SYMM_BIT) != 0;
    int bqt = (int)(meta.qtype & ~(TYPE_U8_BIT | vxq_prog::TYPE_PROG_SYMM_BIT));

    __shared__ int sm_cb4[256];
    __shared__ int2 sm_cb8[256];
    if (bqt == TYPE_VQ15) {
        sm_cb8[tid] = cb8_i2[tid];
        __syncthreads();
    } else if (bqt != TYPE_Q8 && bqt != TYPE_BF16 && !vxq_prog::is_prog_qtype(bqt)) {
        sm_cb4[tid] = cb4_i1[tid];
        __syncthreads();
    }

    int warp = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int n_groups = K >> 7, n_blks = K >> 8;
    size_t bmax_bytes = ((size_t)M >> 4) * sizeof(half);
    size_t su8_bytes  = (size_t)M * n_groups;

    for (int base_j = 0; base_j < total_cnt; base_j += MAXB) {
    int off = off0 + base_j;
    int cnt = min(MAXB, total_cnt - base_j);
    int bs_list[MAXB];
    float acc[MAXB];
    VQ6_BLOOP(j, cnt, MAXB) { bs_list[j] = g_bs[off + j]; acc[j] = 0.0f; }

    float out_scale = cb4_scale;
    if (bqt == TYPE_VQ15) {
        out_scale = cb8_scale;
        int n_u32 = K >> 5;
        const half* bmax = (const half*)ep;
        const uint8_t* su8 = ep + bmax_bytes;
        const uint32_t* base_p = (const uint32_t*)(su8 + su8_bytes);
        const uint16_t* sym_p  = (const uint16_t*)((const uint8_t*)base_p + (size_t)M * n_groups * 16);
        out_scale *= __half2float(__ldg(bmax + (row >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu = su8 + (size_t)row * n_groups;
        const uint32_t* rb = base_p + (size_t)row * n_u32;
        const uint16_t* ry = sym_p  + (size_t)row * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            uint32_t b4 = __ldg(rb + idx);
            uint16_t y4 = __ldg(ry + idx);
            float s = (float)__ldg(rsu + (idx >> 2));
            int cx[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t fl, fh;
                int2 c = sm_cb8[(b4 >> (k * 8)) & 255u];
                h8_flips((y4 >> (k * 4)) & 15u, fl, fh);
                cx[2*k] = (int)((uint32_t)c.x ^ fl);
                cx[2*k+1] = (int)((uint32_t)c.y ^ fh);
            }
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xa = __ldg(x_i8_all + (size_t)x_idx * (K >> 4) + idx * 2 + 0);
                int4 xb = __ldg(x_i8_all + (size_t)x_idx * (K >> 4) + idx * 2 + 1);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 3));
                int d = dp4a(cx[0], xa.x, dp4a(cx[1], xa.y, dp4a(cx[2], xa.z, dp4a(cx[3], xa.w,
                        dp4a(cx[4], xb.x, dp4a(cx[5], xb.y, dp4a(cx[6], xb.z, dp4a(cx[7], xb.w, 0))))))));
                acc[j] = fmaf(s * xsc, (float)d, acc[j]);
            }
        }
    } else if (bqt == TYPE_VQ2) {
        int n_u32 = K >> 4;
        const half* bmax = (const half*)ep;
        const uint8_t* su8 = ep + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(su8 + su8_bytes);
        out_scale *= __half2float(__ldg(bmax + (row >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu = su8 + (size_t)row * n_groups;
        const uint32_t* ri = i0_p + (size_t)row * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            uint32_t q = __ldg(ri + idx);
            float s = (float)__ldg(rsu + (idx >> 3));
            int c0 = sm_cb4[q & 255], c1 = sm_cb4[(q >> 8) & 255], c2 = sm_cb4[(q >> 16) & 255], c3 = sm_cb4[q >> 24];
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
                int d = dp4a(c0, xv.x, dp4a(c1, xv.y, dp4a(c2, xv.z, dp4a(c3, xv.w, 0))));
                acc[j] = fmaf(s * xsc, (float)d, acc[j]);
            }
        }
    } else if (bqt == TYPE_VQ4) {
        int n_u32 = K >> 4;
        size_t i_bytes = (size_t)M * n_groups * 32;
        const half* bm0_p = (const half*)ep;
        const uint8_t* su0_p = ep + bmax_bytes;
        const half* bm1_p = (const half*)(su0_p + su8_bytes);
        const uint8_t* su1_p = (const uint8_t*)bm1_p + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(su1_p + su8_bytes);
        const uint32_t* i1_p = (const uint32_t*)((const uint8_t*)i0_p + i_bytes);
        float bm0 = __half2float(__ldg(bm0_p + (row >> 4))) * (1.0f / 255.0f);
        float bm1 = __half2float(__ldg(bm1_p + (row >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su0_p + (size_t)row * n_groups;
        const uint8_t* rsu1 = su1_p + (size_t)row * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row * n_u32;
        const uint32_t* ri1 = i1_p + (size_t)row * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            uint32_t qa = __ldg(ri0 + idx), qb = __ldg(ri1 + idx);
            float sa = (float)__ldg(rsu0 + (idx >> 3)) * bm0;
            float sb = (float)__ldg(rsu1 + (idx >> 3)) * bm1;
            int a0 = sm_cb4[qa & 255], a1 = sm_cb4[(qa >> 8) & 255], a2 = sm_cb4[(qa >> 16) & 255], a3 = sm_cb4[qa >> 24];
            int b0 = sm_cb4[qb & 255], b1 = sm_cb4[(qb >> 8) & 255], b2 = sm_cb4[(qb >> 16) & 255], b3 = sm_cb4[qb >> 24];
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
                int da = dp4a(a0, xv.x, dp4a(a1, xv.y, dp4a(a2, xv.z, dp4a(a3, xv.w, 0))));
                int db = dp4a(b0, xv.x, dp4a(b1, xv.y, dp4a(b2, xv.z, dp4a(b3, xv.w, 0))));
                acc[j] = fmaf(sa * xsc, (float)da, fmaf(sb * xsc, (float)db, acc[j]));
            }
        }
    } else if (bqt == TYPE_VQ6) {
        int n_u32 = K >> 4;
        size_t i_bytes = (size_t)M * n_groups * 32;
        const half* bm0_p = (const half*)ep;
        const uint8_t* su0_p = ep + bmax_bytes;
        const half* bm1_p = (const half*)(su0_p + su8_bytes);
        const uint8_t* su1_p = (const uint8_t*)bm1_p + bmax_bytes;
        const half* bm2_p = (const half*)(su1_p + su8_bytes);
        const uint8_t* su2_p = (const uint8_t*)bm2_p + bmax_bytes;
        const uint32_t* i0_p = (const uint32_t*)(su2_p + su8_bytes);
        const uint32_t* i1_p = (const uint32_t*)((const uint8_t*)i0_p + i_bytes);
        const uint32_t* i2_p = (const uint32_t*)((const uint8_t*)i1_p + i_bytes);
        float bm0 = __half2float(__ldg(bm0_p + (row >> 4))) * (1.0f / 255.0f);
        float bm1 = __half2float(__ldg(bm1_p + (row >> 4))) * (1.0f / 255.0f);
        float bm2 = __half2float(__ldg(bm2_p + (row >> 4))) * (1.0f / 255.0f);
        const uint8_t* rsu0 = su0_p + (size_t)row * n_groups;
        const uint8_t* rsu1 = su1_p + (size_t)row * n_groups;
        const uint8_t* rsu2 = su2_p + (size_t)row * n_groups;
        const uint32_t* ri0 = i0_p + (size_t)row * n_u32;
        const uint32_t* ri1 = i1_p + (size_t)row * n_u32;
        const uint32_t* ri2 = i2_p + (size_t)row * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            uint32_t qa = __ldg(ri0 + idx), qb = __ldg(ri1 + idx), qc = __ldg(ri2 + idx);
            float sa = (float)__ldg(rsu0 + (idx >> 3)) * bm0;
            float sb = (float)__ldg(rsu1 + (idx >> 3)) * bm1;
            float sc = (float)__ldg(rsu2 + (idx >> 3)) * bm2;
            int a0 = sm_cb4[qa & 255], a1 = sm_cb4[(qa >> 8) & 255], a2 = sm_cb4[(qa >> 16) & 255], a3 = sm_cb4[qa >> 24];
            int b0 = sm_cb4[qb & 255], b1 = sm_cb4[(qb >> 8) & 255], b2 = sm_cb4[(qb >> 16) & 255], b3 = sm_cb4[qb >> 24];
            int c0 = sm_cb4[qc & 255], c1 = sm_cb4[(qc >> 8) & 255], c2 = sm_cb4[(qc >> 16) & 255], c3 = sm_cb4[qc >> 24];
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
                int da = dp4a(a0, xv.x, dp4a(a1, xv.y, dp4a(a2, xv.z, dp4a(a3, xv.w, 0))));
                int db = dp4a(b0, xv.x, dp4a(b1, xv.y, dp4a(b2, xv.z, dp4a(b3, xv.w, 0))));
                int dc = dp4a(c0, xv.x, dp4a(c1, xv.y, dp4a(c2, xv.z, dp4a(c3, xv.w, 0))));
                acc[j] = fmaf(sa * xsc, (float)da, fmaf(sb * xsc, (float)db, fmaf(sc * xsc, (float)dc, acc[j])));
            }
        }
    } else if (bqt == TYPE_Q8) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        const half* s0_p = (const half*)ep;
        const int4* q_p = (const int4*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs = s0_p + (size_t)row * n_groups;
        const int4* rq = q_p + (size_t)row * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 wv = __ldg(rq + idx);
            float s = __half2float(__ldg(rs + (idx >> 3)));
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
                int d = dp4a(wv.x, xv.x, dp4a(wv.y, xv.y, dp4a(wv.z, xv.z, dp4a(wv.w, xv.w, 0))));
                acc[j] = fmaf(s * xsc, (float)d, acc[j]);
            }
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q3) {
        out_scale = 1.0f;
        int n32 = K >> 5, n16 = K >> 4;
        float neg_bias = prog_symm ? -112.5f : -112.0f;
        const half* s0_p = (const half*)ep;
        const uint32_t* p0_p = (const uint32_t*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs = s0_p + (size_t)row * n_groups;
        const uint32_t* rp = p0_p + (size_t)row * (size_t)n32 * 3;
        for (int i32 = lane; i32 < n32; i32 += 32) {
            uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
            vxq_prog::unpack_p0_32(__ldg(rp + i32 * 3 + 0), __ldg(rp + i32 * 3 + 1), __ldg(rp + i32 * 3 + 2),
                                   v0, v1, v2, v3, v4, v5, v6, v7);
            float s = __half2float(__ldg(rs + (i32 >> 2)));
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xa = __ldg(x_i8_all + (size_t)x_idx * n16 + i32 * 2 + 0);
                int4 xb = __ldg(x_i8_all + (size_t)x_idx * n16 + i32 * 2 + 1);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (i32 >> 3));
                int xsum = dp4a(0x01010101, xa.x, dp4a(0x01010101, xa.y, dp4a(0x01010101, xa.z, dp4a(0x01010101, xa.w,
                           dp4a(0x01010101, xb.x, dp4a(0x01010101, xb.y, dp4a(0x01010101, xb.z, dp4a(0x01010101, xb.w, 0))))))));
                int d = dp4a((int)v0, xa.x, dp4a((int)v1, xa.y, dp4a((int)v2, xa.z, dp4a((int)v3, xa.w,
                        dp4a((int)v4, xb.x, dp4a((int)v5, xb.y, dp4a((int)v6, xb.z, dp4a((int)v7, xb.w, 0))))))));
                acc[j] = fmaf(s * xsc, fmaf(32.0f, (float)d, neg_bias * (float)xsum), acc[j]);
            }
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q4) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float neg_bias = prog_symm ? -120.5f : -120.0f;
        const half* s0_p = (const half*)ep;
        const int2* q4_p = (const int2*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs = s0_p + (size_t)row * n_groups;
        const int2* rq = q4_p + (size_t)row * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int2 pv = __ldg(rq + idx);
            uint32_t ua = (uint32_t)pv.x & 0x0F0F0F0Fu, ub = ((uint32_t)pv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t uc = (uint32_t)pv.y & 0x0F0F0F0Fu, ud = ((uint32_t)pv.y >> 4) & 0x0F0F0F0Fu;
            float s = __half2float(__ldg(rs + (idx >> 3)));
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
                int xsum = dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
                int d = dp4a((int)ua, xv.x, dp4a((int)ub, xv.y, dp4a((int)uc, xv.z, dp4a((int)ud, xv.w, 0))));
                acc[j] = fmaf(s * xsc, fmaf(16.0f, (float)d, neg_bias * (float)xsum), acc[j]);
            }
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q6) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float neg_bias = prog_symm ? -126.5f : -126.0f;
        const half* s0_p = (const half*)ep;
        const int2* q4_p = (const int2*)(ep + (size_t)M * n_groups * sizeof(half));
        const uint32_t* p2_p = (const uint32_t*)((const uint8_t*)q4_p + (size_t)M * (K >> 1));
        const half* rs = s0_p + (size_t)row * n_groups;
        const int2* rq = q4_p + (size_t)row * n_u32;
        const uint32_t* rp2 = p2_p + (size_t)row * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int2 pv = __ldg(rq + idx);
            uint32_t w2 = __ldg(rp2 + idx);
            uint32_t ua, ub, uc, ud;
            vxq_prog::unpack_q6_16((uint32_t)pv.x, (uint32_t)pv.y, w2, ua, ub, uc, ud);
            float s = __half2float(__ldg(rs + (idx >> 3)));
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
                int xsum = dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
                int d = dp4a((int)ua, xv.x, dp4a((int)ub, xv.y, dp4a((int)uc, xv.z, dp4a((int)ud, xv.w, 0))));
                acc[j] = fmaf(s * xsc, fmaf(4.0f, (float)d, neg_bias * (float)xsum), acc[j]);
            }
        }
    } else if (bqt == vxq_prog::TYPE_PROG_Q8) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        float bias = prog_symm ? 0.0f : 0.5f;
        const half* s0_p = (const half*)ep;
        const int4* q_p = (const int4*)(ep + (size_t)M * n_groups * sizeof(half));
        const half* rs = s0_p + (size_t)row * n_groups;
        const int4* rq = q_p + (size_t)row * n_u32;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 wv = __ldg(rq + idx);
            float s = __half2float(__ldg(rs + (idx >> 3)));
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
                int d = dp4a(wv.x, xv.x, dp4a(wv.y, xv.y, dp4a(wv.z, xv.z, dp4a(wv.w, xv.w, 0))));
                int xsum = prog_symm ? 0 : dp4a(0x01010101, xv.x, dp4a(0x01010101, xv.y, dp4a(0x01010101, xv.z, dp4a(0x01010101, xv.w, 0))));
                acc[j] = fmaf(s * xsc, fmaf(bias, (float)xsum, (float)d), acc[j]);
            }
        }
    } else if (bqt == TYPE_BF16) {
        out_scale = 1.0f;
        int n_u32 = K >> 4;
        const uint2* rw = (const uint2*)ep + (size_t)row * (K >> 2);
        for (int idx = lane; idx < n_u32; idx += 32) {
            VQ6_BLOOP(j, cnt, MAXB) {
                int x_idx = per_bs_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                int4 xv = __ldg(x_i8_all + (size_t)x_idx * n_u32 + idx);
                float xsc = __ldg(x_sc_all + (size_t)x_idx * n_blks + (idx >> 4));
                acc[j] = fmaf(xsc, vq8_bf16_dot16(rw + idx * 4, xv), acc[j]);
            }
        }
    }

    VQ6_BLOOP(j, cnt, MAXB) {
        float a = acc[j];
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) out_all[(size_t)bs_list[j] * M + row] = __float2half(a * out_scale);
    }
    } // end base_j chunk loop
}

// ============================================================================
// VortexQ v7/v8 Dense, LM-Head & Embedding Kernels (VQ4-embed, VQ6, Q8, BF16)
// ============================================================================

__global__ void embed_vq4_hc4_kernel(
    const int* __restrict__ d_token_id,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint8_t* __restrict__ i0_all, const uint8_t* __restrict__ i1_all,
    const half2* __restrict__ cb4_h2, const float* __restrict__ signs, half* __restrict__ hc_out) {
    int token_id = *d_token_id;
    int blk = blockIdx.x, lane = threadIdx.x;
    int n_groups = Q4_H >> 7;
    int g = blk * 2 + (lane >> 4), v_in_g = (lane & 15) * 2;
    size_t s_off = (size_t)token_id * n_groups + g;
    float s0 = __half2float(s0_all[s_off]);
    float s1 = __half2float(s1_all[s_off]);
    size_t i_off = s_off * 32 + v_in_g;
    uint8_t ia0 = i0_all[i_off], ib0 = i0_all[i_off + 1];
    uint8_t ia1 = i1_all[i_off], ib1 = i1_all[i_off + 1];
    float2 a0 = __half22float2(cb4_h2[ia0*2]), a1 = __half22float2(cb4_h2[ia0*2+1]);
    float2 b0 = __half22float2(cb4_h2[ib0*2]), b1 = __half22float2(cb4_h2[ib0*2+1]);
    float2 c0 = __half22float2(cb4_h2[ia1*2]), c1 = __half22float2(cb4_h2[ia1*2+1]);
    float2 d0 = __half22float2(cb4_h2[ib1*2]), d1 = __half22float2(cb4_h2[ib1*2+1]);
    float v[8] = {
        s0*a0.x + s1*c0.x, s0*a0.y + s1*c0.y, s0*a1.x + s1*c1.x, s0*a1.y + s1*c1.y,
        s0*b0.x + s1*d0.x, s0*b0.y + s1*d0.y, s0*b1.x + s1*d1.x, s0*b1.y + s1*d1.y
    };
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

__global__ void embed_vq4_hc4_batch_kernel(
    const int* __restrict__ d_ids,
    const half* __restrict__ s0_all, const half* __restrict__ s1_all,
    const uint8_t* __restrict__ i0_all, const uint8_t* __restrict__ i1_all,
    const half2* __restrict__ cb4_h2, const float* __restrict__ signs, half* __restrict__ hc_all) {
    int b = blockIdx.y;
    int token_id = d_ids[b];
    int blk = blockIdx.x, lane = threadIdx.x;
    int n_groups = Q4_H >> 7;
    int g = blk * 2 + (lane >> 4), v_in_g = (lane & 15) * 2;
    size_t s_off = (size_t)token_id * n_groups + g;
    float s0 = __half2float(s0_all[s_off]);
    float s1 = __half2float(s1_all[s_off]);
    size_t i_off = s_off * 32 + v_in_g;
    uint8_t ia0 = i0_all[i_off], ib0 = i0_all[i_off + 1];
    uint8_t ia1 = i1_all[i_off], ib1 = i1_all[i_off + 1];
    float2 a0 = __half22float2(cb4_h2[ia0*2]), a1 = __half22float2(cb4_h2[ia0*2+1]);
    float2 b0 = __half22float2(cb4_h2[ib0*2]), b1 = __half22float2(cb4_h2[ib0*2+1]);
    float2 c0 = __half22float2(cb4_h2[ia1*2]), c1 = __half22float2(cb4_h2[ia1*2+1]);
    float2 d0 = __half22float2(cb4_h2[ib1*2]), d1 = __half22float2(cb4_h2[ib1*2+1]);
    float v[8] = {
        s0*a0.x + s1*c0.x, s0*a0.y + s1*c0.y, s0*a1.x + s1*c1.x, s0*a1.y + s1*c1.y,
        s0*b0.x + s1*d0.x, s0*b0.y + s1*d0.y, s0*b1.x + s1*d1.x, s0*b1.y + s1*d1.y
    };
    fwht256_warp(v, lane);
    half* hc_out = hc_all + (size_t)b * Q4_HCH;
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

__global__ void embed_bf16_hc4_kernel(
    const int* __restrict__ d_token_id, const uint16_t* __restrict__ emb_bf16, half* __restrict__ hc_out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Q4_H) return;
    int token_id = *d_token_id;
    half hv = __float2half(vq8_bf16_to_f32(emb_bf16[(size_t)token_id * Q4_H + tid]));
    hc_out[0 * Q4_H + tid] = hv;
    hc_out[1 * Q4_H + tid] = hv;
    hc_out[2 * Q4_H + tid] = hv;
    hc_out[3 * Q4_H + tid] = hv;
}

__global__ void embed_bf16_hc4_batch_kernel(
    const int* __restrict__ d_ids, const uint16_t* __restrict__ emb_bf16, half* __restrict__ hc_all) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Q4_H) return;
    int b = blockIdx.y;
    int token_id = d_ids[b];
    half hv = __float2half(vq8_bf16_to_f32(emb_bf16[(size_t)token_id * Q4_H + tid]));
    half* hc_out = hc_all + (size_t)b * Q4_HCH;
    hc_out[0 * Q4_H + tid] = hv;
    hc_out[1 * Q4_H + tid] = hv;
    hc_out[2 * Q4_H + tid] = hv;
    hc_out[3 * Q4_H + tid] = hv;
}

template <typename OutT>
__global__ void __launch_bounds__(256) vq6_dp4a_gemv_kernel(
    int M, int K,
    const half* __restrict__ s0, const half* __restrict__ s1, const half* __restrict__ s2,
    const uint32_t* __restrict__ i0, const uint32_t* __restrict__ i1, const uint32_t* __restrict__ i2,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x4, const float* __restrict__ xsc, OutT* __restrict__ out) {
    __shared__ int sm_cb4[256];
    sm_cb4[threadIdx.x] = cb4_i1[threadIdx.x];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n_u32 = K >> 4, ng = K >> 7;
    const half *rs0 = s0 + (size_t)row0 * ng, *rs1 = s1 + (size_t)row0 * ng, *rs2 = s2 + (size_t)row0 * ng;
    const uint32_t *ri0 = i0 + (size_t)row0 * n_u32, *ri1 = i1 + (size_t)row0 * n_u32, *ri2 = i2 + (size_t)row0 * n_u32;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xv = __ldg(x4 + idx);
        float xs = __ldg(xsc + (idx >> 4));
        uint32_t a0 = __ldg(ri0 + idx), b0 = __ldg(ri1 + idx), c0 = __ldg(ri2 + idx);
        int d0a = dp4a(sm_cb4[a0 & 255], xv.x, dp4a(sm_cb4[(a0 >> 8) & 255], xv.y, dp4a(sm_cb4[(a0 >> 16) & 255], xv.z, dp4a(sm_cb4[a0 >> 24], xv.w, 0))));
        int d0b = dp4a(sm_cb4[b0 & 255], xv.x, dp4a(sm_cb4[(b0 >> 8) & 255], xv.y, dp4a(sm_cb4[(b0 >> 16) & 255], xv.z, dp4a(sm_cb4[b0 >> 24], xv.w, 0))));
        int d0c = dp4a(sm_cb4[c0 & 255], xv.x, dp4a(sm_cb4[(c0 >> 8) & 255], xv.y, dp4a(sm_cb4[(c0 >> 16) & 255], xv.z, dp4a(sm_cb4[c0 >> 24], xv.w, 0))));
        acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xs, (float)d0a,
               fmaf(__half2float(__ldg(rs1 + (idx >> 3))) * xs, (float)d0b,
               fmaf(__half2float(__ldg(rs2 + (idx >> 3))) * xs, (float)d0c, acc0)));
        if (row0 + 1 < M) {
            uint32_t a1 = __ldg(ri0 + n_u32 + idx), b1 = __ldg(ri1 + n_u32 + idx), c1 = __ldg(ri2 + n_u32 + idx);
            int d1a = dp4a(sm_cb4[a1 & 255], xv.x, dp4a(sm_cb4[(a1 >> 8) & 255], xv.y, dp4a(sm_cb4[(a1 >> 16) & 255], xv.z, dp4a(sm_cb4[a1 >> 24], xv.w, 0))));
            int d1b = dp4a(sm_cb4[b1 & 255], xv.x, dp4a(sm_cb4[(b1 >> 8) & 255], xv.y, dp4a(sm_cb4[(b1 >> 16) & 255], xv.z, dp4a(sm_cb4[b1 >> 24], xv.w, 0))));
            int d1c = dp4a(sm_cb4[c1 & 255], xv.x, dp4a(sm_cb4[(c1 >> 8) & 255], xv.y, dp4a(sm_cb4[(c1 >> 16) & 255], xv.z, dp4a(sm_cb4[c1 >> 24], xv.w, 0))));
            acc1 = fmaf(__half2float(__ldg(rs0 + ng + (idx >> 3))) * xs, (float)d1a,
                   fmaf(__half2float(__ldg(rs1 + ng + (idx >> 3))) * xs, (float)d1b,
                   fmaf(__half2float(__ldg(rs2 + ng + (idx >> 3))) * xs, (float)d1c, acc1)));
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        if constexpr (std::is_same<OutT, half>::value) {
            out[row0] = __float2half(acc0 * cb4_scale);
            if (row0 + 1 < M) out[row0 + 1] = __float2half(acc1 * cb4_scale);
        } else {
            out[row0] = acc0 * cb4_scale;
            if (row0 + 1 < M) out[row0 + 1] = acc1 * cb4_scale;
        }
    }
}

template <typename OutT, int MAXB = 16>
__global__ void __launch_bounds__(256) vq6_dp4a_batch_kernel(
    int B, int M, int K,
    const half* __restrict__ s0, const half* __restrict__ s1, const half* __restrict__ s2,
    const uint32_t* __restrict__ i0, const uint32_t* __restrict__ i1, const uint32_t* __restrict__ i2,
    const int* __restrict__ cb4_i1, float cb4_scale,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all, OutT* __restrict__ out_all) {
    __shared__ int sm_cb4[256];
    sm_cb4[threadIdx.x] = cb4_i1[threadIdx.x];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int n_u32 = K >> 4, ng = K >> 7, n_blks = K >> 8;
    const half *rs0 = s0 + (size_t)row * ng, *rs1 = s1 + (size_t)row * ng, *rs2 = s2 + (size_t)row * ng;
    const uint32_t *ri0 = i0 + (size_t)row * n_u32, *ri1 = i1 + (size_t)row * n_u32, *ri2 = i2 + (size_t)row * n_u32;
    for (int b0 = 0; b0 < B; b0 += MAXB) {
        int cnt = min(MAXB, B - b0);
        float acc[MAXB];
        for (int j = 0; j < MAXB; ++j) acc[j] = 0.0f;
        for (int idx = lane; idx < n_u32; idx += 32) {
            uint32_t qa = __ldg(ri0 + idx), qb = __ldg(ri1 + idx), qc = __ldg(ri2 + idx);
            float sa = __half2float(__ldg(rs0 + (idx >> 3)));
            float sb = __half2float(__ldg(rs1 + (idx >> 3)));
            float sc = __half2float(__ldg(rs2 + (idx >> 3)));
            int a0 = sm_cb4[qa & 255], a1 = sm_cb4[(qa >> 8) & 255], a2 = sm_cb4[(qa >> 16) & 255], a3 = sm_cb4[qa >> 24];
            int b0c = sm_cb4[qb & 255], b1c = sm_cb4[(qb >> 8) & 255], b2c = sm_cb4[(qb >> 16) & 255], b3c = sm_cb4[qb >> 24];
            int c0 = sm_cb4[qc & 255], c1 = sm_cb4[(qc >> 8) & 255], c2 = sm_cb4[(qc >> 16) & 255], c3 = sm_cb4[qc >> 24];
            for (int j = 0; j < cnt; ++j) {
                int bi = b0 + j;
                int4 xv = __ldg(x4_all + (size_t)bi * n_u32 + idx);
                float xs = __ldg(xsc_all + (size_t)bi * n_blks + (idx >> 4));
                int da = dp4a(a0, xv.x, dp4a(a1, xv.y, dp4a(a2, xv.z, dp4a(a3, xv.w, 0))));
                int db = dp4a(b0c, xv.x, dp4a(b1c, xv.y, dp4a(b2c, xv.z, dp4a(b3c, xv.w, 0))));
                int dc = dp4a(c0, xv.x, dp4a(c1, xv.y, dp4a(c2, xv.z, dp4a(c3, xv.w, 0))));
                acc[j] = fmaf(sa * xs, (float)da, fmaf(sb * xs, (float)db, fmaf(sc * xs, (float)dc, acc[j])));
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float a = acc[j];
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) {
                if constexpr (std::is_same<OutT, half>::value) out_all[(size_t)(b0 + j) * M + row] = __float2half(a * cb4_scale);
                else out_all[(size_t)(b0 + j) * M + row] = a * cb4_scale;
            }
        }
    }
}

// Fast K=256 Q8 GEMV (hc.up 8192x256): 16 lanes/row, 2 rows/half-warp = 32 rows/CTA (zero idle lanes!)
template <typename OutT>
__global__ void __launch_bounds__(256) q8_dp4a_gemv_k256_kernel(
    int M, const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4, const float* __restrict__ xsc, OutT* __restrict__ out) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int hw = lane >> 4, l16 = lane & 15;
    int row0 = ((blockIdx.x * 8 + warp) * 2 + hw) * 2;
    if (row0 >= M) return;
    int4 xv = __ldg(x4 + l16);
    float xs = __ldg(xsc + 0);
    int g = l16 >> 3;
    const half* rs0 = s0 + (size_t)row0 * 2;
    const int4* rq0 = q_i8 + (size_t)row0 * 16;
    int4 w0 = __ldg(rq0 + l16);
    int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
    float acc0 = __half2float(__ldg(rs0 + g)) * xs * (float)d0;
    float acc1 = 0.0f;
    if (row0 + 1 < M) {
        int4 w1 = __ldg(rq0 + 16 + l16);
        int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
        acc1 = __half2float(__ldg(rs0 + 2 + g)) * xs * (float)d1;
    }
    for (int m = 8; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (l16 == 0) {
        if constexpr (std::is_same<OutT, half>::value) {
            out[row0] = __float2half(acc0);
            if (row0 + 1 < M) out[row0 + 1] = __float2half(acc1);
        } else {
            out[row0] = acc0;
            if (row0 + 1 < M) out[row0 + 1] = acc1;
        }
    }
}

// High-occupancy multi-warp-per-row Q8 GEMV for small-M wide-K projections (hc.down 256x8192 WPR=4, sa_wk/sh_g 512x2048 WPR=2)
template <typename OutT, int WPR>
__global__ void __launch_bounds__(256) q8_dp4a_gemv_wide_kernel(
    int M, int K, const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4, const float* __restrict__ xsc, OutT* __restrict__ out) {
    constexpr int ROWS_PER_CTA = 8 / WPR;
    __shared__ float sm[ROWS_PER_CTA][WPR];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r_local = warp / WPR;
    int w_sub = warp % WPR;
    int row = blockIdx.x * ROWS_PER_CTA + r_local;
    if (row >= M) return;
    int n_u32 = K >> 4, ng = K >> 7;
    const half* rs = s0 + (size_t)row * ng;
    const int4* rq = q_i8 + (size_t)row * n_u32;
    float acc = 0.0f;
    for (int idx = w_sub * 32 + lane; idx < n_u32; idx += WPR * 32) {
        int4 xv = __ldg(x4 + idx);
        float xs = __ldg(xsc + (idx >> 4));
        int4 wv = __ldg(rq + idx);
        int d = dp4a(wv.x, xv.x, dp4a(wv.y, xv.y, dp4a(wv.z, xv.z, dp4a(wv.w, xv.w, 0))));
        acc = fmaf(__half2float(__ldg(rs + (idx >> 3))) * xs, (float)d, acc);
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) sm[r_local][w_sub] = acc;
    __syncthreads();
    if (w_sub == 0 && lane == 0) {
        float sum = sm[r_local][0];
        #pragma unroll
        for (int k = 1; k < WPR; ++k) sum += sm[r_local][k];
        if constexpr (std::is_same<OutT, half>::value) out[row] = __float2half(sum);
        else out[row] = sum;
    }
}

// Persistent Fused Single-Token Q8 LM Head (K=2048) + Stage-1 Argmax: grid=256, block=256 (eliminates 2 MB logits round-trip!)
__global__ void __launch_bounds__(256) q8_dp4a_lmhead_argmax_stage1_kernel(
    int V, const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4, const float* __restrict__ xsc,
    float* __restrict__ block_val, int* __restrict__ block_idx) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int chunk = (((V + gridDim.x - 1) / gridDim.x) + 15) & ~15;
    int r_start = blockIdx.x * chunk;
    int r_end = min(V, r_start + chunk);
    float best_v = -1e30f;
    int best_i = 0;

    for (int row0 = r_start + warp * 2; row0 + 1 < r_end; row0 += 16) {
        const half* rs0 = s0 + (size_t)row0 * 16;
        const int4* rq0 = q_i8 + (size_t)row0 * 128;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int idx = lane; idx < 128; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xs = __ldg(xsc + (idx >> 4));
            int4 w0 = __ldg(rq0 + idx);
            int4 w1 = __ldg(rq0 + 128 + idx);
            int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
            int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
            acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xs, (float)d0, acc0);
            acc1 = fmaf(__half2float(__ldg(rs0 + 16 + (idx >> 3))) * xs, (float)d1, acc1);
        }
        for (int m = 16; m > 0; m >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
        }
        if (lane == 0) {
            if (acc0 > best_v || (acc0 == best_v && row0 < best_i)) { best_v = acc0; best_i = row0; }
            if (acc1 > best_v || (acc1 == best_v && row0 + 1 < best_i)) { best_v = acc1; best_i = row0 + 1; }
        }
    }
    int tail0 = r_end & ~1;
    if (tail0 >= r_start && tail0 < r_end && warp == 0) {
        int row = tail0;
        const half* rs0 = s0 + (size_t)row * 16;
        const int4* rq0 = q_i8 + (size_t)row * 128;
        float acc = 0.0f;
        for (int idx = lane; idx < 128; idx += 32) {
            int4 xv = __ldg(x4 + idx);
            float xs = __ldg(xsc + (idx >> 4));
            int4 w0 = __ldg(rq0 + idx);
            int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
            acc = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xs, (float)d0, acc);
        }
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane == 0 && (acc > best_v || (acc == best_v && row < best_i))) { best_v = acc; best_i = row; }
    }
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = sm_v[0]; int fi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) { fv = sm_v[w]; fi = sm_i[w]; }
        }
        block_val[blockIdx.x] = fv;
        block_idx[blockIdx.x] = fi;
    }
}

__global__ void q8_lmhead_argmax_stage2_kernel(
    const float* __restrict__ block_val, const int* __restrict__ block_idx, int N, int* __restrict__ out_id) {
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float bv = (tid < N) ? block_val[tid] : -1e30f;
    int bi = (tid < N) ? block_idx[tid] : 0x7fffffff;
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        int oi = __shfl_xor_sync(0xffffffffu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0]; int fi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) { fv = sm_v[w]; fi = sm_i[w]; }
        }
        *out_id = fi;
    }
}

template <typename OutT>
__global__ void __launch_bounds__(256) q8_dp4a_gemv_kernel(
    int M, int K, const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4, const float* __restrict__ xsc, OutT* __restrict__ out) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n_u32 = K >> 4, ng = K >> 7;
    const half* rs0 = s0 + (size_t)row0 * ng;
    const int4* rq0 = q_i8 + (size_t)row0 * n_u32;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xv = __ldg(x4 + idx);
        float xs = __ldg(xsc + (idx >> 4));
        int4 w0 = __ldg(rq0 + idx);
        int d0 = dp4a(w0.x, xv.x, dp4a(w0.y, xv.y, dp4a(w0.z, xv.z, dp4a(w0.w, xv.w, 0))));
        acc0 = fmaf(__half2float(__ldg(rs0 + (idx >> 3))) * xs, (float)d0, acc0);
        if (row0 + 1 < M) {
            int4 w1 = __ldg(rq0 + n_u32 + idx);
            int d1 = dp4a(w1.x, xv.x, dp4a(w1.y, xv.y, dp4a(w1.z, xv.z, dp4a(w1.w, xv.w, 0))));
            acc1 = fmaf(__half2float(__ldg(rs0 + ng + (idx >> 3))) * xs, (float)d1, acc1);
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        if constexpr (std::is_same<OutT, half>::value) {
            out[row0] = __float2half(acc0);
            if (row0 + 1 < M) out[row0 + 1] = __float2half(acc1);
        } else {
            out[row0] = acc0;
            if (row0 + 1 < M) out[row0 + 1] = acc1;
        }
    }
}

template <typename OutT, int MAXB = 16>
__global__ void __launch_bounds__(256) q8_dp4a_batch_kernel(
    int B, int M, int K, const half* __restrict__ s0, const int4* __restrict__ q_i8,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all, OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n_u32 = K >> 4, ng = K >> 7, n_blks = K >> 8;
    if (n_u32 == 16) {
        int l16 = lane & 15;
        int row = (blockIdx.x * 8 + warp) * 2 + (lane >> 4);
        if (row >= M) return;
        const half* rs = s0 + (size_t)row * 2;
        const int4* rq = q_i8 + (size_t)row * 16;
        int4 wv = __ldg(rq + l16);
        float s = __half2float(__ldg(rs + (l16 >> 3)));
        for (int b0 = 0; b0 < B; b0 += MAXB) {
            int cnt = min(MAXB, B - b0);
            for (int j = 0; j < cnt; ++j) {
                int bi = b0 + j;
                int4 xv = __ldg(x4_all + (size_t)bi * 16 + l16);
                float xs = __ldg(xsc_all + (size_t)bi);
                int d = dp4a(wv.x, xv.x, dp4a(wv.y, xv.y, dp4a(wv.z, xv.z, dp4a(wv.w, xv.w, 0))));
                float a = s * xs * (float)d;
                for (int m = 8; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
                if (l16 == 0) {
                    if constexpr (std::is_same<OutT, half>::value) out_all[(size_t)bi * M + row] = __float2half(a);
                    else out_all[(size_t)bi * M + row] = a;
                }
            }
        }
        return;
    }
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    const half* rs = s0 + (size_t)row * ng;
    const int4* rq = q_i8 + (size_t)row * n_u32;
    for (int b0 = 0; b0 < B; b0 += MAXB) {
        int cnt = min(MAXB, B - b0);
        float acc[MAXB];
        for (int j = 0; j < MAXB; ++j) acc[j] = 0.0f;
        for (int idx = lane; idx < n_u32; idx += 32) {
            int4 wv = __ldg(rq + idx);
            float s = __half2float(__ldg(rs + (idx >> 3)));
            for (int j = 0; j < cnt; ++j) {
                int bi = b0 + j;
                int4 xv = __ldg(x4_all + (size_t)bi * n_u32 + idx);
                float xs = __ldg(xsc_all + (size_t)bi * n_blks + (idx >> 4));
                int d = dp4a(wv.x, xv.x, dp4a(wv.y, xv.y, dp4a(wv.z, xv.z, dp4a(wv.w, xv.w, 0))));
                acc[j] = fmaf(s * xs, (float)d, acc[j]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float a = acc[j];
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) {
                if constexpr (std::is_same<OutT, half>::value) out_all[(size_t)(b0 + j) * M + row] = __float2half(a);
                else out_all[(size_t)(b0 + j) * M + row] = a;
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(256) bf16_i8_gemv_kernel(
    int M, int K, const uint2* __restrict__ w_bf16,
    const int4* __restrict__ x4, const float* __restrict__ xsc, OutT* __restrict__ out) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;
    int n_u32 = K >> 4;
    const uint2* rw0 = w_bf16 + (size_t)row0 * (K >> 2);
    const uint2* rw1 = rw0 + (K >> 2);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < n_u32; idx += 32) {
        int4 xv = __ldg(x4 + idx);
        float xs = __ldg(xsc + (idx >> 4));
        acc0 = fmaf(xs, vq8_bf16_dot16(rw0 + idx * 4, xv), acc0);
        if (row0 + 1 < M) acc1 = fmaf(xs, vq8_bf16_dot16(rw1 + idx * 4, xv), acc1);
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, m);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, m);
    }
    if (lane == 0) {
        if constexpr (std::is_same<OutT, half>::value) {
            out[row0] = __float2half(acc0);
            if (row0 + 1 < M) out[row0 + 1] = __float2half(acc1);
        } else {
            out[row0] = acc0;
            if (row0 + 1 < M) out[row0 + 1] = acc1;
        }
    }
}

template <typename OutT, int MAXB = 16>
__global__ void __launch_bounds__(256) bf16_i8_batch_kernel(
    int B, int M, int K, const uint2* __restrict__ w_bf16,
    const int4* __restrict__ x4_all, const float* __restrict__ xsc_all, OutT* __restrict__ out_all) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    int n_u32 = K >> 4, n_blks = K >> 8;
    const uint2* rw = w_bf16 + (size_t)row * (K >> 2);
    for (int b0 = 0; b0 < B; b0 += MAXB) {
        int cnt = min(MAXB, B - b0);
        float acc[MAXB];
        for (int j = 0; j < MAXB; ++j) acc[j] = 0.0f;
        for (int idx = lane; idx < n_u32; idx += 32) {
            for (int j = 0; j < cnt; ++j) {
                int bi = b0 + j;
                int4 xv = __ldg(x4_all + (size_t)bi * n_u32 + idx);
                float xs = __ldg(xsc_all + (size_t)bi * n_blks + (idx >> 4));
                acc[j] = fmaf(xs, vq8_bf16_dot16(rw + idx * 4, xv), acc[j]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            float a = acc[j];
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) {
                if constexpr (std::is_same<OutT, half>::value) out_all[(size_t)(b0 + j) * M + row] = __float2half(a);
                else out_all[(size_t)(b0 + j) * M + row] = a;
            }
        }
    }
}
