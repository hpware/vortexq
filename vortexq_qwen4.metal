#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int Q4_H = 2048;
constant int Q4_HC = 4;
constant int Q4_HCH = 8192;
constant int Q4_HC_LR = 256;
constant int Q4_LA_QKV = 8192;
constant int Q4_LA_V = 4096;
constant int Q4_LA_VH = 32;
constant int Q4_SA_NH = 16;
constant int Q4_SA_NKV = 2;
constant int Q4_SA_ROPE_D = 64;
constant int Q4_TOPK = 8;
constant int Q4_MOE_I = 512;
// Max tokens per batched prefill launch (keeps per-thread accumulators in regs)
#define Q4_PF_MAX_B 32
#define Q4_FLASH_SPLITS 8
#define Q4_ARGMAX_TGS 64

// Specialization constant for uint8 block16 MoE scales (TYPE_U8_BIT = 64)
constant bool U8S [[function_constant(0)]];

// ============================================================================
// Pure-register H8 symmetry sign-flip masks for VQ15 in native FP16 (half4)
// Flipping any FP16 lane's sign is a single XOR with 0x8000!
//
// Precomputed 16-entry LUT (sym = 3 pattern bits | 1 sign bit) -> 8 lane masks,
// so the old 8x popcount() chain (16 ALU ops per lookup) is 2 constant loads.
//   mask[j] = (neg ^ parity(row & j)) << 15,  row = sym & 7, neg = sym >> 3
// ============================================================================
constant ushort4 kH8MaskLo[16] = {
    ushort4(0x0000u, 0x0000u, 0x0000u, 0x0000u),
    ushort4(0x0000u, 0x8000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x8000u, 0x8000u),
    ushort4(0x0000u, 0x8000u, 0x8000u, 0x0000u),
    ushort4(0x0000u, 0x0000u, 0x0000u, 0x0000u),
    ushort4(0x0000u, 0x8000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x8000u, 0x8000u),
    ushort4(0x0000u, 0x8000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x8000u, 0x8000u),
    ushort4(0x8000u, 0x0000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x0000u, 0x0000u),
    ushort4(0x8000u, 0x0000u, 0x0000u, 0x8000u),
    ushort4(0x8000u, 0x8000u, 0x8000u, 0x8000u),
    ushort4(0x8000u, 0x0000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x0000u, 0x0000u),
    ushort4(0x8000u, 0x0000u, 0x0000u, 0x8000u)
};

constant ushort4 kH8MaskHi[16] = {
    ushort4(0x0000u, 0x0000u, 0x0000u, 0x0000u),
    ushort4(0x0000u, 0x8000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x8000u, 0x8000u),
    ushort4(0x0000u, 0x8000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x8000u, 0x8000u),
    ushort4(0x8000u, 0x0000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x0000u, 0x0000u),
    ushort4(0x8000u, 0x0000u, 0x0000u, 0x8000u),
    ushort4(0x8000u, 0x8000u, 0x8000u, 0x8000u),
    ushort4(0x8000u, 0x0000u, 0x8000u, 0x0000u),
    ushort4(0x8000u, 0x8000u, 0x0000u, 0x0000u),
    ushort4(0x8000u, 0x0000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x0000u, 0x0000u),
    ushort4(0x0000u, 0x8000u, 0x0000u, 0x8000u),
    ushort4(0x0000u, 0x0000u, 0x8000u, 0x8000u),
    ushort4(0x0000u, 0x8000u, 0x8000u, 0x0000u)
};

inline void h8_sign_masks_f16(uint sym, thread ushort4& ml, thread ushort4& mh) {
    uint s = sym & 15u;
    ml = kH8MaskLo[s];
    mh = kH8MaskHi[s];
}

inline half4 flip_h4(half4 c, ushort4 mask) {
    return as_type<half4>(as_type<ushort4>(c) ^ mask);
}

inline float h4_sum(half4 v) {
    return float(v.x) + float(v.y) + float(v.z) + float(v.w);
}

// 256-point Walsh-Hadamard Transform across 32 threads (8 floats/thread)
inline void fwht256_8(thread float v[8], uint lane) {
    float a, b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
    a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;

    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
    a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;

    a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
    a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
    a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
    a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

    for (uint s = 1; s < 32; s <<= 1) {
        bool hi = (lane & s) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p = simd_shuffle_xor(v[i], s);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;  // 1 / sqrt(256)
}

inline void store_block_h4(thread float v[8], uint lane, device half4* out_h4, uint blk) {
    out_h4[blk * 64 + lane * 2 + 0] = half4(half(v[0]), half(v[1]), half(v[2]), half(v[3]));
    out_h4[blk * 64 + lane * 2 + 1] = half4(half(v[4]), half(v[5]), half(v[6]), half(v[7]));
}

// ============================================================================
// Embedding & Vision Injection
// ============================================================================
kernel void embed_vq2_hc4_kernel(
    device const int* d_token_id [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const uchar* idx [[buffer(2)]],
    device const half2* cb4_h2 [[buffer(3)]],
    device const float* signs [[buffer(4)]],
    device half* out_hc [[buffer(5)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int tid = *d_token_id;
    uint g = blk * 2 + (lane >> 4);
    float sc = float(scales[uint(tid) * (Q4_H / 128) + g]);
    uint i0 = idx[uint(tid) * (Q4_H / 4) + blk * 64 + lane * 2 + 0];
    uint i1 = idx[uint(tid) * (Q4_H / 4) + blk * 64 + lane * 2 + 1];
    half2 a0 = cb4_h2[i0 * 2 + 0], a1 = cb4_h2[i0 * 2 + 1];
    half2 b0 = cb4_h2[i1 * 2 + 0], b1 = cb4_h2[i1 * 2 + 1];
    float v[8] = {
        float(a0.x) * sc, float(a0.y) * sc, float(a1.x) * sc, float(a1.y) * sc,
        float(b0.x) * sc, float(b0.y) * sc, float(b1.x) * sc, float(b1.y) * sc
    };
    fwht256_8(v, lane);
    uint base = blk * 256 + lane * 8;
    for (int j = 0; j < 8; ++j) {
        half val = half(v[j] * signs[lane * 8 + j]);
        out_hc[0 * Q4_H + base + j] = val;
        out_hc[1 * Q4_H + base + j] = val;
        out_hc[2 * Q4_H + base + j] = val;
        out_hc[3 * Q4_H + base + j] = val;
    }
}

kernel void vision_embed_hc4_kernel(
    device const half* vis_emb [[buffer(0)]],
    device half* out_hc [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    half v = vis_emb[i];
    out_hc[0 * Q4_H + i] = v;
    out_hc[1 * Q4_H + i] = v;
    out_hc[2 * Q4_H + i] = v;
    out_hc[3 * Q4_H + i] = v;
}

// ============================================================================
// Qwen4 RMSNorm ((1 + w)), RHT-256, and HyperConnections
// ============================================================================
struct NormParams { int D; float eps; };

kernel void qwen4_group_rmsnorm_kernel(
    device const half* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    if (p.D == Q4_H) {
        // Fast path: D=2048 -> 2 half4 per thread, single-pass register-cached!
        device const half4* xg4 = (device const half4*)(x + g * Q4_H);
        device const float4* wg4 = (device const float4*)(w + g * Q4_H);
        device half4* yg4 = (device half4*)(out + g * Q4_H);
        float4 v0 = float4(xg4[tid]);
        float4 v1 = float4(xg4[tid + 256u]);
        float ss = dot(v0, v0) + dot(v1, v1);
        ss = simd_sum(ss);
        if (lane == 0u) red[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f / float(Q4_H)) + p.eps);
        yg4[tid]        = half4(v0 * inv * (float4(1.0f) + wg4[tid]));
        yg4[tid + 256u] = half4(v1 * inv * (float4(1.0f) + wg4[tid + 256u]));
        return;
    }
    device const half* xg = x + g * p.D;
    device const float* wg = w + g * p.D;
    device half* yg = out + g * p.D;
    float ss = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) {
        float v = float(xg[i]); ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D) + p.eps);
    for (int i = int(tid); i < p.D; i += 256) {
        yg[i] = half(float(xg[i]) * inv * (1.0f + wg[i]));
    }
}

kernel void qwen4_head_rmsnorm_kernel(
    device half* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    constant NormParams& p [[buffer(2)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device half* xh = x + h * p.D;
    float v = float(xh[tid]);
    float ss = simd_sum(v * v);
    if (lane == 0) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D) + p.eps);
    xh[tid] = half(v * inv * (1.0f + w[tid]));
}

kernel void rht256_h4_kernel(
    device const half* x [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device half4* out_h4 [[buffer(2)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    device const half4* x4 = (device const half4*)(x + blk * 256u + lane * 8u);
    device const float4* s4 = (device const float4*)(signs + lane * 8u);
    float4 a = float4(x4[0]) * s4[0];
    float4 b = float4(x4[1]) * s4[1];
    float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4, blk);
}

kernel void hc_silu_div4_rht256_h4_kernel(
    device const half* in_down [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device half4* out_h4 [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]]) {
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = float(in_down[lane * 8 + j]) * 0.25f;
        float s = x / (1.0f + exp(-x));
        v[j] = s * signs[lane * 8 + j];
    }
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4, 0);
}

kernel void hc_mix_kernel(
    device const half* hn [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device half* out_x [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        float u = float(up[s * Q4_H + i]);
        float g = 1.0f / (1.0f + exp(-u));
        acc = fma(g, float(hn[s * Q4_H + i]), acc);
    }
    out_x[i] = half(acc * 0.25f);
}

kernel void hc_inject_weights_kernel(
    device const half* hn [[buffer(0)]],
    device const half* inj_w [[buffer(1)]],
    device float* out_inj [[buffer(2)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const half4* hn4 = (device const half4*)hn;
    device const half4* wr4 = (device const half4*)(inj_w + s * Q4_HCH);
    float acc = 0.0f;
    for (int i = int(tid); i < Q4_HCH / 4; i += 256) {
        acc += dot(float4(hn4[i]), float4(wr4[i]));
    }
    acc = simd_sum(acc);
    if (lane == 0) red[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * 0.25f;
        out_inj[s] = 2.0f / (1.0f + exp(-sum));
    }
}

kernel void hc_inject_add_kernel(
    device half* hc [[buffer(0)]],
    device const half* y [[buffer(1)]],
    device const float* inj [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    float yv = float(y[i]);
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = half(fma(yv, inj[s], float(hc[s * Q4_H + i])));
    }
}

// ============================================================================
// Layer 1 PLE Kernels
// ============================================================================
kernel void ple_gate_kernel(
    device const half* kn [[buffer(0)]],
    device const half* qn [[buffer(1)]],
    device const half* val [[buffer(2)]],
    device half* out_gv [[buffer(3)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const half* ks = kn + s * Q4_H;
    device const half* qs = qn + s * Q4_H;
    device half* dst = out_gv + s * Q4_H;
    float dot = 0.0f;
    for (int i = int(tid); i < Q4_H; i += 256) dot += float(ks[i]) * float(qs[i]);
    dot = simd_sum(dot);
    if (lane == 0) red[warp] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * 0.0220970869f; // 1/sqrt(2048)
    float sg = sqrt(max(abs(g), 1e-6f)) * ((g >= 0.0f) ? 1.0f : -1.0f);
    float gate = 1.0f / (1.0f + exp(-sg));
    for (int i = int(tid); i < Q4_H; i += 256) dst[i] = half(gate * float(val[i]));
}

kernel void ple_dilated_conv_add_kernel(
    device half* hc [[buffer(0)]],
    device const half* gv [[buffer(1)]],
    device const half* gvn [[buffer(2)]],
    device const float* conv_w [[buffer(3)]],
    device float* conv_st [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= uint(Q4_HCH)) return;
    float s0 = conv_st[0 * Q4_HCH + c];
    float s3 = conv_st[3 * Q4_HCH + c];
    float s6 = conv_st[6 * Q4_HCH + c];
    float x = float(gvn[c]);
    device const float* w = conv_w + c * 4;
    float y = s0 * w[0] + s3 * w[1] + s6 * w[2] + x * w[3];
    float cy = y / (1.0f + exp(-y));
    for (int t = 0; t < 8; ++t) conv_st[t * Q4_HCH + c] = conv_st[(t + 1) * Q4_HCH + c];
    conv_st[8 * Q4_HCH + c] = x;
    hc[c] = half(float(hc[c]) + float(gv[c]) + cy);
}

// ============================================================================
// Core GEMV Kernels: FP16, VQ4 (half & float), MoE VQ15 & VQ2
// ============================================================================
struct GemvParams { int M; int K; float cb_scale; int per_slot_x; };

kernel void fp16_gemv_kernel(
    device const half* W [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row = int(gid) * 8 + int(warp);
    if (row >= p.M) return;
    int k4 = p.K >> 2;
    device const half4* wr4 = ((device const half4*)W) + ulong(row) * ulong(k4);
    device const half4* x4 = (device const half4*)x;
    float acc = 0.0f;
    for (int i = int(lane); i < k4; i += 32) {
        acc += dot(float4(wr4[i]), float4(x4[i]));
    }
    acc = simd_sum(acc);
    if (lane == 0u) out[row] = acc;
}

kernel void vq4_h4_gemv_h_kernel(
    device const half* s0_all [[buffer(0)]],
    device const half* s1_all [[buffer(1)]],
    device const uint* i0_u32 [[buffer(2)]],
    device const uint* i1_u32 [[buffer(3)]],
    constant half4* cb4_h4 [[buffer(4)]],
    device const half4* x_h4 [[buffer(5)]],
    device half* out [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    if (n_u32 == 16) {
        // K=256 (hc.up): 16 lanes per half-warp, 2 rows per half-warp = 4 rows/simdgroup, 32 rows/TG!
        int row0 = ((int(gid) * 8 + int(warp)) * 2 + int(lane >> 4)) * 2;
        if (row0 >= p.M) return;
        int idx = int(lane & 15u);
        int g = idx >> 3;
        half4 x0 = x_h4[idx * 4 + 0], x1 = x_h4[idx * 4 + 1];
        half4 x2 = x_h4[idx * 4 + 2], x3 = x_h4[idx * 4 + 3];
        device const half* rs0 = s0_all + ulong(row0) * ulong(n_groups);
        device const half* rs1 = s1_all + ulong(row0) * ulong(n_groups);
        device const uint* ri0 = i0_u32 + ulong(row0) * 16ul;
        device const uint* ri1 = i1_u32 + ulong(row0) * 16ul;

        uint q0a = ri0[idx], q1a = ri1[idx];
        half4 d0a = fma(cb4_h4[q0a & 255u], x0, fma(cb4_h4[(q0a >> 8) & 255u], x1,
                    fma(cb4_h4[(q0a >> 16) & 255u], x2, cb4_h4[q0a >> 24] * x3)));
        half4 d1a = fma(cb4_h4[q1a & 255u], x0, fma(cb4_h4[(q1a >> 8) & 255u], x1,
                    fma(cb4_h4[(q1a >> 16) & 255u], x2, cb4_h4[q1a >> 24] * x3)));
        float acc0 = fma(float(rs0[g]), h4_sum(d0a), float(rs1[g]) * h4_sum(d1a));
        acc0 += simd_shuffle_xor(acc0, 8);
        acc0 += simd_shuffle_xor(acc0, 4);
        acc0 += simd_shuffle_xor(acc0, 2);
        acc0 += simd_shuffle_xor(acc0, 1);
        if (idx == 0) out[row0] = half(acc0);

        if (row0 + 1 < p.M) {
            uint q0b = ri0[16 + idx], q1b = ri1[16 + idx];
            half4 d0b = fma(cb4_h4[q0b & 255u], x0, fma(cb4_h4[(q0b >> 8) & 255u], x1,
                        fma(cb4_h4[(q0b >> 16) & 255u], x2, cb4_h4[q0b >> 24] * x3)));
            half4 d1b = fma(cb4_h4[q1b & 255u], x0, fma(cb4_h4[(q1b >> 8) & 255u], x1,
                        fma(cb4_h4[(q1b >> 16) & 255u], x2, cb4_h4[q1b >> 24] * x3)));
            float acc1 = fma(float(rs0[n_groups + g]), h4_sum(d0b), float(rs1[n_groups + g]) * h4_sum(d1b));
            acc1 += simd_shuffle_xor(acc1, 8);
            acc1 += simd_shuffle_xor(acc1, 4);
            acc1 += simd_shuffle_xor(acc1, 2);
            acc1 += simd_shuffle_xor(acc1, 1);
            if (idx == 0) out[row0 + 1] = half(acc1);
        }
        return;
    }

    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.M <= 512) {
        // 1 row per simdgroup -> 2x more TGs across M4 Pro's 16 GPU cores (hc.down, moe_sh_g/u, sa_wk/wv)!
        int row = int(gid) * 8 + int(warp);
        if (row >= p.M) return;
        device const half* rs0 = s0_all + ulong(row) * ulong(n_groups);
        device const half* rs1 = s1_all + ulong(row) * ulong(n_groups);
        device const uint* ri0 = i0_u32 + ulong(row) * ulong(n_u32);
        device const uint* ri1 = i1_u32 + ulong(row) * ulong(n_u32);
        float acc = 0.0f;
        for (int idx = int(lane); idx < n_u32; idx += 32) {
            half4 x0 = x_h4[idx * 4 + 0], x1 = x_h4[idx * 4 + 1];
            half4 x2 = x_h4[idx * 4 + 2], x3 = x_h4[idx * 4 + 3];
            int g = idx >> 3;
            uint q0 = ri0[idx], q1 = ri1[idx];
            half4 d0 = fma(sm_cb[q0 & 255u], x0, fma(sm_cb[(q0 >> 8) & 255u], x1,
                       fma(sm_cb[(q0 >> 16) & 255u], x2, sm_cb[q0 >> 24] * x3)));
            half4 d1 = fma(sm_cb[q1 & 255u], x0, fma(sm_cb[(q1 >> 8) & 255u], x1,
                       fma(sm_cb[(q1 >> 16) & 255u], x2, sm_cb[q1 >> 24] * x3)));
            acc = fma(float(rs0[g]), h4_sum(d0), fma(float(rs1[g]), h4_sum(d1), acc));
        }
        acc = simd_sum(acc);
        if (lane == 0u) out[row] = half(acc);
        return;
    }

    if (p.M >= 2048) {
        // Large M (la_qkv, la_z, la_out, sa_wq, sa_wo): 4 rows/simdgroup, 32 rows/TG -> 2x fewer sm_cb loads & 2x x4 reuse!
        int row0 = (int(gid) * 8 + int(warp)) * 4;
        if (row0 >= p.M) return;
        device const half* rs0 = s0_all + ulong(row0) * ulong(n_groups);
        device const half* rs1 = s1_all + ulong(row0) * ulong(n_groups);
        device const uint* ri0 = i0_u32 + ulong(row0) * ulong(n_u32);
        device const uint* ri1 = i1_u32 + ulong(row0) * ulong(n_u32);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int idx = int(lane); idx < n_u32; idx += 32) {
            half4 x0 = x_h4[idx * 4 + 0], x1 = x_h4[idx * 4 + 1];
            half4 x2 = x_h4[idx * 4 + 2], x3 = x_h4[idx * 4 + 3];
            int g = idx >> 3;

            uint q0a = ri0[idx], q1a = ri1[idx];
            half4 d0a = fma(sm_cb[q0a & 255u], x0, fma(sm_cb[(q0a >> 8) & 255u], x1,
                        fma(sm_cb[(q0a >> 16) & 255u], x2, sm_cb[q0a >> 24] * x3)));
            half4 d1a = fma(sm_cb[q1a & 255u], x0, fma(sm_cb[(q1a >> 8) & 255u], x1,
                        fma(sm_cb[(q1a >> 16) & 255u], x2, sm_cb[q1a >> 24] * x3)));
            acc0 = fma(float(rs0[g]), h4_sum(d0a), fma(float(rs1[g]), h4_sum(d1a), acc0));

            uint q0b = ri0[n_u32 + idx], q1b = ri1[n_u32 + idx];
            half4 d0b = fma(sm_cb[q0b & 255u], x0, fma(sm_cb[(q0b >> 8) & 255u], x1,
                        fma(sm_cb[(q0b >> 16) & 255u], x2, sm_cb[q0b >> 24] * x3)));
            half4 d1b = fma(sm_cb[q1b & 255u], x0, fma(sm_cb[(q1b >> 8) & 255u], x1,
                        fma(sm_cb[(q1b >> 16) & 255u], x2, sm_cb[q1b >> 24] * x3)));
            acc1 = fma(float(rs0[n_groups + g]), h4_sum(d0b), fma(float(rs1[n_groups + g]), h4_sum(d1b), acc1));

            uint q0c = ri0[2 * n_u32 + idx], q1c = ri1[2 * n_u32 + idx];
            half4 d0c = fma(sm_cb[q0c & 255u], x0, fma(sm_cb[(q0c >> 8) & 255u], x1,
                        fma(sm_cb[(q0c >> 16) & 255u], x2, sm_cb[q0c >> 24] * x3)));
            half4 d1c = fma(sm_cb[q1c & 255u], x0, fma(sm_cb[(q1c >> 8) & 255u], x1,
                        fma(sm_cb[(q1c >> 16) & 255u], x2, sm_cb[q1c >> 24] * x3)));
            acc2 = fma(float(rs0[2 * n_groups + g]), h4_sum(d0c), fma(float(rs1[2 * n_groups + g]), h4_sum(d1c), acc2));

            uint q0d = ri0[3 * n_u32 + idx], q1d = ri1[3 * n_u32 + idx];
            half4 d0d = fma(sm_cb[q0d & 255u], x0, fma(sm_cb[(q0d >> 8) & 255u], x1,
                        fma(sm_cb[(q0d >> 16) & 255u], x2, sm_cb[q0d >> 24] * x3)));
            half4 d1d = fma(sm_cb[q1d & 255u], x0, fma(sm_cb[(q1d >> 8) & 255u], x1,
                        fma(sm_cb[(q1d >> 16) & 255u], x2, sm_cb[q1d >> 24] * x3)));
            acc3 = fma(float(rs0[3 * n_groups + g]), h4_sum(d0d), fma(float(rs1[3 * n_groups + g]), h4_sum(d1d), acc3));
        }
        acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
        if (lane == 0u) {
            out[row0] = half(acc0);
            if (row0 + 1 < p.M) out[row0 + 1] = half(acc1);
            if (row0 + 2 < p.M) out[row0 + 2] = half(acc2);
            if (row0 + 3 < p.M) out[row0 + 3] = half(acc3);
        }
        return;
    }

    int row0 = (int(gid) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;
    device const half* rs0 = s0_all + ulong(row0) * ulong(n_groups);
    device const half* rs1 = s1_all + ulong(row0) * ulong(n_groups);
    device const uint* ri0 = i0_u32 + ulong(row0) * ulong(n_u32);
    device const uint* ri1 = i1_u32 + ulong(row0) * ulong(n_u32);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 x0 = x_h4[idx * 4 + 0], x1 = x_h4[idx * 4 + 1];
        half4 x2 = x_h4[idx * 4 + 2], x3 = x_h4[idx * 4 + 3];
        int g = idx >> 3;

        uint q0a = ri0[idx], q1a = ri1[idx];
        half4 d0a = fma(sm_cb[q0a & 255u], x0, fma(sm_cb[(q0a >> 8) & 255u], x1,
                    fma(sm_cb[(q0a >> 16) & 255u], x2, sm_cb[q0a >> 24] * x3)));
        half4 d1a = fma(sm_cb[q1a & 255u], x0, fma(sm_cb[(q1a >> 8) & 255u], x1,
                    fma(sm_cb[(q1a >> 16) & 255u], x2, sm_cb[q1a >> 24] * x3)));
        acc0 = fma(float(rs0[g]), h4_sum(d0a), fma(float(rs1[g]), h4_sum(d1a), acc0));

        if (row0 + 1 < p.M) {
            uint q0b = ri0[n_u32 + idx], q1b = ri1[n_u32 + idx];
            half4 d0b = fma(sm_cb[q0b & 255u], x0, fma(sm_cb[(q0b >> 8) & 255u], x1,
                        fma(sm_cb[(q0b >> 16) & 255u], x2, sm_cb[q0b >> 24] * x3)));
            half4 d1b = fma(sm_cb[q1b & 255u], x0, fma(sm_cb[(q1b >> 8) & 255u], x1,
                        fma(sm_cb[(q1b >> 16) & 255u], x2, sm_cb[q1b >> 24] * x3)));
            acc1 = fma(float(rs0[n_groups + g]), h4_sum(d0b), fma(float(rs1[n_groups + g]), h4_sum(d1b), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[row0] = half(acc0);
        if (row0 + 1 < p.M) out[row0 + 1] = half(acc1);
    }
}

kernel void vq4_h4_gemv_f_kernel(
    device const half* s0_all [[buffer(0)]],
    device const half* s1_all [[buffer(1)]],
    device const uint* i0_u32 [[buffer(2)]],
    device const uint* i1_u32 [[buffer(3)]],
    device const half4* cb4_h4 [[buffer(4)]],
    device const half4* x_h4 [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 rows/simdgroup, 32 rows/TG -> halves sm_cb loads & doubles x4 reuse on 248K LM head!
    int row0 = (int(gid) * 8 + int(warp)) * 4;
    if (row0 >= p.M) return;
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    device const half* rs0 = s0_all + ulong(row0) * ulong(n_groups);
    device const half* rs1 = s1_all + ulong(row0) * ulong(n_groups);
    device const uint* ri0 = i0_u32 + ulong(row0) * ulong(n_u32);
    device const uint* ri1 = i1_u32 + ulong(row0) * ulong(n_u32);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 x0 = x_h4[idx * 4 + 0], x1 = x_h4[idx * 4 + 1];
        half4 x2 = x_h4[idx * 4 + 2], x3 = x_h4[idx * 4 + 3];
        int g = idx >> 3;

        uint q0a = ri0[idx], q1a = ri1[idx];
        half4 d0a = fma(sm_cb[q0a & 255u], x0, fma(sm_cb[(q0a >> 8) & 255u], x1,
                    fma(sm_cb[(q0a >> 16) & 255u], x2, sm_cb[q0a >> 24] * x3)));
        half4 d1a = fma(sm_cb[q1a & 255u], x0, fma(sm_cb[(q1a >> 8) & 255u], x1,
                    fma(sm_cb[(q1a >> 16) & 255u], x2, sm_cb[q1a >> 24] * x3)));
        acc0 = fma(float(rs0[g]), h4_sum(d0a), fma(float(rs1[g]), h4_sum(d1a), acc0));

        if (row0 + 1 < p.M) {
            uint q0b = ri0[n_u32 + idx], q1b = ri1[n_u32 + idx];
            half4 d0b = fma(sm_cb[q0b & 255u], x0, fma(sm_cb[(q0b >> 8) & 255u], x1,
                        fma(sm_cb[(q0b >> 16) & 255u], x2, sm_cb[q0b >> 24] * x3)));
            half4 d1b = fma(sm_cb[q1b & 255u], x0, fma(sm_cb[(q1b >> 8) & 255u], x1,
                        fma(sm_cb[(q1b >> 16) & 255u], x2, sm_cb[q1b >> 24] * x3)));
            acc1 = fma(float(rs0[n_groups + g]), h4_sum(d0b), fma(float(rs1[n_groups + g]), h4_sum(d1b), acc1));
        }
        if (row0 + 2 < p.M) {
            uint q0c = ri0[2 * n_u32 + idx], q1c = ri1[2 * n_u32 + idx];
            half4 d0c = fma(sm_cb[q0c & 255u], x0, fma(sm_cb[(q0c >> 8) & 255u], x1,
                        fma(sm_cb[(q0c >> 16) & 255u], x2, sm_cb[q0c >> 24] * x3)));
            half4 d1c = fma(sm_cb[q1c & 255u], x0, fma(sm_cb[(q1c >> 8) & 255u], x1,
                        fma(sm_cb[(q1c >> 16) & 255u], x2, sm_cb[q1c >> 24] * x3)));
            acc2 = fma(float(rs0[2 * n_groups + g]), h4_sum(d0c), fma(float(rs1[2 * n_groups + g]), h4_sum(d1c), acc2));
        }
        if (row0 + 3 < p.M) {
            uint q0d = ri0[3 * n_u32 + idx], q1d = ri1[3 * n_u32 + idx];
            half4 d0d = fma(sm_cb[q0d & 255u], x0, fma(sm_cb[(q0d >> 8) & 255u], x1,
                        fma(sm_cb[(q0d >> 16) & 255u], x2, sm_cb[q0d >> 24] * x3)));
            half4 d1d = fma(sm_cb[q1d & 255u], x0, fma(sm_cb[(q1d >> 8) & 255u], x1,
                        fma(sm_cb[(q1d >> 16) & 255u], x2, sm_cb[q1d >> 24] * x3)));
            acc3 = fma(float(rs0[3 * n_groups + g]), h4_sum(d0d), fma(float(rs1[3 * n_groups + g]), h4_sum(d1d), acc3));
        }
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        out[row0] = acc0;
        if (row0 + 1 < p.M) out[row0 + 1] = acc1;
        if (row0 + 2 < p.M) out[row0 + 2] = acc2;
        if (row0 + 3 < p.M) out[row0 + 3] = acc3;
    }
}

// Simdgroup-Matrix (Apple GPU Matrix Unit) Batched VQ4 GEMM for prefill (B <= 32, K multiple of 32)!
// 4 simdgroups (128 threads) = 32 rows/TG, K_STEP=32, shares X tile across all 32 rows, ~4.5 KB TG mem!
// grid=((M+31)/32), block=128
kernel void vq4_half4_sgm_batch_kernel(
    device const half* s0_all [[buffer(0)]],
    device const half* s1_all [[buffer(1)]],
    device const uint* i0_u32 [[buffer(2)]],
    device const uint* i1_u32 [[buffer(3)]],
    device const half4* cb4_h4 [[buffer(4)]],
    device const half4* x_h4_all [[buffer(5)]],
    device half* out_all [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    constant int& B [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    sm_cb[tid + 128u] = cb4_h4[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row_base = int(gid) * 32 + int(warp) * 8;
    int b_n = min(B, Q4_PF_MAX_B);
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    ulong k4 = ulong(p.K >> 2);

    // X tile: [Q4_PF_MAX_B][32] halfs; W tile per simdgroup: [8][32] halfs
    threadgroup half sm_X[Q4_PF_MAX_B * 32];
    threadgroup half sm_W[4][8 * 32];
    threadgroup float sm_C[4][64];

    constexpr int N_BT = (Q4_PF_MAX_B + 7) / 8;
    simdgroup_float8x8 acc[N_BT];
    #pragma unroll
    for (int bt = 0; bt < N_BT; ++bt) acc[bt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = lane >> 2;          // 0..7 row within simdgroup
    uint c = lane & 3u;          // 0..3 half4 within 16-col uint
    int g_row = min(row_base + int(r), p.M - 1);
    device const half* rs0 = s0_all + ulong(g_row) * ulong(n_groups);
    device const half* rs1 = s1_all + ulong(g_row) * ulong(n_groups);
    device const uint* ri0 = i0_u32 + ulong(g_row) * ulong(n_u32);
    device const uint* ri1 = i1_u32 + ulong(g_row) * ulong(n_u32);

    threadgroup half4* sm_X4 = (threadgroup half4*)sm_X;
    threadgroup half4* sm_W4 = (threadgroup half4*)sm_W[warp];

    for (int k16 = 0; k16 < n_u32; k16 += 2) {
        // 1. All 128 threads cooperatively load sm_X[0..Q4_PF_MAX_B-1][0..31] (Q4_PF_MAX_B * 8 half4s)
        for (uint idx = tid; idx < uint(Q4_PF_MAX_B * 8); idx += 128u) {
            uint b = idx >> 3;
            uint k4_off = idx & 7u;
            sm_X4[idx] = (int(b) < b_n) ? x_h4_all[ulong(b) * k4 + ulong(k16 * 4) + k4_off] : half4(0.0h);
        }

        // 2. Each simdgroup dequantizes its 8x32 weight tile into sm_W[warp]
        int g0 = k16 >> 3;
        half hs0_a = rs0[g0], hs1_a = rs1[g0];
        uint q0_a = ri0[k16], q1_a = ri1[k16];
        uint q0_b = ri0[k16 + 1], q1_b = ri1[k16 + 1];
        uint sh = c * 8u;
        sm_W4[r * 8u + c]      = fma(sm_cb[(q0_a >> sh) & 255u], hs0_a, sm_cb[(q1_a >> sh) & 255u] * hs1_a);
        sm_W4[r * 8u + 4u + c] = fma(sm_cb[(q0_b >> sh) & 255u], hs0_a, sm_cb[(q1_b >> sh) & 255u] * hs1_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware 8x8 matrix multiply-accumulate across all 4 K-slices of 8!
        if (row_base < p.M) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_half8x8 matA;
                simdgroup_load(matA, sm_W[warp] + ks, 32, ulong2(0, 0), false);
                #pragma unroll
                for (int bt = 0; bt < N_BT; ++bt) {
                    if (bt * 8 < b_n) {
                        simdgroup_half8x8 matB;
                        simdgroup_load(matB, sm_X + (bt * 8) * 32 + ks, 32, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc[bt], matA, matB, acc[bt]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base >= p.M) return;
    #pragma unroll
    for (int bt = 0; bt < N_BT; ++bt) {
        int b0 = bt * 8;
        if (b0 < b_n) {
            simdgroup_store(acc[bt], sm_C[warp], 8, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // 32 lanes copy 64 floats ([8 tokens][8 rows]) coalesced to out_all
            #pragma unroll
            for (uint t = 0; t < 2; ++t) {
                uint idx = lane + t * 32u;
                int jb = int(idx >> 3);
                int jr = int(idx & 7u);
                if (b0 + jb < b_n && row_base + jr < p.M) {
                    out_all[ulong(b0 + jb) * ulong(p.M) + ulong(row_base + jr)] = half(sm_C[warp][idx]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Batched VQ4 GEMV for prefill: one weight read serves B (<= Q4_PF_MAX_B) tokens.
// Pre-scales w = s0*c0 + s1*c1 ONCE before the token loop -> 2x fewer inner-loop FMAs & half the regs!
// For K==256 (n_u32==16, e.g. hc.up), splits each simdgroup into two 16-lane halves (100% lane util!).
kernel void vq4_half4_batch_kernel(
    device const half* s0_all [[buffer(0)]],
    device const half* s1_all [[buffer(1)]],
    device const uint* i0_u32 [[buffer(2)]],
    device const uint* i1_u32 [[buffer(3)]],
    constant half4* cb4_h4 [[buffer(4)]],
    device const half4* x_h4_all [[buffer(5)]],
    device half* out_all [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    constant int& B [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int b_n = min(B, Q4_PF_MAX_B);
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    ulong k4 = ulong(p.K >> 2);

    if (n_u32 == 16) {
        // 16 lanes per row -> 2 rows per simdgroup, 16 rows per TG (grid = (M+15)/16)
        int row = (int(gid) * 8 + int(warp)) * 2 + int(lane >> 4);
        if (row >= p.M) return;
        int idx = int(lane & 15u);
        int g = idx >> 3;
        half hs0 = s0_all[ulong(row) * ulong(n_groups) + uint(g)];
        half hs1 = s1_all[ulong(row) * ulong(n_groups) + uint(g)];
        uint q0 = i0_u32[ulong(row) * 16ul + uint(idx)];
        uint q1 = i1_u32[ulong(row) * 16ul + uint(idx)];
        half4 w0 = fma(cb4_h4[q0 & 255u],         hs0, cb4_h4[q1 & 255u]         * hs1);
        half4 w1 = fma(cb4_h4[(q0 >> 8) & 255u],  hs0, cb4_h4[(q1 >> 8) & 255u]  * hs1);
        half4 w2 = fma(cb4_h4[(q0 >> 16) & 255u], hs0, cb4_h4[(q1 >> 16) & 255u] * hs1);
        half4 w3 = fma(cb4_h4[q0 >> 24],          hs0, cb4_h4[q1 >> 24]          * hs1);
        #pragma unroll
        for (int j = 0; j < Q4_PF_MAX_B; ++j) {
            if (j < b_n) {
                device const half4* x4 = x_h4_all + ulong(j) * k4 + ulong(idx * 4);
                half4 d = fma(w0, x4[0], fma(w1, x4[1], fma(w2, x4[2], w3 * x4[3])));
                float a = h4_sum(d);
                a += simd_shuffle_xor(a, 8);
                a += simd_shuffle_xor(a, 4);
                a += simd_shuffle_xor(a, 2);
                a += simd_shuffle_xor(a, 1);
                if (idx == 0) out_all[ulong(j) * ulong(p.M) + ulong(row)] = half(a);
            }
        }
        return;
    }

    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = int(gid) * 8 + int(warp);
    if (row >= p.M) return;
    device const half* rs0 = s0_all + ulong(row) * ulong(n_groups);
    device const half* rs1 = s1_all + ulong(row) * ulong(n_groups);
    device const uint* ri0 = i0_u32 + ulong(row) * ulong(n_u32);
    device const uint* ri1 = i1_u32 + ulong(row) * ulong(n_u32);

    float acc[Q4_PF_MAX_B];
    #pragma unroll
    for (int j = 0; j < Q4_PF_MAX_B; ++j) acc[j] = 0.0f;

    if (b_n == Q4_PF_MAX_B) {
        for (int idx = int(lane); idx < n_u32; idx += 32) {
            int g = idx >> 3;
            uint q0 = ri0[idx], q1 = ri1[idx];
            half hs0 = rs0[g], hs1 = rs1[g];
            half4 w0 = fma(sm_cb[q0 & 255u],         hs0, sm_cb[q1 & 255u]         * hs1);
            half4 w1 = fma(sm_cb[(q0 >> 8) & 255u],  hs0, sm_cb[(q1 >> 8) & 255u]  * hs1);
            half4 w2 = fma(sm_cb[(q0 >> 16) & 255u], hs0, sm_cb[(q1 >> 16) & 255u] * hs1);
            half4 w3 = fma(sm_cb[q0 >> 24],          hs0, sm_cb[q1 >> 24]          * hs1);
            #pragma unroll
            for (int j = 0; j < Q4_PF_MAX_B; ++j) {
                device const half4* x4 = x_h4_all + ulong(j) * k4 + ulong(idx * 4);
                half4 d = fma(w0, x4[0], fma(w1, x4[1], fma(w2, x4[2], w3 * x4[3])));
                acc[j] += h4_sum(d);
            }
        }
        #pragma unroll
        for (int j = 0; j < Q4_PF_MAX_B; ++j) {
            float a = simd_sum(acc[j]);
            if (lane == 0) out_all[ulong(j) * ulong(p.M) + ulong(row)] = half(a);
        }
    } else {
        for (int idx = int(lane); idx < n_u32; idx += 32) {
            int g = idx >> 3;
            uint q0 = ri0[idx], q1 = ri1[idx];
            half hs0 = rs0[g], hs1 = rs1[g];
            half4 w0 = fma(sm_cb[q0 & 255u],         hs0, sm_cb[q1 & 255u]         * hs1);
            half4 w1 = fma(sm_cb[(q0 >> 8) & 255u],  hs0, sm_cb[(q1 >> 8) & 255u]  * hs1);
            half4 w2 = fma(sm_cb[(q0 >> 16) & 255u], hs0, sm_cb[(q1 >> 16) & 255u] * hs1);
            half4 w3 = fma(sm_cb[q0 >> 24],          hs0, sm_cb[q1 >> 24]          * hs1);
            #pragma unroll
            for (int j = 0; j < Q4_PF_MAX_B; ++j) {
                if (j < b_n) {
                    device const half4* x4 = x_h4_all + ulong(j) * k4 + ulong(idx * 4);
                    half4 d = fma(w0, x4[0], fma(w1, x4[1], fma(w2, x4[2], w3 * x4[3])));
                    acc[j] += h4_sum(d);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < Q4_PF_MAX_B; ++j) {
            if (j < b_n) {
                float a = simd_sum(acc[j]);
                if (lane == 0) out_all[ulong(j) * ulong(p.M) + ulong(row)] = half(a);
            }
        }
    }
}

// ============================================================================
// Gated DeltaNet (Linear Attention) Kernels
// ============================================================================
kernel void la_conv1d_silu_kernel(
    device const half* in_qkv [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device half* out_qkv [[buffer(3)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= uint(Q4_LA_QKV)) return;
    float s0 = conv_state[0 * Q4_LA_QKV + c];
    float s1 = conv_state[1 * Q4_LA_QKV + c];
    float s2 = conv_state[2 * Q4_LA_QKV + c];
    float x = float(in_qkv[c]);
    device const float* w = conv_w + c * 4;
    float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
    conv_state[0 * Q4_LA_QKV + c] = s1;
    conv_state[1 * Q4_LA_QKV + c] = s2;
    conv_state[2 * Q4_LA_QKV + c] = x;
    out_qkv[c] = half(y / (1.0f + exp(-y)));
}

kernel void gated_delta_rule_kernel(
    device const half* qkv [[buffer(0)]],
    device const half* z [[buffer(1)]],
    device const float* ab [[buffer(2)]],
    device const float* A_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device const float* norm_w [[buffer(5)]],
    device float* state [[buffer(6)]],
    device half* out [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint kh = vh >> 1;
    uint dv = tid & 127u;
    uint k_grp = tid >> 7;
    uint dk0 = k_grp * 32u;

    threadgroup float sq[128], sk[128], sv[128];
    threadgroup float red_q[4], red_k[4];
    threadgroup float tg_kv[4][128], tg_o[4][128];

    float qv = 0.0f, kv = 0.0f, vv = 0.0f;
    if (k_grp == 0u) {
        qv = float(qkv[kh * 128 + dv]);
        kv = float(qkv[2048 + kh * 128 + dv]);
        vv = float(qkv[4096 + vh * 128 + dv]);
        float q2 = simd_sum(qv * qv);
        float k2 = simd_sum(kv * kv);
        if (lane == 0u) { red_q[warp] = q2; red_k[warp] = k2; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_grp == 0u) {
        float q_inv = rsqrt(red_q[0] + red_q[1] + red_q[2] + red_q[3] + 1e-6f) * 0.0883883476f;
        float k_inv = rsqrt(red_k[0] + red_k[1] + red_k[2] + red_k[3] + 1e-6f);
        sq[dv] = qv * q_inv;
        sk[dv] = kv * k_inv;
        sv[dv] = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a_val = ab[vh];
    float b_val = ab[32 + vh];
    float beta = 1.0f / (1.0f + exp(-b_val));
    float ax = a_val + dt_bias[vh];
    float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
    float decay = exp(-exp(A_log[vh]) * sp);

    device float* S = state + ulong(vh) * 128ul * 128ul;
    float s_reg[32];
    float kv_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float s_val = S[(dk0 + uint(i)) * 128u + dv] * decay;
        s_reg[i] = s_val;
        kv_part = fma(s_val, sk[dk0 + uint(i)], kv_part);
    }
    tg_kv[k_grp][dv] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kv_mem = tg_kv[0][dv] + tg_kv[1][dv] + tg_kv[2][dv] + tg_kv[3][dv];
    float delta = (sv[dv] - kv_mem) * beta;

    float o_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float s_val = fma(sk[dk0 + uint(i)], delta, s_reg[i]);
        S[(dk0 + uint(i)) * 128u + dv] = s_val;
        o_part = fma(s_val, sq[dk0 + uint(i)], o_part);
    }
    tg_o[k_grp][dv] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float o_val = 0.0f;
    if (k_grp == 0u) {
        o_val = tg_o[0][dv] + tg_o[1][dv] + tg_o[2][dv] + tg_o[3][dv];
        float o2 = simd_sum(o_val * o_val);
        if (lane == 0u) red_q[warp] = o2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_grp == 0u) {
        float rms_inv = rsqrt((red_q[0] + red_q[1] + red_q[2] + red_q[3]) * 0.0078125f + eps);
        float zv = float(z[vh * 128 + dv]);
        float g = 1.0f / (1.0f + exp(-zv));
        out[vh * 128 + dv] = half(o_val * rms_inv * norm_w[dv] * g);
    }
}

// ----------------------------------------------------------------------------
// Batched prefill variants (B <= Q4_PF_MAX_B): one launch instead of B.
// ----------------------------------------------------------------------------

// Batched Conv1D(k=4) + SiLU for Linear Attention across B tokens.
// grid=(Q4_LA_QKV / 256), block=256
kernel void la_conv1d_silu_batch_kernel(
    device const half* in_qkv_all [[buffer(0)]],   // [B][Q4_LA_QKV]
    device const float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device half* out_qkv_all [[buffer(3)]],        // [B][Q4_LA_QKV]
    constant int& B [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= uint(Q4_LA_QKV)) return;
    device const float* w = conv_w + c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float s0 = conv_state[0 * Q4_LA_QKV + c];
    float s1 = conv_state[1 * Q4_LA_QKV + c];
    float s2 = conv_state[2 * Q4_LA_QKV + c];
    int b_n = min(B, Q4_PF_MAX_B);
    for (int b = 0; b < b_n; ++b) {
        float x = float(in_qkv_all[ulong(b) * Q4_LA_QKV + c]);
        float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1; s1 = s2; s2 = x;
        out_qkv_all[ulong(b) * Q4_LA_QKV + c] = half(y / (1.0f + exp(-y)));
    }
    conv_state[0 * Q4_LA_QKV + c] = s0;
    conv_state[1 * Q4_LA_QKV + c] = s1;
    conv_state[2 * Q4_LA_QKV + c] = s2;
}

// Batched register-resident Gated DeltaNet: 4 threads per dv (512 threads/TG),
// so each thread holds only s_reg[32] (ZERO register spill on Apple M4 GPU!),
// loads S[128,128] ONCE, steps all B tokens in-register, stores S ONCE!
// grid=(Q4_LA_VH=32), block=512
kernel void gated_delta_rule_batch_kernel(
    device const half* qkv_all [[buffer(0)]],      // [B][Q4_LA_QKV]
    device const half* z_all [[buffer(1)]],        // [B][Q4_LA_V]
    device const float* a_all [[buffer(2)]],       // [B][Q4_LA_VH]
    device const float* b_all [[buffer(3)]],       // [B][Q4_LA_VH]
    device const float* A_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* state [[buffer(7)]],
    device half* out_all [[buffer(8)]],            // [B][Q4_LA_V]
    constant float& eps [[buffer(9)]],
    constant int& B [[buffer(10)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint kh = vh >> 1;
    uint dv = tid & 127u;
    uint k_grp = tid >> 7;        // 0..3
    uint dk0 = k_grp * 32u;

    threadgroup float sq[128], sk[128], sv[128];
    threadgroup float red_q[4], red_k[4];
    threadgroup float tg_kv[4][128], tg_o[4][128];

    device float* S = state + ulong(vh) * 128ul * 128ul;
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) s_reg[i] = S[(dk0 + uint(i)) * 128u + dv];

    float A_exp = exp(A_log[vh]);
    float dt_b = dt_bias[vh];
    float nw = norm_w[dv];
    int b_n = min(B, Q4_PF_MAX_B);

    for (int b = 0; b < b_n; ++b) {
        device const half* qkv = qkv_all + ulong(b) * Q4_LA_QKV;
        device const half* z = z_all + ulong(b) * Q4_LA_V;

        float qv = 0.0f, kv = 0.0f, vv = 0.0f;
        if (k_grp == 0u) {
            qv = float(qkv[kh * 128 + dv]);
            kv = float(qkv[2048 + kh * 128 + dv]);
            vv = float(qkv[4096 + vh * 128 + dv]);
            float q2 = simd_sum(qv * qv);
            float k2 = simd_sum(kv * kv);
            if (lane == 0u) { red_q[warp] = q2; red_k[warp] = k2; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_grp == 0u) {
            float q_inv = rsqrt(red_q[0] + red_q[1] + red_q[2] + red_q[3] + 1e-6f) * 0.0883883476f;
            float k_inv = rsqrt(red_k[0] + red_k[1] + red_k[2] + red_k[3] + 1e-6f);
            sq[dv] = qv * q_inv;
            sk[dv] = kv * k_inv;
            sv[dv] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float beta = 1.0f / (1.0f + exp(-b_all[ulong(b) * Q4_LA_VH + vh]));
        float ax = a_all[ulong(b) * Q4_LA_VH + vh] + dt_b;
        float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
        float decay = exp(-A_exp * sp);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float s_val = s_reg[i] * decay;
            s_reg[i] = s_val;
            kv_part = fma(s_val, sk[dk0 + uint(i)], kv_part);
        }
        tg_kv[k_grp][dv] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = tg_kv[0][dv] + tg_kv[1][dv] + tg_kv[2][dv] + tg_kv[3][dv];
        float delta = (sv[dv] - kv_mem) * beta;

        float o_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float s_val = fma(sk[dk0 + uint(i)], delta, s_reg[i]);
            s_reg[i] = s_val;
            o_part = fma(s_val, sq[dk0 + uint(i)], o_part);
        }
        tg_o[k_grp][dv] = o_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float o_val = 0.0f;
        if (k_grp == 0u) {
            o_val = tg_o[0][dv] + tg_o[1][dv] + tg_o[2][dv] + tg_o[3][dv];
            float o2 = simd_sum(o_val * o_val);
            if (lane == 0u) red_q[warp] = o2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_grp == 0u) {
            float rms_inv = rsqrt((red_q[0] + red_q[1] + red_q[2] + red_q[3]) * 0.0078125f + eps);
            float zv = float(z[vh * 128 + dv]);
            float g = 1.0f / (1.0f + exp(-zv));
            out_all[ulong(b) * Q4_LA_V + vh * 128 + dv] = half(o_val * rms_inv * nw * g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int i = 0; i < 32; ++i) S[(dk0 + uint(i)) * 128u + dv] = s_reg[i];
}

// ============================================================================
// Additional Batched Prefill Kernels (B <= Q4_PF_MAX_B)
// ============================================================================

// Batched Text/Vision Embed -> hc[B][4][2048]: grid=(Q4_H/256, B), block=32
kernel void embed_vq2_hc4_batch_kernel(
    device const int* tok_ids [[buffer(0)]],
    device const int* vis_map [[buffer(1)]],
    device const half* vis_embeds [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device const uchar* idx [[buffer(4)]],
    device const half2* cb4_h2 [[buffer(5)]],
    device const float* signs [[buffer(6)]],
    device half* out_hc [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint blk = gid.x;
    uint b = gid.y;
    uint base = blk * 256u + lane * 8u;
    device half* dst = out_hc + ulong(b) * ulong(Q4_HCH);
    int vidx = vis_map[b];
    if (vidx >= 0) {
        device const half* src = vis_embeds + ulong(vidx) * ulong(Q4_H) + base;
        for (int j = 0; j < 8; ++j) {
            half val = src[j];
            dst[0 * Q4_H + base + j] = val;
            dst[1 * Q4_H + base + j] = val;
            dst[2 * Q4_H + base + j] = val;
            dst[3 * Q4_H + base + j] = val;
        }
        return;
    }
    int tid = tok_ids[b];
    uint g = blk * 2u + (lane >> 4);
    float sc = float(scales[ulong(tid) * (Q4_H / 128) + g]);
    uint i0 = idx[ulong(tid) * (Q4_H / 4) + blk * 64u + lane * 2u + 0u];
    uint i1 = idx[ulong(tid) * (Q4_H / 4) + blk * 64u + lane * 2u + 1u];
    half2 a0 = cb4_h2[i0 * 2u + 0u], a1 = cb4_h2[i0 * 2u + 1u];
    half2 b0 = cb4_h2[i1 * 2u + 0u], b1 = cb4_h2[i1 * 2u + 1u];
    float v[8] = {
        float(a0.x) * sc, float(a0.y) * sc, float(a1.x) * sc, float(a1.y) * sc,
        float(b0.x) * sc, float(b0.y) * sc, float(b1.x) * sc, float(b1.y) * sc
    };
    fwht256_8(v, lane);
    for (int j = 0; j < 8; ++j) {
        half val = half(v[j] * signs[lane * 8u + j]);
        dst[0 * Q4_H + base + j] = val;
        dst[1 * Q4_H + base + j] = val;
        dst[2 * Q4_H + base + j] = val;
        dst[3 * Q4_H + base + j] = val;
    }
}

// Batched Group RMSNorm ((1 + w)): grid=(Q4_HC, B), block=256
kernel void qwen4_group_rmsnorm_batch_kernel(
    device const half* x_all [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out_all [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint g = gid.x, b = gid.y;
    threadgroup float red[8];
    device const half* xg = x_all + (ulong(b) * ulong(Q4_HC) + ulong(g)) * ulong(p.D);
    device const float* wg = w + ulong(g) * ulong(p.D);
    device half* yg = out_all + (ulong(b) * ulong(Q4_HC) + ulong(g)) * ulong(p.D);
    float ss = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) {
        float v = float(xg[i]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D) + p.eps);
    for (int i = int(tid); i < p.D; i += 256) {
        yg[i] = half(float(xg[i]) * inv * (1.0f + wg[i]));
    }
}

// Batched RHT-256 -> half4: grid=(K/256, B), block=32
kernel void rht256_h4_batch_kernel(
    device const half* x_all [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device half4* out_h4 [[buffer(2)]],
    constant int& K [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint blk = gid.x, b = gid.y;
    device const half* x = x_all + ulong(b) * ulong(K) + ulong(blk * 256u + lane * 8u);
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = float(x[j]) * signs[lane * 8u + j];
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4 + ulong(b) * ulong(K >> 2), blk);
}

// Batched HC SiLU(x/4) + RHT256 -> half4: grid=(1, B), block=32
kernel void hc_silu_div4_rht256_h4_batch_kernel(
    device const half* in_down [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device half4* out_h4 [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint b = gid.y;
    device const half* src = in_down + ulong(b) * ulong(Q4_HC_LR) + lane * 8u;
    float v[8];
    for (int j = 0; j < 8; ++j) {
        float x = float(src[j]) * 0.25f;
        float s = x / (1.0f + exp(-x));
        v[j] = s * signs[lane * 8u + j];
    }
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4 + ulong(b) * 64ul, 0u);
}

// Batched HC mix: grid=(Q4_H/256, B), block=256
kernel void hc_mix_batch_kernel(
    device const half* hn_all [[buffer(0)]],
    device const half* up_all [[buffer(1)]],
    device half* out_x [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint i = gid.x * 256u + tid;
    uint b = gid.y;
    if (i >= uint(Q4_H)) return;
    device const half* hn = hn_all + ulong(b) * ulong(Q4_HCH);
    device const half* up = up_all + ulong(b) * ulong(Q4_HCH);
    float acc = 0.0f;
    for (int s = 0; s < Q4_HC; ++s) {
        float u = float(up[s * Q4_H + i]);
        acc = fma(1.0f / (1.0f + exp(-u)), float(hn[s * Q4_H + i]), acc);
    }
    out_x[ulong(b) * ulong(Q4_H) + i] = half(acc * 0.25f);
}

// Batched HC inject weights: grid=(Q4_HC, B), block=256
kernel void hc_inject_weights_batch_kernel(
    device const half* hn_all [[buffer(0)]],
    device const half* inj_w [[buffer(1)]],
    device float* out_inj [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint s = gid.x, b = gid.y;
    threadgroup float red[8];
    device const half4* hn4 = (device const half4*)(hn_all + ulong(b) * ulong(Q4_HCH));
    device const half4* wr4 = (device const half4*)(inj_w + ulong(s) * ulong(Q4_HCH));
    float acc = 0.0f;
    for (int i = int(tid); i < Q4_HCH / 4; i += 256) {
        float4 h = float4(hn4[i]);
        float4 w = float4(wr4[i]);
        acc = fma(h.x, w.x, fma(h.y, w.y, fma(h.z, w.z, fma(h.w, w.w, acc))));
    }
    acc = simd_sum(acc);
    if (lane == 0u) red[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * 0.25f;
        out_inj[b * uint(Q4_HC) + s] = 2.0f / (1.0f + exp(-sum));
    }
}

// Batched HC inject add: grid=(Q4_H/256, B), block=256
kernel void hc_inject_add_batch_kernel(
    device half* hc_all [[buffer(0)]],
    device const half* y_all [[buffer(1)]],
    device const float* inj_all [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint i = gid.x * 256u + tid;
    uint b = gid.y;
    if (i >= uint(Q4_H)) return;
    device half* hc = hc_all + ulong(b) * ulong(Q4_HCH);
    float yv = float(y_all[ulong(b) * ulong(Q4_H) + i]);
    device const float* inj = inj_all + b * uint(Q4_HC);
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = half(fma(yv, inj[s], float(hc[s * Q4_H + i])));
    }
}

// Batched PLE gate: grid=(Q4_HC, B), block=256
kernel void ple_gate_batch_kernel(
    device const half* kn_all [[buffer(0)]],
    device const half* qn_all [[buffer(1)]],
    device const half* val_all [[buffer(2)]],
    device half* out_gv_all [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint s = gid.x, b = gid.y;
    threadgroup float red[8];
    device const half* ks = kn_all + (ulong(b) * ulong(Q4_HC) + s) * ulong(Q4_H);
    device const half* qs = qn_all + (ulong(b) * ulong(Q4_HC) + s) * ulong(Q4_H);
    device const half* val = val_all + ulong(b) * ulong(Q4_H);
    device half* dst = out_gv_all + (ulong(b) * ulong(Q4_HC) + s) * ulong(Q4_H);
    float dot = 0.0f;
    for (int i = int(tid); i < Q4_H; i += 256) dot = fma(float(ks[i]), float(qs[i]), dot);
    dot = simd_sum(dot);
    if (lane == 0u) red[warp] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * 0.0220970869f;
    float sg = sqrt(max(abs(g), 1e-6f)) * ((g >= 0.0f) ? 1.0f : -1.0f);
    float gate = 1.0f / (1.0f + exp(-sg));
    for (int i = int(tid); i < Q4_H; i += 256) dst[i] = half(gate * float(val[i]));
}

// Batched PLE dilated conv1d (k=4, d=3) + add across B tokens: grid=(Q4_HCH/256), block=256
kernel void ple_dilated_conv_add_batch_kernel(
    device half* hc_all [[buffer(0)]],
    device const half* gv_all [[buffer(1)]],
    device const half* gvn_all [[buffer(2)]],
    device const float* conv_w [[buffer(3)]],
    device float* conv_st [[buffer(4)]],
    constant int& B [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= uint(Q4_HCH)) return;
    device const float* w = conv_w + c * 4u;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float st[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) st[t] = conv_st[t * Q4_HCH + c];
    int b_n = min(B, Q4_PF_MAX_B);
    for (int b = 0; b < b_n; ++b) {
        ulong off = ulong(b) * ulong(Q4_HCH) + c;
        float x = float(gvn_all[off]);
        float y = st[0] * w0 + st[3] * w1 + st[6] * w2 + x * w3;
        float cy = y / (1.0f + exp(-y));
        #pragma unroll
        for (int t = 0; t < 8; ++t) st[t] = st[t + 1];
        st[8] = x;
        hc_all[off] = half(float(hc_all[off]) + float(gv_all[off]) + cy);
    }
    #pragma unroll
    for (int t = 0; t < 9; ++t) conv_st[t * Q4_HCH + c] = st[t];
}

// Batched FP16 GEMM: Y[B, M] = X[B, K] @ W[M, K]^T (reads W ONCE for all B tokens!)
// grid=((M+7)/8), block=256
kernel void fp16_gemm_batch_kernel(
    device const half* W [[buffer(0)]],
    device const half* x_all [[buffer(1)]],
    device float* out_all [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    constant int& B [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row = int(gid) * 8 + int(warp);
    if (row >= p.M) return;
    int b_n = min(B, Q4_PF_MAX_B);
    int k4 = p.K >> 2;
    device const half4* wr4 = ((device const half4*)W) + ulong(row) * ulong(k4);
    device const half4* x4_all = (device const half4*)x_all;
    float acc[Q4_PF_MAX_B];
    #pragma unroll
    for (int b = 0; b < Q4_PF_MAX_B; ++b) acc[b] = 0.0f;
    if (b_n == Q4_PF_MAX_B) {
        for (int i = int(lane); i < k4; i += 32) {
            float4 wf = float4(wr4[i]);
            #pragma unroll
            for (int b = 0; b < Q4_PF_MAX_B; ++b) {
                float4 xf = float4(x4_all[ulong(b) * ulong(k4) + uint(i)]);
                acc[b] = fma(wf.x, xf.x, fma(wf.y, xf.y, fma(wf.z, xf.z, fma(wf.w, xf.w, acc[b]))));
            }
        }
        #pragma unroll
        for (int b = 0; b < Q4_PF_MAX_B; ++b) {
            float a = simd_sum(acc[b]);
            if (lane == 0u) out_all[ulong(b) * ulong(p.M) + ulong(row)] = a;
        }
    } else {
        for (int i = int(lane); i < k4; i += 32) {
            float4 wf = float4(wr4[i]);
            #pragma unroll
            for (int b = 0; b < Q4_PF_MAX_B; ++b) {
                if (b < b_n) {
                    float4 xf = float4(x4_all[ulong(b) * ulong(k4) + uint(i)]);
                    acc[b] = fma(wf.x, xf.x, fma(wf.y, xf.y, fma(wf.z, xf.z, fma(wf.w, xf.w, acc[b]))));
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < Q4_PF_MAX_B; ++b) {
            if (b < b_n) {
                float a = simd_sum(acc[b]);
                if (lane == 0u) out_all[ulong(b) * ulong(p.M) + ulong(row)] = a;
            }
        }
    }
}

// Batched split Q & Gate: grid=(Q4_SA_NH, B), block=256
kernel void split_q_gate_batch_kernel(
    device const half* qg_all [[buffer(0)]],
    device half* q_all [[buffer(1)]],
    device half* gate_all [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
    uint h = gid.x, b = gid.y;
    ulong q_off = ulong(b) * ulong(Q4_SA_NH * 256) + h * 256u + d;
    ulong qg_off = ulong(b) * ulong(Q4_SA_NH * 512) + h * 512u + d;
    q_all[q_off] = qg_all[qg_off];
    gate_all[q_off] = qg_all[qg_off + 256u];
}

// Batched Head RMSNorm: grid=(n_heads, B), block=256
kernel void qwen4_head_rmsnorm_batch_kernel(
    device half* x_all [[buffer(0)]],
    device const float* w [[buffer(1)]],
    constant NormParams& p [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 gsize [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint h = gid.x, b = gid.y;
    threadgroup float red[8];
    device half* xh = x_all + (ulong(b) * ulong(gsize.x) + ulong(h)) * ulong(p.D);
    float v = float(xh[tid]);
    float ss = simd_sum(v * v);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D) + p.eps);
    xh[tid] = half(v * inv * (1.0f + w[tid]));
}

// Batched RoPE + INT4 KV Cache Store: grid=(Q4_SA_NH + Q4_SA_NKV, B), block=256
kernel void qwen4_rope_kv_store_i4_batch_kernel(
    device half* q_all [[buffer(0)]],
    device half* k_all [[buffer(1)]],
    device const half* v_all [[buffer(2)]],
    device uchar* k_q_cache [[buffer(3)]],
    device half* k_s_cache [[buffer(4)]],
    device uchar* v_q_cache [[buffer(5)]],
    device half* v_s_cache [[buffer(6)]],
    device const int* pos_arr [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint h = gid.x, b = gid.y;
    int pos = pos_arr[b];
    device half* q = q_all + ulong(b) * ulong(Q4_SA_NH * 256);
    device half* k = k_all + ulong(b) * ulong(Q4_SA_NKV * 256);
    device const half* v = v_all + ulong(b) * ulong(Q4_SA_NKV * 256);
    if (d < 32u) {
        float freq = 1.0f / pow(rope_theta, float(2u * d) / float(Q4_SA_ROPE_D));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        device half* ptr = (int(h) < Q4_SA_NH) ? (q + h * 256u) : (k + (h - uint(Q4_SA_NH)) * 256u);
        float x0 = float(ptr[d]), x1 = float(ptr[d + 32u]);
        ptr[d] = half(x0 * cs - x1 * sn);
        ptr[d + 32u] = half(x1 * cs + x0 * sn);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (int(h) >= Q4_SA_NH) {
        int kvh = int(h) - Q4_SA_NH;
        threadgroup float s_k[256], s_v[256], red_k[8], red_v[8];
        float kv = float(k[kvh * 256 + int(d)]);
        float vv = float(v[kvh * 256 + int(d)]);
        s_k[d] = kv; s_v[d] = vv;
        float mk = simd_max(abs(kv));
        float mv = simd_max(abs(vv));
        if (lane == 0u) { red_k[warp] = mk; red_v[warp] = mv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_max = max(max(max(red_k[0], red_k[1]), max(red_k[2], red_k[3])),
                          max(max(red_k[4], red_k[5]), max(red_k[6], red_k[7])));
        float v_max = max(max(max(red_v[0], red_v[1]), max(red_v[2], red_v[3])),
                          max(max(red_v[4], red_v[5]), max(red_v[6], red_v[7])));
        float ks = max(k_max, 1e-6f) / 7.5f;
        float vs = max(v_max, 1e-6f) / 7.5f;
        ulong vec_idx = ulong(pos) * ulong(Q4_SA_NKV) + ulong(kvh);
        if (d == 0u) {
            k_s_cache[vec_idx] = half(ks);
            v_s_cache[vec_idx] = half(vs);
        }
        if (d < 128u) {
            float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
            int k0 = clamp(int(rint(s_k[2u * d] * inv_ks + 7.5f)), 0, 15);
            int k1 = clamp(int(rint(s_k[2u * d + 1u] * inv_ks + 7.5f)), 0, 15);
            int v0 = clamp(int(rint(s_v[2u * d] * inv_vs + 7.5f)), 0, 15);
            int v1 = clamp(int(rint(s_v[2u * d + 1u] * inv_vs + 7.5f)), 0, 15);
            k_q_cache[vec_idx * 128ul + d] = uchar(k0 | (k1 << 4));
            v_q_cache[vec_idx * 128ul + d] = uchar(v0 | (v1 << 4));
        }
    }
}

// Batched Causal Full Attention (INT4 KV): 1 simdgroup (32 threads) per (head, b), 8 dims/lane!
// ZERO threadgroup_barriers inside token loop, coalesced 32-bit uint K/V loads (8 nibbles/load)!
// grid=(Q4_SA_NH, B), block=32
kernel void qwen4_full_attn_i4_batch_kernel(
    device const half* q_all [[buffer(0)]],
    device const half* gate_all [[buffer(1)]],
    device const uint* k_q_u32 [[buffer(2)]],
    device const half* k_s_cache [[buffer(3)]],
    device const uint* v_q_u32 [[buffer(4)]],
    device const half* v_s_cache [[buffer(5)]],
    device const int* pos_arr [[buffer(6)]],
    device half* out_all [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint h = gid.x, b = gid.y;
    int seq_len = pos_arr[b] + 1;
    int kvh = int(h) / (Q4_SA_NH / Q4_SA_NKV);

    ulong q_base = ulong(b) * ulong(Q4_SA_NH * 256) + h * 256u + lane * 8u;
    float qd[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qd[j] = float(q_all[q_base + uint(j)]);

    float m_max = -1e30f, l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t = 0; t < seq_len; ++t) {
        ulong vec_idx = ulong(t) * ulong(Q4_SA_NKV) + ulong(kvh);
        uint kb = k_q_u32[vec_idx * 32ul + lane];
        float ks = float(k_s_cache[vec_idx]);
        float dot_k = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float kv = (float((kb >> (j * 4)) & 0xFu) - 7.5f);
            dot_k = fma(qd[j], kv, dot_k);
        }
        float sc = simd_sum(dot_k) * (ks * 0.0625f);

        float nm = max(m_max, sc);
        float alpha = exp(m_max - nm);
        float p = exp(sc - nm);
        uint vb = v_q_u32[vec_idx * 32ul + lane];
        float p_vs = p * float(v_s_cache[vec_idx]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vv = float((vb >> (j * 4)) & 0xFu) - 7.5f;
            acc[j] = fma(p_vs, vv, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = nm;
    }
    float inv_l = 1.0f / max(l_sum, 1e-6f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float gv = float(gate_all[q_base + uint(j)]);
        float sig_g = 1.0f / (1.0f + exp(-gv));
        out_all[q_base + uint(j)] = half(acc[j] * inv_l * sig_g);
    }
}

// Batched top-8 MoE router: 1 simdgroup (32 threads, 8 experts/lane) per token — ZERO barriers!
// grid=(B), block=32
kernel void moe_topk8_router_batch_kernel(
    device const float* logits_all [[buffer(0)]],
    device int* topk_ids_all [[buffer(1)]],
    device float* topk_w_all [[buffer(2)]],
    uint b [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    device const float* lg = logits_all + ulong(b) * 256ul + lane * 8u;
    float v[8];
    float lmx = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = lg[j]; lmx = max(lmx, v[j]); }
    float mx = simd_max(lmx);
    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = exp(v[j] - mx); lsum += v[j]; }
    float sum_all = simd_sum(lsum);
    float inv_all = 1.0f / max(sum_all, 1e-12f);

    device int* ids = topk_ids_all + b * uint(Q4_TOPK);
    device float* ws = topk_w_all + b * uint(Q4_TOPK);
    float top_w[Q4_TOPK];
    float sum_top = 0.0f;
    #pragma unroll
    for (int k = 0; k < Q4_TOPK; ++k) {
        float bv = -1.0f; int bi = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (v[j] > bv) { bv = v[j]; bi = int(lane * 8u) + j; }
        }
        float gbv = simd_max(bv);
        int gbi = simd_min((bv == gbv) ? bi : 999);
        if (lane == 0u) {
            ids[k] = gbi;
            top_w[k] = gbv * inv_all;
            sum_top += top_w[k];
        }
        if (int(lane) == (gbi >> 3)) {
            int r = gbi & 7;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j == r) v[j] = -2.0f;
        }
    }
    if (lane == 0u) {
        float inv_top = 1.0f / max(sum_top, 1e-8f);
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; ++k) ws[k] = top_w[k] * inv_top;
    }
}

// Group active (b, slot) pairs by expert_id on GPU (1 TG of 1 thread)
kernel void moe_group_experts_kernel(
    device const int* topk_ids_all [[buffer(0)]],
    device int* u_exp [[buffer(1)]],
    device int* u_off [[buffer(2)]],
    device int* u_cnt [[buffer(3)]],
    device int* g_bs [[buffer(4)]],
    device int* d_n_unique [[buffer(5)]],
    constant int& B [[buffer(6)]]) {
    int total = min(B, Q4_PF_MAX_B) * Q4_TOPK;
    int counts[256];
    for (int e = 0; e < 256; ++e) counts[e] = 0;
    for (int i = 0; i < total; ++i) counts[topk_ids_all[i]]++;
    int nu = 0, off = 0;
    int e_to_pos[256];
    for (int e = 0; e < 256; ++e) {
        if (counts[e] > 0) {
            u_exp[nu] = e;
            u_off[nu] = off;
            u_cnt[nu] = counts[e];
            e_to_pos[e] = off;
            off += counts[e];
            nu++;
        }
    }
    for (int i = 0; i < total; ++i) {
        int e = topk_ids_all[i];
        g_bs[e_to_pos[e]++] = i;
    }
    *d_n_unique = nu;
}

// Dedicated zero-TG-memory 16-lane half-warp Grouped MoE VQ15 GEMM for K=512 (moe_dn):
// grid=((M+15)/16, B*Q4_TOPK), block=256
kernel void moe_vq15_h4_grouped_k512_kernel(
    device const int* d_n_unique [[buffer(0)]],
    device const int* u_exp [[buffer(1)]],
    device const int* u_off [[buffer(2)]],
    device const int* u_cnt [[buffer(3)]],
    device const int* g_bs [[buffer(4)]],
    device const half* scales_all [[buffer(5)]],
    device const uint* base_all [[buffer(6)]],
    device const ushort* sym_all [[buffer(7)]],
    constant half4* cb8_h4 [[buffer(8)]],
    device const half4* x_h4_all [[buffer(9)]],
    device half* out_all [[buffer(10)]],
    constant GemvParams& p [[buffer(11)]],
    device const uchar* s0_u8_all [[buffer(12)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int uid = int(gid.y);
    if (uid >= *d_n_unique) return;
    int row = (int(gid.x) * 8 + int(warp)) * 2 + int(lane >> 4);
    if (row >= p.M) return;

    int expert = u_exp[uid];
    int off = u_off[uid];
    int cnt = min(Q4_PF_MAX_B, u_cnt[uid]);
    int idx = int(lane & 15u);

    ulong g_row = ulong(expert) * ulong(p.M) + ulong(row);
    device const half* rs = scales_all + g_row * 4ul;
    device const uchar* rsu = s0_u8_all + g_row * 4ul;
    device const uint* rb = base_all + g_row * 16ul;
    device const ushort* ry = sym_all + g_row * 16ul;

    uint b4 = rb[idx];
    ushort y4 = ry[idx];
    half hs = U8S ? half(float(rsu[idx >> 2]) * (float(scales_all[g_row >> 4]) * (1.0f / 255.0f))) : rs[idx >> 2];
    half4 wv[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ushort4 ml, mh;
        uint c = ((b4 >> (k * 8)) & 255u) * 2u;
        h8_sign_masks_f16((y4 >> (k * 4)) & 15u, ml, mh);
        wv[2 * k + 0] = flip_h4(cb8_h4[c + 0u], ml) * hs;
        wv[2 * k + 1] = flip_h4(cb8_h4[c + 1u], mh) * hs;
    }
    for (int j = 0; j < cnt; ++j) {
        int bs = g_bs[off + j];
        int x_idx = p.per_slot_x ? bs : (bs / Q4_TOPK);
        device const half4* x4 = x_h4_all + ulong(x_idx) * 128ul + ulong(idx * 8);
        half4 h = fma(wv[0], x4[0], fma(wv[1], x4[1], fma(wv[2], x4[2], wv[3] * x4[3])));
        h = fma(wv[4], x4[4], fma(wv[5], x4[5], fma(wv[6], x4[6], fma(wv[7], x4[7], h))));
        float a = h4_sum(h);
        a += simd_shuffle_xor(a, 8); a += simd_shuffle_xor(a, 4);
        a += simd_shuffle_xor(a, 2); a += simd_shuffle_xor(a, 1);
        if (idx == 0) out_all[ulong(bs) * ulong(p.M) + ulong(row)] = half(a);
    }
}

// Grouped MoE VQ15 (half4) GEMM for K=2048 (moe_gu):
// sm_cb[512] in threadgroup memory + low-register 8-token tiling -> zero spill at B=32!
// grid=((M+7)/8, B*Q4_TOPK), block=256
kernel void moe_vq15_h4_grouped_kernel(
    device const int* d_n_unique [[buffer(0)]],
    device const int* u_exp [[buffer(1)]],
    device const int* u_off [[buffer(2)]],
    device const int* u_cnt [[buffer(3)]],
    device const int* g_bs [[buffer(4)]],
    device const half* scales_all [[buffer(5)]],
    device const uint* base_all [[buffer(6)]],
    device const ushort* sym_all [[buffer(7)]],
    device const half4* cb8_h4 [[buffer(8)]],
    device const half4* x_h4_all [[buffer(9)]],
    device half* out_all [[buffer(10)]],
    constant GemvParams& p [[buffer(11)]],
    device const uchar* s0_u8_all [[buffer(12)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int uid = int(gid.y);
    if (uid >= *d_n_unique) return;
    threadgroup half4 sm_cb[512];
    sm_cb[tid * 2u + 0u] = cb8_h4[tid * 2u + 0u];
    sm_cb[tid * 2u + 1u] = cb8_h4[tid * 2u + 1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = int(gid.x) * 8 + int(warp);
    if (row >= p.M) return;

    int expert = u_exp[uid];
    int off = u_off[uid];
    int cnt = min(Q4_PF_MAX_B, u_cnt[uid]);
    int n_u32 = p.K >> 5, n_groups = p.K >> 7;
    ulong k4 = ulong(p.K >> 2);

    ulong g_row = ulong(expert) * ulong(p.M) + ulong(row);
    device const half* rs = scales_all + g_row * ulong(n_groups);
    device const uchar* rsu = s0_u8_all + g_row * ulong(n_groups);
    float bmax_f = U8S ? (float(scales_all[g_row >> 4]) * (1.0f / 255.0f)) : 1.0f;
    device const uint* rb = base_all + g_row * ulong(n_u32);
    device const ushort* ry = sym_all + g_row * ulong(n_u32);

    if (cnt == 1) {
        int bs0 = g_bs[off];
        int x_idx0 = p.per_slot_x ? bs0 : (bs0 / Q4_TOPK);
        device const half4* x4_0 = x_h4_all + ulong(x_idx0) * k4;
        float a0 = 0.0f;
        for (int idx = int(lane); idx < n_u32; idx += 32) {
            uint b4 = rb[idx];
            ushort y4 = ry[idx];
            float s = U8S ? float(rsu[idx >> 2]) : float(rs[idx >> 2]);
            device const half4* xp = x4_0 + ulong(idx * 8);
            half4 h = half4(0.0h);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ushort4 ml, mh;
                uint c = ((b4 >> (k * 8)) & 255u) * 2u;
                h8_sign_masks_f16((y4 >> (k * 4)) & 15u, ml, mh);
                h = fma(flip_h4(sm_cb[c + 0u], ml), xp[2 * k + 0], h);
                h = fma(flip_h4(sm_cb[c + 1u], mh), xp[2 * k + 1], h);
            }
            a0 = fma(s, h4_sum(h), a0);
        }
        a0 = simd_sum(a0);
        if (lane == 0u) out_all[ulong(bs0) * ulong(p.M) + ulong(row)] = half(U8S ? (a0 * bmax_f) : a0);
        return;
    }

    if (cnt == 2) {
        int bs0 = g_bs[off], bs1 = g_bs[off + 1];
        device const half4* x4_0 = x_h4_all + ulong(p.per_slot_x ? bs0 : (bs0 / Q4_TOPK)) * k4;
        device const half4* x4_1 = x_h4_all + ulong(p.per_slot_x ? bs1 : (bs1 / Q4_TOPK)) * k4;
        float a0 = 0.0f, a1 = 0.0f;
        for (int idx = int(lane); idx < n_u32; idx += 32) {
            uint b4 = rb[idx];
            ushort y4 = ry[idx];
            half hs = U8S ? half(float(rsu[idx >> 2]) * bmax_f) : rs[idx >> 2];
            half4 wv[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ushort4 ml, mh;
                uint c = ((b4 >> (k * 8)) & 255u) * 2u;
                h8_sign_masks_f16((y4 >> (k * 4)) & 15u, ml, mh);
                wv[2 * k + 0] = flip_h4(sm_cb[c + 0u], ml) * hs;
                wv[2 * k + 1] = flip_h4(sm_cb[c + 1u], mh) * hs;
            }
            device const half4* xp0 = x4_0 + ulong(idx * 8);
            device const half4* xp1 = x4_1 + ulong(idx * 8);
            half4 h0 = fma(wv[0], xp0[0], fma(wv[1], xp0[1], fma(wv[2], xp0[2], wv[3] * xp0[3])));
            h0 = fma(wv[4], xp0[4], fma(wv[5], xp0[5], fma(wv[6], xp0[6], fma(wv[7], xp0[7], h0))));
            half4 h1 = fma(wv[0], xp1[0], fma(wv[1], xp1[1], fma(wv[2], xp1[2], wv[3] * xp1[3])));
            h1 = fma(wv[4], xp1[4], fma(wv[5], xp1[5], fma(wv[6], xp1[6], fma(wv[7], xp1[7], h1))));
            a0 += h4_sum(h0);
            a1 += h4_sum(h1);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lane == 0u) {
            out_all[ulong(bs0) * ulong(p.M) + ulong(row)] = half(a0);
            out_all[ulong(bs1) * ulong(p.M) + ulong(row)] = half(a1);
        }
        return;
    }

    // Tile in chunks of 8 tokens -> only 8 acc + 8 bs registers (zero register spill!)
    for (int j0 = 0; j0 < cnt; j0 += 8) {
        int tc = min(8, cnt - j0);
        int bs_list[8];
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            bs_list[j] = (j < tc) ? g_bs[off + j0 + j] : 0;
            acc[j] = 0.0f;
        }
        for (int idx = int(lane); idx < n_u32; idx += 32) {
            uint b4 = rb[idx];
            ushort y4 = ry[idx];
            half hs = U8S ? half(float(rsu[idx >> 2]) * bmax_f) : rs[idx >> 2];
            half4 wv[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ushort4 ml, mh;
                uint c = ((b4 >> (k * 8)) & 255u) * 2u;
                h8_sign_masks_f16((y4 >> (k * 4)) & 15u, ml, mh);
                wv[2 * k + 0] = flip_h4(sm_cb[c + 0u], ml) * hs;
                wv[2 * k + 1] = flip_h4(sm_cb[c + 1u], mh) * hs;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < tc) {
                    int x_idx = p.per_slot_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                    device const half4* x4 = x_h4_all + ulong(x_idx) * k4 + ulong(idx * 8);
                    half4 h = fma(wv[0], x4[0], fma(wv[1], x4[1], fma(wv[2], x4[2], wv[3] * x4[3])));
                    h = fma(wv[4], x4[4], fma(wv[5], x4[5], fma(wv[6], x4[6], fma(wv[7], x4[7], h))));
                    acc[j] += h4_sum(h);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < tc) {
                float a = simd_sum(acc[j]);
                if (lane == 0u) out_all[ulong(bs_list[j]) * ulong(p.M) + ulong(row)] = half(a);
            }
        }
    }
}

// Grouped MoE VQ2 (half4) GEMM: grid=((M+7)/8, B*Q4_TOPK), block=256
kernel void moe_vq2_h4_grouped_kernel(
    device const int* d_n_unique [[buffer(0)]],
    device const int* u_exp [[buffer(1)]],
    device const int* u_off [[buffer(2)]],
    device const int* u_cnt [[buffer(3)]],
    device const int* g_bs [[buffer(4)]],
    device const half* scales_all [[buffer(5)]],
    device const uint* idx_all [[buffer(6)]],
    device const half4* cb4_h4 [[buffer(7)]],
    device const half4* x_h4_all [[buffer(8)]],
    device half* out_all [[buffer(9)]],
    constant GemvParams& p [[buffer(10)]],
    device const uchar* s0_u8_all [[buffer(11)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int uid = int(gid.y);
    if (uid >= *d_n_unique) return;
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = int(gid.x) * 8 + int(warp);
    if (row >= p.M) return;

    int expert = u_exp[uid];
    int off = u_off[uid];
    int cnt = min(Q4_PF_MAX_B, u_cnt[uid]);
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    ulong k4 = ulong(p.K >> 2);

    ulong g_row = ulong(expert) * ulong(p.M) + ulong(row);
    device const half* rs = scales_all + g_row * ulong(n_groups);
    device const uchar* rsu = s0_u8_all + g_row * ulong(n_groups);
    float bmax_f = U8S ? (float(scales_all[g_row >> 4]) * (1.0f / 255.0f)) : 1.0f;
    device const uint* ri = idx_all + g_row * ulong(n_u32);

    int bs_list[Q4_PF_MAX_B];
    float acc[Q4_PF_MAX_B];
    #pragma unroll
    for (int j = 0; j < Q4_PF_MAX_B; ++j) {
        bs_list[j] = (j < cnt) ? g_bs[off + j] : 0;
        acc[j] = 0.0f;
    }

    for (int idx = int(lane); idx < n_u32; idx += 32) {
        uint q = ri[idx];
        float s = U8S ? float(rsu[idx >> 3]) : float(rs[idx >> 3]);
        half4 c0 = sm_cb[q & 255u], c1 = sm_cb[(q >> 8) & 255u];
        half4 c2 = sm_cb[(q >> 16) & 255u], c3 = sm_cb[q >> 24];
        #pragma unroll
        for (int j = 0; j < Q4_PF_MAX_B; ++j) {
            if (j < cnt) {
                int x_idx = p.per_slot_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                device const half4* x4 = x_h4_all + ulong(x_idx) * k4 + ulong(idx * 4);
                half4 d = fma(c0, x4[0], fma(c1, x4[1], fma(c2, x4[2], c3 * x4[3])));
                acc[j] = fma(s, h4_sum(d), acc[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Q4_PF_MAX_B; ++j) {
        if (j < cnt) {
            float a = simd_sum(acc[j]);
            if (lane == 0u) out_all[ulong(bs_list[j]) * ulong(p.M) + ulong(row)] = half(U8S ? (a * bmax_f) : a);
        }
    }
}

// Grouped MoE VQ4 (half4) GEMM: grid=((M+7)/8, B*Q4_TOPK), block=256
kernel void moe_vq4_h4_grouped_kernel(
    device const int* d_n_unique [[buffer(0)]],
    device const int* u_exp [[buffer(1)]],
    device const int* u_off [[buffer(2)]],
    device const int* u_cnt [[buffer(3)]],
    device const int* g_bs [[buffer(4)]],
    device const half* s0_all [[buffer(5)]],
    device const half* s1_all [[buffer(6)]],
    device const uint* i0_all [[buffer(7)]],
    device const uint* i1_all [[buffer(8)]],
    device const half4* cb4_h4 [[buffer(9)]],
    device const half4* x_h4_all [[buffer(10)]],
    device half* out_all [[buffer(11)]],
    constant GemvParams& p [[buffer(12)]],
    device const uchar* s0_u8_all [[buffer(13)]],
    device const uchar* s1_u8_all [[buffer(14)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int uid = int(gid.y);
    if (uid >= *d_n_unique) return;
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = int(gid.x) * 8 + int(warp);
    if (row >= p.M) return;

    int expert = u_exp[uid];
    int off = u_off[uid];
    int cnt = min(Q4_PF_MAX_B, u_cnt[uid]);
    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    ulong k4 = ulong(p.K >> 2);

    ulong g_row = ulong(expert) * ulong(p.M) + ulong(row);
    ulong row_off_g = g_row * ulong(n_groups);
    ulong row_off_u = g_row * ulong(n_u32);
    device const half* rs0 = s0_all + row_off_g;
    device const half* rs1 = s1_all + row_off_g;
    device const uchar* rsu0 = s0_u8_all + row_off_g;
    device const uchar* rsu1 = s1_u8_all + row_off_g;
    float bm0 = U8S ? (float(s0_all[g_row >> 4]) * (1.0f / 255.0f)) : 1.0f;
    float bm1 = U8S ? (float(s1_all[g_row >> 4]) * (1.0f / 255.0f)) : 1.0f;
    device const uint* ri0 = i0_all + row_off_u;
    device const uint* ri1 = i1_all + row_off_u;

    int bs_list[Q4_PF_MAX_B];
    float acc[Q4_PF_MAX_B];
    #pragma unroll
    for (int j = 0; j < Q4_PF_MAX_B; ++j) {
        bs_list[j] = (j < cnt) ? g_bs[off + j] : 0;
        acc[j] = 0.0f;
    }

    for (int idx = int(lane); idx < n_u32; idx += 32) {
        int g = idx >> 3;
        uint q0 = ri0[idx], q1 = ri1[idx];
        float s0 = U8S ? (float(rsu0[g]) * bm0) : float(rs0[g]);
        float s1 = U8S ? (float(rsu1[g]) * bm1) : float(rs1[g]);
        half4 c00 = sm_cb[q0 & 255u], c01 = sm_cb[(q0 >> 8) & 255u];
        half4 c02 = sm_cb[(q0 >> 16) & 255u], c03 = sm_cb[q0 >> 24];
        half4 c10 = sm_cb[q1 & 255u], c11 = sm_cb[(q1 >> 8) & 255u];
        half4 c12 = sm_cb[(q1 >> 16) & 255u], c13 = sm_cb[q1 >> 24];
        #pragma unroll
        for (int j = 0; j < Q4_PF_MAX_B; ++j) {
            if (j < cnt) {
                int x_idx = p.per_slot_x ? bs_list[j] : (bs_list[j] / Q4_TOPK);
                device const half4* x4 = x_h4_all + ulong(x_idx) * k4 + ulong(idx * 4);
                half4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                half4 d0 = fma(c00, x0, fma(c01, x1, fma(c02, x2, c03 * x3)));
                half4 d1 = fma(c10, x0, fma(c11, x1, fma(c12, x2, c13 * x3)));
                acc[j] = fma(s0, h4_sum(d0), fma(s1, h4_sum(d1), acc[j]));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Q4_PF_MAX_B; ++j) {
        if (j < cnt) {
            float a = simd_sum(acc[j]);
            if (lane == 0u) out_all[ulong(bs_list[j]) * ulong(p.M) + ulong(row)] = half(a);
        }
    }
}

// Batched Shared SwiGLU + RHT256 -> half4: grid=(2, B), block=32
kernel void shared_swiglu_rht256_h4_batch_kernel(
    device const half* sh_g [[buffer(0)]],
    device const half* sh_u [[buffer(1)]],
    device const float* signs [[buffer(2)]],
    device half4* out_h4 [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint blk = gid.x, b = gid.y;
    ulong off = ulong(b) * ulong(Q4_MOE_I) + ulong(blk * 256u + lane * 8u);
    float v[8];
    for (int j = 0; j < 8; ++j) {
        float g = float(sh_g[off + j]);
        float u = float(sh_u[off + j]);
        v[j] = (g / (1.0f + exp(-g))) * u * signs[lane * 8u + j];
    }
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4 + ulong(b) * ulong(Q4_MOE_I >> 2), blk);
}

// Batched MoE Combine + HC Inject Add (fused -> saves 40 dispatches/chunk & eliminates pf_y traffic!)
// grid=(Q4_H/256, B), block=256
kernel void moe_combine_hc_add_batch_kernel(
    device const half* exp_out [[buffer(0)]],
    device const float* topk_w [[buffer(1)]],
    device const half* sh_out [[buffer(2)]],
    device const float* sh_gl [[buffer(3)]],
    device const float* inj_all [[buffer(4)]],
    device half* hc_all [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint i = gid.x * 256u + tid;
    uint b = gid.y;
    if (i >= uint(Q4_H)) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < Q4_TOPK; ++k) {
        acc = fma(topk_w[b * uint(Q4_TOPK) + uint(k)],
                  float(exp_out[(ulong(b) * ulong(Q4_TOPK) + ulong(k)) * ulong(Q4_H) + i]),
                  acc);
    }
    float sg = 1.0f / (1.0f + exp(-sh_gl[b]));
    float yv = float(half(fma(sg, float(sh_out[ulong(b) * ulong(Q4_H) + i]), acc)));
    device half* hc = hc_all + ulong(b) * ulong(Q4_HCH);
    device const float* inj = inj_all + b * uint(Q4_HC);
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = half(fma(yv, inj[s], float(hc[s * Q4_H + i])));
    }
}

// Batched MoE Combine: grid=(Q4_H/256, B), block=256
kernel void moe_combine_batch_kernel(
    device const half* exp_out [[buffer(0)]],
    device const float* topk_w [[buffer(1)]],
    device const half* sh_out [[buffer(2)]],
    device const float* sh_gl [[buffer(3)]],
    device half* out_y [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint i = gid.x * 256u + tid;
    uint b = gid.y;
    if (i >= uint(Q4_H)) return;
    float acc = 0.0f;
    for (int k = 0; k < Q4_TOPK; ++k) {
        acc = fma(topk_w[b * uint(Q4_TOPK) + uint(k)],
                  float(exp_out[(ulong(b) * ulong(Q4_TOPK) + ulong(k)) * ulong(Q4_H) + i]),
                  acc);
    }
    float sg = 1.0f / (1.0f + exp(-sh_gl[b]));
    out_y[ulong(b) * ulong(Q4_H) + i] = half(fma(sg, float(sh_out[ulong(b) * ulong(Q4_H) + i]), acc));
}

// ============================================================================
// Full Attention with INT4 KV Cache (2x64K contexts in 650 MiB!)
// ============================================================================
kernel void split_q_gate_kernel(
    device const half* qg [[buffer(0)]],
    device half* q [[buffer(1)]],
    device half* gate [[buffer(2)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
    q[h * 256 + d] = qg[h * 512 + d];
    gate[h * 256 + d] = qg[h * 512 + 256 + d];
}

kernel void qwen4_rope_kv_store_i4_kernel(
    device half* q [[buffer(0)]],
    device half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device uchar* k_q_cache [[buffer(3)]],
    device half* k_s_cache [[buffer(4)]],
    device uchar* v_q_cache [[buffer(5)]],
    device half* v_s_cache [[buffer(6)]],
    device const int* d_pos [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int pos = *d_pos;
    if (d < 32) {
        float freq = 1.0f / pow(rope_theta, float(2 * d) / float(Q4_SA_ROPE_D));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        device half* ptr = (int(h) < Q4_SA_NH) ? (q + h * 256) : (k + (h - Q4_SA_NH) * 256);
        float x0 = float(ptr[d]), x1 = float(ptr[d + 32]);
        ptr[d] = half(x0 * cs - x1 * sn);
        ptr[d + 32] = half(x1 * cs + x0 * sn);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (int(h) >= Q4_SA_NH) {
        int kvh = int(h) - Q4_SA_NH;
        threadgroup float s_k[256], s_v[256], red_k[8], red_v[8];
        float kv = float(k[kvh * 256 + d]);
        float vv = float(v[kvh * 256 + d]);
        s_k[d] = kv; s_v[d] = vv;
        float mk = simd_max(abs(kv));
        float mv = simd_max(abs(vv));
        if (lane == 0) { red_k[warp] = mk; red_v[warp] = mv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_max = max(max(max(red_k[0], red_k[1]), max(red_k[2], red_k[3])),
                          max(max(red_k[4], red_k[5]), max(red_k[6], red_k[7])));
        float v_max = max(max(max(red_v[0], red_v[1]), max(red_v[2], red_v[3])),
                          max(max(red_v[4], red_v[5]), max(red_v[6], red_v[7])));
        float ks = max(k_max, 1e-6f) / 7.5f;
        float vs = max(v_max, 1e-6f) / 7.5f;
        ulong vec_idx = ulong(pos) * ulong(Q4_SA_NKV) + ulong(kvh);
        if (d == 0) {
            k_s_cache[vec_idx] = half(ks);
            v_s_cache[vec_idx] = half(vs);
        }
        if (d < 128) {
            float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
            int k0 = clamp(int(rint(s_k[2 * d] * inv_ks + 7.5f)), 0, 15);
            int k1 = clamp(int(rint(s_k[2 * d + 1] * inv_ks + 7.5f)), 0, 15);
            int v0 = clamp(int(rint(s_v[2 * d] * inv_vs + 7.5f)), 0, 15);
            int v1 = clamp(int(rint(s_v[2 * d + 1] * inv_vs + 7.5f)), 0, 15);
            k_q_cache[vec_idx * 128ul + d] = uchar(k0 | (k1 << 4));
            v_q_cache[vec_idx * 128ul + d] = uchar(v0 | (v1 << 4));
        }
    }
}

// Flash-Decoding Split-K for INT4 KV Cache: grid=(Q4_SA_NH, Q4_FLASH_SPLITS), block=32
// 1 simdgroup (32 threads, 8 dims/lane) per (head, split), ZERO threadgroup barriers, 32-bit uint K/V loads!
kernel void qwen4_flash_decode_split_kernel(
    device const half* q [[buffer(0)]],
    device const uint* k_q_u32 [[buffer(1)]],
    device const half* k_s_cache [[buffer(2)]],
    device const uint* v_q_u32 [[buffer(3)]],
    device const half* v_s_cache [[buffer(4)]],
    device const int* d_pos [[buffer(5)]],
    device float* part_acc [[buffer(6)]],
    device float* part_m [[buffer(7)]],
    device float* part_l [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint h = gid.x, split = gid.y;
    int seq_len = (*d_pos) + 1;
    int chunk = (seq_len + Q4_FLASH_SPLITS - 1) / Q4_FLASH_SPLITS;
    int t_start = int(split) * chunk;
    int t_end = min(seq_len, t_start + chunk);
    ulong out_slot = ulong(h) * ulong(Q4_FLASH_SPLITS) + ulong(split);

    if (t_start >= t_end) {
        if (lane == 0u) { part_m[out_slot] = -1e30f; part_l[out_slot] = 0.0f; }
        device float* pa = part_acc + out_slot * 256ul + lane * 8u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) pa[j] = 0.0f;
        return;
    }

    int kvh = int(h) / (Q4_SA_NH / Q4_SA_NKV);
    ulong q_base = ulong(h) * 256ul + lane * 8u;
    float qd[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qd[j] = float(q[q_base + uint(j)]);

    float m_max = -1e30f, l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t = t_start; t < t_end; ++t) {
        ulong vec_idx = ulong(t) * ulong(Q4_SA_NKV) + ulong(kvh);
        uint kb = k_q_u32[vec_idx * 32ul + lane];
        float ks = float(k_s_cache[vec_idx]);
        float dot_k = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float kv = float((kb >> (j * 4)) & 0xFu) - 7.5f;
            dot_k = fma(qd[j], kv, dot_k);
        }
        float sc = simd_sum(dot_k) * (ks * 0.0625f);

        float nm = max(m_max, sc);
        float alpha = exp(m_max - nm);
        float p = exp(sc - nm);
        uint vb = v_q_u32[vec_idx * 32ul + lane];
        float p_vs = p * float(v_s_cache[vec_idx]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vv = float((vb >> (j * 4)) & 0xFu) - 7.5f;
            acc[j] = fma(p_vs, vv, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = nm;
    }
    if (lane == 0u) { part_m[out_slot] = m_max; part_l[out_slot] = l_sum; }
    device float* pa = part_acc + out_slot * 256ul + lane * 8u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) pa[j] = acc[j];
}

// Flash-Decoding Reduce + Output Gate: grid=(Q4_SA_NH), block=32
kernel void qwen4_flash_decode_reduce_kernel(
    device const half* gate [[buffer(0)]],
    device const float* part_acc [[buffer(1)]],
    device const float* part_m [[buffer(2)]],
    device const float* part_l [[buffer(3)]],
    device half* out [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    float sm_m[Q4_FLASH_SPLITS], sm_l[Q4_FLASH_SPLITS];
    float g_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < Q4_FLASH_SPLITS; ++s) {
        sm_m[s] = part_m[h * uint(Q4_FLASH_SPLITS) + uint(s)];
        sm_l[s] = part_l[h * uint(Q4_FLASH_SPLITS) + uint(s)];
        g_max = max(g_max, sm_m[s]);
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float l_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < Q4_FLASH_SPLITS; ++s) {
        if (sm_l[s] > 0.0f) {
            float w = exp(sm_m[s] - g_max);
            l_tot = fma(sm_l[s], w, l_tot);
            device const float* pa = part_acc + (ulong(h) * ulong(Q4_FLASH_SPLITS) + ulong(s)) * 256ul + lane * 8u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fma(pa[j], w, acc[j]);
        }
    }
    float inv_l = 1.0f / max(l_tot, 1e-6f);
    ulong obase = ulong(h) * 256ul + lane * 8u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float gv = float(gate[obase + uint(j)]);
        float sig_g = 1.0f / (1.0f + exp(-gv));
        out[obase + uint(j)] = half(acc[j] * inv_l * sig_g);
    }
}

kernel void qwen4_full_attn_i4_kernel(
    device const half* q [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    device const uint* k_q_u32 [[buffer(2)]],
    device const half* k_s_cache [[buffer(3)]],
    device const uint* v_q_u32 [[buffer(4)]],
    device const half* v_s_cache [[buffer(5)]],
    device const int* d_pos [[buffer(6)]],
    device half* out [[buffer(7)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int seq_len = (*d_pos) + 1;
    int kvh = int(h) / (Q4_SA_NH / Q4_SA_NKV);
    ulong q_base = ulong(h) * 256ul + lane * 8u;
    float qd[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qd[j] = float(q[q_base + uint(j)]);

    float m_max = -1e30f, l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t = 0; t < seq_len; ++t) {
        ulong vec_idx = ulong(t) * ulong(Q4_SA_NKV) + ulong(kvh);
        uint kb = k_q_u32[vec_idx * 32ul + lane];
        float ks = float(k_s_cache[vec_idx]);
        float dot_k = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float kv = float((kb >> (j * 4)) & 0xFu) - 7.5f;
            dot_k = fma(qd[j], kv, dot_k);
        }
        float sc = simd_sum(dot_k) * (ks * 0.0625f);

        float nm = max(m_max, sc);
        float alpha = exp(m_max - nm);
        float p = exp(sc - nm);
        uint vb = v_q_u32[vec_idx * 32ul + lane];
        float p_vs = p * float(v_s_cache[vec_idx]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vv = float((vb >> (j * 4)) & 0xFu) - 7.5f;
            acc[j] = fma(p_vs, vv, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = nm;
    }
    float inv_l = 1.0f / max(l_sum, 1e-6f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float gv = float(gate[q_base + uint(j)]);
        float sig_g = 1.0f / (1.0f + exp(-gv));
        out[q_base + uint(j)] = half(acc[j] * inv_l * sig_g);
    }
}

// ============================================================================
// 256-Expert MoE Kernels (Router + VQ15/VQ2 + SwiGLU + Combine + Argmax)
// ============================================================================
// 1 simdgroup (32 threads, 8 experts/lane) -> ZERO barriers, 32x parallel exp & topk!
kernel void moe_topk8_router_kernel(
    device const float* logits [[buffer(0)]],
    device int* topk_ids [[buffer(1)]],
    device float* topk_w [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]]) {
    device const float* lg = logits + lane * 8u;
    float v[8];
    float lmx = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = lg[j]; lmx = max(lmx, v[j]); }
    float mx = simd_max(lmx);
    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = exp(v[j] - mx); lsum += v[j]; }
    float sum_all = simd_sum(lsum);
    float inv_all = 1.0f / max(sum_all, 1e-12f);

    float top_w[Q4_TOPK];
    float sum_top = 0.0f;
    #pragma unroll
    for (int k = 0; k < Q4_TOPK; ++k) {
        float bv = -1.0f; int bi = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (v[j] > bv) { bv = v[j]; bi = int(lane * 8u) + j; }
        }
        float gbv = simd_max(bv);
        int gbi = simd_min((bv == gbv) ? bi : 999);
        if (lane == 0u) {
            topk_ids[k] = gbi;
            top_w[k] = gbv * inv_all;
            sum_top += top_w[k];
        }
        if (int(lane) == (gbi >> 3)) {
            int r = gbi & 7;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j == r) v[j] = -2.0f;
        }
    }
    if (lane == 0u) {
        float inv_top = 1.0f / max(sum_top, 1e-8f);
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; ++k) topk_w[k] = top_w[k] * inv_top;
    }
}

// Dedicated zero-TG-memory 16-lane half-warp MoE VQ15 GEMV for K=512 (moe_dn):
// 2 rows/half-warp = 4 rows/simdgroup, 32 rows/TG, direct constant cb8_h4, 100% lane util!
kernel void moe_vq15_h4_k512_kernel(
    device const int* topk_ids [[buffer(0)]],
    device const half* scales_all [[buffer(1)]],
    device const uint* base_all [[buffer(2)]],
    device const ushort* sym_all [[buffer(3)]],
    constant half4* cb8_h4 [[buffer(4)]],
    device const half4* x_h4_all [[buffer(5)]],
    device half* out_all [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    device const uchar* s0_u8_all [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int slot = int(gid.y);
    int expert = topk_ids[slot];
    int row0 = ((int(gid.x) * 8 + int(warp)) * 2 + int(lane >> 4)) * 2;
    if (row0 >= p.M) return;

    int idx = int(lane & 15u);
    ulong g_row0 = ulong(expert) * ulong(p.M) + ulong(row0);
    device const half* rs0 = scales_all + g_row0 * 4ul;
    device const uchar* rsu0 = s0_u8_all + g_row0 * 4ul;
    float bmax_f = U8S ? (float(scales_all[g_row0 >> 4]) * (1.0f / 255.0f)) : 1.0f;
    device const uint* rb0 = base_all + g_row0 * 16ul;
    device const ushort* ry0 = sym_all + g_row0 * 16ul;
    device const half4* x4 = p.per_slot_x ? (x_h4_all + ulong(slot) * 128ul) : x_h4_all;
    device half* dst = out_all + ulong(slot) * ulong(p.M);

    half4 xs[8] = {
        x4[idx * 8 + 0], x4[idx * 8 + 1], x4[idx * 8 + 2], x4[idx * 8 + 3],
        x4[idx * 8 + 4], x4[idx * 8 + 5], x4[idx * 8 + 6], x4[idx * 8 + 7]
    };
    uint b4_0 = rb0[idx];
    ushort y4_0 = ry0[idx];
    half4 h0 = half4(0.0h);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ushort4 ml0, mh0;
        uint c0 = ((b4_0 >> (k * 8)) & 255u) * 2u;
        h8_sign_masks_f16((y4_0 >> (k * 4)) & 15u, ml0, mh0);
        h0 = fma(flip_h4(cb8_h4[c0 + 0], ml0), xs[2 * k + 0], h0);
        h0 = fma(flip_h4(cb8_h4[c0 + 1], mh0), xs[2 * k + 1], h0);
    }
    float acc0 = (U8S ? float(rsu0[idx >> 2]) : float(rs0[idx >> 2])) * h4_sum(h0);
    acc0 += simd_shuffle_xor(acc0, 8); acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2); acc0 += simd_shuffle_xor(acc0, 1);
    if (idx == 0) dst[row0] = half(U8S ? (acc0 * bmax_f) : acc0);

    if (row0 + 1 < p.M) {
        uint b4_1 = rb0[16 + idx];
        ushort y4_1 = ry0[16 + idx];
        half4 h1 = half4(0.0h);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            ushort4 ml1, mh1;
            uint c1 = ((b4_1 >> (k * 8)) & 255u) * 2u;
            h8_sign_masks_f16((y4_1 >> (k * 4)) & 15u, ml1, mh1);
            h1 = fma(flip_h4(cb8_h4[c1 + 0], ml1), xs[2 * k + 0], h1);
            h1 = fma(flip_h4(cb8_h4[c1 + 1], mh1), xs[2 * k + 1], h1);
        }
        float acc1 = (U8S ? float(rsu0[4 + (idx >> 2)]) : float(rs0[4 + (idx >> 2)])) * h4_sum(h1);
        acc1 += simd_shuffle_xor(acc1, 8); acc1 += simd_shuffle_xor(acc1, 4);
        acc1 += simd_shuffle_xor(acc1, 2); acc1 += simd_shuffle_xor(acc1, 1);
        if (idx == 0) dst[row0 + 1] = half(U8S ? (acc1 * bmax_f) : acc1);
    }
}

// Dedicated 2-row/simdgroup MoE VQ15 GEMV for K=2048 (moe_gu): sm_cb[512] + xs[8] -> 2.45 ms on M4 Pro!
kernel void moe_vq15_h4_kernel(
    device const int* topk_ids [[buffer(0)]],
    device const half* scales_all [[buffer(1)]],
    device const uint* base_all [[buffer(2)]],
    device const ushort* sym_all [[buffer(3)]],
    device const half4* cb8_h4 [[buffer(4)]],
    device const half4* x_h4_all [[buffer(5)]],
    device half* out_all [[buffer(6)]],
    constant GemvParams& p [[buffer(7)]],
    device const uchar* s0_u8_all [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[512];
    sm_cb[tid * 2 + 0] = cb8_h4[tid * 2 + 0];
    sm_cb[tid * 2 + 1] = cb8_h4[tid * 2 + 1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = int(gid.y);
    int expert = topk_ids[slot];
    int row0 = (int(gid.x) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;

    int n_u32 = p.K >> 5, n_groups = p.K >> 7;
    ulong g_row0 = ulong(expert) * ulong(p.M) + ulong(row0);
    device const half* rs0 = scales_all + g_row0 * ulong(n_groups);
    device const uchar* rsu0 = s0_u8_all + g_row0 * ulong(n_groups);
    float bmax_f = U8S ? (float(scales_all[g_row0 >> 4]) * (1.0f / 255.0f)) : 1.0f;
    device const uint* rb0 = base_all + g_row0 * ulong(n_u32);
    device const ushort* ry0 = sym_all + g_row0 * ulong(n_u32);
    device const half4* x4 = p.per_slot_x ? (x_h4_all + ulong(slot) * ulong(p.K >> 2)) : x_h4_all;
    device half* dst = out_all + ulong(slot) * ulong(p.M);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 xs[8] = {
            x4[idx * 8 + 0], x4[idx * 8 + 1], x4[idx * 8 + 2], x4[idx * 8 + 3],
            x4[idx * 8 + 4], x4[idx * 8 + 5], x4[idx * 8 + 6], x4[idx * 8 + 7]
        };
        uint b4_0 = rb0[idx];
        ushort y4_0 = ry0[idx];
        uint b4_1 = rb0[n_u32 + idx];
        ushort y4_1 = ry0[n_u32 + idx];

        half4 h0 = half4(0.0h), h1 = half4(0.0h);
        for (int k = 0; k < 4; ++k) {
            ushort4 ml0, mh0, ml1, mh1;
            uint c0 = ((b4_0 >> (k * 8)) & 255u) * 2u;
            h8_sign_masks_f16((y4_0 >> (k * 4)) & 15u, ml0, mh0);
            h0 = fma(flip_h4(sm_cb[c0 + 0], ml0), xs[2 * k + 0], h0);
            h0 = fma(flip_h4(sm_cb[c0 + 1], mh0), xs[2 * k + 1], h0);

            uint c1 = ((b4_1 >> (k * 8)) & 255u) * 2u;
            h8_sign_masks_f16((y4_1 >> (k * 4)) & 15u, ml1, mh1);
            h1 = fma(flip_h4(sm_cb[c1 + 0], ml1), xs[2 * k + 0], h1);
            h1 = fma(flip_h4(sm_cb[c1 + 1], mh1), xs[2 * k + 1], h1);
        }
        acc0 = fma(U8S ? float(rsu0[idx >> 2]) : float(rs0[idx >> 2]), h4_sum(h0), acc0);
        acc1 = fma(U8S ? float(rsu0[n_groups + (idx >> 2)]) : float(rs0[n_groups + (idx >> 2)]), h4_sum(h1), acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        dst[row0] = half(U8S ? (acc0 * bmax_f) : acc0);
        if (row0 + 1 < p.M) dst[row0 + 1] = half(U8S ? (acc1 * bmax_f) : acc1);
    }
}

kernel void moe_vq2_h4_kernel(
    device const int* topk_ids [[buffer(0)]],
    device const half* scales_all [[buffer(1)]],
    device const uint* idx_all [[buffer(2)]],
    device const half4* cb4_h4 [[buffer(3)]],
    device const half4* x_h4_all [[buffer(4)]],
    device half* out_all [[buffer(5)]],
    constant GemvParams& p [[buffer(6)]],
    device const uchar* s0_u8_all [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = int(gid.y);
    int expert = topk_ids[slot];
    int row0 = (int(gid.x) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;

    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    ulong g_row0 = ulong(expert) * ulong(p.M) + ulong(row0);
    device const half* rs0 = scales_all + g_row0 * ulong(n_groups);
    device const uchar* rsu0 = s0_u8_all + g_row0 * ulong(n_groups);
    float bmax_f = U8S ? (float(scales_all[g_row0 >> 4]) * (1.0f / 255.0f)) : 1.0f;
    device const uint* ri0 = idx_all + g_row0 * ulong(n_u32);
    device const half4* x4 = p.per_slot_x ? (x_h4_all + ulong(slot) * ulong(p.K >> 2)) : x_h4_all;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 x0 = x4[idx * 4 + 0], x1 = x4[idx * 4 + 1];
        half4 x2 = x4[idx * 4 + 2], x3 = x4[idx * 4 + 3];
        int g = idx >> 3;
        uint q0 = ri0[idx], q1 = ri0[n_u32 + idx];
        half4 d0 = fma(sm_cb[q0 & 255u], x0, fma(sm_cb[(q0 >> 8) & 255u], x1,
                   fma(sm_cb[(q0 >> 16) & 255u], x2, sm_cb[q0 >> 24] * x3)));
        half4 d1 = fma(sm_cb[q1 & 255u], x0, fma(sm_cb[(q1 >> 8) & 255u], x1,
                   fma(sm_cb[(q1 >> 16) & 255u], x2, sm_cb[q1 >> 24] * x3)));
        acc0 = fma(U8S ? float(rsu0[g]) : float(rs0[g]), h4_sum(d0), acc0);
        acc1 = fma(U8S ? float(rsu0[n_groups + g]) : float(rs0[n_groups + g]), h4_sum(d1), acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        device half* dst = out_all + ulong(slot) * ulong(p.M);
        dst[row0] = half(U8S ? (acc0 * bmax_f) : acc0);
        if (row0 + 1 < p.M) dst[row0 + 1] = half(U8S ? (acc1 * bmax_f) : acc1);
    }
}

// Top-8 MoE VQ4 (2 sub-codebooks per 8 weights) GEMV for RCO high-precision
// routed experts: same layout as vq4_h4_gemv_h_kernel + moe_vq2_h4_kernel.
kernel void moe_vq4_h4_kernel(
    device const int* topk_ids [[buffer(0)]],
    device const half* s0_all [[buffer(1)]],
    device const half* s1_all [[buffer(2)]],
    device const uint* i0_all [[buffer(3)]],
    device const uint* i1_all [[buffer(4)]],
    device const half4* cb4_h4 [[buffer(5)]],
    device const half4* x_h4_all [[buffer(6)]],
    device half* out_all [[buffer(7)]],
    constant GemvParams& p [[buffer(8)]],
    device const uchar* s0_u8_all [[buffer(9)]],
    device const uchar* s1_u8_all [[buffer(10)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_cb[256];
    sm_cb[tid] = cb4_h4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = int(gid.y);
    int expert = topk_ids[slot];
    int row0 = (int(gid.x) * 8 + int(warp)) * 2;
    if (row0 >= p.M) return;

    int n_u32 = p.K >> 4, n_groups = p.K >> 7;
    ulong g_row0 = ulong(expert) * ulong(p.M) + ulong(row0);
    device const half* rs0 = s0_all + g_row0 * ulong(n_groups);
    device const half* rs1 = s1_all + g_row0 * ulong(n_groups);
    device const uchar* rsu0 = s0_u8_all + g_row0 * ulong(n_groups);
    device const uchar* rsu1 = s1_u8_all + g_row0 * ulong(n_groups);
    float bm0 = U8S ? (float(s0_all[g_row0 >> 4]) * (1.0f / 255.0f)) : 1.0f;
    float bm1 = U8S ? (float(s1_all[g_row0 >> 4]) * (1.0f / 255.0f)) : 1.0f;
    device const uint* ri0 = i0_all + g_row0 * ulong(n_u32);
    device const uint* ri1 = i1_all + g_row0 * ulong(n_u32);
    device const half4* x4 = p.per_slot_x ? (x_h4_all + ulong(slot) * ulong(p.K >> 2)) : x_h4_all;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = int(lane); idx < n_u32; idx += 32) {
        half4 x0 = x4[idx * 4 + 0], x1 = x4[idx * 4 + 1];
        half4 x2 = x4[idx * 4 + 2], x3 = x4[idx * 4 + 3];
        int g = idx >> 3;

        uint q0a = ri0[idx], q1a = ri1[idx];
        half4 d0a = fma(sm_cb[q0a & 255u], x0, fma(sm_cb[(q0a >> 8) & 255u], x1,
                    fma(sm_cb[(q0a >> 16) & 255u], x2, sm_cb[q0a >> 24] * x3)));
        half4 d1a = fma(sm_cb[q1a & 255u], x0, fma(sm_cb[(q1a >> 8) & 255u], x1,
                    fma(sm_cb[(q1a >> 16) & 255u], x2, sm_cb[q1a >> 24] * x3)));
        float s0a = U8S ? (float(rsu0[g]) * bm0) : float(rs0[g]);
        float s1a = U8S ? (float(rsu1[g]) * bm1) : float(rs1[g]);
        acc0 = fma(s0a, h4_sum(d0a), fma(s1a, h4_sum(d1a), acc0));

        if (row0 + 1 < p.M) {
            uint q0b = ri0[n_u32 + idx], q1b = ri1[n_u32 + idx];
            half4 d0b = fma(sm_cb[q0b & 255u], x0, fma(sm_cb[(q0b >> 8) & 255u], x1,
                        fma(sm_cb[(q0b >> 16) & 255u], x2, sm_cb[q0b >> 24] * x3)));
            half4 d1b = fma(sm_cb[q1b & 255u], x0, fma(sm_cb[(q1b >> 8) & 255u], x1,
                        fma(sm_cb[(q1b >> 16) & 255u], x2, sm_cb[q1b >> 24] * x3)));
            float s0b = U8S ? (float(rsu0[n_groups + g]) * bm0) : float(rs0[n_groups + g]);
            float s1b = U8S ? (float(rsu1[n_groups + g]) * bm1) : float(rs1[n_groups + g]);
            acc1 = fma(s0b, h4_sum(d0b), fma(s1b, h4_sum(d1b), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        device half* dst = out_all + ulong(slot) * ulong(p.M);
        dst[row0] = half(acc0);
        if (row0 + 1 < p.M) dst[row0 + 1] = half(acc1);
    }
}

kernel void moe_swiglu_rht256_h4_kernel(
    device const half* exp_gu [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device half4* out_h4 [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint blk = gid.x;
    uint slot = gid.y;
    device const half* gu = exp_gu + slot * (2 * Q4_MOE_I);
    uint base = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = float(gu[base + j]);
        float u = float(gu[Q4_MOE_I + base + j]);
        v[j] = (g / (1.0f + exp(-g))) * u * signs[lane * 8 + j];
    }
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4, slot * 2 + blk);
}

kernel void shared_swiglu_rht256_h4_kernel(
    device const half* sh_g [[buffer(0)]],
    device const half* sh_u [[buffer(1)]],
    device const float* signs [[buffer(2)]],
    device half4* out_h4 [[buffer(3)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint base = blk * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = float(sh_g[base + j]);
        float u = float(sh_u[base + j]);
        v[j] = (g / (1.0f + exp(-g))) * u * signs[lane * 8 + j];
    }
    fwht256_8(v, lane);
    store_block_h4(v, lane, out_h4, blk);
}

kernel void moe_combine_hc_add_kernel(
    device const half* exp_out [[buffer(0)]],
    device const float* topk_w [[buffer(1)]],
    device const half* sh_out [[buffer(2)]],
    device const float* sh_gate_logit [[buffer(3)]],
    device const float* inj [[buffer(4)]],
    device half* hc [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < Q4_TOPK; ++k) acc = fma(topk_w[k], float(exp_out[k * Q4_H + i]), acc);
    float sg = 1.0f / (1.0f + exp(-(*sh_gate_logit)));
    float yv = float(half(fma(sg, float(sh_out[i]), acc)));
    #pragma unroll
    for (int s = 0; s < Q4_HC; ++s) {
        hc[s * Q4_H + i] = half(fma(yv, inj[s], float(hc[s * Q4_H + i])));
    }
}

kernel void moe_combine_kernel(
    device const half* exp_out [[buffer(0)]],
    device const float* topk_w [[buffer(1)]],
    device const half* sh_out [[buffer(2)]],
    device const float* sh_gate_logit [[buffer(3)]],
    device half* out_y [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= uint(Q4_H)) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < Q4_TOPK; ++k) acc = fma(topk_w[k], float(exp_out[k * Q4_H + i]), acc);
    float sg = 1.0f / (1.0f + exp(-(*sh_gate_logit)));
    out_y[i] = half(fma(sg, float(sh_out[i]), acc));
}

// 2-stage parallel argmax across Q4_ARGMAX_TGS=64 TGs (16384 threads -> ~10x faster on V=248320!)
kernel void argmax_stage1_kernel(
    device const float* logits [[buffer(0)]],
    device float* block_val [[buffer(1)]],
    device int* block_idx [[buffer(2)]],
    constant int& V [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    int stride = Q4_ARGMAX_TGS * 256;
    float bv = -1e30f; int bi = 0;
    for (int i = int(gid) * 256 + int(tid); i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    float wmax = simd_max(bv);
    int widx = simd_min((bv == wmax) ? bi : 0x7fffffff);
    if (lane == 0u) { sm_v[warp] = wmax; sm_i[warp] = widx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sm_v[0]; int fi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) { fv = sm_v[w]; fi = sm_i[w]; }
        }
        block_val[gid] = fv;
        block_idx[gid] = fi;
    }
}

kernel void argmax_stage2_kernel(
    device const float* block_val [[buffer(0)]],
    device const int* block_idx [[buffer(1)]],
    device int* out_id [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_v[2];
    threadgroup int sm_i[2];
    float bv = block_val[tid];
    int bi = block_idx[tid];
    float wmax = simd_max(bv);
    int widx = simd_min((bv == wmax) ? bi : 0x7fffffff);
    if (lane == 0u) { sm_v[warp] = wmax; sm_i[warp] = widx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        *out_id = (sm_v[1] > sm_v[0] || (sm_v[1] == sm_v[0] && sm_i[1] < sm_i[0])) ? sm_i[1] : sm_i[0];
    }
}

kernel void argmax_kernel(
    device const float* logits [[buffer(0)]],
    device int* out_id [[buffer(1)]],
    constant int& V [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_v[256];
    threadgroup int sm_i[256];
    float bv = -1e30f; int bi = 0;
    for (int i = int(tid); i < V; i += 256) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sm_v[tid] = bv; sm_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_v[tid + s] > sm_v[tid]) {
            sm_v[tid] = sm_v[tid + s]; sm_i[tid] = sm_i[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) *out_id = sm_i[0];
}

// ============================================================================
// Vision Encoder Metal Shaders (Qwen4 27-layer INT8 ViT)
// ============================================================================
struct VisLnParams { int N; int D; float eps; };
struct VisLinParams { int N; int M; int K; int act_mode; int add_res; };
struct VisPeParams { int N; int D; int K; };
struct VisAttnParams { int N; int H; int Dh; float scale; };

kernel void vis_layernorm_kernel(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VisLnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (int(row) >= p.N) return;
    threadgroup float red[8];
    threadgroup float s_mean_a[1], s_inv_a[1];
    device const float* xr = x + ulong(row) * ulong(p.D);
    device float* yr = out + ulong(row) * ulong(p.D);

    float sum = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) sum += xr[i];
    sum = simd_sum(sum);
    if (lane == 0) red[warp] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) s_mean_a[0] = (red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean_a[0], var = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) { float d = xr[i] - mean; var += d * d; }
    var = simd_sum(var);
    if (lane == 0) red[warp] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) s_inv_a[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_inv_a[0];
    for (int i = int(tid); i < p.D; i += 256) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

kernel void vis_patch_pos_embed_kernel(
    device const float* patches [[buffer(0)]],
    device const half* pe_w [[buffer(1)]],
    device const float* pe_b [[buffer(2)]],
    device const half* pos_emb [[buffer(3)]],
    device const int* pos_idx [[buffer(4)]],
    device const float* pos_w [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant VisPeParams& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row = int(gid.y);
    int col = int(gid.x) * 8 + int(warp);
    if (row >= p.N || col >= p.D) return;
    device const float* xr = patches + ulong(row) * ulong(p.K);
    device const half* wr = pe_w + ulong(col) * ulong(p.K);
    float acc = 0.0f;
    for (int i = int(lane); i < p.K; i += 32) acc = fma(xr[i], float(wr[i]), acc);
    acc = simd_sum(acc);
    if (lane == 0) {
        float pos = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int pidx = pos_idx[row * 4 + k];
            pos = fma(pos_w[row * 4 + k], float(pos_emb[ulong(pidx) * ulong(p.D) + ulong(col)]), pos);
        }
        out[ulong(row) * ulong(p.D) + ulong(col)] = acc + pe_b[col] + pos;
    }
}

kernel void vis_linear_i8_kernel(
    device const float* X [[buffer(0)]],
    device const char4* Wq [[buffer(1)]],
    device const half* Ws [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant VisLinParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row = int(gid.y);
    int col = int(gid.x) * 8 + int(warp);
    if (row >= p.N || col >= p.M) return;
    int k4 = p.K >> 2;
    device const float4* x4 = (device const float4*)(X + ulong(row) * ulong(p.K));
    device const char4* w4 = Wq + ulong(col) * ulong(k4);
    float acc = 0.0f;
    for (int i = int(lane); i < k4; i += 32) {
        float4 xv = x4[i]; char4 wv = w4[i];
        acc = fma(xv.x, float(wv.x), acc);
        acc = fma(xv.y, float(wv.y), acc);
        acc = fma(xv.z, float(wv.z), acc);
        acc = fma(xv.w, float(wv.w), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float v = acc * float(Ws[col]) + bias[col];
        if (p.act_mode == 1) {
            float c = 0.7978845608f * (v + 0.044715f * v * v * v);
            v = 0.5f * v * (1.0f + tanh(c));
        } else if (p.act_mode == 2) {
            // Fast accurate GELU (Abramowitz-Stegun erf approximation)
            float x = abs(v) * 0.7071067812f;
            float t = 1.0f / (1.0f + 0.3275911f * x);
            float e = 1.0f - (((((1.061405429f*t - 1.453152027f)*t) + 1.421413741f)*t - 0.284496736f)*t + 0.254829592f)*t * exp(-x*x);
            float erf_v = (v >= 0.0f) ? e : -e;
            v = 0.5f * v * (1.0f + erf_v);
        }
        ulong idx = ulong(row) * ulong(p.M) + ulong(col);
        if (p.add_res) Y[idx] += v; else Y[idx] = v;
    }
}

kernel void vis_rope_qkv_kernel(
    device float* qkv [[buffer(0)]],
    device const float* cos_t [[buffer(1)]],
    device const float* sin_t [[buffer(2)]],
    constant VisAttnParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    int half_d = p.Dh >> 1;
    int total = p.N * p.H * half_d;
    if (int(idx) >= total) return;
    int d = int(idx) % half_d;
    int tmp = int(idx) / half_d;
    int h = tmp % p.H;
    int n = tmp / p.H;
    float c0 = cos_t[n * p.Dh + d], s0 = sin_t[n * p.Dh + d];
    float c1 = cos_t[n * p.Dh + d + half_d], s1 = sin_t[n * p.Dh + d + half_d];
    for (int qk = 0; qk < 2; ++qk) {
        device float* ptr = qkv + (ulong(n) * 3ul + ulong(qk)) * ulong(p.H * p.Dh) + ulong(h * p.Dh);
        float x0 = ptr[d], x1 = ptr[d + half_d];
        ptr[d] = x0 * c0 - x1 * s0;
        ptr[d + half_d] = x1 * c1 + x0 * s1;
    }
}

kernel void vis_bidir_attn_kernel(
    device const float* qkv [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant VisAttnParams& p [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int n = int(gid.x), h = int(gid.y);
    if (n >= p.N || h >= p.H) return;
    threadgroup float sq[72], red[4];
    if (int(d) < p.Dh) sq[d] = qkv[(ulong(n) * 3ul + 0ul) * ulong(p.H * p.Dh) + ulong(h * p.Dh) + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;
    for (int j = 0; j < p.N; ++j) {
        device const float* kj = qkv + (ulong(j) * 3ul + 1ul) * ulong(p.H * p.Dh) + ulong(h * p.Dh);
        float prod = (int(d) < p.Dh) ? (sq[d] * kj[d]) : 0.0f;
        prod = simd_sum(prod);
        if (lane == 0) red[warp] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = (red[0] + red[1] + red[2] + red[3]) * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_new = max(m_max, dot);
        float alpha = exp(m_max - m_new);
        float beta = exp(dot - m_new);
        l_sum = l_sum * alpha + beta;
        if (int(d) < p.Dh) {
            float vj = qkv[(ulong(j) * 3ul + 2ul) * ulong(p.H * p.Dh) + ulong(h * p.Dh) + d];
            acc = acc * alpha + beta * vj;
        }
        m_max = m_new;
    }
    if (int(d) < p.Dh) out[ulong(n) * ulong(p.H * p.Dh) + ulong(h * p.Dh) + d] = acc / max(l_sum, 1e-6f);
}

kernel void vis_f32_to_f16_kernel(
    device const float* in [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant int& total [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (int(i) < total) out[i] = half(in[i]);
}
