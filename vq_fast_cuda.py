"""Fused CUDA kernels for VortexQ VQ1.5 (WHT-8), VQ2, VQ4, and VQ6 compression.

Replaces brute-force PyTorch [N, 4096] matmul+argmin with zero-temp-memory
shared-memory + register-resident kernels (~100-200x faster on T4/L4/A100/Blackwell)
while producing bit-identical packed layouts matching v7_mixed.inc.
"""
from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float halfwarp_sum16(unsigned mask, float v) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

// Each block has 128 threads = 8 half-warps (8 groups of 128 elements).
// Within each half-warp (16 threads), lane16 owns 1 8D subvector (8 floats).
__global__ void vq15_quantize_kernel(
    const float* __restrict__ w_rot,  // [total_groups, 128]
    const float* __restrict__ cb8,    // [256, 8]
    const float* __restrict__ cb8_n2, // [256]
    int total_groups,
    __half* __restrict__ s_out,       // [total_groups]
    uint8_t* __restrict__ b_out,      // [total_groups, 16]
    uint8_t* __restrict__ y_out,      // [total_groups, 8]
    double* __restrict__ err_acc      // [1]
) {
    __shared__ float sm_cb8[256 * 8];
    __shared__ float sm_n2[256];
    for (int i = threadIdx.x; i < 256 * 8; i += blockDim.x) sm_cb8[i] = cb8[i];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sm_n2[i] = cb8_n2[i];
    __syncthreads();

    int hw_in_blk = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    int g_idx = blockIdx.x * (blockDim.x >> 4) + hw_in_blk;
    if (g_idx >= total_groups) return;

    const float* wp = w_rot + (size_t)g_idx * 128 + lane16 * 8;
    float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
    float w4 = wp[4], w5 = wp[5], w6 = wp[6], w7 = wp[7];

    float w_sq = w0*w0 + w1*w1 + w2*w2 + w3*w3 + w4*w4 + w5*w5 + w6*w6 + w7*w7;
    float sc = sqrtf(halfwarp_sum16(hw_mask, w_sq) * (1.0f / 128.0f));
    if (sc < 1e-6f) sc = 1e-6f;

    int best_k = 0;
    int best_s = 0;

    for (int it = 0; it < 2; ++it) {
        float inv_sc = 1.0f / sc;
        float v0 = w0 * inv_sc, v1 = w1 * inv_sc, v2 = w2 * inv_sc, v3 = w3 * inv_sc;
        float v4 = w4 * inv_sc, v5 = w5 * inv_sc, v6 = w6 * inv_sc, v7 = w7 * inv_sc;

        float best_score = 1e30f;
        best_k = 0;
        best_s = 0;

        #pragma unroll 4
        for (int k = 0; k < 256; ++k) {
            const float* c = sm_cb8 + k * 8;
            float p0 = v0 * c[0], p1 = v1 * c[1], p2 = v2 * c[2], p3 = v3 * c[3];
            float p4 = v4 * c[4], p5 = v5 * c[5], p6 = v6 * c[6], p7 = v7 * c[7];

            // Exact 8-point Walsh-Hadamard transform (24 adds/subs) for all 16 +/-H_8 symmetries
            float a0 = p0 + p1, a1 = p0 - p1;
            float a2 = p2 + p3, a3 = p2 - p3;
            float a4 = p4 + p5, a5 = p4 - p5;
            float a6 = p6 + p7, a7 = p6 - p7;

            float b0 = a0 + a2, b2 = a0 - a2;
            float b1 = a1 + a3, b3 = a1 - a3;
            float b4 = a4 + a6, b6 = a4 - a6;
            float b5 = a5 + a7, b7 = a5 - a7;

            float h0 = b0 + b4, h4 = b0 - b4;
            float h1 = b1 + b5, h5 = b1 - b5;
            float h2 = b2 + b6, h6 = b2 - b6;
            float h3 = b3 + b7, h7 = b3 - b7;

            float max_abs = fabsf(h0); int br = 0; float bh = h0;
            float t;
            t = fabsf(h1); if (t > max_abs) { max_abs = t; br = 1; bh = h1; }
            t = fabsf(h2); if (t > max_abs) { max_abs = t; br = 2; bh = h2; }
            t = fabsf(h3); if (t > max_abs) { max_abs = t; br = 3; bh = h3; }
            t = fabsf(h4); if (t > max_abs) { max_abs = t; br = 4; bh = h4; }
            t = fabsf(h5); if (t > max_abs) { max_abs = t; br = 5; bh = h5; }
            t = fabsf(h6); if (t > max_abs) { max_abs = t; br = 6; bh = h6; }
            t = fabsf(h7); if (t > max_abs) { max_abs = t; br = 7; bh = h7; }

            float score = sm_n2[k] - 2.0f * max_abs;
            if (score < best_score) {
                best_score = score;
                best_k = k;
                best_s = (bh >= 0.0f) ? br : (br + 8);
            }
        }

        // Reconstruct chosen signed centroid to update optimal group scale
        const float* ck = sm_cb8 + best_k * 8;
        int r = best_s & 7;
        float neg = (best_s >= 8) ? -1.0f : 1.0f;
        float q0 = ck[0] * neg;
        float q1 = ck[1] * ((r & 1) ? -neg : neg);
        float q2 = ck[2] * ((r & 2) ? -neg : neg);
        float q3 = ck[3] * (((__popc(r & 3)) & 1) ? -neg : neg);
        float q4 = ck[4] * ((r & 4) ? -neg : neg);
        float q5 = ck[5] * (((__popc(r & 5)) & 1) ? -neg : neg);
        float q6 = ck[6] * (((__popc(r & 6)) & 1) ? -neg : neg);
        float q7 = ck[7] * (((__popc(r & 7)) & 1) ? -neg : neg);

        float num = w0*q0 + w1*q1 + w2*q2 + w3*q3 + w4*q4 + w5*q5 + w6*q6 + w7*q7;
        float den = sm_n2[best_k];
        float tot_num = halfwarp_sum16(hw_mask, num);
        float tot_den = halfwarp_sum16(hw_mask, den);
        sc = tot_num / fmaxf(tot_den, 1e-6f);
        if (sc < 1e-6f) sc = 1e-6f;
    }

    __half sc_h = __float2half(sc);
    float sc_f = __half2float(sc_h);

    if (lane16 == 0) {
        s_out[g_idx] = sc_h;
    }
    b_out[(size_t)g_idx * 16 + lane16] = (uint8_t)best_k;
    int pair_s = __shfl_xor_sync(hw_mask, best_s, 1);
    if ((lane16 & 1) == 0) {
        y_out[(size_t)g_idx * 8 + (lane16 >> 1)] = (uint8_t)((best_s & 15) | ((pair_s & 15) << 4));
    }

    // Residual energy for SNR reporting
    const float* ck = sm_cb8 + best_k * 8;
    int r = best_s & 7;
    float neg = (best_s >= 8) ? -1.0f : 1.0f;
    float d0 = w0 - ck[0] * neg * sc_f;
    float d1 = w1 - ck[1] * ((r & 1) ? -neg : neg) * sc_f;
    float d2 = w2 - ck[2] * ((r & 2) ? -neg : neg) * sc_f;
    float d3 = w3 - ck[3] * (((__popc(r & 3)) & 1) ? -neg : neg) * sc_f;
    float d4 = w4 - ck[4] * ((r & 4) ? -neg : neg) * sc_f;
    float d5 = w5 - ck[5] * (((__popc(r & 5)) & 1) ? -neg : neg) * sc_f;
    float d6 = w6 - ck[6] * (((__popc(r & 6)) & 1) ? -neg : neg) * sc_f;
    float d7 = w7 - ck[7] * (((__popc(r & 7)) & 1) ? -neg : neg) * sc_f;
    float esq = halfwarp_sum16(hw_mask, d0*d0 + d1*d1 + d2*d2 + d3*d3 + d4*d4 + d5*d5 + d6*d6 + d7*d7);
    if (lane16 == 0) {
        atomicAdd(err_acc, (double)esq);
    }
}

// Each block has 128 threads = 4 warps (4 groups of 128 elements).
// Within each warp (32 threads), lane owns 1 4D subvector (4 floats).
// Supports VQ2 (n_stages=1, refine=3), VQ4 (n_stages=2, refine=2), VQ6 (n_stages=3, refine=2).
__global__ void vq4d_quantize_kernel(
    const float* __restrict__ w_rot,  // [total_groups, 128]
    const float* __restrict__ cb4,    // [256, 4]
    const float* __restrict__ cb4_n2, // [256]
    int total_groups,
    int n_stages,
    int refine_steps,
    __half* __restrict__ s_out,       // [n_stages, total_groups]
    uint8_t* __restrict__ i_out,      // [n_stages, total_groups, 32]
    double* __restrict__ err_acc      // [1]
) {
    __shared__ float sm_cb4[256 * 4];
    __shared__ float sm_n2[256];
    for (int i = threadIdx.x; i < 256 * 4; i += blockDim.x) sm_cb4[i] = cb4[i];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sm_n2[i] = cb4_n2[i];
    __syncthreads();

    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_idx = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (g_idx >= total_groups) return;

    const float* wp = w_rot + (size_t)g_idx * 128 + lane * 4;
    float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];

    for (int st = 0; st < n_stages; ++st) {
        float w_sq = w0*w0 + w1*w1 + w2*w2 + w3*w3;
        float sc = sqrtf(warp_sum32(w_sq) * (1.0f / 128.0f));
        if (sc < 1e-6f) sc = 1e-6f;
        int best_k = 0;

        for (int it = 0; it < refine_steps; ++it) {
            float inv_sc = 1.0f / sc;
            float v0 = w0 * inv_sc, v1 = w1 * inv_sc, v2 = w2 * inv_sc, v3 = w3 * inv_sc;
            float best_score = 1e30f;
            best_k = 0;

            #pragma unroll 4
            for (int k = 0; k < 256; ++k) {
                const float* c = sm_cb4 + k * 4;
                float dot = v0*c[0] + v1*c[1] + v2*c[2] + v3*c[3];
                float score = sm_n2[k] - 2.0f * dot;
                if (score < best_score) {
                    best_score = score;
                    best_k = k;
                }
            }

            const float* ck = sm_cb4 + best_k * 4;
            float num = w0*ck[0] + w1*ck[1] + w2*ck[2] + w3*ck[3];
            float den = sm_n2[best_k];
            sc = warp_sum32(num) / fmaxf(warp_sum32(den), 1e-6f);
            if (sc < 1e-6f) sc = 1e-6f;
        }

        __half sc_h = __float2half(sc);
        float sc_f = __half2float(sc_h);
        if (lane == 0) {
            s_out[(size_t)st * total_groups + g_idx] = sc_h;
        }
        i_out[((size_t)st * total_groups + g_idx) * 32 + lane] = (uint8_t)best_k;

        const float* ck = sm_cb4 + best_k * 4;
        w0 -= ck[0] * sc_f;
        w1 -= ck[1] * sc_f;
        w2 -= ck[2] * sc_f;
        w3 -= ck[3] * sc_f;
    }

    float esq = warp_sum32(w0*w0 + w1*w1 + w2*w2 + w3*w3);
    if (lane == 0) {
        atomicAdd(err_acc, (double)esq);
    }
}

std::vector<torch::Tensor> vq15_quantize_cuda(torch::Tensor w_rot, torch::Tensor cb8, torch::Tensor cb8_n2) {
    TORCH_CHECK(w_rot.is_cuda() && w_rot.is_contiguous(), "w_rot must be contiguous CUDA float32");
    int64_t R = w_rot.size(0);
    int64_t K = w_rot.size(1);
    int64_t ng = K / 128;
    int total_groups = (int)(R * ng);
    auto opts_h = torch::TensorOptions().dtype(torch::kFloat16).device(w_rot.device());
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(w_rot.device());
    auto s_out = torch::empty({R, ng}, opts_h);
    auto b_out = torch::empty({R, ng, 16}, opts_u8);
    auto y_out = torch::empty({R, ng, 8}, opts_u8);
    auto err_acc = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat64).device(w_rot.device()));
    int threads = 128;
    int groups_per_block = threads / 16;
    int blocks = (total_groups + groups_per_block - 1) / groups_per_block;
    vq15_quantize_kernel<<<blocks, threads>>>(
        w_rot.data_ptr<float>(),
        cb8.data_ptr<float>(),
        cb8_n2.data_ptr<float>(),
        total_groups,
        reinterpret_cast<__half*>(s_out.data_ptr<at::Half>()),
        b_out.data_ptr<uint8_t>(),
        y_out.data_ptr<uint8_t>(),
        err_acc.data_ptr<double>()
    );
    return {s_out, b_out, y_out, err_acc};
}

std::vector<torch::Tensor> vq4d_quantize_cuda(
    torch::Tensor w_rot, torch::Tensor cb4, torch::Tensor cb4_n2, int n_stages, int refine_steps
) {
    TORCH_CHECK(w_rot.is_cuda() && w_rot.is_contiguous(), "w_rot must be contiguous CUDA float32");
    int64_t R = w_rot.size(0);
    int64_t K = w_rot.size(1);
    int64_t ng = K / 128;
    int total_groups = (int)(R * ng);
    auto opts_h = torch::TensorOptions().dtype(torch::kFloat16).device(w_rot.device());
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(w_rot.device());
    auto s_out = torch::empty({n_stages, R, ng}, opts_h);
    auto i_out = torch::empty({n_stages, R, ng, 32}, opts_u8);
    auto err_acc = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat64).device(w_rot.device()));
    int threads = 128;
    int groups_per_block = threads / 32;
    int blocks = (total_groups + groups_per_block - 1) / groups_per_block;
    vq4d_quantize_kernel<<<blocks, threads>>>(
        w_rot.data_ptr<float>(),
        cb4.data_ptr<float>(),
        cb4_n2.data_ptr<float>(),
        total_groups,
        n_stages,
        refine_steps,
        reinterpret_cast<__half*>(s_out.data_ptr<at::Half>()),
        i_out.data_ptr<uint8_t>(),
        err_acc.data_ptr<double>()
    );
    return {s_out, i_out, err_acc};
}
"""

_CPP_DECL = r"""
std::vector<torch::Tensor> vq15_quantize_cuda(torch::Tensor w_rot, torch::Tensor cb8, torch::Tensor cb8_n2);
std::vector<torch::Tensor> vq4d_quantize_cuda(torch::Tensor w_rot, torch::Tensor cb4, torch::Tensor cb4_n2, int n_stages, int refine_steps);
"""

_MOD = None


def get_module():
    global _MOD
    if _MOD is None:
        _MOD = load_inline(
            name="vortexq_fast_vq_ext",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_SRC],
            functions=["vq15_quantize_cuda", "vq4d_quantize_cuda"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _MOD
