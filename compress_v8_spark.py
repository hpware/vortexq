#!/usr/bin/env python3
"""
VortexQ v8 Hybrid Compressor for NVIDIA DGX Spark (128 GB Unified Memory, sm_121)
=================================================================================
Runs ONE real BF16 forward calibration + Hessian Cholesky-LDLQ pass on Qwen4-35B-A3B
and emits the DGX Spark hybrid precision ladder in a single run (batched GPU):

  - Qwen4-35B-A3B-v8-spark-24gb.vxq (~24.8 GiB): BF16 embed + Q8 lm_head/dense + GEMQ(Q8/VQ6/VQ4) MoE
  - Qwen4-35B-A3B-v8-spark-40gb.vxq (~40.4 GiB): BF16 embed/lm_head/dense + GEMQ(BF16/Q8/VQ6) MoE
  - Qwen4-35B-A3B-v8-spark-64gb.vxq (~63.3 GiB): BF16 embed/lm_head/dense + GEMQ(BF16/Q8) MoE

(Optional: --profiles 9gb,15gb,24gb,40gb,64gb also builds v7-spark-9gb / v7-spark-15gb.)

Usage on Colab (H100/A100) or DGX Spark:
  python3 compress_v8_spark.py --out-dir ./models --profiles 24gb --hf-repo yuanhau/Qwen4-35B-A3B-VortexQ
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ["USE_KERNELS"] = "0"

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress as vxq

TYPE_Q8 = 7
TYPE_BF16 = 8

CALIB_TEXTS = [
    """def dijkstra(graph: dict[int, list[tuple[int, float]]], src: int) -> dict[int, float]:
    import heapq
    dist = {src: 0.0}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist
""",
    "The Fourier transform decomposes a function of time into its constituent frequencies. For a continuous function f(t), F(omega) = integral f(t) exp(-i omega t) dt. Parseval's theorem guarantees energy conservation between time and frequency domains.",
    "Theorem: Every bounded monotonic sequence of real numbers converges. Proof: Suppose {a_n} is monotonically increasing and bounded above. Let L = sup{a_n}. For every epsilon > 0, there exists N such that L - epsilon < a_N <= a_n <= L for all n >= N.",
    "SELECT u.id, u.email, COUNT(o.id) AS order_count, COALESCE(SUM(o.total_cents), 0) AS revenue FROM users u LEFT JOIN orders o ON o.user_id = u.id AND o.status = 'paid' GROUP BY u.id, u.email HAVING COUNT(o.id) >= 3 ORDER BY revenue DESC LIMIT 50;",
    "In CUDA, a warp consists of 32 threads executing in lockstep (SIMT). Coalesced global memory accesses allow a single 128-byte cache line transaction to serve all 32 threads simultaneously, while bank conflicts in shared memory serialize accesses across 32 banks.",
    "To solve the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0 = 1, a_1 = 4, form the characteristic polynomial r^2 - 3r + 2 = (r - 1)(r - 2) = 0. Thus a_n = A + B * 2^n. Solving A + B = 1 and A + 2B = 4 yields B = 3, A = -2, so a_n = 3 * 2^n - 2.",
    "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, k: int) -> int:\n        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n",
    "HTTP/2 multiplexes multiple request-response streams over a single TCP connection using binary framing, HPACK header compression, and stream prioritization, eliminating HTTP/1.1 head-of-line blocking at the application layer.",
    "The Karush-Kuhn-Tucker (KKT) conditions provide first-order necessary conditions for a solution in nonlinear programming to be optimal, assuming regularity conditions (constraint qualifications) hold: stationarity, primal feasibility, dual feasibility, and complementary slackness.",
    "In Rust, ownership ensures memory safety without garbage collection: each value has a single owner, values can be borrowed immutably multiple times or mutably once, and lifetimes prevent dangling references at compile time.",
    "Mixture-of-Experts (MoE) layers route each token to top-k experts via a learned gating network, decoupling total parameter capacity from per-token FLOPs while requiring load-balancing losses or auxiliary-loss-free bias updates to prevent expert collapse.",
    "Given an array of intervals [[s_i, e_i]], sort by start time s_i ascending. Maintain a merged list; if the current interval overlaps the last merged interval (s_i <= last_e), extend last_e = max(last_e, e_i), else append.",
]


@torch.no_grad()
def apply_rht_auto(W_f32: torch.Tensor, signs: torch.Tensor, h256: torch.Tensor, h128: torch.Tensor | None = None) -> torch.Tensor:
    """Apply RHT-256 if K % 256 == 0, else RHT-128 (matches compress.py and vortexq_qwen4.cu)."""
    K = W_f32.shape[-1]
    if K % 256 == 0:
        return vxq.apply_rht_256(W_f32, signs, h256)
    assert K % 128 == 0, f"K={K} must be a multiple of 128"
    if h128 is None:
        h128 = vxq.hadamard_matrix_128(W_f32.device)
    return vxq.apply_rht_128(W_f32, signs[:128], h128)


@torch.no_grad()
def quantize_q8_rotated(W_f32: torch.Tensor, signs: torch.Tensor, h256: torch.Tensor, h128: torch.Tensor | None = None) -> tuple[bytes, float]:
    """Group-128 symmetric INT8 in RHT space: [s0 (M*ng*fp16), q_i8 (M*K*int8)]. Chunked for low VRAM."""
    M, K = W_f32.shape
    ng = K // vxq.GROUP_SIZE
    s0_out = np.empty((M, ng), dtype=np.float16)
    q_out = np.empty((M, K), dtype=np.int8)
    err, sig = 0.0, 0.0
    chunk = 16384
    for r0 in range(0, M, chunk):
        r1 = min(M, r0 + chunk)
        W_rot = apply_rht_auto(W_f32[r0:r1], signs, h256, h128)
        Wg = W_rot.reshape(r1 - r0, ng, vxq.GROUP_SIZE)
        amax = Wg.abs().amax(dim=-1).clamp(min=1e-8)
        s0 = (amax / 127.0).to(torch.float16)
        s0_f = s0.float().unsqueeze(-1)
        q = torch.clamp(torch.round(Wg / s0_f), -127, 127).to(torch.int8)
        err += float((Wg - q.float() * s0_f).pow(2).sum().item())
        sig += float(Wg.pow(2).sum().item())
        s0_out[r0:r1] = s0.cpu().numpy()
        q_out[r0:r1] = q.reshape(r1 - r0, K).cpu().numpy()
        del W_rot, Wg, amax, s0, s0_f, q
    snr = 10.0 * float(np.log10(max(sig, 1e-12) / max(err, 1e-12)))
    return s0_out.tobytes() + q_out.tobytes(), snr


@torch.no_grad()
def pack_bf16_matrix(W_f32: torch.Tensor, signs: torch.Tensor, h256: torch.Tensor, rotate: bool = True, h128: torch.Tensor | None = None) -> tuple[bytes, float]:
    """Raw BF16 matrix (rotated for linear/MoE layers, unrotated for embed_tokens)."""
    W_out = apply_rht_auto(W_f32, signs, h256, h128) if rotate else W_f32
    W_bf16 = W_out.to(torch.bfloat16)
    u16 = W_bf16.view(torch.uint16).cpu().numpy()
    err = float((W_out - W_bf16.float()).pow(2).sum().item())
    sig = float(W_out.pow(2).sum().item())
    snr = 10.0 * float(np.log10(max(sig, 1e-12) / max(err, 1e-12)))
    return np.ascontiguousarray(u16, dtype=np.uint16).tobytes(), snr


def quantize_scales_u8(s_f16: np.ndarray) -> bytes:
    """Pack [rows, ng] FP16 scales into [rows/16 fp16 block-max, rows*ng uint8]."""
    rows, ng = s_f16.shape
    assert rows % 16 == 0, f"rows={rows} must be a multiple of 16 for u8 scales"
    s_f32 = s_f16.astype(np.float32)
    blk = s_f32.reshape(rows // 16, 16, ng)
    bmax = np.maximum(np.max(blk, axis=(1, 2)), 1e-12).astype(np.float16)
    bmax_f32 = bmax.astype(np.float32)[:, None, None]
    q = np.clip(np.rint((blk / bmax_f32) * 255.0), 0.0, 255.0).astype(np.uint8)
    return bmax.tobytes() + q.reshape(rows, ng).tobytes()


@torch.no_grad()
def make_h_inv_chol(H_cpu: torch.Tensor | None, dev: torch.device) -> torch.Tensor | None:
    if H_cpu is None:
        return None
    H = H_cpu.to(dev, dtype=torch.float32)
    k = H.shape[0]
    damp = 0.01 * torch.diag(H).mean().clamp(min=1e-5)
    H = H + torch.eye(k, device=dev, dtype=torch.float32) * damp
    try:
        L = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L)
        return torch.linalg.cholesky(H_inv, upper=True)
    except RuntimeError:
        return None


@torch.no_grad()
def compress_experts_batched(
    w_batch: torch.Tensor,
    mode: int,
    cb4: torch.Tensor,
    cb4_t: torch.Tensor,
    cb4_n2: torch.Tensor,
    all_cb8: torch.Tensor,
    all_cb8_n2: torch.Tensor,
    signs: torch.Tensor,
    h256: torch.Tensor,
    h_inv_chol: torch.Tensor | None = None,
    cb8_base: torch.Tensor | None = None,
    cb8_base_n2: torch.Tensor | None = None,
    fast_mod=None,
) -> tuple[list[bytes], int, float]:
    """Batched GPU compression for [N_e, R_e, K] expert tensors (VQ15/VQ2/VQ4/VQ6 u8 + Q8 + BF16)."""
    dev = cb4.device
    N_e, R_e, K = w_batch.shape
    R = N_e * R_e
    ng = K // vxq.GROUP_SIZE
    w_rot = vxq.apply_rht_256(w_batch.reshape(R, K).to(dev, dtype=torch.float32), signs, h256).contiguous()
    orig_e = float((w_rot * w_rot).sum().item())

    if mode == TYPE_BF16:
        w_bf16 = w_rot.to(torch.bfloat16)
        err_e = float((w_rot - w_bf16.float()).pow(2).sum().item())
        u16_np = w_bf16.view(torch.uint16).reshape(N_e, R_e, K).cpu().numpy()
        slices = [np.ascontiguousarray(u16_np[e], dtype=np.uint16).tobytes() for e in range(N_e)]
        snr = 10.0 * float(np.log10(max(orig_e, 1e-12) / max(err_e, 1e-12)))
        return slices, TYPE_BF16, snr

    if mode == TYPE_Q8:
        wg = w_rot.reshape(R, ng, vxq.GROUP_SIZE)
        amax = wg.abs().amax(dim=-1).clamp(min=1e-8)
        s0 = (amax / 127.0).to(torch.float16)
        s0_f = s0.float().unsqueeze(-1)
        q = torch.clamp(torch.round(wg / s0_f), -127, 127).to(torch.int8)
        err_e = float((wg - q.float() * s0_f).pow(2).sum().item())
        s0_np = s0.view(N_e, R_e, ng).cpu().numpy()
        q_np = q.view(N_e, R_e, K).cpu().numpy()
        slices = [
            np.ascontiguousarray(s0_np[e], dtype=np.float16).tobytes()
            + np.ascontiguousarray(q_np[e], dtype=np.int8).tobytes()
            for e in range(N_e)
        ]
        snr = 10.0 * float(np.log10(max(orig_e, 1e-12) / max(err_e, 1e-12)))
        return slices, TYPE_Q8, snr

    # Fast fused CUDA path (no Hessian LDLQ): ~100-200x faster on T4/L4/A100/Blackwell
    if fast_mod is not None and h_inv_chol is None and dev.type == "cuda":
        if mode == vxq.TYPE_VQ15 and cb8_base is not None and cb8_base_n2 is not None:
            s_all, b_all, y_all, err_t = fast_mod.vq15_quantize_cuda(w_rot, cb8_base, cb8_base_n2)
            err_e = float(err_t.item())
            s_np = s_all.view(N_e, R_e, ng).cpu().numpy()
            b_np = b_all.view(N_e, R_e, ng, 16).cpu().numpy()
            y_np = y_all.view(N_e, R_e, ng, 8).cpu().numpy()
            slices = [
                quantize_scales_u8(s_np[e]) + np.ascontiguousarray(b_np[e]).tobytes() + np.ascontiguousarray(y_np[e]).tobytes()
                for e in range(N_e)
            ]
            snr = 10.0 * float(np.log10(max(orig_e, 1e-12) / max(err_e, 1e-12)))
            return slices, (mode | vxq.TYPE_U8_BIT), snr
        if mode in (vxq.TYPE_VQ2, vxq.TYPE_VQ4, vxq.TYPE_VQ6):
            n_stages = 1 if mode == vxq.TYPE_VQ2 else (2 if mode == vxq.TYPE_VQ4 else 3)
            refine = 3 if mode == vxq.TYPE_VQ2 else 2
            s_st, i_st, err_t = fast_mod.vq4d_quantize_cuda(w_rot, cb4, cb4_n2, n_stages, refine)
            err_e = float(err_t.item())
            s_np = s_st.view(n_stages, N_e, R_e, ng).cpu().numpy()
            i_np = i_st.view(n_stages, N_e, R_e, ng, 32).cpu().numpy()
            slices = []
            for e in range(N_e):
                parts = [quantize_scales_u8(s_np[st][e]) for st in range(n_stages)]
                parts.extend(np.ascontiguousarray(i_np[st][e]).tobytes() for st in range(n_stages))
                slices.append(b"".join(parts))
            snr = 10.0 * float(np.log10(max(orig_e, 1e-12) / max(err_e, 1e-12)))
            return slices, (mode | vxq.TYPE_U8_BIT), snr

    w_work = w_rot.clone()
    err_e = 0.0
    d_inv_groups = None
    if h_inv_chol is not None:
        d_inv_groups = [
            torch.linalg.inv(h_inv_chol[g * vxq.GROUP_SIZE : (g + 1) * vxq.GROUP_SIZE, g * vxq.GROUP_SIZE : (g + 1) * vxq.GROUP_SIZE])
            for g in range(ng)
        ]

    if mode in (vxq.TYPE_VQ4, vxq.TYPE_VQ6):
        n_stages = 2 if mode == vxq.TYPE_VQ4 else 3
        s_list = [torch.empty((R, ng), dtype=torch.float16, device=dev) for _ in range(n_stages)]
        i_list = [torch.empty((R, ng, 32), dtype=torch.uint8, device=dev) for _ in range(n_stages)]
        for g in range(ng):
            c0, c1 = g * vxq.GROUP_SIZE, (g + 1) * vxq.GROUP_SIZE
            wg = w_work[:, c0:c1]
            if mode == vxq.TYPE_VQ4:
                s0, i0, s1, i1, recon = vxq.quantize_group_vq4(wg, cb4, cb4_t, cb4_n2)
                s_list[0][:, g], s_list[1][:, g] = s0, s1
                i_list[0][:, g], i_list[1][:, g] = i0, i1
            else:
                s0, i0, s1, i1, s2, i2, recon = vxq.quantize_group_vq6(wg, cb4, cb4_t, cb4_n2)
                s_list[0][:, g], s_list[1][:, g], s_list[2][:, g] = s0, s1, s2
                i_list[0][:, g], i_list[1][:, g], i_list[2][:, g] = i0, i1, i2
            if h_inv_chol is not None and c1 < K:
                w_work[:, c1:] -= ((wg - recon) @ d_inv_groups[g]) @ h_inv_chol[c0:c1, c1:]
            diff = w_rot[:, c0:c1] - recon
            err_e += float((diff * diff).sum().item())
        s_np = [s.view(N_e, R_e, ng).cpu().numpy() for s in s_list]
        i_np = [idx.view(N_e, R_e, ng, 32).cpu().numpy() for idx in i_list]
        slices = []
        for e in range(N_e):
            parts = [quantize_scales_u8(s_np[st][e]) for st in range(n_stages)]
            parts.extend(np.ascontiguousarray(i_np[st][e]).tobytes() for st in range(n_stages))
            slices.append(b"".join(parts))
    elif mode == vxq.TYPE_VQ2:
        s_all = torch.empty((R, ng), dtype=torch.float16, device=dev)
        i_all = torch.empty((R, ng, 32), dtype=torch.uint8, device=dev)
        for g in range(ng):
            c0, c1 = g * vxq.GROUP_SIZE, (g + 1) * vxq.GROUP_SIZE
            wg = w_work[:, c0:c1]
            s_opt, idx_group, recon = vxq.quantize_group_vq2(wg, cb4, cb4_t, cb4_n2, refine_steps=3)
            if h_inv_chol is not None and c1 < K:
                w_work[:, c1:] -= ((wg - recon) @ d_inv_groups[g]) @ h_inv_chol[c0:c1, c1:]
            s_all[:, g], i_all[:, g] = s_opt, idx_group
            diff = w_rot[:, c0:c1] - recon
            err_e += float((diff * diff).sum().item())
        s_np = s_all.view(N_e, R_e, ng).cpu().numpy()
        i_np = i_all.view(N_e, R_e, ng, 32).cpu().numpy()
        slices = [quantize_scales_u8(s_np[e]) + np.ascontiguousarray(i_np[e]).tobytes() for e in range(N_e)]
    else:
        use_fp16_tc = (dev.type == "cuda")
        eff_t = all_cb8.half().t().contiguous() if use_fp16_tc else all_cb8.t().contiguous()
        eff_n2 = all_cb8_n2.half() if use_fp16_tc else all_cb8_n2
        s_all = torch.empty((R, ng), dtype=torch.float16, device=dev)
        b_all = torch.empty((R, ng, 16), dtype=torch.uint8, device=dev)
        y_all = torch.empty((R, ng, 8), dtype=torch.uint8, device=dev)
        v_chunk = 32768
        for g in range(ng):
            c0, c1 = g * vxq.GROUP_SIZE, (g + 1) * vxq.GROUP_SIZE
            wg = w_work[:, c0:c1]
            sc = torch.sqrt((wg * wg).mean(dim=-1)).clamp(min=1e-6)
            for _ in range(2):
                normed = (wg / sc.unsqueeze(-1)).reshape(R * 16, 8)
                idx_flat = torch.empty(normed.shape[0], dtype=torch.int32, device=dev)
                for vs in range(0, normed.shape[0], v_chunk):
                    vb = normed[vs : vs + v_chunk]
                    if use_fp16_tc:
                        vb = vb.half()
                    idx_flat[vs : vs + v_chunk] = (eff_n2.unsqueeze(0) - 2.0 * (vb @ eff_t)).argmin(dim=-1).to(torch.int32)
                idx = idx_flat.reshape(R, 16)
                q_unit = all_cb8[idx.long()].reshape(R, 128)
                sc = ((wg * q_unit).sum(dim=-1) / (q_unit * q_unit).sum(dim=-1).clamp(min=1e-6)).clamp(min=1e-6)
            sc_h = sc.to(torch.float16)
            recon = q_unit * sc_h.float().unsqueeze(-1)
            if h_inv_chol is not None and c1 < K:
                w_work[:, c1:] -= ((wg - recon) @ d_inv_groups[g]) @ h_inv_chol[c0:c1, c1:]
            s_all[:, g] = sc_h
            b_all[:, g] = (idx >> 4).to(torch.uint8)
            sn = (idx & 15).to(torch.uint8)
            y_all[:, g] = sn[:, 0::2] | (sn[:, 1::2] << 4)
            diff = w_rot[:, c0:c1] - recon
            err_e += float((diff * diff).sum().item())
        s_np = s_all.view(N_e, R_e, ng).cpu().numpy()
        b_np = b_all.view(N_e, R_e, ng, 16).cpu().numpy()
        y_np = y_all.view(N_e, R_e, ng, 8).cpu().numpy()
        slices = [
            quantize_scales_u8(s_np[e]) + np.ascontiguousarray(b_np[e]).tobytes() + np.ascontiguousarray(y_np[e]).tobytes()
            for e in range(N_e)
        ]

    snr = 10.0 * float(np.log10(max(orig_e, 1e-12) / max(err_e, 1e-12)))
    return slices, (mode | vxq.TYPE_U8_BIT), snr


SPARK_PROFILES = {
    "9gb": {
        "file": "Qwen4-35B-A3B-v7-spark-9gb.vxq",
        "embed": vxq.TYPE_VQ2,
        "lm_head": vxq.TYPE_VQ4,
        "dense": vxq.TYPE_VQ4,
        "gu": [(vxq.TYPE_VQ4, 28), (vxq.TYPE_VQ2, 68), (vxq.TYPE_VQ15, 160)],
        "dn": [(vxq.TYPE_VQ4, 56), (vxq.TYPE_VQ2, 100), (vxq.TYPE_VQ15, 100)],
    },
    "15gb": {
        "file": "Qwen4-35B-A3B-v7-spark-15gb.vxq",
        "embed": vxq.TYPE_VQ4,
        "lm_head": vxq.TYPE_VQ6,
        "dense": vxq.TYPE_VQ4,
        "gu": [(vxq.TYPE_VQ6, 24), (vxq.TYPE_VQ4, 104), (vxq.TYPE_VQ2, 128)],
        "dn": [(vxq.TYPE_VQ6, 48), (vxq.TYPE_VQ4, 144), (vxq.TYPE_VQ2, 64)],
    },
    "24gb": {
        "file": "Qwen4-35B-A3B-v8-spark-24gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(TYPE_Q8, 32), (vxq.TYPE_VQ6, 144), (vxq.TYPE_VQ4, 80)],
        "dn": [(TYPE_Q8, 64), (vxq.TYPE_VQ6, 128), (vxq.TYPE_VQ4, 64)],
    },
    "q8": {
        "file": "Qwen4-35B-A3B-v8-spark-q8.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(TYPE_Q8, 256)],
        "dn": [(TYPE_Q8, 256)],
    },
    "40gb": {
        "file": "Qwen4-35B-A3B-v8-spark-40gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_BF16,
        "dense": TYPE_BF16,
        "gu": [(TYPE_BF16, 48), (TYPE_Q8, 160), (vxq.TYPE_VQ6, 48)],
        "dn": [(TYPE_BF16, 64), (TYPE_Q8, 160), (vxq.TYPE_VQ6, 32)],
    },
    "64gb": {
        "file": "Qwen4-35B-A3B-v8-spark-64gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_BF16,
        "dense": TYPE_BF16,
        "gu": [(TYPE_BF16, 208), (TYPE_Q8, 48)],
        "dn": [(TYPE_BF16, 224), (TYPE_Q8, 32)],
    },
}


def build_gemq_plan(exp_mass: np.ndarray, layer_types: list[str], spec: list[tuple[int, int]]) -> np.ndarray:
    """Global depth + routing-mass weighted expert precision assignment across all (L, E) experts."""
    L, E = exp_mass.shape
    depth_w = np.ones(L, dtype=np.float64)
    for li in range(L):
        if li == 0 or layer_types[li] != "linear_attention" or li >= 22:
            depth_w[li] = 1.45
        elif li <= 6:
            depth_w[li] = 0.80
    score = np.zeros((L, E), dtype=np.float64)
    for li in range(L):
        m_row = exp_mass[li]
        m_norm = (m_row + 0.05 * max(float(m_row.mean()), 1e-6)) / max(float(m_row.mean()), 1e-6)
        score[li] = m_norm * depth_w[li]

    total_e = L * E
    order = np.argsort(-score.reshape(-1))
    plan = np.zeros(total_e, dtype=np.int32)
    cur = 0
    for qtype, frac256 in spec:
        cnt = int(round(total_e * frac256 / 256.0))
        end = min(total_e, cur + cnt)
        plan[order[cur:end]] = qtype
        cur = end
    if cur < total_e:
        plan[order[cur:]] = spec[-1][0]
    return plan.reshape(L, E)


def calibrate(local_dir: Path, calib_path: Path, signs: torch.Tensor, h256: torch.Tensor, dev: torch.device) -> dict:
    if calib_path.exists():
        print(f"[v8-spark] Reusing cached calibration {calib_path}", flush=True)
        return torch.load(calib_path, map_location="cpu", weights_only=False)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    raw_cfg = json.loads((local_dir / "config.json").read_text())
    tc = raw_cfg.get("text_config", raw_cfg)
    hidden = int(tc["hidden_size"])
    num_layers = int(tc["num_hidden_layers"])
    num_experts = int(tc.get("num_experts", 256))
    top_k = int(tc.get("num_experts_per_tok", 8))

    print("[v8-spark] Loading BF16 model for single-pass calibration...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(local_dir),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        experts_implementation="eager",
    )
    model.eval()

    exp_mass = torch.zeros((num_layers, num_experts), dtype=torch.float64)
    H_lm = torch.zeros((hidden, hidden), dtype=torch.float64)
    H_attn = [torch.zeros((hidden, hidden), dtype=torch.float64) for _ in range(num_layers)]
    H_moe = [torch.zeros((hidden, hidden), dtype=torch.float64) for _ in range(num_layers)]
    n_tok_layer = [0] * num_layers
    hooks = []

    def add_rht_h(H_cpu: torch.Tensor, x: torch.Tensor):
        x2 = x.detach().reshape(-1, x.shape[-1]).to(dev, dtype=torch.float32)
        xr = vxq.apply_rht_256(x2, signs, h256)
        H_cpu.add_((xr.T @ xr).to("cpu", dtype=torch.float64))

    lm_mod = getattr(model, "lm_head", None)
    if lm_mod is not None:
        hooks.append(lm_mod.register_forward_pre_hook(
            lambda _m, inp: add_rht_h(H_lm, inp[0]) if inp and torch.is_tensor(inp[0]) and inp[0].shape[-1] == hidden else None
        ))

    lm_root = getattr(model, "model", model)
    if hasattr(lm_root, "language_model"):
        lm_root = lm_root.language_model

    for li, layer in enumerate(lm_root.layers):
        attn_mod = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
        if attn_mod is not None:
            def _mk_attn(idx):
                def _hk(_m, inp):
                    if inp and torch.is_tensor(inp[0]) and inp[0].shape[-1] == hidden:
                        add_rht_h(H_attn[idx], inp[0])
                        n_tok_layer[idx] += int(inp[0].reshape(-1, hidden).shape[0])
                return _hk
            hooks.append(attn_mod.register_forward_pre_hook(_mk_attn(li)))
        if hasattr(layer, "mlp"):
            hooks.append(layer.mlp.register_forward_pre_hook(
                lambda _m, inp, idx=li: add_rht_h(H_moe[idx], inp[0]) if inp and torch.is_tensor(inp[0]) and inp[0].shape[-1] == hidden else None
            ))
            if hasattr(layer.mlp, "gate"):
                def _mk_gate(idx):
                    def _hk(_m, _inp, out):
                        logits = out[0] if isinstance(out, tuple) else out
                        if torch.is_tensor(logits) and logits.shape[-1] == num_experts:
                            probs = F.softmax(logits.detach().float().reshape(-1, num_experts), dim=-1)
                            tw, ti = probs.topk(top_k, dim=-1)
                            tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                            exp_mass[idx].index_add_(0, ti.reshape(-1).cpu(), (tw * tw).reshape(-1).to("cpu", dtype=torch.float64))
                    return _hk
                hooks.append(layer.mlp.gate.register_forward_hook(_mk_gate(li)))

    total_nll, total_tok = 0.0, 0
    with torch.no_grad():
        for i, txt in enumerate(CALIB_TEXTS):
            pair = txt + "\n\n" + CALIB_TEXTS[(i + 5) % len(CALIB_TEXTS)]
            ids = tok.encode(pair, return_tensors="pt")[:, :512].to(dev)
            out = model(input_ids=ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tok += int(targets.numel())
            if (i + 1) % 4 == 0 or i == len(CALIB_TEXTS) - 1:
                ppl = float(np.exp(total_nll / max(total_tok, 1)))
                print(f"  [calib] {i+1}/{len(CALIB_TEXTS)} | tokens={total_tok} | BF16 PPL={ppl:.3f}", flush=True)

    for h in hooks:
        h.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    n_tok = max(n_tok_layer[0], 1)
    bf16_ppl = float(np.exp(total_nll / max(total_tok, 1)))
    calib = {
        "n_tokens": n_tok,
        "bf16_ppl": bf16_ppl,
        "H_attn": [(h / n_tok).to(torch.float32) for h in H_attn],
        "H_moe": [(h / n_tok).to(torch.float32) for h in H_moe],
        "H_lm": (H_lm / n_tok).to(torch.float32),
        "exp_mass": exp_mass.to(torch.float32),
    }
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(calib, calib_path)
    print(f"[v8-spark] Calibration saved -> {calib_path} (BF16 PPL={bf16_ppl:.3f}, {time.time()-t0:.1f}s)", flush=True)
    return calib


def main():
    ap = argparse.ArgumentParser(description="Build VortexQ v8 DGX Spark hybrid checkpoints in one calibration pass.")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="HF model ID or local path")
    ap.add_argument("--out-dir", default="./models", help="Output directory for .vxq files")
    ap.add_argument("--calib-path", default="", help="Optional path to save/load calibration .pt")
    ap.add_argument("--profiles", default="24gb,40gb,64gb", help="Comma-separated profiles: 9gb,15gb,24gb,q8,40gb,64gb")
    ap.add_argument("--skip-calib", action="store_true", help="Skip full BF16 forward calibration (use router-norm salience + fused CUDA VQ)")
    ap.add_argument("--hf-repo", default="", help="Optional HuggingFace repo ID to upload each finished .vxq")
    ap.add_argument("--delete-after-upload", action="store_true", help="Delete local .vxq after successful HF upload")
    ap.add_argument("--seed", type=int, default=20260405)
    args = ap.parse_args()

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for p in profiles:
        if p not in SPARK_PROFILES:
            raise SystemExit(f"Unknown profile '{p}'. Choose from: {list(SPARK_PROFILES)}")

    remote_files: set[str] = set()
    if args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_repo, repo_type="model", exist_ok=True)
        remote_files = set(api.list_repo_files(args.hf_repo, repo_type="model"))
        print(f"[v8-spark] Verified HF repo: {args.hf_repo} ({len(remote_files)} existing files)", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib_path = Path(args.calib_path) if args.calib_path else (out_dir / "vortexq_v8_calib.pt")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v8-spark] Device: {dev} | Model: {args.model} | Profiles: {profiles}", flush=True)

    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    if os.path.isdir(args.model):
        local_dir = Path(args.model)
    else:
        t_dl = time.time()
        print(f"[v8-spark] Downloading {args.model}...", flush=True)
        local_dir = Path(snapshot_download(
            args.model,
            allow_patterns=["*.json", "*.py", "*.safetensors", "*.model", "tokenizer*", "vocab*", "merges*"],
        ))
        print(f"[v8-spark] Snapshot ready at {local_dir} in {time.time()-t_dl:.1f}s", flush=True)

    signs_np = vxq.make_hadamard_signs(seed=args.seed)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.hadamard_matrix_256(dev)
    h128 = vxq.hadamard_matrix_128(dev)

    need_calib = not args.skip_calib and any(p != "q8" for p in profiles)
    calib = calibrate(local_dir, calib_path, signs, h256, dev) if need_calib else None

    raw_cfg = json.loads((local_dir / "config.json").read_text())
    tc = raw_cfg.get("text_config", raw_cfg)
    hidden = int(tc["hidden_size"])
    num_layers = int(tc["num_hidden_layers"])
    moe_inter = int(tc.get("moe_intermediate_size", 512))
    num_experts = int(tc.get("num_experts", 256))
    vocab_size = int(tc["vocab_size"])
    layer_types = list(tc.get("layer_types", ["linear_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(num_layers)]))
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 10000000.0)))
    eos_raw = tc.get("eos_token_id", 248044)
    eos_id = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)
    bos_id = int(tc.get("bos_token_id", 248044) or 0)

    wmap = json.loads((local_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, object] = {}

    def get_t(name: str) -> torch.Tensor:
        key = name if name in wmap else name.replace("model.language_model.", "model.")
        fname = wmap[key]
        if fname not in handles:
            handles[fname] = safe_open(str(local_dir / fname), framework="pt", device="cpu")
        return handles[fname].get_tensor(key)

    print("[v8-spark] Training model-adapted cb4 & cb8...", flush=True)
    rng = torch.Generator(device=dev).manual_seed(20261207)
    s4, s8 = [], []
    for li in (0, 3, 7, 15, 23, 31, 35, 39):
        if li >= num_layers:
            continue
        dn = get_t(f"model.language_model.layers.{li}.mlp.experts.down_proj")[:16].reshape(-1, moe_inter).to(dev, dtype=torch.float32)
        wr = vxq.apply_rht_256(dn, signs, h256)
        wg = wr.view(-1, vxq.GROUP_SIZE)
        sc = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        s4.append((wg / sc).reshape(-1, 4)[torch.randint(0, wg.numel() // 4, (163_840,), generator=rng, device=dev)])
        s8.append((wg / sc).reshape(-1, 8)[torch.randint(0, wg.numel() // 8, (163_840,), generator=rng, device=dev)])
        del dn, wr, wg, sc
    cb4 = vxq.train_gaussian_4d_codebook(seed=20261207, device=str(dev)).contiguous()
    cb8 = vxq.train_gaussian_8d_sym_codebook(seed=20261207, device=str(dev)).contiguous()
    cb8_n2 = cb8.pow(2).sum(dim=-1).contiguous()
    del s4, s8
    torch.cuda.empty_cache()

    h8_signs = vxq.hadamard_sym16(dev)
    all_cb8 = (cb8.unsqueeze(1) * h8_signs.unsqueeze(0)).reshape(4096, 8)
    all_cb8_n2 = all_cb8.pow(2).sum(dim=-1)
    cb4_n2 = cb4.pow(2).sum(dim=-1).contiguous()
    cb4_t = cb4.t().contiguous()

    fast_mod = None
    if dev.type == "cuda" and calib is None:
        try:
            import vq_fast_cuda
            print("[v8-spark] Compiling fused WHT-8 VQ CUDA kernels...", flush=True)
            fast_mod = vq_fast_cuda.get_module()
            print("[v8-spark] Fused CUDA kernels ready!", flush=True)
        except Exception as exc:
            print(f"[v8-spark] Note: vq_fast_cuda unavailable ({exc}); using PyTorch GPU path", flush=True)

    tok_blob = vxq.pack_tokenizer_blob(local_dir)
    if calib is not None:
        exp_mass_np = calib["exp_mass"].numpy()
        H_attn = calib["H_attn"]
        H_moe = calib["H_moe"]
        H_lm = calib["H_lm"]
    else:
        print("[v8-spark] Computing router-norm salience across layers (no BF16 calib pass)...", flush=True)
        exp_mass_np = np.zeros((num_layers, num_experts), dtype=np.float32)
        for li in range(num_layers):
            gw = get_t(f"model.language_model.layers.{li}.mlp.gate.weight").float()
            exp_mass_np[li] = gw.norm(dim=-1).numpy()
        H_attn = [None] * num_layers
        H_moe = [None] * num_layers
        H_lm = None

    def compress_any(W: torch.Tensor, mode: int, hessian=None, rotate: bool = True) -> tuple[bytes, float]:
        Wf = W.reshape(-1, W.shape[-1]).to(dev, dtype=torch.float32)
        if mode == TYPE_BF16:
            return pack_bf16_matrix(Wf, signs, h256, rotate=rotate, h128=h128)
        if mode == TYPE_Q8:
            return quantize_q8_rotated(Wf, signs, h256, h128=h128)
        return vxq.compress_matrix(Wf, mode, cb4, cb8, signs, h256, hessian=hessian)

    cfg_dict = {
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": moe_inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(tc["num_attention_heads"]),
        "num_key_value_heads": int(tc["num_key_value_heads"]),
        "head_dim": int(tc["head_dim"]),
        "max_position_embeddings": int(tc.get("max_position_embeddings", 262144)),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "rope_theta": rope_theta,
        "has_qkv_bias": 0,
        "tie_word_embeddings": 0,
    }

    for prof_name in profiles:
        pt0 = time.time()
        spec = SPARK_PROFILES[prof_name]
        if args.hf_repo and spec["file"] in remote_files:
            print(f"[v8-spark] Skipping '{prof_name}' ({spec['file']}) — already on {args.hf_repo}!", flush=True)
            continue
        out_path = out_dir / spec["file"]
        gu_plan = build_gemq_plan(exp_mass_np, layer_types, spec["gu"])
        dn_plan = build_gemq_plan(exp_mass_np, layer_types, spec["dn"])
        print(f"\n[v8-spark] === Building profile '{prof_name}' -> {out_path} ===", flush=True)

        writer = vxq.VXQWriter(
            out_path,
            cfg_dict,
            cb4.cpu().numpy().astype(np.float16),
            cb8.cpu().numpy().astype(np.float16),
            signs_np,
            tok_blob,
        )

        def add_f32(name: str, t: torch.Tensor):
            arr = np.ascontiguousarray(t.float().cpu().numpy(), dtype=np.float32)
            writer.add_tensor(name, vxq.TYPE_FP32, 1, arr.size, arr.tobytes())

        def add_f16(name: str, t: torch.Tensor):
            arr = np.ascontiguousarray(t.to(torch.float16).cpu().numpy(), dtype=np.float16)
            rows = t.shape[0] if t.ndim >= 2 else 1
            writer.add_tensor(name, vxq.TYPE_FP16, rows, arr.size // rows, arr.tobytes())

        def add_lin(name: str, t: torch.Tensor, mode: int, hessian=None, rotate: bool = True):
            m_mat = t.reshape(-1, t.shape[-1])
            payload, snr = compress_any(m_mat, mode, hessian=hessian, rotate=rotate)
            writer.add_tensor(name, mode, m_mat.shape[0], m_mat.shape[1], payload)
            return snr

        emb_snr = add_lin("embed_tokens", get_t("model.language_model.embed_tokens.weight"), spec["embed"], rotate=(spec["embed"] != TYPE_BF16))
        lm_snr = add_lin("lm_head", get_t("lm_head.weight"), spec["lm_head"], hessian=H_lm)
        print(f"  embed(t={spec['embed']}) {emb_snr:.2f}dB | lm_head(t={spec['lm_head']}) {lm_snr:.2f}dB", flush=True)

        dm = spec["dense"]
        add_f32("final_hc.norm", get_t("model.language_model.hyper_connection_mixer.hc_norm.weight"))
        add_lin("final_hc.down", get_t("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"), dm)
        add_lin("final_hc.up", get_t("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"), dm)

        mult = get_t("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").to(torch.int64).cpu().numpy()
        vsizes = get_t("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").to(torch.int64).cpu().numpy()
        voffs = get_t("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").to(torch.int64).cpu().numpy()
        add_f32("ple.norm_key", get_t("model.language_model.layers.1.ple.norm_key.weight"))
        add_f32("ple.norm_query", get_t("model.language_model.layers.1.ple.norm_query.weight"))
        add_f32("ple.norm_conv", get_t("model.language_model.layers.1.ple.norm_conv.weight"))
        add_f32("ple.conv1d", get_t("model.language_model.layers.1.ple.conv1d.weight"))
        add_lin("ple.key_proj", get_t("model.language_model.layers.1.ple.key_proj.weight"), dm)
        add_lin("ple.value_proj", get_t("model.language_model.layers.1.ple.value_proj.weight"), dm)
        writer.add_tensor("ple.multipliers", vxq.TYPE_FP32, 1, mult.size * 2, mult.tobytes())
        writer.add_tensor("ple.vocab_sizes", vxq.TYPE_FP32, 1, vsizes.size * 2, vsizes.tobytes())
        writer.add_tensor("ple.vocab_offsets", vxq.TYPE_FP32, 1, voffs.size * 2, voffs.tobytes())

        def pack_moe_mixed(W_exp: torch.Tensor, plan_row: np.ndarray, h_inv_chol: torch.Tensor | None) -> tuple[bytes, float]:
            slices_by_e: list[bytes | None] = [None] * num_experts
            stored_qtypes = [0] * num_experts
            snrs = []
            for qt_base in (TYPE_BF16, TYPE_Q8, vxq.TYPE_VQ6, vxq.TYPE_VQ4, vxq.TYPE_VQ2, vxq.TYPE_VQ15):
                e_ids = np.where(plan_row == qt_base)[0]
                if len(e_ids) == 0:
                    continue
                for c0 in range(0, len(e_ids), 32):
                    sub_ids = e_ids[c0 : c0 + 32]
                    sub_slices, qt_stored, snr = compress_experts_batched(
                        W_exp[sub_ids], qt_base, cb4, cb4_t, cb4_n2, all_cb8, all_cb8_n2, signs, h256, h_inv_chol,
                        cb8_base=cb8, cb8_base_n2=cb8_n2, fast_mod=fast_mod,
                    )
                    snrs.append(snr)
                    for k_i, eid in enumerate(sub_ids):
                        slices_by_e[int(eid)] = sub_slices[k_i]
                        stored_qtypes[int(eid)] = qt_stored
            buf = bytearray(num_experts * 16)
            for e in range(num_experts):
                pad = (64 - (len(buf) % 64)) % 64
                if pad:
                    buf.extend(b"\x00" * pad)
                off = len(buf)
                struct.pack_into("<QII", buf, e * 16, off, stored_qtypes[e], 0)
                buf.extend(slices_by_e[e])
            return bytes(buf), float(np.mean(snrs))

        for li in range(num_layers):
            lt0 = time.time()
            lp = f"model.language_model.layers.{li}"
            ltype = layer_types[li]
            H_a, H_m = H_attn[li], H_moe[li]
            H_m_chol = make_h_inv_chol(H_m, dev)

            for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
                short = "ahc" if tag.startswith("attn") else "mhc"
                add_f32(f"L{li}.{short}.norm", get_t(f"{lp}.{tag}.hc_norm.weight"))
                add_lin(f"L{li}.{short}.down", get_t(f"{lp}.{tag}.input_mix_weight_down.weight"), dm)
                add_lin(f"L{li}.{short}.up", get_t(f"{lp}.{tag}.input_mix_weight_up.weight"), dm)
                add_f16(f"L{li}.{short}.inj", get_t(f"{lp}.{tag}.block_inject_weight.weight"))

            if ltype == "linear_attention":
                add_f32(f"L{li}.la.A_log", get_t(f"{lp}.linear_attn.A_log"))
                add_f32(f"L{li}.la.dt_bias", get_t(f"{lp}.linear_attn.dt_bias"))
                add_f32(f"L{li}.la.conv1d", get_t(f"{lp}.linear_attn.conv1d.weight"))
                add_f32(f"L{li}.la.norm", get_t(f"{lp}.linear_attn.norm.weight"))
                add_f16(f"L{li}.la.in_a", get_t(f"{lp}.linear_attn.in_proj_a.weight"))
                add_f16(f"L{li}.la.in_b", get_t(f"{lp}.linear_attn.in_proj_b.weight"))
                add_lin(f"L{li}.la.qkv", get_t(f"{lp}.linear_attn.in_proj_qkv.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.la.z", get_t(f"{lp}.linear_attn.in_proj_z.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.la.out", get_t(f"{lp}.linear_attn.out_proj.weight"), dm)
            else:
                add_f32(f"L{li}.sa.q_norm", get_t(f"{lp}.self_attn.q_norm.weight"))
                add_f32(f"L{li}.sa.k_norm", get_t(f"{lp}.self_attn.k_norm.weight"))
                add_lin(f"L{li}.sa.wq", get_t(f"{lp}.self_attn.q_proj.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.sa.wk", get_t(f"{lp}.self_attn.k_proj.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.sa.wv", get_t(f"{lp}.self_attn.v_proj.weight"), dm, hessian=H_a)
                add_lin(f"L{li}.sa.wo", get_t(f"{lp}.self_attn.o_proj.weight"), dm)

            add_f16(f"L{li}.moe.gate", get_t(f"{lp}.mlp.gate.weight"))
            add_f16(f"L{li}.moe.sh_gate", get_t(f"{lp}.mlp.shared_expert_gate.weight"))
            add_lin(f"L{li}.moe.sh_g", get_t(f"{lp}.mlp.shared_expert.gate_proj.weight"), dm, hessian=H_m)
            add_lin(f"L{li}.moe.sh_u", get_t(f"{lp}.mlp.shared_expert.up_proj.weight"), dm, hessian=H_m)
            add_lin(f"L{li}.moe.sh_d", get_t(f"{lp}.mlp.shared_expert.down_proj.weight"), dm)

            gu_all = get_t(f"{lp}.mlp.experts.gate_up_proj")
            dn_all = get_t(f"{lp}.mlp.experts.down_proj")
            gu_pay, snr_gu = pack_moe_mixed(gu_all, gu_plan[li], H_m_chol)
            writer.add_tensor(f"L{li}.moe.gu", vxq.TYPE_MOE_MIXED, gu_all.shape[0] * gu_all.shape[1], gu_all.shape[2], gu_pay)
            dn_pay, snr_dn = pack_moe_mixed(dn_all, dn_plan[li], None)
            writer.add_tensor(f"L{li}.moe.dn", vxq.TYPE_MOE_MIXED, dn_all.shape[0] * dn_all.shape[1], dn_all.shape[2], dn_pay)
            del gu_all, dn_all, gu_pay, dn_pay, H_m_chol
            torch.cuda.empty_cache()

            if li % 5 == 0 or li == num_layers - 1:
                print(f"  [{prof_name}] L{li:2d}/{num_layers-1} ({time.time()-lt0:4.1f}s) | gu={snr_gu:.1f}dB | dn={snr_dn:.1f}dB", flush=True)

        writer.finish()
        sz_gib = out_path.stat().st_size / (1024 ** 3)
        print(f"[v8-spark] Finished {out_path} -> {sz_gib:.3f} GiB in {time.time()-pt0:.1f}s", flush=True)

        if args.hf_repo:
            from huggingface_hub import HfApi
            print(f"[v8-spark] Uploading {out_path.name} -> {args.hf_repo}...", flush=True)
            api = HfApi()
            api.upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=out_path.name,
                repo_id=args.hf_repo,
                repo_type="model",
                commit_message=f"Add VortexQ v8 Spark {prof_name} ({out_path.name}, {sz_gib:.2f} GiB)",
            )
            print(f"[v8-spark] Uploaded {out_path.name} to {args.hf_repo}", flush=True)
            if args.delete_after_upload:
                out_path.unlink()
                print(f"[v8-spark] Deleted local {out_path.name} to save disk", flush=True)


if __name__ == "__main__":
    main()
