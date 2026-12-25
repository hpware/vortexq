#!/usr/bin/env python3
"""VortexQ v2 (.vxq) from-scratch extreme sub-2-bit LLM compressor.

Implements:
  1. Block-256 Randomized Walsh-Hadamard Incoherence Transform (RHT-256).
  2. Dual shared-memory Vector Quantization codebooks:
       - 4D Gaussian VQ (256 centroids in R^4 = 2 KB fp16):
           * VQ2 (2.125 bpw): 1 fp16 scale + 32 uint8 indices per 128 weights (34 bytes).
           * VQ4 (4.250 bpw): 2-stage residual 4D-VQ (68 bytes per 128 weights).
       - 8D Hadamard-Symmetry VQ (256 base centroids in R^8 = 4 KB fp16, x16 signed H_8 symmetries
         = 4,096 effective 8D centroids in 12 bits per 8 weights!):
           * VQ15 (1.625 bpw, 9.85x compression): 1 fp16 scale + 16 uint8 base + 8 uint8 packed
             4-bit H8 symmetry indices per 128 weights (26 bytes per 128 weights!).
  3. Cholesky-inverse Hessian-aware block-8 / block-4 GPTQ error feedback + optimal scale refinement.
  4. Single flat 64-byte-aligned .vxq v2 binary container with embedded BPE tokenizer.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

MAGIC = b"VXQ2"
VERSION = 2
BLOCK_H = 256
GROUP_SIZE = 128
VQ4_DIM = 4
VQ8_DIM = 8
VQ_K = 256

TYPE_VQ15 = 15
TYPE_VQ2 = 2
TYPE_VQ4 = 4
TYPE_VQ6 = 6
TYPE_MOE_MIXED = 20
TYPE_FP16 = 16
TYPE_FP32 = 32
TYPE_U8_BIT = 64


def make_hadamard_signs(seed: int = 20260405) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=BLOCK_H)


def hadamard_matrix_256(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(8):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * (1.0 / 16.0)


def hadamard_matrix_128(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * (1.0 / math.sqrt(128.0))


def hadamard_sym16(device: torch.device) -> torch.Tensor:
    """16 signed Walsh-Hadamard-8 symmetry vectors [+H_8, -H_8] of shape [16, 8]."""
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(3):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return torch.cat([h, -h], dim=0)


def apply_rht_256(w: torch.Tensor, signs: torch.Tensor, h256: torch.Tensor) -> torch.Tensor:
    orig_shape = w.shape
    k = orig_shape[-1]
    assert k % BLOCK_H == 0, f"K={k} must be a multiple of {BLOCK_H}"
    y = w.float().reshape(-1, k // BLOCK_H, BLOCK_H)
    y = (y * signs) @ h256
    return y.reshape(orig_shape)


def apply_rht_128(w: torch.Tensor, signs128: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    orig_shape = w.shape
    k = orig_shape[-1]
    assert k % 128 == 0, f"K={k} must be a multiple of 128"
    y = w.float().reshape(-1, k // 128, 128)
    y = (y * signs128) @ h128
    return y.reshape(orig_shape)


def invert_rht_256(w_rot: torch.Tensor, signs: torch.Tensor, h256: torch.Tensor) -> torch.Tensor:
    orig_shape = w_rot.shape
    k = orig_shape[-1]
    y = w_rot.float().reshape(-1, k // BLOCK_H, BLOCK_H)
    y = (y @ h256) * signs
    return y.reshape(orig_shape)


def train_gaussian_4d_codebook(
    num_samples: int = 262_144,
    iters: int = 40,
    seed: int = 42,
    device: str = "cpu",
) -> torch.Tensor:
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(num_samples, VQ4_DIM, generator=g, dtype=torch.float32).to(dev)
    c = x[torch.randperm(num_samples, generator=g)[:VQ_K]].clone()
    for _ in range(iters):
        sums = torch.zeros_like(c)
        counts = torch.zeros(VQ_K, dtype=torch.float32, device=dev)
        c_t = c.t().contiguous()
        c_sq = (c * c).sum(dim=-1)
        for start in range(0, num_samples, 65536):
            xb = x[start : start + 65536]
            idx = (c_sq.unsqueeze(0) - 2.0 * (xb @ c_t)).argmin(dim=-1)
            sums.index_add_(0, idx, xb)
            counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
        empty = counts < 1.0
        if empty.any():
            sums[empty] = x[torch.randint(0, num_samples, (int(empty.sum().item()),), device=dev)]
            counts[empty] = 1.0
        c = sums / counts.unsqueeze(-1)
    rms = torch.sqrt((c * c).mean()).clamp(min=1e-6)
    return (c / rms).to(torch.float16).to(torch.float32)


def train_gaussian_8d_sym_codebook(
    num_samples: int = 524_288,
    iters: int = 40,
    seed: int = 123,
    device: str = "cpu",
) -> torch.Tensor:
    """Train 256 base 8D centroids under the 16 signed H_8 symmetries (4,096 effective centroids)."""
    dev = torch.device(device)
    sym16 = hadamard_sym16(dev)  # [16, 8]
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(num_samples, VQ8_DIM, generator=g, dtype=torch.float32).to(dev)
    c = x[torch.randperm(num_samples, generator=g)[:VQ_K]].clone()
    for _ in range(iters):
        eff = (sym16[:, None, :] * c[None, :, :]).reshape(4096, 8)
        eff_t = eff.t().contiguous()
        eff_sq = (eff * eff).sum(dim=-1)
        sums = torch.zeros_like(c)
        counts = torch.zeros(VQ_K, dtype=torch.float32, device=dev)
        for start in range(0, num_samples, 32768):
            xb = x[start : start + 32768]
            idx = (eff_sq.unsqueeze(0) - 2.0 * (xb @ eff_t)).argmin(dim=-1)
            sym_i = idx >> 8
            base_i = idx & 255
            x_canon = xb * sym16[sym_i]
            sums.index_add_(0, base_i, x_canon)
            counts.index_add_(0, base_i, torch.ones_like(base_i, dtype=torch.float32))
        empty = counts < 1.0
        if empty.any():
            sums[empty] = x[torch.randint(0, num_samples, (int(empty.sum().item()),), device=dev)]
            counts[empty] = 1.0
        c = sums / counts.unsqueeze(-1)
    rms = torch.sqrt((c * c).mean()).clamp(min=1e-6)
    return (c / rms).to(torch.float16).to(torch.float32)


@torch.no_grad()
def _vq_assign(v: torch.Tensor, eff: torch.Tensor, eff_t: torch.Tensor, eff_sq: torch.Tensor) -> torch.Tensor:
    out = torch.empty(v.shape[0], dtype=torch.int32, device=v.device)
    chunk = 32768
    for s in range(0, v.shape[0], chunk):
        vb = v[s : s + chunk]
        out[s : s + chunk] = (eff_sq.unsqueeze(0) - 2.0 * (vb @ eff_t)).argmin(dim=-1).to(torch.int32)
    return out


@torch.no_grad()
def quantize_group_vq2(
    w_rot: torch.Tensor,
    cb4: torch.Tensor,
    cb4_t: torch.Tensor,
    cb4_sq: torch.Tensor,
    refine_steps: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = w_rot.shape[0]
    scale = torch.sqrt((w_rot * w_rot).mean(dim=-1)).clamp(min=1e-6)
    for _ in range(refine_steps):
        normed = (w_rot / scale.unsqueeze(-1)).reshape(m * 32, 4)
        idx = _vq_assign(normed, cb4, cb4_t, cb4_sq).to(torch.uint8).reshape(m, 32)
        q_unit = cb4[idx.long()].reshape(m, 128)
        denom = (q_unit * q_unit).sum(dim=-1).clamp(min=1e-6)
        scale = ((w_rot * q_unit).sum(dim=-1) / denom).clamp(min=1e-6)
    scale_fp16 = scale.to(torch.float16)
    return scale_fp16, idx, q_unit * scale_fp16.float().unsqueeze(-1)


@torch.no_grad()
def quantize_group_vq4(
    w_rot: torch.Tensor,
    cb4: torch.Tensor,
    cb4_t: torch.Tensor,
    cb4_sq: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s0, i0, r0 = quantize_group_vq2(w_rot, cb4, cb4_t, cb4_sq, refine_steps=2)
    s1, i1, r1 = quantize_group_vq2(w_rot - r0, cb4, cb4_t, cb4_sq, refine_steps=2)
    return s0, i0, s1, i1, r0 + r1


@torch.no_grad()
def quantize_group_vq6(
    w_rot: torch.Tensor,
    cb4: torch.Tensor,
    cb4_t: torch.Tensor,
    cb4_sq: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s0, i0, r0 = quantize_group_vq2(w_rot, cb4, cb4_t, cb4_sq, refine_steps=2)
    s1, i1, r1 = quantize_group_vq2(w_rot - r0, cb4, cb4_t, cb4_sq, refine_steps=2)
    s2, i2, r2 = quantize_group_vq2(w_rot - r0 - r1, cb4, cb4_t, cb4_sq, refine_steps=2)
    return s0, i0, s1, i1, s2, i2, r0 + r1 + r2


@torch.no_grad()
def compress_matrix(
    w: torch.Tensor,
    mode: int,
    cb4: torch.Tensor,
    cb8: torch.Tensor,
    signs: torch.Tensor,
    h256: torch.Tensor,
    hessian: Optional[torch.Tensor] = None,
) -> Tuple[bytes, float]:
    """Compress [M, K] weight matrix to VortexQ v2 bytes (TYPE_VQ15 / TYPE_VQ2 / TYPE_VQ4)."""
    dev = cb4.device
    m, k = w.shape
    assert k % GROUP_SIZE == 0, f"Shape {(m, k)} incompatible with group size {GROUP_SIZE}"
    if k % BLOCK_H == 0:
        w_rot = apply_rht_256(w.to(dev, dtype=torch.float32), signs, h256)
    else:
        h128 = hadamard_matrix_128(dev)
        w_rot = apply_rht_128(w.to(dev, dtype=torch.float32), signs[:128], h128)
    w_orig_energy = float((w_rot * w_rot).sum().item())
    n_groups = k // GROUP_SIZE

    h_inv_chol = None
    if hessian is not None:
        h = hessian.to(dev, dtype=torch.float32)
        diag = torch.diag(h)
        damp = 0.01 * diag.mean().clamp(min=1e-5)
        h = h + torch.eye(k, device=dev, dtype=torch.float32) * damp
        try:
            l_mat = torch.linalg.cholesky(h)
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv_chol = torch.linalg.cholesky(h_inv, upper=True)
        except RuntimeError:
            h_inv_chol = None

    w_work = w_rot.clone()
    err_sq_total = 0.0

    if mode == TYPE_VQ15:
        sym16 = hadamard_sym16(dev)
        eff = (sym16[:, None, :] * cb8[None, :, :]).reshape(4096, 8)
        eff_t = eff.t().contiguous()
        eff_sq = (eff * eff).sum(dim=-1)

        scales_all = torch.empty((m, n_groups), dtype=torch.float16, device=dev)
        base_all = torch.empty((m, n_groups, 16), dtype=torch.uint8, device=dev)
        sym_packed_all = torch.empty((m, n_groups, 8), dtype=torch.uint8, device=dev)

        for g in range(n_groups):
            c0, c1 = g * GROUP_SIZE, (g + 1) * GROUP_SIZE
            wg = w_work[:, c0:c1]
            if h_inv_chol is None:
                sc = torch.sqrt((wg * wg).mean(dim=-1)).clamp(min=1e-6)
                for _ in range(2):
                    normed = (wg / sc.unsqueeze(-1)).reshape(m * 16, 8)
                    idx = _vq_assign(normed, eff, eff_t, eff_sq).reshape(m, 16)
                    q_unit = eff[idx.long()].reshape(m, 128)
                    sc = ((wg * q_unit).sum(dim=-1) / (q_unit * q_unit).sum(dim=-1).clamp(min=1e-6)).clamp(min=1e-6)
                sc_h = sc.to(torch.float16)
                recon = q_unit * sc_h.float().unsqueeze(-1)
                idx_group = idx
            else:
                # Block-8 Cholesky-Hessian GPTQ within each 128-group
                sc_h = torch.sqrt((wg * wg).mean(dim=-1)).clamp(min=1e-6).to(torch.float16)
                s_f = sc_h.float()
                err_group = torch.zeros_like(wg)
                idx_group = torch.empty((m, 16), dtype=torch.int32, device=dev)
                h_sub = h_inv_chol[c0:c1, c0:c1]
                for b8 in range(16):
                    j0, j1 = b8 * 8, (b8 + 1) * 8
                    w8 = wg[:, j0:j1]
                    idx8 = _vq_assign(w8 / s_f.unsqueeze(-1), eff, eff_t, eff_sq)
                    idx_group[:, b8] = idx8
                    q8 = eff[idx8.long()] * s_f.unsqueeze(-1)
                    d_inv = torch.linalg.inv(h_sub[j0:j1, j0:j1])
                    e8 = (w8 - q8) @ d_inv
                    err_group[:, j0:j1] = e8
                    if j1 < GROUP_SIZE:
                        wg[:, j1:] -= e8 @ h_sub[j0:j1, j1:]
                q_unit = eff[idx_group.long()].reshape(m, 128)
                sc_h = (
                    (w_rot[:, c0:c1] * q_unit).sum(dim=-1)
                    / (q_unit * q_unit).sum(dim=-1).clamp(min=1e-6)
                ).clamp(min=1e-6).to(torch.float16)
                if c1 < k:
                    w_work[:, c1:] -= err_group @ h_inv_chol[c0:c1, c1:]
                recon = q_unit * sc_h.float().unsqueeze(-1)

            scales_all[:, g] = sc_h
            base_all[:, g] = (idx_group & 255).to(torch.uint8)
            sym_nib = ((idx_group >> 8) & 15).to(torch.uint8)  # [M, 16]
            sym_packed_all[:, g] = sym_nib[:, 0::2] | (sym_nib[:, 1::2] << 4)
            diff = w_rot[:, c0:c1] - recon
            err_sq_total += float((diff * diff).sum().item())

        payload = (
            scales_all.cpu().numpy().tobytes()
            + base_all.cpu().numpy().tobytes()
            + sym_packed_all.cpu().numpy().tobytes()
        )
    elif mode == TYPE_VQ2:
        cb4_t = cb4.t().contiguous()
        cb4_sq = (cb4 * cb4).sum(dim=-1)
        scales_all = torch.empty((m, n_groups), dtype=torch.float16, device=dev)
        indices_all = torch.empty((m, n_groups, 32), dtype=torch.uint8, device=dev)
        for g in range(n_groups):
            c0, c1 = g * GROUP_SIZE, (g + 1) * GROUP_SIZE
            wg = w_work[:, c0:c1]
            if h_inv_chol is None:
                s, idx, recon = quantize_group_vq2(wg, cb4, cb4_t, cb4_sq, refine_steps=2)
                scales_all[:, g] = s
                indices_all[:, g] = idx
                diff = w_rot[:, c0:c1] - recon
                err_sq_total += float((diff * diff).sum().item())
            else:
                s_init = torch.sqrt((wg * wg).mean(dim=-1)).clamp(min=1e-6).to(torch.float16)
                s_f = s_init.float()
                err_group = torch.zeros_like(wg)
                idx_group = torch.empty((m, 32), dtype=torch.uint8, device=dev)
                h_sub = h_inv_chol[c0:c1, c0:c1]
                for b4 in range(32):
                    j0, j1 = b4 * 4, (b4 + 1) * 4
                    w4 = wg[:, j0:j1]
                    idx4 = _vq_assign(w4 / s_f.unsqueeze(-1), cb4, cb4_t, cb4_sq).to(torch.uint8)
                    idx_group[:, b4] = idx4
                    q4 = cb4[idx4.long()] * s_f.unsqueeze(-1)
                    d_inv = torch.linalg.inv(h_sub[j0:j1, j0:j1])
                    e4 = (w4 - q4) @ d_inv
                    err_group[:, j0:j1] = e4
                    if j1 < GROUP_SIZE:
                        wg[:, j1:] -= e4 @ h_sub[j0:j1, j1:]
                q_unit = cb4[idx_group.long()].reshape(m, 128)
                s_opt = (
                    (w_rot[:, c0:c1] * q_unit).sum(dim=-1)
                    / (q_unit * q_unit).sum(dim=-1).clamp(min=1e-6)
                ).clamp(min=1e-6).to(torch.float16)
                scales_all[:, g] = s_opt
                indices_all[:, g] = idx_group
                if c1 < k:
                    w_work[:, c1:] -= err_group @ h_inv_chol[c0:c1, c1:]
                recon = q_unit * s_opt.float().unsqueeze(-1)
                diff = w_rot[:, c0:c1] - recon
                err_sq_total += float((diff * diff).sum().item())
        payload = scales_all.cpu().numpy().tobytes() + indices_all.cpu().numpy().tobytes()
    elif mode == TYPE_VQ4:
        cb4_t = cb4.t().contiguous()
        cb4_sq = (cb4 * cb4).sum(dim=-1)
        s0_all = torch.empty((m, n_groups), dtype=torch.float16, device=dev)
        s1_all = torch.empty((m, n_groups), dtype=torch.float16, device=dev)
        i0_all = torch.empty((m, n_groups, 32), dtype=torch.uint8, device=dev)
        i1_all = torch.empty((m, n_groups, 32), dtype=torch.uint8, device=dev)
        for g in range(n_groups):
            c0, c1 = g * GROUP_SIZE, (g + 1) * GROUP_SIZE
            wg = w_work[:, c0:c1]
            s0, i0, s1, i1, recon = quantize_group_vq4(wg, cb4, cb4_t, cb4_sq)
            if h_inv_chol is not None and c1 < k:
                d_inv = torch.linalg.inv(h_inv_chol[c0:c1, c0:c1])
                err_g = (wg - recon) @ d_inv
                w_work[:, c1:] -= err_g @ h_inv_chol[c0:c1, c1:]
            s0_all[:, g] = s0
            s1_all[:, g] = s1
            i0_all[:, g] = i0
            i1_all[:, g] = i1
            diff = w_rot[:, c0:c1] - recon
            err_sq_total += float((diff * diff).sum().item())
        payload = (
            s0_all.cpu().numpy().tobytes()
            + s1_all.cpu().numpy().tobytes()
            + i0_all.cpu().numpy().tobytes()
            + i1_all.cpu().numpy().tobytes()
        )
    elif mode == TYPE_VQ6:
        cb4_t = cb4.t().contiguous()
        cb4_sq = (cb4 * cb4).sum(dim=-1)
        s0_all = torch.empty((m, n_groups), dtype=torch.float16, device=dev)
        s1_all = torch.empty((m, n_groups), dtype=torch.float16, device=dev)
        s2_all = torch.empty((m, n_groups), dtype=torch.float16, device=dev)
        i0_all = torch.empty((m, n_groups, 32), dtype=torch.uint8, device=dev)
        i1_all = torch.empty((m, n_groups, 32), dtype=torch.uint8, device=dev)
        i2_all = torch.empty((m, n_groups, 32), dtype=torch.uint8, device=dev)
        for g in range(n_groups):
            c0, c1 = g * GROUP_SIZE, (g + 1) * GROUP_SIZE
            wg = w_work[:, c0:c1]
            s0, i0, s1, i1, s2, i2, recon = quantize_group_vq6(wg, cb4, cb4_t, cb4_sq)
            if h_inv_chol is not None and c1 < k:
                d_inv = torch.linalg.inv(h_inv_chol[c0:c1, c0:c1])
                err_g = (wg - recon) @ d_inv
                w_work[:, c1:] -= err_g @ h_inv_chol[c0:c1, c1:]
            s0_all[:, g] = s0
            s1_all[:, g] = s1
            s2_all[:, g] = s2
            i0_all[:, g] = i0
            i1_all[:, g] = i1
            i2_all[:, g] = i2
            diff = w_rot[:, c0:c1] - recon
            err_sq_total += float((diff * diff).sum().item())
        payload = (
            s0_all.cpu().numpy().tobytes()
            + s1_all.cpu().numpy().tobytes()
            + s2_all.cpu().numpy().tobytes()
            + i0_all.cpu().numpy().tobytes()
            + i1_all.cpu().numpy().tobytes()
            + i2_all.cpu().numpy().tobytes()
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    snr_db = 10.0 * math.log10(max(w_orig_energy, 1e-12) / max(err_sq_total, 1e-12))
    return payload, snr_db


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def pack_tokenizer_blob(tokenizer_dir: Path) -> bytes:
    tok_path = tokenizer_dir / "tokenizer.json"
    tik_path = tokenizer_dir / "tiktoken.model"
    if tok_path.exists():
        data = json.loads(tok_path.read_text(encoding="utf-8"))
        model = data["model"]
        vocab: Dict[str, int] = dict(model["vocab"])
        for added in data.get("added_tokens", []):
            vocab[added["content"]] = int(added["id"])
        vocab_size = max(vocab.values()) + 1
        id_to_tok = [""] * vocab_size
        for tok, tid in vocab.items():
            if 0 <= tid < vocab_size:
                id_to_tok[tid] = tok

        merges_raw = model.get("merges", [])
        merges: List[Tuple[int, int, int]] = []
        for entry in merges_raw:
            if isinstance(entry, list):
                a, b = entry[0], entry[1]
            else:
                parts = entry.split(" ")
                if len(parts) != 2:
                    continue
                a, b = parts
            ab = a + b
            if a in vocab and b in vocab and ab in vocab:
                merges.append((vocab[a], vocab[b], vocab[ab]))
    elif tik_path.exists():
        import base64

        b2u = _gpt2_bytes_to_unicode()
        bytes_to_rank: Dict[bytes, int] = {}
        rank_to_bytes: Dict[int, bytes] = {}
        for line in tik_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            b64, r_str = line.split()
            raw = base64.b64decode(b64)
            r = int(r_str)
            bytes_to_rank[raw] = r
            rank_to_bytes[r] = raw

        added_tokens: Dict[int, str] = {}
        tc_path = tokenizer_dir / "tokenizer_config.json"
        if tc_path.exists():
            tc_data = json.loads(tc_path.read_text(encoding="utf-8"))
            for tid_s, info in tc_data.get("added_tokens_decoder", {}).items():
                if isinstance(info, dict) and "content" in info:
                    added_tokens[int(tid_s)] = info["content"]

        max_id = max(max(rank_to_bytes.keys(), default=0), max(added_tokens.keys(), default=0))
        vocab_size = max_id + 1
        id_to_tok = [""] * vocab_size
        for r, raw in rank_to_bytes.items():
            id_to_tok[r] = "".join(b2u[b] for b in raw)
        for tid, content in added_tokens.items():
            if 0 <= tid < vocab_size:
                id_to_tok[tid] = content

        # Reconstruct canonical BPE merge triples (ia, ib, iab) in rank order
        merges = []
        for r in sorted(rank_to_bytes.keys()):
            raw = rank_to_bytes[r]
            if len(raw) < 2:
                continue
            best = None
            best_score = 1 << 62
            for split in range(1, len(raw)):
                ra = bytes_to_rank.get(raw[:split])
                if ra is None or ra >= r:
                    continue
                rb = bytes_to_rank.get(raw[split:])
                if rb is None or rb >= r:
                    continue
                sc = max(ra, rb)
                if sc < best_score:
                    best_score = sc
                    best = (ra, rb, r)
            if best is not None:
                merges.append(best)
    else:
        raise FileNotFoundError(f"Neither tokenizer.json nor tiktoken.model found in {tokenizer_dir}")

    chunks = [struct.pack("<II", vocab_size, len(merges))]
    for s in id_to_tok:
        b = s.encode("utf-8")
        chunks.append(struct.pack("<H", len(b)))
        chunks.append(b)
    for ia, ib, iab in merges:
        chunks.append(struct.pack("<III", ia, ib, iab))
    return b"".join(chunks)


@dataclass
class TensorEntry:
    name: str
    qtype: int
    rows: int
    cols: int
    offset: int
    nbytes: int


class VXQWriter:
    """Writes a 64-byte-aligned .vxq v2 model file (with 4D + 8D codebooks)."""

    HEADER_FMT = "<4sIIIIIIIIIIIffIIIQQQ"
    HEADER_SIZE = 256

    def __init__(
        self,
        out_path: Path,
        cfg: dict,
        cb4_fp16: np.ndarray,
        cb8_fp16: np.ndarray,
        signs_fp32: np.ndarray,
        tok_blob: bytes,
    ):
        self.out_path = out_path
        self.cfg = cfg
        self.cb4_fp16 = np.ascontiguousarray(cb4_fp16, dtype=np.float16)
        self.cb8_fp16 = np.ascontiguousarray(cb8_fp16, dtype=np.float16)
        self.signs_fp32 = np.ascontiguousarray(signs_fp32, dtype=np.float32)
        self.entries: List[TensorEntry] = []
        self._f = open(out_path, "wb")
        self._f.write(b"\x00" * self.HEADER_SIZE)
        # Codebook block: cb4 (2048 B) + signs (1024 B) + cb8 (4096 B)
        self._align(64)
        self.codebook_offset = self._f.tell()
        assert self.cb4_fp16.nbytes == 2048 and self.signs_fp32.nbytes == 1024 and self.cb8_fp16.nbytes == 4096
        self._f.write(self.cb4_fp16.tobytes())
        self._f.write(self.signs_fp32.tobytes())
        self._f.write(self.cb8_fp16.tobytes())
        # Tokenizer
        self._align(64)
        self.tokenizer_offset = self._f.tell()
        self._f.write(tok_blob)
        self._align(64)

    def _align(self, alignment: int = 64) -> None:
        pos = self._f.tell()
        rem = pos % alignment
        if rem:
            self._f.write(b"\x00" * (alignment - rem))

    def add_tensor(self, name: str, qtype: int, rows: int, cols: int, data: bytes) -> None:
        self._align(64)
        offset = self._f.tell()
        self._f.write(data)
        self.entries.append(TensorEntry(name, qtype, rows, cols, offset, len(data)))

    def finish(self) -> None:
        self._align(64)
        dir_offset = self._f.tell()
        dir_json = json.dumps(
            [
                {
                    "name": e.name,
                    "qtype": e.qtype,
                    "rows": e.rows,
                    "cols": e.cols,
                    "offset": e.offset,
                    "nbytes": e.nbytes,
                }
                for e in self.entries
            ]
        ).encode("utf-8")
        self._f.write(struct.pack("<Q", len(dir_json)))
        self._f.write(dir_json)

        c = self.cfg
        header = struct.pack(
            self.HEADER_FMT,
            MAGIC,
            VERSION,
            int(c["vocab_size"]),
            int(c["hidden_size"]),
            int(c["intermediate_size"]),
            int(c["num_hidden_layers"]),
            int(c["num_attention_heads"]),
            int(c["num_key_value_heads"]),
            int(c["head_dim"]),
            int(c.get("max_position_embeddings", 32768)),
            int(c.get("bos_token_id", 151643)),
            int(c.get("eos_token_id", 151645)),
            float(c.get("rms_norm_eps", 1e-6)),
            float(c.get("rope_theta", 1000000.0)),
            int(c.get("has_qkv_bias", 1)),
            int(c.get("tie_word_embeddings", 0)),
            len(self.entries),
            int(self.codebook_offset),
            int(self.tokenizer_offset),
            int(dir_offset),
        )
        assert len(header) <= self.HEADER_SIZE
        self._f.seek(0)
        self._f.write(header)
        self._f.close()
