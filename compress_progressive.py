#!/usr/bin/env python3
"""
VortexQ Bit-Sliced Mid-Riser RHT-256 INT8 Progressive Compressor & Converter
===========================================================================
Stores Q3 / Q4 / Q6 / Q8 weights in 4 non-overlapping bit-plane files totaling
~8.125 bpw (the exact payload size of a single Q8 model, saving 47-60% disk &
HuggingFace storage compared to hosting separate Q3 + Q4 + Q6 + Q8 models):

  - <stem>.p0_q3.vxq : VXQ2 header, codebooks, RHT-256 signs, tokenizer,
                       non-sliced FP32/FP16/BF16 tensors, FP16 group-128 scales,
                       and packed top 3 bits (b7..b5)  [3.125 bpw]
  - <stem>.p1_q4.vxq : VXP1 header + packed bit b4     [+1.000 bpw -> Q4 = 4.125 bpw]
  - <stem>.p2_q6.vxq : VXP1 header + packed bits b3..b2[+2.000 bpw -> Q6 = 6.125 bpw]
  - <stem>.p3_q8.vxq : VXP1 header + packed bits b1..b0[+2.000 bpw -> Q8 = 8.125 bpw]

Mid-Riser Uniform Grid (Group-128 in RHT-256 rotated space):
  u in [0..255] represents (u - 127.5) * s:
    - Top 3 bits (u >> 5) -> 8-level mid-riser Q3:  (2*q3 - 7)  * 16 * s  (+-16, +-48, +-80, +-112 * s)
    - Top 4 bits (u >> 4) -> 16-level mid-riser Q4: (2*q4 - 15) *  8 * s
    - Top 6 bits (u >> 2) -> 64-level mid-riser Q6: (2*q6 - 63) *  2 * s
    - All 8 bits (u)      -> 256-level mid-riser Q8: ((u ^ 0x80) + 0.5) * s

SIMD 4-Byte Lane Swizzled Packing (32 weights per block = 8 x 4-byte dp4a vectors):
  - p0: 12 bytes / 32 weights (3 x uint32) — natively executable by prog_q3_dp4a without conversion!
  - p1:  4 bytes / 32 weights (1 x uint32) — 1-shift merge with p0 into native Q4 int2 dp4a layout!
  - p2:  8 bytes / 32 weights (2 x uint32) — 1-shift merge with Q4 into native Q6 dp4a layout!
  - p3:  8 bytes / 32 weights (2 x uint32) — 1-shift merge with Q6 into exact Q8 int4 dp4a layout!

Works with pure NumPy (zero PyTorch dependency) and automatically uses PyTorch/CUDA
for fast RHT-256 when torch is installed.

Usage:
  # 1) Convert an existing VortexQ v8 Q8 .vxq (or multi-shard set) to progressive planes:
  python3 compress_progressive.py convert-vxq model-v8-q8.vxq --out-dir ./prog_models [--mode midriser|lossless]

  # 2) Compress a HuggingFace SafeTensors model directly to progressive planes:
  python3 compress_progressive.py compress --model Qwen/Qwen4-35B-A3B --out-dir ./prog_models [--shard-layers 0]

  # 3) Inspect and verify progressive plane files:
  python3 compress_progressive.py inspect ./prog_models/model.p0_q3.vxq
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False

# ============================================================================
# Format Constants (100% compatible with VortexQ v2/v8 VXQHeader & qtypes)
# ============================================================================
VXQ_MAGIC = b"VXQ2"
VXQ_VERSION = 2
VXQ_HEADER_FMT = "<4sIIIIIIIIIIIffIIIQQQ"
VXQ_HEADER_SIZE = 256

VXP_MAGIC = b"VXP1"
VXP_VERSION = 1
# 64-byte compact plane-delta header:
#   magic[4], version, plane_id, bits_per_weight, group_size,
#   flags (bit0: 0=midriser, 1=lossless-sym), num_tensors, reserved0,
#   dir_offset, base_checksum, reserved1[2]
VXP_HEADER_FMT = "<4sIIIIIIIQQQQ"
VXP_HEADER_SIZE = 64
assert struct.calcsize(VXP_HEADER_FMT) == VXP_HEADER_SIZE

BLOCK_H = 256
GROUP_SIZE = 128

# Existing VortexQ qtypes
TYPE_VQ2 = 2
TYPE_VQ4 = 4
TYPE_VQ6 = 6
TYPE_Q8 = 7
TYPE_BF16 = 8
TYPE_VQ15 = 15
TYPE_FP16 = 16
TYPE_MOE_MIXED = 20
TYPE_FP32 = 32
TYPE_U8_BIT = 64

# New Progressive Bit-Sliced qtypes
TYPE_PROG_Q3 = 21       # On-disk p0 + GPU Q3 (3.125 bpw)
TYPE_PROG_Q4 = 22       # GPU Q4 (4.125 bpw)
TYPE_PROG_Q6 = 23       # GPU Q6 (6.125 bpw)
TYPE_PROG_Q8 = 24       # GPU Q8 mid-riser (8.125 bpw)
TYPE_MOE_PROG = 25      # On-disk MoE container: E contiguous TYPE_PROG_Q3 slices
TYPE_PROG_SYMM_BIT = 128  # Flag: bijective lossless symmetric grid (u - 128)*s instead of (u - 127.5)*s

PLANE_SUFFIXES = (
    ".p0_q3.vxq",
    ".p1_q4.vxq",
    ".p2_q6.vxq",
    ".p3_q8.vxq",
)
PLANE_BPW = (3, 1, 2, 2)


# ============================================================================
# RHT-256 / RHT-128 (Matches compress.py & CUDA kernels bit-for-bit)
# ============================================================================
def make_hadamard_signs(seed: int = 20260405) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=BLOCK_H)


def hadamard_matrix_np(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    steps = int(round(math.log2(n)))
    assert (1 << steps) == n
    for _ in range(steps):
        h = np.block([[h, h], [h, -h]])
    return (h * (1.0 / math.sqrt(float(n)))).astype(np.float32)


_H256_NP: Optional[np.ndarray] = None
_H128_NP: Optional[np.ndarray] = None


def apply_rht_np(w: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Apply RHT-256 if K % 256 == 0, else RHT-128 (pure NumPy)."""
    global _H256_NP, _H128_NP
    orig_shape = w.shape
    k = orig_shape[-1]
    wf = np.ascontiguousarray(w, dtype=np.float32)
    if k % 256 == 0:
        if _H256_NP is None:
            _H256_NP = hadamard_matrix_np(256)
        y = wf.reshape(-1, k // 256, 256) * signs[None, None, :]
        y = y @ _H256_NP
        return y.reshape(orig_shape)
    assert k % 128 == 0, f"K={k} must be a multiple of 128"
    if _H128_NP is None:
        _H128_NP = hadamard_matrix_np(128)
    y = wf.reshape(-1, k // 128, 128) * signs[:128][None, None, :]
    y = y @ _H128_NP
    return y.reshape(orig_shape)


def invert_rht_np(w_rot: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Invert RHT-256 / RHT-128 (pure NumPy)."""
    global _H256_NP, _H128_NP
    orig_shape = w_rot.shape
    k = orig_shape[-1]
    wf = np.ascontiguousarray(w_rot, dtype=np.float32)
    if k % 256 == 0:
        if _H256_NP is None:
            _H256_NP = hadamard_matrix_np(256)
        y = (wf.reshape(-1, k // 256, 256) @ _H256_NP) * signs[None, None, :]
        return y.reshape(orig_shape)
    assert k % 128 == 0, f"K={k} must be a multiple of 128"
    if _H128_NP is None:
        _H128_NP = hadamard_matrix_np(128)
    y = (wf.reshape(-1, k // 128, 128) @ _H128_NP) * signs[:128][None, None, :]
    return y.reshape(orig_shape)


def apply_rht_auto(w: np.ndarray, signs: np.ndarray, use_cuda: bool = True) -> np.ndarray:
    """Apply RHT-256/128 using PyTorch CUDA if available, else NumPy."""
    if use_cuda and _HAS_TORCH and torch.cuda.is_available():
        dev = torch.device("cuda")
        k = w.shape[-1]
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(dev)
        st = torch.from_numpy(signs).to(dev)
        if k % 256 == 0:
            if _H256_NP is None:
                _H256_NP = hadamard_matrix_np(256)
            ht = torch.from_numpy(_H256_NP).to(dev)
            y = (wt.reshape(-1, k // 256, 256) * st) @ ht
        else:
            assert k % 128 == 0, f"K={k} must be a multiple of 128"
            if _H128_NP is None:
                _H128_NP = hadamard_matrix_np(128)
            ht = torch.from_numpy(_H128_NP).to(dev)
            y = (wt.reshape(-1, k // 128, 128) * st[:128]) @ ht
        return y.reshape(w.shape).cpu().numpy()
    return apply_rht_np(w, signs)


# ============================================================================
# Mid-Riser Group-128 Q8 Quantization & Dequantization (Q3 / Q4 / Q6 / Q8)
# ============================================================================
def quantize_midriser_q8(
    w_rot: np.ndarray,
    group_size: int = GROUP_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize rotated weights [M, K] onto a 256-level mid-riser grid:
       w_hat(u) = (u - 127.5) * s0,  u in [0..255].
    Returns (s0_fp16 [M, K//128], u_uint8 [M, K]).
    """
    assert w_rot.ndim == 2
    M, K = w_rot.shape
    assert K % group_size == 0, f"K={K} must be divisible by {group_size}"
    ng = K // group_size
    wg = np.ascontiguousarray(w_rot, dtype=np.float32).reshape(M, ng, group_size)
    amax = np.maximum(np.max(np.abs(wg), axis=-1), 1e-8)
    s0 = (amax / 127.5).astype(np.float16)
    sf = np.maximum(s0.astype(np.float32), 1e-8)[..., None]
    u = np.clip(np.floor(wg / sf + 128.0), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(s0), np.ascontiguousarray(u.reshape(M, K))


def dequantize_progressive(
    s0: np.ndarray,
    u: np.ndarray,
    bits: int = 8,
    symmetric_grid: bool = False,
    group_size: int = GROUP_SIZE,
) -> np.ndarray:
    """Dequantize progressive uint8 codes `u` at bit-width `bits` in {3, 4, 6, 8}.

    - Mid-riser grid (symmetric_grid=False):
        u represents (u - 127.5) * s0
        Top `b` bits qb = u >> (8-b) reconstruct midpoint:
          (qb - (2^(b-1) - 0.5)) * 2^(8-b) * s0
        Q3: +-16, +-48, +-80, +-112 * s0
        Q4: +-8, +-24, ..., +-120 * s0
        Q6: +-2, +-6, ..., +-126 * s0
        Q8: (u - 127.5) * s0
    - Lossless-symmetric grid (symmetric_grid=True, u = q_sym + 128):
        u represents (u - 128.0) * s0 (bit-exact to existing TYPE_Q8 at Q8!)
        Top `b` bits qb = u >> (8-b) reconstruct midpoint:
          ((qb - (2^(b-1) - 0.5)) * 2^(8-b) - 0.5) * s0  (for b < 8)
          (u - 128.0) * s0                               (for b == 8)
    """
    assert bits in (3, 4, 6, 8), f"Unsupported progressive bits={bits}"
    M, K = u.shape
    ng = K // group_size
    sf = s0.astype(np.float32).reshape(M, ng, 1)
    ug = u.reshape(M, ng, group_size)
    shift = 8 - bits
    step = float(1 << shift)
    qb = (ug >> shift).astype(np.float32)
    if not symmetric_grid:
        offset = float((1 << (bits - 1)) - 0.5)
        w_rec = (qb - offset) * step * sf
    else:
        if bits == 8:
            w_rec = (ug.astype(np.float32) - 128.0) * sf
        else:
            offset = float((1 << (bits - 1)) - 0.5)
            w_rec = ((qb - offset) * step - 0.5) * sf
    return w_rec.reshape(M, K)


def compute_snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    err64 = ref64 - approx.astype(np.float64)
    sig = float(np.sum(ref64 * ref64))
    err = float(np.sum(err64 * err64))
    if err <= 1e-30:
        return float("inf")
    return 10.0 * math.log10(max(sig, 1e-30) / err)


# ============================================================================
# SIMD 4-Byte Lane Swizzled Bit-Plane Packing & Unpacking (Pure Vectorized NumPy)
# ============================================================================
def pack_bitplanes(u: np.ndarray) -> Tuple[bytes, bytes, bytes, bytes]:
    """Split uint8 matrix `u` [M, K] (K % 32 == 0) into 4 non-overlapping bit planes:
      - p0: top 3 bits (b7..b5) -> 12 bytes / 32 weights (3.000 bpw)
      - p1: bit b4              ->  4 bytes / 32 weights (1.000 bpw)
      - p2: bits b3..b2         ->  8 bytes / 32 weights (2.000 bpw)
      - p3: bits b1..b0         ->  8 bytes / 32 weights (2.000 bpw)

    Within every 32-weight block, weights are grouped into 8 x 4-byte SIMD vectors
    v[k, b] = u[4*k + b] (k in 0..7, b in 0..3) so GPU dp4a kernels unpack 32 weights
    in parallel across 4-byte SIMD lanes with zero cross-byte bit-gather loops!
    """
    assert u.dtype == np.uint8 and u.ndim == 2
    M, K = u.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    n32 = K // 32

    # Shape [M, n32, 8, 4]: axis 2 = k (0..7), axis 3 = byte lane b (0..3)
    blk = u.reshape(M, n32, 8, 4)

    # --- Plane 0: 3 bits (b7..b5) -> 3 bytes per byte-lane = 3 x uint32 per 32 weights ---
    v = (blk >> 5) & 0x07  # [M, n32, 8, 4]
    w0 = (v[:, :, 0, :] | (v[:, :, 1, :] << 3) | ((v[:, :, 2, :] & 0x03) << 6)).astype(np.uint8)
    w1 = ((v[:, :, 2, :] >> 2) | (v[:, :, 3, :] << 1) | (v[:, :, 4, :] << 4) | ((v[:, :, 5, :] & 0x01) << 7)).astype(np.uint8)
    w2 = ((v[:, :, 5, :] >> 1) | (v[:, :, 6, :] << 2) | (v[:, :, 7, :] << 5)).astype(np.uint8)
    # Stack as [M, n32, 3, 4] bytes -> each [3, 4] is 3 little-endian uint32 words!
    p0 = np.ascontiguousarray(np.stack([w0, w1, w2], axis=2), dtype=np.uint8)

    # --- Plane 1: 1 bit (b4) -> 1 byte per byte-lane = 1 x uint32 per 32 weights ---
    b4 = (blk >> 4) & 0x01
    p1_b = (
        b4[:, :, 0, :]
        | (b4[:, :, 1, :] << 1)
        | (b4[:, :, 2, :] << 2)
        | (b4[:, :, 3, :] << 3)
        | (b4[:, :, 4, :] << 4)
        | (b4[:, :, 5, :] << 5)
        | (b4[:, :, 6, :] << 6)
        | (b4[:, :, 7, :] << 7)
    ).astype(np.uint8)
    p1 = np.ascontiguousarray(p1_b, dtype=np.uint8)

    # --- Plane 2: 2 bits (b3..b2) -> 2 bytes per byte-lane = 2 x uint32 per 32 weights ---
    b32 = (blk >> 2) & 0x03
    p2_lo = (b32[:, :, 0, :] | (b32[:, :, 1, :] << 2) | (b32[:, :, 2, :] << 4) | (b32[:, :, 3, :] << 6)).astype(np.uint8)
    p2_hi = (b32[:, :, 4, :] | (b32[:, :, 5, :] << 2) | (b32[:, :, 6, :] << 4) | (b32[:, :, 7, :] << 6)).astype(np.uint8)
    p2 = np.ascontiguousarray(np.stack([p2_lo, p2_hi], axis=2), dtype=np.uint8)

    # --- Plane 3: 2 bits (b1..b0) -> 2 bytes per byte-lane = 2 x uint32 per 32 weights ---
    b10 = blk & 0x03
    p3_lo = (b10[:, :, 0, :] | (b10[:, :, 1, :] << 2) | (b10[:, :, 2, :] << 4) | (b10[:, :, 3, :] << 6)).astype(np.uint8)
    p3_hi = (b10[:, :, 4, :] | (b10[:, :, 5, :] << 2) | (b10[:, :, 6, :] << 4) | (b10[:, :, 7, :] << 6)).astype(np.uint8)
    p3 = np.ascontiguousarray(np.stack([p3_lo, p3_hi], axis=2), dtype=np.uint8)

    return p0.tobytes(), p1.tobytes(), p2.tobytes(), p3.tobytes()


def unpack_bitplanes(
    M: int,
    K: int,
    p0_bytes: bytes,
    p1_bytes: Optional[bytes] = None,
    p2_bytes: Optional[bytes] = None,
    p3_bytes: Optional[bytes] = None,
) -> np.ndarray:
    """Reassemble bit planes (p0, optional p1, p2, p3) into uint8 [M, K] codes.
    Missing lower planes are left as zero bits, so:
      - p0 only         -> (u & 0xE0), top 3 bits exact
      - p0 + p1         -> (u & 0xF0), top 4 bits exact
      - p0 + p1 + p2    -> (u & 0xFC), top 6 bits exact
      - p0 + p1 + p2+p3 -> exact original uint8 u (0 max error!)
    """
    assert K % 32 == 0
    n32 = K // 32
    p0 = np.frombuffer(p0_bytes, dtype=np.uint8).reshape(M, n32, 3, 4)
    w0, w1, w2 = p0[:, :, 0, :], p0[:, :, 1, :], p0[:, :, 2, :]

    q3 = np.empty((M, n32, 8, 4), dtype=np.uint8)
    q3[:, :, 0, :] = w0 & 0x07
    q3[:, :, 1, :] = (w0 >> 3) & 0x07
    q3[:, :, 2, :] = ((w0 >> 6) & 0x03) | ((w1 & 0x01) << 2)
    q3[:, :, 3, :] = (w1 >> 1) & 0x07
    q3[:, :, 4, :] = (w1 >> 4) & 0x07
    q3[:, :, 5, :] = ((w1 >> 7) & 0x01) | ((w2 & 0x03) << 1)
    q3[:, :, 6, :] = (w2 >> 2) & 0x07
    q3[:, :, 7, :] = (w2 >> 5) & 0x07

    u = (q3 << 5).astype(np.uint8)

    if p1_bytes is not None:
        p1 = np.frombuffer(p1_bytes, dtype=np.uint8).reshape(M, n32, 4)
        for k in range(8):
            u[:, :, k, :] |= ((p1 >> k) & 0x01) << 4

    if p2_bytes is not None:
        p2 = np.frombuffer(p2_bytes, dtype=np.uint8).reshape(M, n32, 2, 4)
        p2_lo, p2_hi = p2[:, :, 0, :], p2[:, :, 1, :]
        for k in range(4):
            u[:, :, k, :] |= ((p2_lo >> (2 * k)) & 0x03) << 2
            u[:, :, k + 4, :] |= ((p2_hi >> (2 * k)) & 0x03) << 2

    if p3_bytes is not None:
        p3 = np.frombuffer(p3_bytes, dtype=np.uint8).reshape(M, n32, 2, 4)
        p3_lo, p3_hi = p3[:, :, 0, :], p3[:, :, 1, :]
        for k in range(4):
            u[:, :, k, :] |= (p3_lo >> (2 * k)) & 0x03
            u[:, :, k + 4, :] |= (p3_hi >> (2 * k)) & 0x03

    return np.ascontiguousarray(u.reshape(M, K), dtype=np.uint8)


# ============================================================================
# FNV-1a 64-bit Checksum (Matches C++ vortexq_progressive.cuh)
# ============================================================================
def fnv1a64_update(h: int, data: bytes) -> int:
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


FNV1A64_INIT = 0xCBF29CE484222325


# ============================================================================
# Progressive 4-Plane Writer (p0_q3.vxq + p1_q4.vxq + p2_q6.vxq + p3_q8.vxq)
# ============================================================================
@dataclass
class TensorEntry:
    name: str
    qtype: int
    rows: int
    cols: int
    offset: int
    nbytes: int


class ProgressiveVXQWriter:
    """Writes a 4-plane progressive VortexQ model set:
      <stem>.p0_q3.vxq : Full VXQ2 container (header + codebooks + signs + tokenizer + non-sliced + s0/p0)
      <stem>.p1_q4.vxq : VXP1 delta container (bit b4)
      <stem>.p2_q6.vxq : VXP1 delta container (bits b3..b2)
      <stem>.p3_q8.vxq : VXP1 delta container (bits b1..b0)
    """

    def __init__(
        self,
        out_stem: Path,
        cfg: dict,
        cb4_fp16: np.ndarray,
        cb8_fp16: np.ndarray,
        signs_fp32: np.ndarray,
        tok_blob: bytes,
        symmetric_grid: bool = False,
    ):
        self.out_stem = Path(out_stem)
        self.paths = [Path(str(self.out_stem) + suf) for suf in PLANE_SUFFIXES]
        self.cfg = cfg
        self.symmetric_grid = symmetric_grid
        self.sym_flag = TYPE_PROG_SYMM_BIT if symmetric_grid else 0

        self.cb4_fp16 = np.ascontiguousarray(cb4_fp16, dtype=np.float16)
        self.cb8_fp16 = np.ascontiguousarray(cb8_fp16, dtype=np.float16)
        self.signs_fp32 = np.ascontiguousarray(signs_fp32, dtype=np.float32)
        assert self.cb4_fp16.nbytes == 2048 and self.signs_fp32.nbytes == 1024 and self.cb8_fp16.nbytes == 4096

        self.checksum = fnv1a64_update(FNV1A64_INIT, self.signs_fp32.tobytes())
        self.entries: List[List[TensorEntry]] = [[], [], [], []]

        self._files = [open(p, "wb") for p in self.paths]
        # p0: standard VXQ2 header + codebook/signs + tokenizer
        f0 = self._files[0]
        f0.write(b"\x00" * VXQ_HEADER_SIZE)
        self._align(0, 64)
        self.codebook_offset = f0.tell()
        f0.write(self.cb4_fp16.tobytes())
        f0.write(self.signs_fp32.tobytes())
        f0.write(self.cb8_fp16.tobytes())
        self._align(0, 64)
        self.tokenizer_offset = f0.tell()
        f0.write(tok_blob)
        self._align(0, 64)

        # p1..p3: compact 64-byte VXP1 headers
        for pid in (1, 2, 3):
            self._files[pid].write(b"\x00" * VXP_HEADER_SIZE)

    def _align(self, pid: int, alignment: int = 64) -> None:
        f = self._files[pid]
        pos = f.tell()
        rem = pos % alignment
        if rem:
            f.write(b"\x00" * (alignment - rem))

    def _write_entry(self, pid: int, name: str, qtype: int, rows: int, cols: int, data: bytes) -> None:
        self._align(pid, 64)
        f = self._files[pid]
        off = f.tell()
        f.write(data)
        self.entries[pid].append(TensorEntry(name, qtype, rows, cols, off, len(data)))

    def _update_checksum_meta(self, name: str, rows: int, cols: int) -> None:
        self.checksum = fnv1a64_update(
            self.checksum,
            name.encode("utf-8") + struct.pack("<II", rows, cols),
        )

    def add_raw_tensor(self, name: str, qtype: int, rows: int, cols: int, data: bytes) -> None:
        """Write a non-sliced tensor (FP32 norm, FP16 router, BF16 embed, etc.) into p0 only."""
        self._write_entry(0, name, qtype, rows, cols, data)

    def add_progressive_tensor(
        self,
        name: str,
        s0_fp16: np.ndarray,
        u_uint8: np.ndarray,
        is_moe: bool = False,
    ) -> None:
        """Slice a Group-128 progressive tensor into p0 (s0+p0), p1, p2, p3."""
        M, K = u_uint8.shape
        assert s0_fp16.shape == (M, K // GROUP_SIZE)
        p0_b, p1_b, p2_b, p3_b = pack_bitplanes(u_uint8)
        s0_b = np.ascontiguousarray(s0_fp16, dtype=np.float16).tobytes()
        qt_base = (TYPE_MOE_PROG if is_moe else TYPE_PROG_Q3) | self.sym_flag
        self._update_checksum_meta(name, M, K)
        self._write_entry(0, name, qt_base, M, K, s0_b + p0_b)
        self._write_entry(1, name, qt_base, M, K, p1_b)
        self._write_entry(2, name, qt_base, M, K, p2_b)
        self._write_entry(3, name, qt_base, M, K, p3_b)

    def add_progressive_moe_experts(
        self,
        name: str,
        expert_s0_list: List[np.ndarray],
        expert_u_list: List[np.ndarray],
    ) -> None:
        """Write E MoE experts [M_e, K_e] as contiguous per-expert slices in TYPE_MOE_PROG.
        Each expert e in p0 is [s0_e (M_e*ng*2 B), p0_e (M_e*K_e*3/8 B)],
        and in p1/p2/p3 is [pK_e (M_e*K_e*bpw/8 B)], with zero wasted padding.
        """
        E = len(expert_u_list)
        assert E > 0 and len(expert_s0_list) == E
        M_e, K_e = expert_u_list[0].shape
        assert K_e % GROUP_SIZE == 0
        total_M = E * M_e
        qt_base = TYPE_MOE_PROG | self.sym_flag
        self._update_checksum_meta(name, total_M, K_e)

        # Stream each expert directly to disk so peak RAM stays tiny even for 512-expert Hy4.1!
        offs = []
        for pid in range(4):
            self._align(pid, 64)
            offs.append(self._files[pid].tell())
        lens = [0, 0, 0, 0]

        for e in range(E):
            s0_e = np.ascontiguousarray(expert_s0_list[e], dtype=np.float16)
            u_e = np.ascontiguousarray(expert_u_list[e], dtype=np.uint8)
            assert u_e.shape == (M_e, K_e) and s0_e.shape == (M_e, K_e // GROUP_SIZE)
            p0_b, p1_b, p2_b, p3_b = pack_bitplanes(u_e)
            s0_b = s0_e.tobytes()
            chunks = (s0_b + p0_b, p1_b, p2_b, p3_b)
            for pid in range(4):
                self._files[pid].write(chunks[pid])
                lens[pid] += len(chunks[pid])

        for pid in range(4):
            self.entries[pid].append(TensorEntry(name, qt_base, total_M, K_e, offs[pid], lens[pid]))

    def finish(self) -> List[Path]:
        # Finalize p0 (standard VXQ2 directory + header)
        self._align(0, 64)
        f0 = self._files[0]
        dir_off0 = f0.tell()
        dir_json0 = json.dumps(
            [
                {
                    "name": e.name,
                    "qtype": e.qtype,
                    "rows": e.rows,
                    "cols": e.cols,
                    "offset": e.offset,
                    "nbytes": e.nbytes,
                }
                for e in self.entries[0]
            ],
            separators=(",", ":"),
        ).encode("utf-8")
        f0.write(struct.pack("<Q", len(dir_json0)))
        f0.write(dir_json0)

        c = self.cfg
        hdr0 = struct.pack(
            VXQ_HEADER_FMT,
            VXQ_MAGIC,
            VXQ_VERSION,
            int(c["vocab_size"]),
            int(c["hidden_size"]),
            int(c["intermediate_size"]),
            int(c["num_hidden_layers"]),
            int(c["num_attention_heads"]),
            int(c["num_key_value_heads"]),
            int(c["head_dim"]),
            int(c.get("max_position_embeddings", 32768)),
            int(c.get("bos_token_id", 0)),
            int(c.get("eos_token_id", 0)),
            float(c.get("rms_norm_eps", 1e-6)),
            float(c.get("rope_theta", 1000000.0)),
            int(c.get("has_qkv_bias", 0)),
            int(c.get("tie_word_embeddings", 0)),
            len(self.entries[0]),
            int(self.codebook_offset),
            int(self.tokenizer_offset),
            int(dir_off0),
        )
        f0.seek(0)
        f0.write(hdr0)
        f0.close()

        # Finalize p1..p3 (compact VXP1 directory + header)
        flags = 1 if self.symmetric_grid else 0
        for pid in (1, 2, 3):
            self._align(pid, 64)
            fp = self._files[pid]
            dir_off = fp.tell()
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
                    for e in self.entries[pid]
                ],
                separators=(",", ":"),
            ).encode("utf-8")
            fp.write(struct.pack("<Q", len(dir_json)))
            fp.write(dir_json)

            hdrp = struct.pack(
                VXP_HEADER_FMT,
                VXP_MAGIC,
                VXP_VERSION,
                pid,
                PLANE_BPW[pid],
                GROUP_SIZE,
                flags,
                len(self.entries[pid]),
                0,
                int(dir_off),
                int(self.checksum),
                0,
                0,
            )
            fp.seek(0)
            fp.write(hdrp)
            fp.close()

        return self.paths


# ============================================================================
# Converter: Existing VortexQ v8 Q8 .vxq -> 4-Plane Progressive Bit-Sliced .vxq
# ============================================================================
def _read_vxq_metadata(vxq_path: Path):
    with open(vxq_path, "rb") as f:
        raw_hdr = f.read(struct.calcsize(VXQ_HEADER_FMT))
        hdr = struct.unpack(VXQ_HEADER_FMT, raw_hdr)
        magic = hdr[0]
        if magic not in (b"VXQ1", b"VXQ2"):
            raise ValueError(f"Unsupported VXQ magic {magic!r} in {vxq_path}")
        cfg = {
            "vocab_size": hdr[2],
            "hidden_size": hdr[3],
            "intermediate_size": hdr[4],
            "num_hidden_layers": hdr[5],
            "num_attention_heads": hdr[6],
            "num_key_value_heads": hdr[7],
            "head_dim": hdr[8],
            "max_position_embeddings": hdr[9],
            "bos_token_id": hdr[10],
            "eos_token_id": hdr[11],
            "rms_norm_eps": hdr[12],
            "rope_theta": hdr[13],
            "has_qkv_bias": hdr[14],
            "tie_word_embeddings": hdr[15],
        }
        cb_off, tok_off, dir_off = hdr[17], hdr[18], hdr[19]

        f.seek(cb_off)
        cb4_fp16 = np.frombuffer(f.read(2048), dtype=np.float16).copy()
        signs_fp32 = np.frombuffer(f.read(1024), dtype=np.float32).copy()
        cb8_fp16 = np.frombuffer(f.read(4096), dtype=np.float16).copy()

        f.seek(dir_off)
        dir_len = struct.unpack("<Q", f.read(8))[0]
        entries = json.loads(f.read(dir_len).decode("utf-8"))

        tok_end = dir_off
        for m in entries:
            if m["offset"] > tok_off:
                tok_end = min(tok_end, m["offset"])
        f.seek(tok_off)
        tok_blob = f.read(tok_end - tok_off)
        # Strip trailing 64-byte alignment padding? Not required; exact copy preserves offsets/size.
    return cfg, cb4_fp16, cb8_fp16, signs_fp32, tok_blob, entries


def _q8_sym_to_prog(
    s_sym: np.ndarray,
    q_i8: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert symmetric Group-128 Q8 (s_sym fp16, q_i8 int8) to progressive (s0, u_uint8).
    - mode == 'lossless': bijective u = uint8(q_i8 ^ 0x80) = q_i8 + 128, exact s0 = s_sym (0 error at Q8!).
    - mode == 'midriser': re-quantizes w_rot = q_i8 * s_sym onto pure mid-riser (u - 127.5) * s_mr.
    """
    if mode == "lossless":
        u = np.bitwise_xor(q_i8.view(np.uint8), np.uint8(0x80))
        return np.ascontiguousarray(s_sym, dtype=np.float16), np.ascontiguousarray(u, dtype=np.uint8)
    elif mode == "midriser":
        M, K = q_i8.shape
        ng = K // GROUP_SIZE
        w_rot = (q_i8.reshape(M, ng, GROUP_SIZE).astype(np.float32) * s_sym.astype(np.float32)[..., None]).reshape(M, K)
        return quantize_midriser_q8(w_rot)
    raise ValueError(f"Unknown mode: {mode}")


def _detect_num_experts_in_moe_mixed(blob: bytes, total_rows: int, cols: int) -> Optional[int]:
    """Inspect TYPE_MOE_MIXED header table to determine num_experts and verify all experts are TYPE_Q8."""
    # First ExpMeta entry's byte_off is aligned to 64 >= E * 16.
    if len(blob) < 64:
        return None
    first_off = struct.unpack_from("<Q", blob, 0)[0]
    if first_off < 16 or first_off > len(blob):
        return None
    # Count valid non-decreasing offsets before first_off (max E = first_off // 16)
    max_e = first_off // 16
    # Find E by checking candidates that divide total_rows and have monotonic offsets matching Q8 size
    ng = cols // GROUP_SIZE
    for e_cand in range(max_e, 0, -1):
        if total_rows % e_cand != 0:
            continue
        m_e = total_rows // e_cand
        exp_q8_bytes = m_e * ng * 2 + m_e * cols
        ok = True
        prev_off = 0
        for e in range(e_cand):
            off, qt, _pad = struct.unpack_from("<QII", blob, e * 16)
            if off < prev_off or off + exp_q8_bytes > len(blob):
                ok = False
                break
            if (qt & ~TYPE_U8_BIT) != TYPE_Q8:
                ok = False
                break
            prev_off = off + exp_q8_bytes
        if ok:
            return e_cand
    return None


def convert_vxq_to_progressive(
    in_vxq: Path,
    out_stem: Path,
    mode: str = "lossless",
    verbose: bool = True,
) -> Dict[str, object]:
    """Convert an existing VortexQ v8 Q8 .vxq file into 4 progressive bit-plane files.
    Returns summary metrics dict (sizes, ratio, tensor counts).
    """
    t0 = time.time()
    cfg, cb4_fp16, cb8_fp16, signs_fp32, tok_blob, entries = _read_vxq_metadata(in_vxq)
    symmetric_grid = (mode == "lossless")

    writer = ProgressiveVXQWriter(
        out_stem=out_stem,
        cfg=cfg,
        cb4_fp16=cb4_fp16,
        cb8_fp16=cb8_fp16,
        signs_fp32=signs_fp32,
        tok_blob=tok_blob,
        symmetric_grid=symmetric_grid,
    )

    n_prog_dense = 0
    n_prog_moe = 0
    n_passthrough = 0

    with open(in_vxq, "rb") as fin:
        for m in entries:
            name = m["name"]
            qt = int(m["qtype"])
            rows = int(m["rows"])
            cols = int(m["cols"])
            off = int(m["offset"])
            nbytes = int(m["nbytes"])
            fin.seek(off)

            if qt == TYPE_Q8 and (cols % GROUP_SIZE == 0):
                ng = cols // GROUP_SIZE
                s_bytes = rows * ng * 2
                q_bytes = rows * cols
                assert nbytes == s_bytes + q_bytes, f"{name}: unexpected Q8 size {nbytes}"
                s_sym = np.frombuffer(fin.read(s_bytes), dtype=np.float16).reshape(rows, ng)
                q_i8 = np.frombuffer(fin.read(q_bytes), dtype=np.int8).reshape(rows, cols)
                s0, u = _q8_sym_to_prog(s_sym, q_i8, mode=mode)
                writer.add_progressive_tensor(name, s0, u, is_moe=False)
                n_prog_dense += 1
            elif qt == TYPE_MOE_MIXED and (cols % GROUP_SIZE == 0):
                blob = fin.read(nbytes)
                num_e = _detect_num_experts_in_moe_mixed(blob, rows, cols)
                if num_e is not None:
                    m_e = rows // num_e
                    ng = cols // GROUP_SIZE
                    s_bytes = m_e * ng * 2
                    q_bytes = m_e * cols
                    s0_list, u_list = [], []
                    for e in range(num_e):
                        e_off, _eqt, _pad = struct.unpack_from("<QII", blob, e * 16)
                        s_sym = np.frombuffer(blob, dtype=np.float16, count=m_e * ng, offset=e_off).reshape(m_e, ng)
                        q_i8 = np.frombuffer(blob, dtype=np.int8, count=m_e * cols, offset=e_off + s_bytes).reshape(m_e, cols)
                        s0_e, u_e = _q8_sym_to_prog(s_sym, q_i8, mode=mode)
                        s0_list.append(s0_e)
                        u_list.append(u_e)
                    writer.add_progressive_moe_experts(name, s0_list, u_list)
                    n_prog_moe += 1
                else:
                    # Mixed non-Q8 MoE: keep intact in p0
                    writer.add_raw_tensor(name, qt, rows, cols, blob)
                    n_passthrough += 1
            else:
                data = fin.read(nbytes)
                writer.add_raw_tensor(name, qt, rows, cols, data)
                n_passthrough += 1

    paths = writer.finish()
    orig_size = in_vxq.stat().st_size
    plane_sizes = [p.stat().st_size for p in paths]
    total_size = sum(plane_sizes)
    ratio = total_size / max(orig_size, 1)
    dt = time.time() - t0

    if verbose:
        print(
            f"[progressive] Converted {in_vxq.name} ({orig_size/1e6:.2f} MB) -> 4 planes "
            f"(total={total_size/1e6:.2f} MB, ratio={ratio:.5f}x | mode={mode} | "
            f"dense={n_prog_dense}, moe={n_prog_moe}, raw={n_passthrough}) in {dt:.2f}s"
        )
        for pid, (p, sz) in enumerate(zip(paths, plane_sizes)):
            print(f"    p{pid}: {p.name:48s}  {sz/1e6:8.2f} MB ({100.0*sz/max(orig_size,1):5.2f}% of Q8)")

    return {
        "paths": paths,
        "orig_size": orig_size,
        "plane_sizes": plane_sizes,
        "total_size": total_size,
        "ratio": ratio,
        "n_prog_dense": n_prog_dense,
        "n_prog_moe": n_prog_moe,
        "n_passthrough": n_passthrough,
        "checksum": writer.checksum,
    }


# ============================================================================
# Direct SafeTensors -> Progressive Bit-Sliced Compressor (Dense & MoE)
# ============================================================================
def _discover_vxq_shards(path_str: str) -> List[Path]:
    p = Path(path_str)
    if p.is_dir():
        cands = sorted(p.glob("*.shard-*.vxq"))
        if cands:
            return cands
        return sorted(p.glob("*.vxq"))
    if ".shard-" in p.name:
        prefix = p.name.split(".shard-")[0] + ".shard-"
        return sorted(p.parent.glob(prefix + "*.vxq"))
    return [p]


def _default_dummy_codebooks() -> Tuple[np.ndarray, np.ndarray]:
    """Compact deterministic Gaussian placeholder codebooks for pure-progressive VXQ2 headers."""
    rng = np.random.default_rng(20261207)
    cb4 = rng.standard_normal((256, 4)).astype(np.float16)
    cb8 = rng.standard_normal((256, 8)).astype(np.float16)
    return cb4, cb8


def compress_safetensors_to_progressive(
    model_dir_or_repo: str,
    out_dir: Path,
    stem: str = "",
    seed: int = 20260405,
    keep_bf16_embed: bool = True,
    max_layers: int = 0,
    hf_repo: str = "",
) -> List[Path]:
    """Directly compress a HuggingFace SafeTensors model (dense or MoE) into
    4 non-overlapping progressive mid-riser bit-plane files (.p0_q3/.p1_q4/.p2_q6/.p3_q8.vxq).
    """
    from safetensors import safe_open

    src = Path(model_dir_or_repo)
    if not src.is_dir():
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(model_dir_or_repo, allow_patterns=["*.json", "*.safetensors", "tiktoken.model"]))

    with open(src / "config.json", "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    tc = raw_cfg.get("text_config", raw_cfg)

    idx_path = src / "model.safetensors.index.json"
    if idx_path.exists():
        with open(idx_path, "r", encoding="utf-8") as f:
            weight_map: Dict[str, str] = json.load(f)["weight_map"]
    else:
        single = src / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors or index.json in {src}")
        with safe_open(str(single), framework="np") as sf:
            weight_map = {k: "model.safetensors" for k in sf.keys()}

    handles: Dict[str, object] = {}

    def load_np(key: str) -> np.ndarray:
        sh = weight_map[key]
        if sh not in handles:
            handles[sh] = safe_open(str(src / sh), framework="pt" if _HAS_TORCH else "np")
        t = handles[sh].get_tensor(key)
        if _HAS_TORCH and isinstance(t, torch.Tensor):
            return t.float().cpu().numpy()
        return np.asarray(t, dtype=np.float32)

    # Pack tokenizer blob using compress.py helper if available, else minimal empty table
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import compress as vxq_mod
        tok_blob = vxq_mod.pack_tokenizer_blob(src)
    except Exception:
        tok_blob = struct.pack("<II", 0, 0)

    num_layers = int(tc.get("num_hidden_layers", 0))
    if max_layers > 0:
        num_layers = min(num_layers, max_layers)
    eos_raw = tc.get("eos_token_id", 0)
    eos_id = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)
    bos_id = int(tc.get("bos_token_id", 0) or 0)
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 1000000.0)))

    cfg_dict = {
        "vocab_size": int(tc["vocab_size"]),
        "hidden_size": int(tc["hidden_size"]),
        "intermediate_size": int(tc.get("moe_intermediate_size", tc.get("intermediate_size", 0))),
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(tc["num_attention_heads"]),
        "num_key_value_heads": int(tc.get("num_key_value_heads", tc["num_attention_heads"])),
        "head_dim": int(tc.get("head_dim", tc.get("qk_head_dim", tc["hidden_size"] // tc["num_attention_heads"]))),
        "max_position_embeddings": int(tc.get("max_position_embeddings", 32768)),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "rope_theta": rope_theta,
        "has_qkv_bias": 0,
        "tie_word_embeddings": int(bool(tc.get("tie_word_embeddings", False))),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    if not stem:
        stem = src.name + "-progressive"
    out_stem = out_dir / stem

    signs_np = make_hadamard_signs(seed=seed)
    cb4_fp16, cb8_fp16 = _default_dummy_codebooks()
    writer = ProgressiveVXQWriter(out_stem, cfg_dict, cb4_fp16, cb8_fp16, signs_np, tok_blob, symmetric_grid=False)

    snrs = {3: [], 4: [], 6: [], 8: []}

    def quant_and_add(vxq_name: str, w: np.ndarray, is_moe_3d: bool = False):
        if is_moe_3d:
            E, M_e, K_e = w.shape
            s0_list, u_list = [], []
            for e in range(E):
                wr = apply_rht_auto(w[e], signs_np)
                s0_e, u_e = quantize_midriser_q8(wr)
                s0_list.append(s0_e)
                u_list.append(u_e)
                if e == 0:
                    for b in (3, 4, 6, 8):
                        snrs[b].append(compute_snr_db(wr, dequantize_progressive(s0_e, u_e, b)))
            writer.add_progressive_moe_experts(vxq_name, s0_list, u_list)
        else:
            wr = apply_rht_auto(w, signs_np)
            s0, u = quantize_midriser_q8(wr)
            for b in (3, 4, 6, 8):
                snrs[b].append(compute_snr_db(wr, dequantize_progressive(s0, u, b)))
            writer.add_progressive_tensor(vxq_name, s0, u, is_moe=False)

    for key in sorted(weight_map.keys()):
        arr = load_np(key)
        # Skip layers past max_layers
        if max_layers > 0 and ".layers." in key:
            after = key.split(".layers.", 1)[1]
            li = int(after.split(".", 1)[0])
            if li >= max_layers:
                continue

        if key.endswith("embed_tokens.weight"):
            if keep_bf16_embed:
                # Pack raw BF16 (top 16 bits of float32)
                u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
                bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
                writer.add_raw_tensor("embed_tokens", TYPE_BF16, arr.shape[0], arr.shape[1], bf16.tobytes())
            else:
                quant_and_add("embed_tokens", arr)
        elif key == "lm_head.weight":
            quant_and_add("lm_head", arr)
        elif arr.ndim == 3 and (arr.shape[-1] % GROUP_SIZE == 0) and (".experts." in key):
            quant_and_add(key, arr, is_moe_3d=True)
        elif arr.ndim == 2 and (arr.shape[-1] % GROUP_SIZE == 0) and arr.shape[0] >= 16 and (".gate.weight" not in key):
            quant_and_add(key, arr, is_moe_3d=False)
        elif arr.ndim == 2:
            f16 = np.ascontiguousarray(arr, dtype=np.float16)
            writer.add_raw_tensor(key, TYPE_FP16, f16.shape[0], f16.shape[1], f16.tobytes())
        else:
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            writer.add_raw_tensor(key, TYPE_FP32, 1, f32.size, f32.tobytes())

    paths = writer.finish()
    print(f"[progressive] Compressed {src} -> {out_stem}.p[0..3]_*.vxq")
    for pid, p in enumerate(paths):
        print(f"    p{pid}: {p.name:48s} {p.stat().st_size/1e6:8.2f} MB")
    if snrs[8]:
        print(
            f"[progressive] Mean SNR: Q3={np.mean(snrs[3]):.2f} dB | Q4={np.mean(snrs[4]):.2f} dB | "
            f"Q6={np.mean(snrs[6]):.2f} dB | Q8={np.mean(snrs[8]):.2f} dB"
        )

    if hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(hf_repo, repo_type="model", exist_ok=True)
        for p in paths:
            print(f"[progressive] Uploading {p.name} -> {hf_repo}...", flush=True)
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=hf_repo, repo_type="model")

    return paths


# ============================================================================
# Plane Inspection & Verification Helper
# ============================================================================
def inspect_progressive(p0_path: Path) -> Dict[str, object]:
    p0_str = str(p0_path)
    if not p0_str.endswith(".p0_q3.vxq"):
        raise ValueError(f"Expected *.p0_q3.vxq path, got {p0_path}")
    stem = p0_str[: -len(".p0_q3.vxq")]
    paths = [Path(stem + suf) for suf in PLANE_SUFFIXES]

    cfg, _cb4, _cb8, signs_fp32, _tok, e0 = _read_vxq_metadata(paths[0])
    expected_ck = fnv1a64_update(FNV1A64_INIT, signs_fp32.tobytes())
    prog_tensors = []
    for m in e0:
        bqt = int(m["qtype"]) & ~(TYPE_U8_BIT | TYPE_PROG_SYMM_BIT)
        if bqt in (TYPE_PROG_Q3, TYPE_MOE_PROG):
            expected_ck = fnv1a64_update(
                expected_ck,
                m["name"].encode("utf-8") + struct.pack("<II", int(m["rows"]), int(m["cols"])),
            )
            prog_tensors.append(m)

    present = [p.exists() for p in paths]
    sizes = [p.stat().st_size if p.exists() else 0 for p in paths]
    max_bits = 3
    if present[1]:
        max_bits = 4
        if present[2]:
            max_bits = 6
            if present[3]:
                max_bits = 8

    print(f"[inspect] Base: {paths[0].name} | layers={cfg['num_hidden_layers']} H={cfg['hidden_size']} V={cfg['vocab_size']}")
    print(f"[inspect] Total tensors={len(e0)} | progressive={len(prog_tensors)} | max_available_bits=Q{max_bits}")
    for pid, (p, ok, sz) in enumerate(zip(paths, present, sizes)):
        status = f"{sz/1e6:8.2f} MB" if ok else "MISSING"
        ck_str = ""
        if pid > 0 and ok:
            with open(p, "rb") as fp:
                hp = struct.unpack(VXP_HEADER_FMT, fp.read(VXP_HEADER_SIZE))
                assert hp[0] == VXP_MAGIC, f"Bad VXP1 magic in {p}"
                assert hp[2] == pid, f"Plane ID mismatch in {p}: {hp[2]} != {pid}"
                ck_ok = (hp[9] == expected_ck)
                ck_str = " [checksum OK]" if ck_ok else f" [CHECKSUM MISMATCH: {hp[9]:#x} != {expected_ck:#x}]"
                if not ck_ok:
                    raise ValueError(f"Checksum mismatch in {p}")
        print(f"    p{pid} ({PLANE_SUFFIXES[pid]}): {status}{ck_str}")

    return {
        "paths": paths,
        "present": present,
        "sizes": sizes,
        "max_bits": max_bits,
        "checksum": expected_ck,
        "n_prog_tensors": len(prog_tensors),
    }


def main():
    ap = argparse.ArgumentParser(description="VortexQ Bit-Sliced Mid-Riser RHT-256 Progressive Weight Compressor & Converter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert-vxq", help="Convert existing Q8 .vxq file(s) to 4 progressive bit-plane files")
    p_conv.add_argument("input_vxq", help="Path to existing Q8 .vxq file (or shard-01-of-NN.vxq / directory)")
    p_conv.add_argument("--out-dir", default=".", help="Output directory for *.p[0..3]_*.vxq files")
    p_conv.add_argument("--stem", default="", help="Override output file stem (single-file mode)")
    p_conv.add_argument(
        "--mode",
        default="lossless",
        choices=("lossless", "midriser"),
        help="lossless: bijective u=q^0x80 (0 error at Q8); midriser: pure (u-127.5)*s mid-riser grid",
    )

    p_comp = sub.add_parser("compress", help="Compress HuggingFace SafeTensors model directly into 4 progressive planes")
    p_comp.add_argument("--model", required=True, help="Local model directory or HuggingFace repo ID")
    p_comp.add_argument("--out-dir", default="./models", help="Output directory")
    p_comp.add_argument("--stem", default="", help="Output file stem")
    p_comp.add_argument("--seed", type=int, default=20260405, help="RHT-256 sign seed")
    p_comp.add_argument("--quantize-embed", action="store_true", help="Progressive-quantize embed_tokens instead of BF16")
    p_comp.add_argument("--max-layers", type=int, default=0, help="Limit layers (0 = all)")
    p_comp.add_argument("--hf-repo", default="", help="Optional HuggingFace repo to upload plane files")

    p_insp = sub.add_parser("inspect", help="Inspect and checksum-verify a progressive .p0_q3.vxq plane set")
    p_insp.add_argument("p0_vxq", help="Path to *.p0_q3.vxq")

    args = ap.parse_args()
    if args.cmd == "convert-vxq":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        shards = _discover_vxq_shards(args.input_vxq)
        for sh in shards:
            stem = args.stem if (args.stem and len(shards) == 1) else sh.stem
            convert_vxq_to_progressive(sh, out_dir / stem, mode=args.mode)
    elif args.cmd == "compress":
        compress_safetensors_to_progressive(
            model_dir_or_repo=args.model,
            out_dir=Path(args.out_dir),
            stem=args.stem,
            seed=args.seed,
            keep_bf16_embed=not args.quantize_embed,
            max_layers=args.max_layers,
            hf_repo=args.hf_repo,
        )
    elif args.cmd == "inspect":
        inspect_progressive(Path(args.p0_vxq))


if __name__ == "__main__":
    main()
