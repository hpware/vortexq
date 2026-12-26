#!/usr/bin/env python3
"""
VortexQ v8 Shard-Streaming Compressor for DeepSeek-V4.1-Flash-1214 (763B / 475 GiB)
===================================================================================
Compresses `deepseek-ai/DeepSeek-V4.1-Flash-1214` layer-by-layer (streaming 1-2
safetensors shards at a time, ~12 GiB peak RAM/VRAM, optional --stream-delete so it
runs cleanly on Google Colab H100/A100 or a single 128 GB DGX Spark):

  - Profile `115gb` (DeepSeek-V4.1-Flash-1214-v8-spark-115gb.vxq):
      BF16 embed + Q8 dense/CSA2/lm_head (~10 GiB)
      + GEMQ per-expert mixed MoE: 32/384 VQ4 + 64/384 VQ2 + 288/384 VQ1.5 (~104 GiB)
      -> ~114 GiB neural backbone (fits 100% resident on 128 GB DGX Spark)
  - Profile `96gb` (DeepSeek-V4.1-Flash-1214-v8-spark-96gb.vxq):
      Q8 dense/CSA2/embed/lm_head (~10 GiB)
      + GEMQ per-expert mixed MoE: 16/384 VQ4 + 48/384 VQ2 + 320/384 VQ1.5 (~86 GiB)
      -> ~96 GiB neural backbone (fits 96 GB PRO 6000 or 128 GB Spark w/ extra headroom)

Engram 4-gram tables (shards 47 & 48, ~183 GiB) are skipped during backbone compression
and can be extracted separately via `--pack-engram` into a zero-RAM NVMe SSD file
(`DeepSeek-V4.1-Flash-1214-engram.int4`, ~92 GiB).

Usage on Colab (H100/A100) or DGX Spark:
  python3 compress_ds41.py --profile 96gb --out-dir ./models --stream-delete --hf-repo yuanhau/DeepSeek-V4.1-Flash-1214-VortexQ
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress as vxq
from compress_v8_spark import (
    TYPE_BF16,
    TYPE_Q8,
    compress_experts_batched,
    pack_bf16_matrix,
    quantize_q8_rotated,
)

# OCP MXFP4 (E2M1) 16-entry LUT (signed 4-bit: sign bit = b3, exp = b2..b1, mant = b0)
FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

DS41_PROFILES = {
    "115gb": {
        "file": "DeepSeek-V4.1-Flash-1214-v8-spark-115gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(vxq.TYPE_VQ4, 32), (vxq.TYPE_VQ2, 64), (vxq.TYPE_VQ15, 288)],
        "dn": [(vxq.TYPE_VQ4, 48), (vxq.TYPE_VQ2, 80), (vxq.TYPE_VQ15, 256)],
    },
    "96gb": {
        "file": "DeepSeek-V4.1-Flash-1214-v8-spark-96gb.vxq",
        "embed": TYPE_Q8,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(vxq.TYPE_VQ4, 16), (vxq.TYPE_VQ2, 48), (vxq.TYPE_VQ15, 320)],
        "dn": [(vxq.TYPE_VQ4, 24), (vxq.TYPE_VQ2, 64), (vxq.TYPE_VQ15, 296)],
    },
}


@torch.no_grad()
def dequant_ue8m0(scale_u8: torch.Tensor) -> torch.Tensor:
    """Convert raw uint8 E8M0 exponent tensor to float32 scale: 2^(u8 - 127)."""
    u8 = scale_u8.view(torch.uint8).to(torch.int32)
    return torch.ldexp(torch.ones_like(u8, dtype=torch.float32), u8 - 127)


@torch.no_grad()
def dequant_mxfp4(w_i8: torch.Tensor, scale_u8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """
    Dequantize DeepSeek-V4.1 MXFP4 expert tensor:
      w_i8: [M, K//2] (2 E2M1 nibbles packed per byte: lo nibble = even col, hi nibble = odd col)
      scale_u8: [M, K//32] (F8_E8M0 power-of-2 scale per 32-element block along K)
    Returns float32 [M, K].
    """
    M, K_half = w_i8.shape
    K = K_half * 2
    raw = w_i8.view(torch.uint8)
    lo = (raw & 0x0F).to(torch.int64)
    hi = ((raw >> 4) & 0x0F).to(torch.int64)
    unpacked = torch.empty((M, K), dtype=torch.float32, device=w_i8.device)
    unpacked[:, 0::2] = lut[lo]
    unpacked[:, 1::2] = lut[hi]
    sc = dequant_ue8m0(scale_u8)
    return (unpacked.view(M, K // 32, 32) * sc.unsqueeze(-1)).view(M, K)


@torch.no_grad()
def dequant_mxfp8(w_fp8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """
    Dequantize DeepSeek-V4.1 MXFP8 dense/attention tensor:
      w_fp8: [M, K] float8_e4m3fn
      scale_u8: [M//32, K//32] F8_E8M0 block-32x32 scale
    Returns float32 [M, K].
    """
    M, K = w_fp8.shape
    wf = w_fp8.to(torch.float32)
    sc = dequant_ue8m0(scale_u8)
    return (wf.view(M // 32, 32, K // 32, 32) * sc[:, None, :, None]).view(M, K)


class ShardStreamer:
    """Lazy shard loader from local dir or HuggingFace Hub with optional post-use deletion."""

    def __init__(self, repo_or_dir: str, cache_dir: str, stream_delete: bool = False):
        self.repo_or_dir = repo_or_dir
        self.is_local = os.path.isdir(repo_or_dir)
        self.cache_dir = cache_dir
        self.stream_delete = stream_delete and not self.is_local
        os.makedirs(cache_dir, exist_ok=True)
        self.index = self._load_json("model.safetensors.index.json")
        self.config = self._load_json("config.json")
        self.weight_map: dict[str, str] = self.index["weight_map"]
        self._open_handles: dict[str, object] = {}
        self._headers: dict[str, tuple[int, dict]] = {}
        self._downloaded: set[str] = set()

    def _load_json(self, fname: str) -> dict:
        if self.is_local:
            with open(os.path.join(self.repo_or_dir, fname)) as f:
                return json.load(f)
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(self.repo_or_dir, fname, local_dir=self.cache_dir)
        with open(p) as f:
            return json.load(f)

    def ensure_tokenizer_files(self) -> Path:
        if self.is_local:
            return Path(self.repo_or_dir)
        from huggingface_hub import hf_hub_download
        for fname in ("tokenizer.json", "tokenizer_config.json"):
            try:
                hf_hub_download(self.repo_or_dir, fname, local_dir=self.cache_dir)
            except Exception:
                pass
        return Path(self.cache_dir)

    def _shard_path(self, shard_name: str) -> str:
        if self.is_local:
            return os.path.join(self.repo_or_dir, shard_name)
        p = os.path.join(self.cache_dir, shard_name)
        if not os.path.exists(p):
            from huggingface_hub import hf_hub_download
            t0 = time.time()
            p = hf_hub_download(self.repo_or_dir, shard_name, local_dir=self.cache_dir)
            print(f"  [dl] {shard_name} ({os.path.getsize(p)/1e9:.2f} GB in {time.time()-t0:.1f}s)", flush=True)
            self._downloaded.add(shard_name)
        return p

    def _get_raw_tensor_u8(self, shard_path: str, name: str, device: torch.device) -> torch.Tensor:
        """Fallback raw byte reader for safetensors dtypes like F8_E8M0 on older safetensors/torch."""
        if shard_path not in self._headers:
            with open(shard_path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._headers[shard_path] = (8 + hlen, hdr)
        data_off, hdr = self._headers[shard_path]
        info = hdr[name]
        s0, s1 = info["data_offsets"]
        with open(shard_path, "rb") as f:
            f.seek(data_off + s0)
            raw = f.read(s1 - s0)
        arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(info["shape"])
        return torch.from_numpy(arr).to(device)

    def prefetch_prefix(self, prefix: str):
        """Download any shards needed for `prefix` ahead of time (for background thread)."""
        if self.is_local:
            return
        shards = sorted({sh for k, sh in self.weight_map.items() if k.startswith(prefix) and "engram" not in k})
        for sh in shards:
            self._shard_path(sh)

    def get_tensor(self, name: str, device: torch.device) -> torch.Tensor:
        from safetensors import safe_open
        shard = self.weight_map[name]
        spath = self._shard_path(shard)
        if shard not in self._open_handles:
            self._open_handles[shard] = safe_open(spath, framework="pt", device="cpu")
        try:
            return self._open_handles[shard].get_tensor(name).to(device)
        except Exception:
            return self._get_raw_tensor_u8(spath, name, device)

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def release_shards_not_needed(self, keep_prefixes: tuple[str, ...]):
        """Close (and optionally delete) shards that contain none of keep_prefixes."""
        needed_shards = {
            sh for k, sh in self.weight_map.items()
            if any(k.startswith(p) for p in keep_prefixes)
        }
        for sh in list(self._open_handles.keys()):
            if sh not in needed_shards:
                del self._open_handles[sh]
                p = os.path.join(self.cache_dir, sh)
                self._headers.pop(p, None)
                if self.stream_delete and sh in self._downloaded:
                    if os.path.exists(p):
                        os.remove(p)
                        self._downloaded.discard(sh)


def assign_layer_plan(scores: np.ndarray, spec: list[tuple[int, int]]) -> np.ndarray:
    """Assign per-expert qtypes within a layer according to expert salience scores."""
    E = len(scores)
    order = np.argsort(-scores)
    plan = np.zeros(E, dtype=np.int32)
    cur = 0
    for qtype, cnt in spec:
        end = min(E, cur + cnt)
        plan[order[cur:end]] = qtype
        cur = end
    if cur < E:
        plan[order[cur:]] = spec[-1][0]
    return plan


def pack_engram_int4(streamer: ShardStreamer, out_path: Path, dev: torch.device):
    """Extract Engram shards 47 & 48 into a compact NVMe-streamable INT4 file (~92 GiB)."""
    print(f"[ds41-engram] Packing Engram tables -> {out_path}", flush=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"ENG4", 1, 2))
        for li in (1, 14):
            w_name = f"layers.{li}.engram.embed.weight"
            s_name = f"layers.{li}.engram.embed.scale"
            print(f"  Streaming {w_name} + {s_name}...", flush=True)
            from safetensors import safe_open
            sh = streamer.weight_map[w_name]
            with safe_open(streamer._shard_path(sh), framework="pt", device="cpu") as sf:
                w_slice = sf.get_slice(w_name)
                s_slice = sf.get_slice(s_name)
                N, D = w_slice.get_shape()
                f.write(struct.pack("<IQQ", li, N, D))
                chunk = 262144
                for off in range(0, N, chunk):
                    end = min(N, off + chunk)
                    wc = w_slice[off:end, :].to(dev, dtype=torch.float32)
                    sc = dequant_ue8m0(s_slice[off:end, :].to(dev))
                    if sc.shape[1] != D:
                        blk = D // sc.shape[1]
                        wf = (wc.view(-1, sc.shape[1], blk) * sc.unsqueeze(-1)).view(-1, D)
                    else:
                        wf = wc * sc
                    rmax = wf.abs().amax(dim=-1).clamp(min=1e-8)
                    rs = (rmax / 7.0).to(torch.float16)
                    q = torch.clamp(torch.round(wf / rs.float().unsqueeze(-1)), -7, 7).to(torch.int8) + 8
                    packed = ((q[:, 0::2].to(torch.uint8) & 0x0F) | ((q[:, 1::2].to(torch.uint8) & 0x0F) << 4))
                    rs_np = rs.cpu().numpy().view(np.uint8).reshape(-1, 2)
                    pk_np = packed.cpu().numpy()
                    out_rows = np.concatenate([rs_np, pk_np], axis=1)
                    f.write(np.ascontiguousarray(out_rows).tobytes())
            streamer.release_shards_not_needed(())
    print(f"[ds41-engram] Done: {out_path.stat().st_size/(1024**3):.2f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Shard-streaming VortexQ v8 compressor for DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--profile", default="96gb", choices=list(DS41_PROFILES))
    ap.add_argument("--out-dir", default="./models")
    ap.add_argument("--cache-dir", default="/tmp/ds41_shards")
    ap.add_argument("--stream-delete", action="store_true", help="Delete each downloaded shard after compressing it (essential for Colab)")
    ap.add_argument("--max-layers", type=int, default=40, help="Limit layers for dry-run / testing (default: all 40)")
    ap.add_argument("--pack-engram", action="store_true", help="Also pack shards 47 & 48 into engram.int4 (~92 GiB)")
    ap.add_argument("--hf-repo", default="", help="Optional HuggingFace repo ID to upload finished .vxq")
    ap.add_argument("--shard-layers", type=int, default=0, help="If >0, emit resumable multi-shard .vxq files (e.g. 5 layers per ~15GB shard) and upload each shard to --hf-repo as soon as it finishes")
    ap.add_argument("--delete-after-upload", action="store_true", help="Delete each local shard right after HF upload succeeds")
    ap.add_argument("--batch-size", type=int, default=16, help="Experts per GPU batch (default: 16 w/ fused CUDA kernel)")
    ap.add_argument("--seed", type=int, default=20260405)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_files: set[str] = set()
    if args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_repo, repo_type="model", exist_ok=True)
        remote_files = set(api.list_repo_files(args.hf_repo, repo_type="model"))
        print(f"[ds41] Verified HF repo: {args.hf_repo} ({len(remote_files)} existing files)", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lut = FP4_E2M1_LUT.to(dev)
    spec = DS41_PROFILES[args.profile]
    out_path = out_dir / spec["file"]

    print(f"[ds41] Device: {dev} | Profile: {args.profile} | Output: {out_path}", flush=True)
    streamer = ShardStreamer(args.model, args.cache_dir, stream_delete=args.stream_delete)
    tc = streamer.config.get("text_config", streamer.config)

    tok_dir = streamer.ensure_tokenizer_files()
    tok_blob = vxq.pack_tokenizer_blob(tok_dir)

    signs_np = vxq.make_hadamard_signs(seed=args.seed)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.hadamard_matrix_256(dev)
    h128 = vxq.hadamard_matrix_128(dev)

    print("[ds41] Training Gaussian RHT-256 cb4 & cb8 codebooks...", flush=True)
    cb4 = vxq.train_gaussian_4d_codebook(seed=20261207, device=str(dev)).contiguous()
    cb8 = vxq.train_gaussian_8d_sym_codebook(seed=20261207, device=str(dev)).contiguous()
    cb8_n2 = cb8.pow(2).sum(dim=-1).contiguous()
    h8_signs = vxq.hadamard_sym16(dev)
    all_cb8 = (cb8.unsqueeze(1) * h8_signs.unsqueeze(0)).reshape(4096, 8)
    all_cb8_n2 = all_cb8.pow(2).sum(dim=-1)
    cb4_n2 = cb4.pow(2).sum(dim=-1).contiguous()
    cb4_t = cb4.t().contiguous()
    fast_mod = None
    if dev.type == "cuda":
        import vq_fast_cuda
        print("[ds41] Compiling fused WHT-8 VQ1.5 / VQ2 / VQ4 CUDA kernels...", flush=True)
        fast_mod = vq_fast_cuda.get_module()
        print("[ds41] Fused CUDA kernels ready!", flush=True)

    num_layers = min(args.max_layers, int(tc["num_hidden_layers"]))
    num_experts = int(tc["n_routed_experts"])
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 10000.0)))
    eos_raw = streamer.config.get("eos_token_id", tc.get("eos_token_id", 1))
    eos_id = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)
    bos_id = int(streamer.config.get("bos_token_id", tc.get("bos_token_id", 0)) or 0)

    cfg_dict = {
        "vocab_size": int(tc["vocab_size"]),
        "hidden_size": int(tc["hidden_size"]),
        "intermediate_size": int(tc["moe_intermediate_size"]),
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(tc["num_attention_heads"]),
        "num_key_value_heads": int(tc.get("num_key_value_heads", tc["num_attention_heads"])),
        "head_dim": int(tc.get("head_dim", int(tc["hidden_size"]) // int(tc["num_attention_heads"]))),
        "max_position_embeddings": int(tc.get("max_position_embeddings", 262144)),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "rope_theta": rope_theta,
        "has_qkv_bias": 0,
        "tie_word_embeddings": 0,
    }

    cb4_fp16 = cb4.cpu().numpy().astype(np.float16)
    cb8_fp16 = cb8.cpu().numpy().astype(np.float16)

    shard_layers = args.shard_layers if args.shard_layers > 0 else num_layers
    shard_ranges = [(s, min(num_layers, s + shard_layers)) for s in range(0, num_layers, shard_layers)]
    num_shards = len(shard_ranges)
    base_stem = spec["file"][:-4] if spec["file"].endswith(".vxq") else spec["file"]

    def shard_filename(si: int) -> str:
        if num_shards == 1:
            return spec["file"]
        return f"{base_stem}.shard-{si+1:02d}-of-{num_shards:02d}.vxq"

    def load_dense_f32(base_name: str) -> torch.Tensor:
        w = streamer.get_tensor(base_name + ".weight", dev)
        if streamer.has_tensor(base_name + ".scale"):
            sc = streamer.get_tensor(base_name + ".scale", dev)
            return dequant_mxfp8(w, sc)
        return w.to(torch.float32)

    dm = spec["dense"]
    bs = max(1, args.batch_size)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    for si, (l_start, l_end) in enumerate(shard_ranges):
        fname = shard_filename(si)
        if args.hf_repo and fname in remote_files:
            print(f"[ds41] Skipping shard {si+1}/{num_shards} ({fname}) — already uploaded to {args.hf_repo}!", flush=True)
            continue

        sh_path = out_dir / fname
        st0 = time.time()
        print(f"\n[ds41] === Shard {si+1}/{num_shards}: layers {l_start}..{l_end-1} -> {sh_path} ===", flush=True)
        writer = vxq.VXQWriter(sh_path, cfg_dict, cb4_fp16, cb8_fp16, signs_np, tok_blob)

        def write_lin(out_name: str, W_f32: torch.Tensor, mode: int, rotate: bool = True) -> float:
            M, K = W_f32.shape
            if K % 128 != 0:
                arr = np.ascontiguousarray(W_f32.to(torch.float16).cpu().numpy(), dtype=np.float16)
                writer.add_tensor(out_name, vxq.TYPE_FP16, M, K, arr.tobytes())
                return 60.0
            if mode == TYPE_BF16:
                buf, snr = pack_bf16_matrix(W_f32, signs, h256, rotate=rotate, h128=h128)
            elif mode == TYPE_Q8:
                buf, snr = quantize_q8_rotated(W_f32, signs, h256, h128=h128)
            else:
                buf, snr = vxq.compress_matrix(W_f32, mode, cb4, cb8, signs, h256)
            writer.add_tensor(out_name, mode, M, K, buf)
            return snr

        def write_f32(out_name: str, src_name: str):
            t = streamer.get_tensor(src_name, dev).float().cpu().numpy()
            arr = np.ascontiguousarray(t, dtype=np.float32)
            writer.add_tensor(out_name, vxq.TYPE_FP32, 1, arr.size, arr.tobytes())

        def write_f16(out_name: str, src_name: str):
            t = streamer.get_tensor(src_name, dev).to(torch.float16).cpu().numpy()
            rows = t.shape[0] if t.ndim >= 2 else 1
            arr = np.ascontiguousarray(t, dtype=np.float16)
            writer.add_tensor(out_name, vxq.TYPE_FP16, rows, arr.size // rows, arr.tobytes())

        if si == 0:
            t0 = time.time()
            pf0 = prefetch_pool.submit(streamer.prefetch_prefix, "layers.0.")
            emb_w = load_dense_f32("embed")
            emb_snr = write_lin("embed_tokens", emb_w, spec["embed"], rotate=(spec["embed"] != TYPE_BF16))
            del emb_w
            pf0.result()
            streamer.release_shards_not_needed(tuple(f"layers.{j}." for j in range(num_layers)))
            print(f"[ds41] embed({emb_snr:.2f}dB) in {time.time()-t0:.1f}s", flush=True)

        for li in range(l_start, l_end):
            lt0 = time.time()
            lp = f"layers.{li}"
            # Ensure current layer shard is downloaded, then overlap download of next layer!
            streamer.prefetch_prefix(f"{lp}.")
            next_pf = None
            if li + 1 < l_end:
                next_pf = prefetch_pool.submit(streamer.prefetch_prefix, f"layers.{li+1}.")
            elif si == num_shards - 1:
                next_pf = prefetch_pool.submit(streamer.prefetch_prefix, "head.")

            for nm, src in [
                (f"L{li}.attn_norm", f"{lp}.attn_norm.weight"),
                (f"L{li}.ffn_norm", f"{lp}.ffn_norm.weight"),
                (f"L{li}.attn.sink", f"{lp}.attn.attn_sink"),
                (f"L{li}.attn.q_norm", f"{lp}.attn.q_norm.weight"),
                (f"L{li}.attn.kv_norm", f"{lp}.attn.kv_norm.weight"),
            ]:
                if streamer.has_tensor(src):
                    write_f32(nm, src)
            for hc_tag in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
                if streamer.has_tensor(f"{lp}.{hc_tag}"):
                    write_f32(f"L{li}.{hc_tag}", f"{lp}.{hc_tag}")

            for p in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
                if streamer.has_tensor(f"{lp}.attn.{p}.weight"):
                    w_lin = load_dense_f32(f"{lp}.attn.{p}")
                    write_lin(f"L{li}.attn.{p}", w_lin, dm)
                    del w_lin
            for opt in ("compressor.norm.weight", "compressor.wgate.weight", "compressor.wkv.weight",
                        "indexer.k_norm.weight", "indexer.weights_proj.weight", "indexer.wk.weight"):
                if streamer.has_tensor(f"{lp}.attn.{opt}"):
                    write_f16(f"L{li}.attn.{opt}", f"{lp}.attn.{opt}")
            if streamer.has_tensor(f"{lp}.attn.indexer.wq_b.weight"):
                w_ix = load_dense_f32(f"{lp}.attn.indexer.wq_b")
                write_lin(f"L{li}.attn.indexer.wq_b", w_ix, dm)
                del w_ix

            gate_w = streamer.get_tensor(f"{lp}.ffn.gate.weight", dev).float()
            gate_norms = gate_w.norm(dim=-1).cpu().numpy()
            del gate_w
            write_f16(f"L{li}.moe.gate", f"{lp}.ffn.gate.weight")
            if streamer.has_tensor(f"{lp}.ffn.gate.bias"):
                write_f32(f"L{li}.moe.gate_bias", f"{lp}.ffn.gate.bias")
            if streamer.has_tensor(f"{lp}.ffn.gate.bias_vl"):
                write_f32(f"L{li}.moe.gate_bias_vl", f"{lp}.ffn.gate.bias_vl")

            if streamer.has_tensor(f"{lp}.ffn.shared_experts.w1.weight"):
                for sp in ("w1", "w2", "w3"):
                    w_sp = load_dense_f32(f"{lp}.ffn.shared_experts.{sp}")
                    write_lin(f"L{li}.moe.sh_{sp}", w_sp, dm)
                    del w_sp

            gu_plan = assign_layer_plan(gate_norms, spec["gu"])
            dn_plan = assign_layer_plan(gate_norms, spec["dn"])

            def pack_mixed_blob(slices: list[bytes | None], qtypes: list[int]) -> bytes:
                buf = bytearray(num_experts * 16)
                for e in range(num_experts):
                    pad = (64 - (len(buf) % 64)) % 64
                    if pad:
                        buf.extend(b"\x00" * pad)
                    off = len(buf)
                    struct.pack_into("<QII", buf, e * 16, off, qtypes[e], 0)
                    buf.extend(slices[e])
                return bytes(buf)

            gu_slices: list[bytes | None] = [None] * num_experts
            gu_qtypes = [0] * num_experts
            gu_snrs = []
            for qt_base in (TYPE_BF16, TYPE_Q8, vxq.TYPE_VQ6, vxq.TYPE_VQ4, vxq.TYPE_VQ2, vxq.TYPE_VQ15):
                gu_ids = np.where(gu_plan == qt_base)[0]
                for c0 in range(0, len(gu_ids), bs):
                    sub_ids = gu_ids[c0 : c0 + bs]
                    batch = []
                    for eid in sub_ids:
                        ep = f"{lp}.ffn.experts.{int(eid)}"
                        w1 = dequant_mxfp4(streamer.get_tensor(f"{ep}.w1.weight", dev), streamer.get_tensor(f"{ep}.w1.scale", dev), lut)
                        w3 = dequant_mxfp4(streamer.get_tensor(f"{ep}.w3.weight", dev), streamer.get_tensor(f"{ep}.w3.scale", dev), lut)
                        batch.append(torch.cat([w1, w3], dim=0))
                        del w1, w3
                    w_b = torch.stack(batch, dim=0)
                    del batch
                    sub_sl, qt_st, snr = compress_experts_batched(
                        w_b, qt_base, cb4, cb4_t, cb4_n2, all_cb8, all_cb8_n2, signs, h256,
                        cb8_base=cb8, cb8_base_n2=cb8_n2, fast_mod=fast_mod,
                    )
                    del w_b
                    gu_snrs.append(snr)
                    for k_i, eid in enumerate(sub_ids):
                        gu_slices[int(eid)] = sub_sl[k_i]
                        gu_qtypes[int(eid)] = qt_st
            gu_blob = pack_mixed_blob(gu_slices, gu_qtypes)
            del gu_slices
            gu_gb = len(gu_blob) / 1e9
            writer.add_tensor(f"L{li}.moe.gu", vxq.TYPE_MOE_MIXED, num_experts * 4608, 5120, gu_blob)
            del gu_blob
            torch.cuda.empty_cache()

            dn_slices: list[bytes | None] = [None] * num_experts
            dn_qtypes = [0] * num_experts
            dn_snrs = []
            for qt_base in (TYPE_BF16, TYPE_Q8, vxq.TYPE_VQ6, vxq.TYPE_VQ4, vxq.TYPE_VQ2, vxq.TYPE_VQ15):
                dn_ids = np.where(dn_plan == qt_base)[0]
                for c0 in range(0, len(dn_ids), bs):
                    sub_ids = dn_ids[c0 : c0 + bs]
                    batch = []
                    for eid in sub_ids:
                        ep = f"{lp}.ffn.experts.{int(eid)}"
                        batch.append(dequant_mxfp4(streamer.get_tensor(f"{ep}.w2.weight", dev), streamer.get_tensor(f"{ep}.w2.scale", dev), lut))
                    w_b = torch.stack(batch, dim=0)
                    del batch
                    sub_sl, qt_st, snr = compress_experts_batched(
                        w_b, qt_base, cb4, cb4_t, cb4_n2, all_cb8, all_cb8_n2, signs, h256,
                        cb8_base=cb8, cb8_base_n2=cb8_n2, fast_mod=fast_mod,
                    )
                    del w_b
                    dn_snrs.append(snr)
                    for k_i, eid in enumerate(sub_ids):
                        dn_slices[int(eid)] = sub_sl[k_i]
                        dn_qtypes[int(eid)] = qt_st
            dn_blob = pack_mixed_blob(dn_slices, dn_qtypes)
            del dn_slices
            dn_gb = len(dn_blob) / 1e9
            writer.add_tensor(f"L{li}.moe.dn", vxq.TYPE_MOE_MIXED, num_experts * 5120, 2304, dn_blob)
            del dn_blob
            torch.cuda.empty_cache()

            if next_pf is not None:
                next_pf.result()
            keep = tuple(f"layers.{j}." for j in range(li + 1, num_layers)) + ("head.", "norm.")
            streamer.release_shards_not_needed(keep)
            print(
                f"[ds41] Layer {li+1}/{num_layers} ({time.time()-lt0:.1f}s) | gu={gu_gb:.2f}GB ({np.mean(gu_snrs):.1f}dB) | dn={dn_gb:.2f}GB ({np.mean(dn_snrs):.1f}dB)",
                flush=True,
            )

        if si == num_shards - 1:
            th0 = time.time()
            if streamer.has_tensor("norm.weight"):
                write_f32("final_norm", "norm.weight")
            head_w = load_dense_f32("head")
            head_snr = write_lin("lm_head", head_w, spec["lm_head"])
            del head_w
            streamer.release_shards_not_needed(())
            print(f"[ds41] lm_head({head_snr:.2f}dB) in {time.time()-th0:.1f}s", flush=True)

        writer.finish()
        sz_gib = sh_path.stat().st_size / (1024 ** 3)
        print(f"[ds41] Finished shard {si+1}/{num_shards} ({fname}) -> {sz_gib:.2f} GiB in {time.time()-st0:.1f}s", flush=True)

        if args.hf_repo:
            from huggingface_hub import HfApi
            ut0 = time.time()
            print(f"[ds41] Uploading {fname} ({sz_gib:.2f} GiB) -> {args.hf_repo}...", flush=True)
            HfApi().upload_file(
                path_or_fileobj=str(sh_path),
                path_in_repo=fname,
                repo_id=args.hf_repo,
                repo_type="model",
                commit_message=f"Add DeepSeek-V4.1-Flash-1214 {args.profile} shard {si+1}/{num_shards} (L{l_start}-L{l_end-1}, {sz_gib:.2f} GiB)",
            )
            remote_files.add(fname)
            print(f"[ds41] Uploaded {fname} in {time.time()-ut0:.1f}s!", flush=True)
            if args.delete_after_upload:
                sh_path.unlink()
                print(f"[ds41] Deleted local {fname} to save disk", flush=True)

    prefetch_pool.shutdown(wait=True)

    if args.pack_engram:
        pack_engram_int4(streamer, out_dir / "DeepSeek-V4.1-Flash-1214-engram.int4", dev)


if __name__ == "__main__":
    main()
