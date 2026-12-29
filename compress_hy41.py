#!/usr/bin/env python3
"""
VortexQ v8 Shard-Streaming Compressor for Tencent Hy4.1-flash (220B / 410 GiB BF16)
=================================================================================
Compresses `tencent/Hy4.1-flash` layer-by-layer from native BF16 weights using
fused WHT-8 CUDA kernels (`vq_fast_cuda.py`), overlapped shard prefetching,
and resumable multi-shard HuggingFace upload:

  - Skips the 4 standalone Engram table shards (~126 GiB BF16, optional `--pack-engram`
    to pack into ~32 GiB zero-RAM NVMe `Hy4.1-flash-engram.int4`).
  - Streams & immediately deletes the 82 1-layer MoE expert shards (4.5 + 2.25 GiB/layer)
    while keeping the tiny (~7.5 GiB total) dense/MLA/DFly2.1 shards cached.
  - Profiles:
      * `42gb`: ~44 GiB resident RAM (leaves ~69 GiB free on shared 128 GB DGX Spark)
      * `56gb`: ~58 GiB resident RAM (leaves ~55 GiB free on shared 128 GB DGX Spark)
      * `72gb`: ~72 GiB resident RAM (near-Q4 quality, leaves ~40 GiB free)

Usage on Colab T4/L4/A100:
  python3 compress_hy41.py --profile 56gb --shard-layers 11 --stream-delete \
    --delete-after-upload --hf-repo yuanhau/Hy4.1-flash-VortexQ
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import struct
import sys
import threading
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

HY41_PROFILES = {
    "42gb": {
        "file": "Hy4.1-flash-v8-spark-42gb.vxq",
        "embed": TYPE_Q8,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        # Out of 512 routed experts per MoE layer
        "gu": [(vxq.TYPE_VQ4, 32), (vxq.TYPE_VQ2, 96), (vxq.TYPE_VQ15, 384)],
        "dn": [(vxq.TYPE_VQ4, 48), (vxq.TYPE_VQ2, 128), (vxq.TYPE_VQ15, 336)],
    },
    "56gb": {
        "file": "Hy4.1-flash-v8-spark-56gb.vxq",
        "embed": TYPE_Q8,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(vxq.TYPE_VQ4, 64), (vxq.TYPE_VQ2, 256), (vxq.TYPE_VQ15, 192)],
        "dn": [(vxq.TYPE_VQ4, 96), (vxq.TYPE_VQ2, 256), (vxq.TYPE_VQ15, 160)],
    },
    "72gb": {
        "file": "Hy4.1-flash-v8-spark-72gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(vxq.TYPE_VQ4, 192), (vxq.TYPE_VQ2, 320)],
        "dn": [(vxq.TYPE_VQ4, 256), (vxq.TYPE_VQ2, 256)],
    },
    "80gb": {
        "file": "Hy4.1-flash-v8-spark-80gb.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(vxq.TYPE_VQ4, 512)],
        "dn": [(vxq.TYPE_VQ4, 512)],
    },
    "q8": {
        "file": "Hy4.1-flash-v8-q8.vxq",
        "embed": TYPE_BF16,
        "lm_head": TYPE_Q8,
        "dense": TYPE_Q8,
        "gu": [(TYPE_Q8, 512)],
        "dn": [(TYPE_Q8, 512)],
    },
}


class Hy41ShardStreamer:
    """Lazy shard loader that deletes single-layer expert shards immediately while caching small shared shards."""

    def __init__(self, repo_or_dir: str, cache_dir: str, stream_delete: bool = False):
        self.repo_or_dir = repo_or_dir
        self.is_local = os.path.isdir(repo_or_dir)
        self.cache_dir = cache_dir
        self.stream_delete = stream_delete and not self.is_local
        os.makedirs(cache_dir, exist_ok=True)
        self.index = self._load_json("model.safetensors.index.json")
        self.config = self._load_json("config.json")
        self.weight_map: dict[str, str] = self.index["weight_map"]
        self.expert_shards: set[str] = {
            sh for k, sh in self.weight_map.items() if ".mlp.experts." in k
        }
        self._open_handles: dict[str, object] = {}
        self._downloaded: set[str] = set()
        self._lock = threading.Lock()
        self._sh_locks: dict[str, threading.Lock] = {}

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

    def _get_shard_lock(self, shard_name: str) -> threading.Lock:
        with self._lock:
            if shard_name not in self._sh_locks:
                self._sh_locks[shard_name] = threading.Lock()
            return self._sh_locks[shard_name]

    def _shard_path(self, shard_name: str) -> str:
        if self.is_local:
            return os.path.join(self.repo_or_dir, shard_name)
        p = os.path.join(self.cache_dir, shard_name)
        if os.path.exists(p):
            return p
        with self._get_shard_lock(shard_name):
            if not os.path.exists(p):
                from huggingface_hub import hf_hub_download
                t0 = time.time()
                p = hf_hub_download(self.repo_or_dir, shard_name, local_dir=self.cache_dir)
                print(f"  [dl] {shard_name} ({os.path.getsize(p)/1e9:.2f} GB in {time.time()-t0:.1f}s)", flush=True)
                with self._lock:
                    self._downloaded.add(shard_name)
        return p

    def prefetch_layer(self, li: int):
        """Download all non-engram-embedding shards needed for layer `li`."""
        if self.is_local:
            return
        prefix = f"model.layers.{li}."
        shards = sorted({
            sh for k, sh in self.weight_map.items()
            if k.startswith(prefix) and not k.endswith("multi_head_embedding.embedding.weight")
        })
        for sh in shards:
            self._shard_path(sh)

    def prefetch_keys(self, keys: list[str]):
        if self.is_local:
            return
        shards = sorted({self.weight_map[k] for k in keys if k in self.weight_map})
        for sh in shards:
            self._shard_path(sh)

    def get_tensor(self, name: str, device: torch.device | str = "cpu") -> torch.Tensor:
        from safetensors import safe_open
        shard = self.weight_map[name]
        spath = self._shard_path(shard)
        with self._lock:
            h = self._open_handles.get(shard)
            if h is None:
                h = safe_open(spath, framework="pt", device="cpu")
                self._open_handles[shard] = h
        t = h.get_tensor(name)
        return t if str(device) == "cpu" else t.to(device)

    def get_slice(self, name: str):
        from safetensors import safe_open
        shard = self.weight_map[name]
        spath = self._shard_path(shard)
        with self._lock:
            h = self._open_handles.get(shard)
            if h is None:
                h = safe_open(spath, framework="pt", device="cpu")
                self._open_handles[shard] = h
        return h.get_slice(name)

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def release_layer_expert_shards(self, li: int):
        """Immediately close and delete single-layer MoE expert shards for layer `li`."""
        prefix = f"model.layers.{li}.mlp.experts."
        shards = {sh for k, sh in self.weight_map.items() if k.startswith(prefix)}
        with self._lock:
            for sh in shards:
                self._open_handles.pop(sh, None)
                if self.stream_delete and sh in self._downloaded:
                    p = os.path.join(self.cache_dir, sh)
                    if os.path.exists(p):
                        os.remove(p)
                    self._downloaded.discard(sh)


def assign_layer_plan(scores: np.ndarray, spec: list[tuple[int, int]]) -> np.ndarray:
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


def pack_engram_int4(streamer: Hy41ShardStreamer, out_path: Path, dev: torch.device):
    """Stream the 4 Hy4.1 Engram BF16 tables (~126 GiB) into ~32 GiB NVMe INT4 file."""
    print(f"[hy41-engram] Packing 4 Engram tables -> {out_path}", flush=True)
    eng_keys = sorted(k for k in streamer.weight_map if k.endswith("multi_head_embedding.embedding.weight"))
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"HYE4", 1, len(eng_keys)))
        for k in eng_keys:
            li = int(k.split(".")[2])
            sh = streamer.weight_map[k]
            spath = streamer._shard_path(sh)
            from safetensors import safe_open
            with safe_open(spath, framework="pt", device="cpu") as sf:
                sl = sf.get_slice(k)
                N, D = sl.get_shape()
                print(f"  Streaming L{li} engram [{N}, {D}]...", flush=True)
                f.write(struct.pack("<IQQ", li, N, D))
                chunk = 524288
                for off in range(0, N, chunk):
                    end = min(N, off + chunk)
                    wf = sl[off:end, :].to(dev, dtype=torch.float32)
                    rmax = wf.abs().amax(dim=-1).clamp(min=1e-8)
                    rs = (rmax / 7.0).to(torch.float16)
                    q = torch.clamp(torch.round(wf / rs.float().unsqueeze(-1)), -7, 7).to(torch.int8) + 8
                    packed = ((q[:, 0::2].to(torch.uint8) & 0x0F) | ((q[:, 1::2].to(torch.uint8) & 0x0F) << 4))
                    rs_np = rs.cpu().numpy().view(np.uint8).reshape(-1, 2)
                    pk_np = packed.cpu().numpy()
                    f.write(np.ascontiguousarray(np.concatenate([rs_np, pk_np], axis=1)).tobytes())
            if streamer.stream_delete and os.path.exists(spath):
                os.remove(spath)
    print(f"[hy41-engram] Done: {out_path.stat().st_size/(1024**3):.2f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Shard-streaming VortexQ v8 compressor for Tencent Hy4.1-flash")
    ap.add_argument("--model", default="tencent/Hy4.1-flash")
    ap.add_argument("--profile", default="56gb", choices=list(HY41_PROFILES))
    ap.add_argument("--profiles", default="", help="Comma-separated profiles to build in ONE download pass (e.g. q8,80gb,72gb,42gb)")
    ap.add_argument("--out-dir", default="./models")
    ap.add_argument("--cache-dir", default="/tmp/hy41_shards")
    ap.add_argument("--stream-delete", action="store_true", help="Delete each expert shard right after compressing its layer")
    ap.add_argument("--shard-layers", type=int, default=11, help="Layers per resumable output .vxq shard (default: 11 -> 4 shards)")
    ap.add_argument("--delete-after-upload", action="store_true", help="Delete local output shard right after HF upload")
    ap.add_argument("--max-layers", type=int, default=42)
    ap.add_argument("--pack-engram", action="store_true", help="Also pack the 4 Engram tables into ~32 GiB INT4 SSD file")
    ap.add_argument("--hf-repo", default="", help="HuggingFace repo ID to upload shards (e.g. yuanhau/Hy4.1-flash-VortexQ)")
    ap.add_argument("--batch-size", type=int, default=16, help="Experts per GPU batch (default: 16, safe on 15GB T4)")
    ap.add_argument("--seed", type=int, default=20260405)
    args = ap.parse_args()

    profile_list = [p.strip() for p in args.profiles.split(",") if p.strip()] if args.profiles else [args.profile]
    for p in profile_list:
        if p not in HY41_PROFILES:
            raise SystemExit(f"Unknown profile '{p}'. Choose from: {list(HY41_PROFILES)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_files: set[str] = set()
    if args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_repo, repo_type="model", exist_ok=True)
        remote_files = set(api.list_repo_files(args.hf_repo, repo_type="model"))
        print(f"[hy41] Verified HF repo: {args.hf_repo} ({len(remote_files)} existing files)", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[hy41] Device: {dev} | Profiles: {profile_list} | Model: {args.model}", flush=True)

    streamer = Hy41ShardStreamer(args.model, args.cache_dir, stream_delete=args.stream_delete)
    tc = streamer.config.get("text_config", streamer.config)
    tok_dir = streamer.ensure_tokenizer_files()
    tok_blob = vxq.pack_tokenizer_blob(tok_dir)

    signs_np = vxq.make_hadamard_signs(seed=args.seed)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.hadamard_matrix_256(dev)
    h128 = vxq.hadamard_matrix_128(dev)

    print("[hy41] Training Gaussian RHT-256 cb4 & cb8 codebooks...", flush=True)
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
        print("[hy41] Compiling fused WHT-8 VQ1.5 / VQ2 / VQ4 CUDA kernels...", flush=True)
        fast_mod = vq_fast_cuda.get_module()
        print("[hy41] Fused CUDA kernels ready!", flush=True)

    num_layers = min(args.max_layers, int(tc["num_hidden_layers"]))
    num_experts = int(tc["n_routed_experts"])
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 10000.0)))
    eos_raw = tc.get("eos_token_id", 120025)
    eos_id = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)
    bos_id = int(tc.get("bos_token_id", 120000) or 0)

    cfg_dict = {
        "vocab_size": int(tc["vocab_size"]),
        "hidden_size": int(tc["hidden_size"]),
        "intermediate_size": int(tc["moe_intermediate_size"]),
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(tc["num_attention_heads"]),
        "num_key_value_heads": int(tc.get("num_key_value_heads", tc["num_attention_heads"])),
        "head_dim": int(tc.get("qk_head_dim", tc.get("head_dim", 256))),
        "max_position_embeddings": int(tc.get("max_position_embeddings", 1048576)),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-5)),
        "rope_theta": rope_theta,
        "has_qkv_bias": 0,
        "tie_word_embeddings": 0,
    }

    cb4_fp16 = cb4.cpu().numpy().astype(np.float16)
    cb8_fp16 = cb8.cpu().numpy().astype(np.float16)

    shard_layers = args.shard_layers if args.shard_layers > 0 else num_layers
    shard_ranges = [(s, min(num_layers, s + shard_layers)) for s in range(0, num_layers, shard_layers)]
    num_shards = len(shard_ranges)

    def shard_filename(prof_name: str, si: int) -> str:
        fbase = HY41_PROFILES[prof_name]["file"]
        if num_shards == 1:
            return fbase
        stem = fbase[:-4] if fbase.endswith(".vxq") else fbase
        return f"{stem}.shard-{si+1:02d}-of-{num_shards:02d}.vxq"

    bs = max(1, args.batch_size)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    # Pre-group keys by layer for clean iteration (skipping giant Engram embedding tables)
    layer_keys: dict[int, list[str]] = {li: [] for li in range(num_layers)}
    dfly_keys: list[str] = []
    for k in sorted(streamer.weight_map.keys()):
        if k.endswith("multi_head_embedding.embedding.weight"):
            continue
        if k.startswith("model.layers."):
            li = int(k.split(".")[2])
            if li < num_layers:
                layer_keys[li].append(k)
        elif k.startswith("model.dfly_layers."):
            dfly_keys.append(k)

    def encode_lin(W_f32: torch.Tensor, mode: int, rotate: bool = True) -> tuple[int, int, int, bytes, float]:
        M, K = W_f32.shape
        if K % 128 != 0 or M < 16:
            arr = np.ascontiguousarray(W_f32.to(torch.float16).cpu().numpy(), dtype=np.float16)
            return vxq.TYPE_FP16, M, K, arr.tobytes(), 60.0
        if mode == TYPE_BF16:
            buf, snr = pack_bf16_matrix(W_f32, signs, h256, rotate=rotate, h128=h128)
        elif mode == TYPE_Q8:
            buf, snr = quantize_q8_rotated(W_f32, signs, h256, h128=h128)
        else:
            buf, snr = vxq.compress_matrix(W_f32, mode, cb4, cb8, signs, h256)
        return mode, M, K, buf, snr

    def encode_raw_tensor(src_name: str, dm: int) -> tuple[int, int, int, bytes]:
        t = streamer.get_tensor(src_name, "cpu")
        if t.dtype in (torch.int32, torch.int64):
            arr = np.ascontiguousarray(t.to(torch.int32).numpy(), dtype=np.int32)
            return vxq.TYPE_FP32, 1, arr.size, arr.tobytes()
        if t.dtype == torch.float32 or t.ndim == 1:
            arr = np.ascontiguousarray(t.float().numpy(), dtype=np.float32)
            rows = t.shape[0] if t.ndim >= 2 else 1
            return vxq.TYPE_FP32, rows, arr.size // rows, arr.tobytes()
        if t.ndim == 2 and t.shape[0] >= 128 and t.shape[1] % 256 == 0 and not src_name.endswith("gate.weight"):
            wf = t.to(dev, dtype=torch.float32)
            qtype, M, K, buf, _ = encode_lin(wf, dm)
            del wf
            return qtype, M, K, buf
        arr = np.ascontiguousarray(t.to(torch.float16).numpy(), dtype=np.float16)
        rows = t.shape[0] if t.ndim >= 2 else 1
        return vxq.TYPE_FP16, rows, arr.size // rows, arr.tobytes()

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

    for si, (l_start, l_end) in enumerate(shard_ranges):
        active_profs = [p for p in profile_list if not (args.hf_repo and shard_filename(p, si) in remote_files)]
        if not active_profs:
            print(f"[hy41] Skipping shard {si+1}/{num_shards} — all profiles already on {args.hf_repo}!", flush=True)
            continue

        st0 = time.time()
        print(f"\n[hy41] === Shard {si+1}/{num_shards}: layers {l_start}..{l_end-1} | profiles={active_profs} ===", flush=True)
        writers: dict[str, vxq.VXQWriter] = {}
        sh_paths: dict[str, Path] = {}
        for p in active_profs:
            sp = out_dir / shard_filename(p, si)
            sh_paths[p] = sp
            writers[p] = vxq.VXQWriter(sp, cfg_dict, cb4_fp16, cb8_fp16, signs_np, tok_blob)

        # Shard 0: embed_tokens (encoded once per distinct embed mode across active_profs)
        if si == 0:
            t0 = time.time()
            pf0 = prefetch_pool.submit(streamer.prefetch_layer, 0)
            emb_w = streamer.get_tensor("model.embed_tokens.weight", dev).float()
            emb_cache: dict[int, tuple[int, int, int, bytes, float]] = {}
            for p in active_profs:
                em = HY41_PROFILES[p]["embed"]
                if em not in emb_cache:
                    emb_cache[em] = encode_lin(emb_w, em, rotate=(em != TYPE_BF16))
                qt, M, K, buf, snr = emb_cache[em]
                writers[p].add_tensor("embed_tokens", qt, M, K, buf)
            del emb_w, emb_cache
            pf0.result()
            print(f"[hy41] embed_tokens done in {time.time()-t0:.1f}s", flush=True)

        # Layers in this shard (ONE BF16 download pass shared across all active profiles!)
        for li in range(l_start, l_end):
            lt0 = time.time()
            streamer.prefetch_layer(li)
            next_pf = None
            if li + 1 < l_end:
                next_pf = prefetch_pool.submit(streamer.prefetch_layer, li + 1)
            elif si == num_shards - 1:
                tail_keys = ["lm_head.weight", "model.norm.weight", "model.hc_head.hc_head_base",
                             "model.hc_head.hc_head_fn", "model.hc_head.hc_head_scale"] + dfly_keys
                next_pf = prefetch_pool.submit(streamer.prefetch_keys, tail_keys)

            # Non-expert tensors in layer li (encoded once per distinct dense mode!)
            for src_k in layer_keys[li]:
                if ".mlp.experts." in src_k:
                    continue
                short_name = f"L{li}." + src_k.split(f"model.layers.{li}.", 1)[1]
                raw_cache: dict[int, tuple[int, int, int, bytes]] = {}
                for p in active_profs:
                    dm = HY41_PROFILES[p]["dense"]
                    if dm not in raw_cache:
                        raw_cache[dm] = encode_raw_tensor(src_k, dm)
                    qt, M, K, buf = raw_cache[dm]
                    writers[p].add_tensor(short_name, qt, M, K, buf)

            # Routed MoE experts (layers 1..41) — reuse compressed expert slices across profiles!
            gu_k = f"model.layers.{li}.mlp.experts.gate_up_proj"
            dn_k = f"model.layers.{li}.mlp.experts.down_proj"
            layer_stats = []

            if streamer.has_tensor(gu_k) and streamer.has_tensor(dn_k):
                gate_w = streamer.get_tensor(f"model.layers.{li}.mlp.gate.weight", "cpu").float()
                salience = gate_w.norm(dim=-1).numpy()
                bias_k = f"model.layers.{li}.mlp.gate.e_score_correction_bias"
                if streamer.has_tensor(bias_k):
                    b = streamer.get_tensor(bias_k, "cpu").float().numpy()
                    salience = salience * (1.0 / (1.0 + np.exp(-np.clip(b, -10.0, 10.0))))

                def compress_moe_tensor_multi(tensor_key: str, short_tag: str, plan_field: str):
                    sl = streamer.get_slice(tensor_key)
                    M_e, K_e = sl.get_shape()[1], sl.get_shape()[2]
                    plans = {p: assign_layer_plan(salience, HY41_PROFILES[p][plan_field]) for p in active_profs}
                    # Collect the union of expert IDs needed at each qtype across all active profiles
                    needed: dict[int, list[int]] = {}
                    for qt_base in (TYPE_BF16, TYPE_Q8, vxq.TYPE_VQ6, vxq.TYPE_VQ4, vxq.TYPE_VQ2, vxq.TYPE_VQ15):
                        e_set = sorted({int(e) for p in active_profs for e in np.where(plans[p] == qt_base)[0]})
                        if e_set:
                            needed[qt_base] = e_set
                    # Compress each unique (qt_base, expert_id) ONCE!
                    cache_slices: dict[int, dict[int, bytes]] = {}
                    cache_qtype: dict[int, int] = {}
                    for qt_base, ids in needed.items():
                        cache_slices[qt_base] = {}
                        for c0 in range(0, len(ids), bs):
                            sub = ids[c0 : c0 + bs]
                            w_b = torch.stack([sl[int(eid)] for eid in sub], dim=0).to(dev, dtype=torch.float32)
                            sub_sl, qt_st, _snr = compress_experts_batched(
                                w_b, qt_base, cb4, cb4_t, cb4_n2, all_cb8, all_cb8_n2, signs, h256,
                                cb8_base=cb8, cb8_base_n2=cb8_n2, fast_mod=fast_mod,
                            )
                            del w_b
                            cache_qtype[qt_base] = qt_st
                            for k_i, eid in enumerate(sub):
                                cache_slices[qt_base][int(eid)] = sub_sl[k_i]
                    del sl
                    for p in active_profs:
                        pl = plans[p]
                        p_slices = [cache_slices[int(pl[e])][e] for e in range(num_experts)]
                        p_qtypes = [cache_qtype[int(pl[e])] for e in range(num_experts)]
                        blob = pack_mixed_blob(p_slices, p_qtypes)
                        del p_slices
                        writers[p].add_tensor(f"L{li}.{short_tag}", vxq.TYPE_MOE_MIXED, num_experts * M_e, K_e, blob)
                        if p == active_profs[0]:
                            layer_stats.append(f"{short_tag}({p})={len(blob)/1e9:.2f}GB")
                        del blob
                    del cache_slices
                    torch.cuda.empty_cache()

                compress_moe_tensor_multi(gu_k, "moe.gu", "gu")
                compress_moe_tensor_multi(dn_k, "moe.dn", "dn")

            if next_pf is not None:
                next_pf.result()
            streamer.release_layer_expert_shards(li)
            print(f"[hy41] Layer {li+1}/{num_layers} ({time.time()-lt0:.1f}s) | {' | '.join(layer_stats) if layer_stats else 'dense'}", flush=True)

        # Last shard: final norm, hc_head, lm_head, and DFly2.1 drafter
        if si == num_shards - 1:
            th0 = time.time()
            for top_k in ("model.norm.weight", "model.hc_head.hc_head_base", "model.hc_head.hc_head_fn", "model.hc_head.hc_head_scale"):
                if streamer.has_tensor(top_k):
                    qt, M, K, buf = encode_raw_tensor(top_k, TYPE_Q8)
                    for p in active_profs:
                        writers[p].add_tensor(top_k.replace("model.", ""), qt, M, K, buf)
            head_w = streamer.get_tensor("lm_head.weight", dev).float()
            head_cache: dict[int, tuple[int, int, int, bytes, float]] = {}
            for p in active_profs:
                lm = HY41_PROFILES[p]["lm_head"]
                if lm not in head_cache:
                    head_cache[lm] = encode_lin(head_w, lm)
                qt, M, K, buf, _ = head_cache[lm]
                writers[p].add_tensor("lm_head", qt, M, K, buf)
            del head_w, head_cache
            for dk in dfly_keys:
                raw_cache: dict[int, tuple[int, int, int, bytes]] = {}
                for p in active_profs:
                    dm = HY41_PROFILES[p]["dense"]
                    if dm not in raw_cache:
                        raw_cache[dm] = encode_raw_tensor(dk, dm)
                    qt, M, K, buf = raw_cache[dm]
                    writers[p].add_tensor(dk.replace("model.", ""), qt, M, K, buf)
            print(f"[hy41] lm_head + {len(dfly_keys)} DFly2.1 tensors done in {time.time()-th0:.1f}s", flush=True)

        for p in active_profs:
            writers[p].finish()
            sp = sh_paths[p]
            fname = sp.name
            sz_gib = sp.stat().st_size / (1024 ** 3)
            print(f"[hy41] Finished [{p}] shard {si+1}/{num_shards} ({fname}) -> {sz_gib:.2f} GiB in {time.time()-st0:.1f}s", flush=True)
            if args.hf_repo:
                from huggingface_hub import HfApi
                ut0 = time.time()
                print(f"[hy41] Uploading {fname} ({sz_gib:.2f} GiB) -> {args.hf_repo}...", flush=True)
                HfApi().upload_file(
                    path_or_fileobj=str(sp),
                    path_in_repo=fname,
                    repo_id=args.hf_repo,
                    repo_type="model",
                    commit_message=f"Add Tencent Hy4.1-flash VortexQ v8 {p} shard {si+1}/{num_shards} (L{l_start}-L{l_end-1}, {sz_gib:.2f} GiB)",
                )
                remote_files.add(fname)
                print(f"[hy41] Uploaded {fname} in {time.time()-ut0:.1f}s!", flush=True)
                if args.delete_after_upload:
                    sp.unlink()
                    print(f"[hy41] Deleted local {fname} to save disk", flush=True)

    prefetch_pool.shutdown(wait=True)

    if args.pack_engram:
        eng_path = out_dir / "Hy4.1-flash-engram.int4"
        pack_engram_int4(streamer, eng_path, dev)
        if args.hf_repo:
            from huggingface_hub import HfApi
            HfApi().upload_file(
                path_or_fileobj=str(eng_path),
                path_in_repo=eng_path.name,
                repo_id=args.hf_repo,
                repo_type="model",
                commit_message="Add Hy4.1-flash INT4 NVMe Engram lookup tables (~32 GiB)",
            )
            if args.delete_after_upload:
                eng_path.unlink()


if __name__ == "__main__":
    main()
