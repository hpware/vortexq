"""Modal serverless packer for Qwen4-35B-A3B Vision Encoder -> Qwen4-35B-A3B-vision.vxv (~448 MiB INT8)."""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("vortexq-qwen4-vision-pack")
hf_cache_vol = modal.Volume.from_name("vortexq-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "safetensors>=0.4.5", "huggingface_hub>=0.27.0", "numpy>=1.26.0")
)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def pack_qwen4_vision(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    hf_repos: list[str] = ["yuanhau/Qwen4-35B-A3B-VortexQ", "yuanhau/Qwen4-35B-A3B-Uncensored-VortexQ"],
    out_name: str = "Qwen4-35B-A3B-vision.vxv",
) -> dict:
    import json
    import struct
    import time

    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from safetensors import safe_open

    t0 = time.time()
    # Download only index + config first, then only the shards containing model.visual.*
    meta_dir = Path(snapshot_download(model_id, allow_patterns=["config.json", "model.safetensors.index.json"]))
    cfg = json.loads((meta_dir / "config.json").read_text())
    vc = cfg["vision_config"]
    wmap = json.loads((meta_dir / "model.safetensors.index.json").read_text())["weight_map"]
    vis_shards = sorted({fname for k, fname in wmap.items() if k.startswith("model.visual.")})
    print(f"Visual shards needed: {len(vis_shards)}: {vis_shards}", flush=True)
    local_dir = Path(snapshot_download(model_id, allow_patterns=["config.json", "model.safetensors.index.json"] + vis_shards))

    handles = {}
    def get_t(name: str) -> torch.Tensor:
        fn = wmap[name]
        if fn not in handles:
            handles[fn] = safe_open(str(local_dir / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(name).float()

    # Format: VXV1
    # Header (64 bytes): magic "VXV1", version=1, depth, hidden, inter, num_heads, patch_size, merge_size, num_pos, out_hidden, rope_theta(f32), num_tensors, dir_offset(u64), reserved(8B)
    # Tensors: TYPE_FP32=0, TYPE_FP16=1, TYPE_I8=2 (per-row int8: [rows, cols] int8 + [rows] fp16 scales)
    entries = []
    blobs = []
    cur_off = 64

    def add_tensor(name: str, qtype: int, rows: int, cols: int, data: bytes):
        nonlocal cur_off
        pad = (64 - (cur_off % 64)) % 64
        if pad:
            blobs.append(b"\x00" * pad)
            cur_off += pad
        entries.append((name, qtype, rows, cols, cur_off, len(data)))
        blobs.append(data)
        cur_off += len(data)

    def add_f32(name: str, t: torch.Tensor):
        arr = np.ascontiguousarray(t.numpy(), dtype=np.float32)
        rows = t.shape[0] if t.ndim >= 2 else 1
        cols = arr.size // rows
        add_tensor(name, 0, rows, cols, arr.tobytes())

    def add_f16(name: str, t: torch.Tensor):
        arr = np.ascontiguousarray(t.to(torch.float16).numpy(), dtype=np.float16)
        rows = t.shape[0] if t.ndim >= 2 else 1
        cols = arr.size // rows
        add_tensor(name, 1, rows, cols, arr.tobytes())

    def add_i8(name: str, t: torch.Tensor):
        w = t.reshape(-1, t.shape[-1])
        mx = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        sc = (mx / 127.0).squeeze(-1)
        q = torch.clamp(torch.round(w / sc.unsqueeze(-1)), -127, 127).to(torch.int8)
        payload = np.ascontiguousarray(q.numpy(), dtype=np.int8).tobytes() + np.ascontiguousarray(sc.to(torch.float16).numpy(), dtype=np.float16).tobytes()
        add_tensor(name, 2, w.shape[0], w.shape[1], payload)

    # Patch embed: [1152, 3, 2, 16, 16] -> for single image (temporal frame repeated x2), sum across dim=2 -> [1152, 3*16*16=768]!
    pe_w = get_t("model.visual.patch_embed.proj.weight")  # [1152, 3, 2, 16, 16]
    pe_w_img = pe_w.sum(dim=2).reshape(pe_w.shape[0], -1)  # [1152, 768]
    add_f16("patch_embed.weight", pe_w_img)
    add_f32("patch_embed.bias", get_t("model.visual.patch_embed.proj.bias"))
    add_f16("pos_embed.weight", get_t("model.visual.pos_embed.weight"))  # [2304, 1152]

    depth = int(vc["depth"])
    for b in range(depth):
        p = f"model.visual.blocks.{b}"
        add_f32(f"B{b}.n1.w", get_t(f"{p}.norm1.weight"))
        add_f32(f"B{b}.n1.b", get_t(f"{p}.norm1.bias"))
        add_f32(f"B{b}.n2.w", get_t(f"{p}.norm2.weight"))
        add_f32(f"B{b}.n2.b", get_t(f"{p}.norm2.bias"))
        add_i8(f"B{b}.qkv.w", get_t(f"{p}.attn.qkv.weight"))
        add_f32(f"B{b}.qkv.b", get_t(f"{p}.attn.qkv.bias"))
        add_i8(f"B{b}.proj.w", get_t(f"{p}.attn.proj.weight"))
        add_f32(f"B{b}.proj.b", get_t(f"{p}.attn.proj.bias"))
        add_i8(f"B{b}.fc1.w", get_t(f"{p}.mlp.linear_fc1.weight"))
        add_f32(f"B{b}.fc1.b", get_t(f"{p}.mlp.linear_fc1.bias"))
        add_i8(f"B{b}.fc2.w", get_t(f"{p}.mlp.linear_fc2.weight"))
        add_f32(f"B{b}.fc2.b", get_t(f"{p}.mlp.linear_fc2.bias"))

    # Merger
    add_f32("merger.n.w", get_t("model.visual.merger.norm.weight"))
    add_f32("merger.n.b", get_t("model.visual.merger.norm.bias"))
    add_i8("merger.fc1.w", get_t("model.visual.merger.linear_fc1.weight"))
    add_f32("merger.fc1.b", get_t("model.visual.merger.linear_fc1.bias"))
    add_i8("merger.fc2.w", get_t("model.visual.merger.linear_fc2.weight"))
    add_f32("merger.fc2.b", get_t("model.visual.merger.linear_fc2.bias"))

    pad = (64 - (cur_off % 64)) % 64
    if pad:
        blobs.append(b"\x00" * pad)
        cur_off += pad
    dir_offset = cur_off

    dir_chunks = []
    for name, qtype, rows, cols, off, nbytes in entries:
        nb = name.encode("utf-8")
        dir_chunks.append(struct.pack("<H", len(nb)) + nb + struct.pack("<IIIQQ", qtype, rows, cols, off, nbytes))
    dir_blob = b"".join(dir_chunks)

    rope_theta = float(vc.get("rope_parameters", {}).get("rope_theta", 10000.0))
    header = struct.pack(
        "<4sIIIIIIIIIfIQQ",
        b"VXV1",
        1,
        depth,
        int(vc["hidden_size"]),
        int(vc["intermediate_size"]),
        int(vc["num_heads"]),
        int(vc["patch_size"]),
        int(vc["spatial_merge_size"]),
        int(vc["num_position_embeddings"]),
        int(vc["out_hidden_size"]),
        rope_theta,
        len(entries),
        dir_offset,
        len(dir_blob),
    )
    assert len(header) == 64

    out_path = Path("/tmp") / out_name
    with open(out_path, "wb") as f:
        f.write(header)
        for b in blobs:
            f.write(b)
        f.write(dir_blob)

    mb = out_path.stat().st_size / (1024**2)
    print(f"Packed {out_name}: {mb:.1f} MiB ({len(entries)} tensors) in {time.time()-t0:.1f}s", flush=True)

    token = os.environ.get("HF_TOKEN")
    if token:
        api = HfApi(token=token)
        for repo in hf_repos:
            api.create_repo(repo, exist_ok=True, repo_type="model")
            api.upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=out_name,
                repo_id=repo,
                repo_type="model",
                commit_message=f"Add INT8 vision encoder {out_name} (448 MiB)",
            )
            print(f"Uploaded {out_name} to https://huggingface.co/{repo}", flush=True)

    return {"file": out_name, "mib": round(mb, 1), "tensors": len(entries)}


@app.local_entrypoint()
def main():
    print("RESULT:", pack_qwen4_vision.remote())
