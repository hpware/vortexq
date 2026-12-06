"""Modal serverless packer for Qwen/Qwen4-35B-A3B built-in 1-layer MTP speculative head (~280 MB .vxm).

Uses the exact same VXQ2 binary format as vortexq_qwen4 so CUDA and Metal engines load it
as an optional sidecar (`--mtp models/Qwen4-35B-A3B-mtp.vxm`) with zero format changes.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("vortexq-qwen4-mtp-pack")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.27.0",
        "numpy>=1.26.0",
    )
    .add_local_file(
        str(Path(__file__).resolve().parent / "compress.py"),
        remote_path="/root/compress.py",
    )
)

hf_cache_vol = modal.Volume.from_name("vortexq-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=1200,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def pack_mtp(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    hf_repo: str = "yuanhau/Qwen4-35B-A3B-VortexQ",
    out_name: str = "Qwen4-35B-A3B-mtp.vxm",
) -> dict:
    import json
    import sys
    import time

    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from safetensors import safe_open

    import compress as vxq

    t0 = time.time()
    dev = torch.device("cuda")
    print(f"=== Packing Qwen4-35B-A3B 1-Layer MTP Head on {torch.cuda.get_device_name(0)} ===", flush=True)

    local_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=["config.json", "model.safetensors.index.json"],
        )
    )
    wmap = json.loads((local_dir / "model.safetensors.index.json").read_text())["weight_map"]
    mtp_keys = sorted(k for k in wmap if k.startswith("mtp."))
    mtp_shards = sorted({wmap[k] for k in mtp_keys})
    print(f"Found {len(mtp_keys)} MTP tensors across shards: {mtp_shards}", flush=True)

    local_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=["config.json", "model.safetensors.index.json"] + mtp_shards,
        )
    )
    hf_cache_vol.commit()

    raw_cfg = json.loads((local_dir / "config.json").read_text())
    tc = raw_cfg["text_config"]
    handles = {}

    def get_tensor(name: str) -> torch.Tensor:
        fname = wmap[name]
        if fname not in handles:
            handles[fname] = safe_open(str(local_dir / fname), framework="pt", device="cpu")
        return handles[fname].get_tensor(name)

    signs_np = vxq.make_hadamard_signs(seed=20260405)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.hadamard_matrix_256(dev)

    # Train 4D codebook on actual MTP expert weights
    cb4 = vxq.train_gaussian_4d_codebook(num_samples=524_288, iters=50, seed=42, device="cuda")
    cb8 = vxq.train_gaussian_8d_sym_codebook(num_samples=262_144, iters=30, seed=123, device="cuda")

    out_path = Path("/tmp") / out_name
    writer = vxq.VXQWriter(
        out_path,
        {
            "vocab_size": int(tc["vocab_size"]),
            "hidden_size": int(tc["hidden_size"]),
            "intermediate_size": int(tc["moe_intermediate_size"]),
            "num_hidden_layers": 1,
            "num_attention_heads": int(tc["num_attention_heads"]),
            "num_key_value_heads": int(tc["num_key_value_heads"]),
            "head_dim": int(tc["head_dim"]),
            "max_position_embeddings": int(tc.get("max_position_embeddings", 262144)),
            "bos_token_id": int(tc.get("bos_token_id", 248044)),
            "eos_token_id": int(tc.get("eos_token_id", 248044)),
            "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(tc["rope_parameters"]["rope_theta"]),
            "has_qkv_bias": 0,
            "tie_word_embeddings": 0,
        },
        cb4.cpu().numpy().astype(np.float16),
        cb8.cpu().numpy().astype(np.float16),
        signs_np,
        b"",  # no tokenizer needed in sidecar
    )

    def add_f32(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.float().cpu().numpy(), dtype=np.float32)
        writer.add_tensor(name, vxq.TYPE_FP32, 1, arr.size, arr.tobytes())

    def add_f16(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.to(torch.float16).cpu().numpy(), dtype=np.float16)
        rows = t.shape[0] if t.ndim >= 2 else 1
        cols = arr.size // rows
        writer.add_tensor(name, vxq.TYPE_FP16, rows, cols, arr.tobytes())

    def add_vq(name: str, t: torch.Tensor, mode: int) -> float:
        m_mat = t.reshape(-1, t.shape[-1])
        payload, snr = vxq.compress_matrix(m_mat, mode, cb4, cb8, signs, h256)
        writer.add_tensor(name, mode, m_mat.shape[0], m_mat.shape[1], payload)
        return snr

    # 1. Input fusion & HC mixer
    add_f32("mtp.pre_fc_norm_hidden", get_tensor("mtp.pre_fc_norm_hidden.weight"))
    add_f32("mtp.pre_fc_norm_embedding", get_tensor("mtp.pre_fc_norm_embedding.weight"))
    add_vq("mtp.fc_hidden", get_tensor("mtp.fc_hidden.weight"), vxq.TYPE_VQ4)
    add_vq("mtp.fc_embedding", get_tensor("mtp.fc_embedding.weight"), vxq.TYPE_VQ4)
    add_f32("mtp.hc.norm", get_tensor("mtp.hyper_connection_mixer.hc_norm.weight"))
    add_vq("mtp.hc.down", get_tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight"), vxq.TYPE_VQ4)
    add_vq("mtp.hc.up", get_tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight"), vxq.TYPE_VQ4)

    # 2. Layer 0 full attention + HC
    lp = "mtp.layers.0"
    for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
        short = "ahc" if tag.startswith("attn") else "mhc"
        add_f32(f"mtp.{short}.norm", get_tensor(f"{lp}.{tag}.hc_norm.weight"))
        add_vq(f"mtp.{short}.down", get_tensor(f"{lp}.{tag}.input_mix_weight_down.weight"), vxq.TYPE_VQ4)
        add_vq(f"mtp.{short}.up", get_tensor(f"{lp}.{tag}.input_mix_weight_up.weight"), vxq.TYPE_VQ4)
        add_f16(f"mtp.{short}.inj", get_tensor(f"{lp}.{tag}.block_inject_weight.weight"))

    add_f32("mtp.sa.q_norm", get_tensor(f"{lp}.self_attn.q_norm.weight"))
    add_f32("mtp.sa.k_norm", get_tensor(f"{lp}.self_attn.k_norm.weight"))
    add_vq("mtp.sa.wq", get_tensor(f"{lp}.self_attn.q_proj.weight"), vxq.TYPE_VQ4)
    add_vq("mtp.sa.wk", get_tensor(f"{lp}.self_attn.k_proj.weight"), vxq.TYPE_VQ4)
    add_vq("mtp.sa.wv", get_tensor(f"{lp}.self_attn.v_proj.weight"), vxq.TYPE_VQ4)
    add_vq("mtp.sa.wo", get_tensor(f"{lp}.self_attn.o_proj.weight"), vxq.TYPE_VQ4)

    # 3. Layer 0 MoE + shared expert
    add_f16("mtp.moe.gate", get_tensor(f"{lp}.mlp.gate.weight"))
    add_f16("mtp.moe.sh_gate", get_tensor(f"{lp}.mlp.shared_expert_gate.weight"))
    add_vq("mtp.moe.sh_g", get_tensor(f"{lp}.mlp.shared_expert.gate_proj.weight"), vxq.TYPE_VQ4)
    add_vq("mtp.moe.sh_u", get_tensor(f"{lp}.mlp.shared_expert.up_proj.weight"), vxq.TYPE_VQ4)
    add_vq("mtp.moe.sh_d", get_tensor(f"{lp}.mlp.shared_expert.down_proj.weight"), vxq.TYPE_VQ4)
    snr_gu = add_vq("mtp.moe.gu", get_tensor(f"{lp}.mlp.experts.gate_up_proj"), vxq.TYPE_VQ2)
    snr_dn = add_vq("mtp.moe.dn", get_tensor(f"{lp}.mlp.experts.down_proj"), vxq.TYPE_VQ2)

    writer.finish()
    mb = out_path.stat().st_size / (1024**2)
    elapsed = time.time() - t0
    print(f"=== Packed {out_name}: {mb:.1f} MiB (gu={snr_gu:.2f}dB, dn={snr_dn:.2f}dB) in {elapsed:.1f}s ===", flush=True)

    token = os.environ.get("HF_TOKEN")
    if hf_repo and token:
        api = HfApi(token=token)
        api.create_repo(hf_repo, exist_ok=True, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=out_name,
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Upload {out_name} (Qwen4-35B-A3B 1-layer MTP speculative head)",
        )
        print(f"Uploaded to https://huggingface.co/{hf_repo}", flush=True)

    return {"mtp_file": out_name, "mib": round(mb, 1), "elapsed_s": round(elapsed, 1)}


@app.local_entrypoint()
def main():
    print("RESULT:", pack_mtp.remote())
