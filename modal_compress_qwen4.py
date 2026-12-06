"""Modal serverless VortexQ v2 compressor for Qwen/Qwen4-35B-A3B (70 GB BF16 -> ~7.7 GiB .vxq + 640 MB INT4 PLE host table)."""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("vortexq-qwen4-compress")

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
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def compress_qwen4(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    hf_repo: str = "yuanhau/Qwen4-35B-A3B-VortexQ",
    out_prefix: str = "Qwen4-35B-A3B",
) -> dict:
    import gc
    import json
    import struct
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
    print(f"=== VortexQ v2 Compressing {model_id} on {torch.cuda.get_device_name(0)} ===", flush=True)

    local_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*", "vocab*", "merges*"],
        )
    )
    hf_cache_vol.commit()
    raw_cfg = json.loads((local_dir / "config.json").read_text())
    tc = raw_cfg["text_config"]
    num_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    moe_inter = int(tc["moe_intermediate_size"])
    shared_inter = int(tc["shared_expert_intermediate_size"])
    num_experts = int(tc["num_experts"])
    top_k = int(tc["num_experts_per_tok"])
    vocab_size = int(tc["vocab_size"])
    hc_count = int(tc["hc_count"])
    hc_lowrank = int(tc["hc_lowrank"])
    print(
        f"Arch: L={num_layers} H={hidden} E={num_experts}x{top_k} I={moe_inter} V={vocab_size} HC={hc_count}/{hc_lowrank}",
        flush=True,
    )

    print("Training 4D (256 centroids) + 8D Hadamard-Symmetry (4096 centroids) codebooks on GPU...", flush=True)
    cb4 = vxq.train_gaussian_4d_codebook(num_samples=1_048_576, iters=60, seed=42, device="cuda")
    cb8 = vxq.train_gaussian_8d_sym_codebook(num_samples=1_048_576, iters=60, seed=123, device="cuda")
    signs_np = vxq.make_hadamard_signs(seed=20260405)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.hadamard_matrix_256(dev)

    wmap = json.loads((local_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def get_tensor(name: str) -> torch.Tensor:
        fname = wmap[name]
        if fname not in handles:
            handles[fname] = safe_open(str(local_dir / fname), framework="pt", device="cpu")
        return handles[fname].get_tensor(name)

    tok_blob = vxq.pack_tokenizer_blob(local_dir)
    out_name = f"{out_prefix}-vxq2-turbo.vxq"
    out_path = Path("/tmp") / out_name
    ngram_name = f"{out_prefix}-ngram.int4"
    ngram_path = Path("/tmp") / ngram_name

    # Pack Qwen4-specific header using VXQWriter (architecture fields stored in header + JSON config tensor!)
    writer = vxq.VXQWriter(
        out_path,
        {
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "intermediate_size": moe_inter,
            "num_hidden_layers": num_layers,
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
        tok_blob,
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

    # 1. Embed & LM Head & final HyperConnection mixer
    print("Compressing embed_tokens (VQ2) and lm_head (VQ4)...", flush=True)
    emb_snr = add_vq("embed_tokens", get_tensor("model.language_model.embed_tokens.weight"), vxq.TYPE_VQ2)
    lm_snr = add_vq("lm_head", get_tensor("lm_head.weight"), vxq.TYPE_VQ4)
    print(f"  embed_tokens SNR={emb_snr:.2f} dB | lm_head SNR={lm_snr:.2f} dB", flush=True)

    add_f32("final_hc.norm", get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight"))
    add_vq("final_hc.down", get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"), vxq.TYPE_VQ4)
    add_vq("final_hc.up", get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"), vxq.TYPE_VQ4)

    # 2. Pack Layer 1 PLE N-gram table into a separate INT4 host-mapped file (~640 MB, 0 VRAM!)
    print("Packing Layer 1 PLE N-gram table (128 shards -> INT4 host table)...", flush=True)
    mult = get_tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").to(torch.int64).cpu().numpy()
    vsizes = get_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").to(torch.int64).cpu().numpy()
    voffs = get_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").to(torch.int64).cpu().numpy()
    add_f32("ple.norm_key", get_tensor("model.language_model.layers.1.ple.norm_key.weight"))
    add_f32("ple.norm_query", get_tensor("model.language_model.layers.1.ple.norm_query.weight"))
    add_f32("ple.norm_conv", get_tensor("model.language_model.layers.1.ple.norm_conv.weight"))
    add_f32("ple.conv1d", get_tensor("model.language_model.layers.1.ple.conv1d.weight"))
    add_vq("ple.key_proj", get_tensor("model.language_model.layers.1.ple.key_proj.weight"), vxq.TYPE_VQ4)
    add_vq("ple.value_proj", get_tensor("model.language_model.layers.1.ple.value_proj.weight"), vxq.TYPE_VQ4)
    # Save n-gram metadata into .vxq
    writer.add_tensor("ple.multipliers", vxq.TYPE_FP32, 1, mult.size * 2, mult.tobytes())
    writer.add_tensor("ple.vocab_sizes", vxq.TYPE_FP32, 1, vsizes.size * 2, vsizes.tobytes())
    writer.add_tensor("ple.vocab_offsets", vxq.TYPE_FP32, 1, voffs.size * 2, voffs.tobytes())

    # Stream all 128 shards -> INT4 packed codes (64 bytes/row) + fp16 scale (2 bytes/row)
    total_rows = 0
    dim_ng = 128
    with open(ngram_path, "wb") as nf:
        nf.write(struct.pack("<4sQQ", b"NG4I", 0, dim_ng))  # placeholder header
        for sh in range(int(tc["split_ngram_parts"])):
            w = get_tensor(f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sh}.weight").to(dev, dtype=torch.float32)
            rows, cols = w.shape
            assert cols == dim_ng
            # Symmetric INT4: q in [0..15], val ≈ (q - 7.5) * scale
            mx = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            sc = (mx / 7.5).squeeze(-1)
            q = torch.clamp(torch.round(w / sc.unsqueeze(-1) + 7.5), 0, 15).to(torch.uint8)
            packed = (q[:, 0::2] | (q[:, 1::2] << 4)).cpu().numpy()  # [rows, 64] uint8
            sc_h = sc.to(torch.float16).cpu().numpy()               # [rows] fp16
            # Store interleaved per row: 64 bytes codes + 2 bytes fp16 scale = 66 bytes/row (or pad to 68 bytes = 4-byte aligned!)
            row_buf = np.zeros((rows, 68), dtype=np.uint8)
            row_buf[:, :64] = packed
            row_buf[:, 64:66] = sc_h.view(np.uint8).reshape(rows, 2)
            nf.write(row_buf.tobytes())
            total_rows += rows
            del w, q
        nf.seek(0)
        nf.write(struct.pack("<4sQQ", b"NG4I", total_rows, dim_ng))
    print(f"  PLE N-gram INT4 table: {total_rows:,} rows -> {ngram_path.stat().st_size / 1e6:.1f} MB", flush=True)

    # 3. Compress all 40 layers
    for li in range(num_layers):
        lt0 = time.time()
        lp = f"model.language_model.layers.{li}"
        ltype = tc["layer_types"][li]

        # Hyper-connections (attn & mlp)
        for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
            short = "ahc" if tag.startswith("attn") else "mhc"
            add_f32(f"L{li}.{short}.norm", get_tensor(f"{lp}.{tag}.hc_norm.weight"))
            add_vq(f"L{li}.{short}.down", get_tensor(f"{lp}.{tag}.input_mix_weight_down.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.{short}.up", get_tensor(f"{lp}.{tag}.input_mix_weight_up.weight"), vxq.TYPE_VQ4)
            add_f16(f"L{li}.{short}.inj", get_tensor(f"{lp}.{tag}.block_inject_weight.weight"))

        # Attention (linear_attention OR full_attention)
        if ltype == "linear_attention":
            add_f32(f"L{li}.la.A_log", get_tensor(f"{lp}.linear_attn.A_log"))
            add_f32(f"L{li}.la.dt_bias", get_tensor(f"{lp}.linear_attn.dt_bias"))
            add_f32(f"L{li}.la.conv1d", get_tensor(f"{lp}.linear_attn.conv1d.weight"))
            add_f32(f"L{li}.la.norm", get_tensor(f"{lp}.linear_attn.norm.weight"))
            add_f16(f"L{li}.la.in_a", get_tensor(f"{lp}.linear_attn.in_proj_a.weight"))
            add_f16(f"L{li}.la.in_b", get_tensor(f"{lp}.linear_attn.in_proj_b.weight"))
            add_vq(f"L{li}.la.qkv", get_tensor(f"{lp}.linear_attn.in_proj_qkv.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.la.z", get_tensor(f"{lp}.linear_attn.in_proj_z.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.la.out", get_tensor(f"{lp}.linear_attn.out_proj.weight"), vxq.TYPE_VQ4)
        else:
            add_f32(f"L{li}.sa.q_norm", get_tensor(f"{lp}.self_attn.q_norm.weight"))
            add_f32(f"L{li}.sa.k_norm", get_tensor(f"{lp}.self_attn.k_norm.weight"))
            add_vq(f"L{li}.sa.wq", get_tensor(f"{lp}.self_attn.q_proj.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.sa.wk", get_tensor(f"{lp}.self_attn.k_proj.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.sa.wv", get_tensor(f"{lp}.self_attn.v_proj.weight"), vxq.TYPE_VQ4)
            add_vq(f"L{li}.sa.wo", get_tensor(f"{lp}.self_attn.o_proj.weight"), vxq.TYPE_VQ4)

        # Router + Shared Expert (kept sharp in FP16 / VQ4)
        add_f16(f"L{li}.moe.gate", get_tensor(f"{lp}.mlp.gate.weight"))
        add_f16(f"L{li}.moe.sh_gate", get_tensor(f"{lp}.mlp.shared_expert_gate.weight"))
        add_vq(f"L{li}.moe.sh_g", get_tensor(f"{lp}.mlp.shared_expert.gate_proj.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.moe.sh_u", get_tensor(f"{lp}.mlp.shared_expert.up_proj.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.moe.sh_d", get_tensor(f"{lp}.mlp.shared_expert.down_proj.weight"), vxq.TYPE_VQ4)

        # 256 Routed Experts (92% of the 35B model!):
        #   Edge layers 0, 39 -> VQ2 (2.125 bpw)
        #   Middle layers 1..38 -> VQ15 (1.625 bpw, 4096-centroid H8-8D-VQ!)
        exp_mode = vxq.TYPE_VQ2 if (li == 0 or li == num_layers - 1) else vxq.TYPE_VQ15
        gu = get_tensor(f"{lp}.mlp.experts.gate_up_proj")  # [256, 1024, 2048]
        dn = get_tensor(f"{lp}.mlp.experts.down_proj")     # [256, 2048, 512]
        snr_gu = add_vq(f"L{li}.moe.gu", gu, exp_mode)
        snr_dn = add_vq(f"L{li}.moe.dn", dn, exp_mode)
        del gu, dn
        torch.cuda.empty_cache()

        if li % 4 == 0 or li == num_layers - 1:
            print(
                f"  Layer {li:2d}/{num_layers-1} ({ltype[:6]}, {time.time()-lt0:.1f}s) | "
                f"experts(mode={exp_mode}): gu={snr_gu:.2f} dB, dn={snr_dn:.2f} dB",
                flush=True,
            )

    writer.finish()
    vxq_gb = out_path.stat().st_size / (1024**3)
    ng_mb = ngram_path.stat().st_size / (1024**2)
    elapsed = time.time() - t0
    print(f"=== Finished {out_name}: {vxq_gb:.2f} GiB + {ngram_name}: {ng_mb:.1f} MB in {elapsed:.1f}s ===", flush=True)

    token = os.environ.get("HF_TOKEN")
    if hf_repo and token:
        api = HfApi(token=token)
        api.create_repo(hf_repo, exist_ok=True, repo_type="model")
        for fpath, fname in ((out_path, out_name), (ngram_path, ngram_name)):
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Upload {fname} for VortexQ v2 Turbo Qwen4-35B-A3B",
            )
        readme = (
            f"---\n"
            f"license: apache-2.0\n"
            f"base_model:\n"
            f"  - {model_id}\n"
            f"base_model_relation: quantized\n"
            f"pipeline_tag: text-generation\n"
            f"language:\n"
            f"  - en\n"
            f"  - zh\n"
            f"tags:\n"
            f"  - vortexq\n"
            f"  - quantized\n"
            f"  - vector-quantization\n"
            f"  - hadamard\n"
            f"  - qwen4\n"
            f"  - moe\n"
            f"  - cuda\n"
            f"---\n\n"
            f"# {hf_repo.split('/')[-1]}\n\n"
            f"Compressed [`{model_id}`](https://huggingface.co/{model_id}) (70 GB BF16 + 41 GB PLE -> **{vxq_gb:.2f} GiB** GPU `.vxq` + **{ng_mb / 1024:.2f} GiB** INT4 host-mmap N-gram table, 0 MB VRAM) "
            f"using **VortexQ v2 Turbo** (Block-256 RHT + 4,096-centroid Hadamard-8 Symmetry 8D-VQ at `1.625 bpw` + standalone `int8 dp4a` CUDA engine).\n\n"
            f"- **Engine & Compressor:** [`https://github.com/hpware/vortexq`](https://github.com/hpware/vortexq)\n"
            f"- **Note:** Text backbone only (`model.language_model.*`); vision encoder (`model.visual.*`) is omitted to fit in `<8 GiB` VRAM.\n"
            f"- **Built with:** Gemini 4 Neon\n\n"
            f"## Quickstart (RTX 3060 12 GB — ~69 tok/s @ 7.88 GiB VRAM)\n\n"
            f"```bash\n"
            f"git clone https://github.com/hpware/vortexq.git && cd vortexq\n"
            f"make qwen4 ARCH=sm_86\n"
            f"hf download {hf_repo} --local-dir ./models\n"
            f"./vortexq_qwen4 ./models/{out_name} ./models/{ngram_name} -c 4096 -n 256 -p \"Hello!\"\n"
            f"```\n"
        )
        api.upload_file(
            path_or_fileobj=readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=hf_repo,
            repo_type="model",
            commit_message="Add README",
        )
        print(f"Uploaded to https://huggingface.co/{hf_repo}", flush=True)

    return {
        "vxq_file": out_name,
        "vxq_gib": round(vxq_gb, 3),
        "ngram_mb": round(ng_mb, 1),
        "elapsed_s": round(elapsed, 1),
        "hf_repo": f"https://huggingface.co/{hf_repo}",
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    hf_repo: str = "yuanhau/Qwen4-35B-A3B-VortexQ",
    out_prefix: str = "Qwen4-35B-A3B",
):
    res = compress_qwen4.remote(model_id=model_id, hf_repo=hf_repo, out_prefix=out_prefix)
    print("RESULT:", res)
