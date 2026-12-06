"""Modal serverless VortexQ v2 compressor: extreme ~1.68 bpw (9.5x) compression of 32B models to .vxq."""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("vortexq-compress")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "transformers>=4.48.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.27.0",
        "datasets>=3.2.0",
        "numpy>=1.26.0",
        "accelerate>=1.2.0",
    )
    .add_local_file(
        str(Path(__file__).resolve().parent / "compress.py"),
        remote_path="/root/compress.py",
    )
)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def compress_model_to_vxq(
    model_id: str = "Qwen/Qwen2.5-32B-Instruct",
    hf_repo: str = "yuanhau/Qwen2.5-32B-Instruct-VortexQ",
    calib_samples: int = 24,
    calib_seq_len: int = 512,
    use_hessian: bool = True,
) -> dict:
    import gc
    import json
    import sys
    import time

    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    import compress as vxq

    t0 = time.time()
    dev = torch.device("cuda")
    print(f"=== VortexQ v2 (1.68 bpw) Compressing {model_id} on {torch.cuda.get_device_name(0)} ===", flush=True)

    local_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "vocab*", "merges*"],
        )
    )
    cfg = AutoConfig.from_pretrained(local_dir)
    num_layers = int(cfg.num_hidden_layers)
    hidden = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = getattr(cfg, "head_dim", hidden // n_heads)
    vocab_size = int(cfg.vocab_size)
    print(
        f"Arch: layers={num_layers}, H={hidden}, I={inter}, heads={n_heads}/{n_kv}, head_dim={head_dim}, V={vocab_size}",
        flush=True,
    )

    print("Training 4D (256 centroids) + 8D Hadamard-Symmetry (4096 centroids) codebooks on GPU...", flush=True)
    cb4 = vxq.train_gaussian_4d_codebook(num_samples=1_048_576, iters=60, seed=42, device="cuda")
    cb8 = vxq.train_gaussian_8d_sym_codebook(num_samples=1_048_576, iters=60, seed=123, device="cuda")
    signs_np = vxq.make_hadamard_signs(seed=20260405)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.hadamard_matrix_256(dev)

    print("Loading calibration tokens from Salesforce/wikitext...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(x["text"] for x in ds if len(x["text"].strip()) > 40)
    enc = tokenizer(text, return_tensors="pt")["input_ids"][0]
    calib_batches = [
        enc[i * calib_seq_len : (i + 1) * calib_seq_len].unsqueeze(0)
        for i in range(calib_samples)
    ]

    idx_file = local_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
    else:
        with safe_open(str(local_dir / "model.safetensors"), framework="pt") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}

    handles = {}

    def get_tensor(name: str) -> torch.Tensor:
        fname = wmap[name]
        if fname not in handles:
            handles[fname] = safe_open(str(local_dir / fname), framework="pt", device="cpu")
        return handles[fname].get_tensor(name)

    def has_tensor(name: str) -> bool:
        return name in wmap

    tok_blob = vxq.pack_tokenizer_blob(local_dir)
    has_qkv_bias = 1 if has_tensor("model.layers.0.self_attn.q_proj.bias") else 0
    tie_emb = 1 if (getattr(cfg, "tie_word_embeddings", False) or not has_tensor("lm_head.weight")) else 0

    out_name = f"{model_id.split('/')[-1]}-vxq2-ultra.vxq"
    out_path = Path("/tmp") / out_name
    writer = vxq.VXQWriter(
        out_path,
        {
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "max_position_embeddings": int(getattr(cfg, "max_position_embeddings", 32768)),
            "bos_token_id": int(getattr(cfg, "bos_token_id", None) or 151643),
            "eos_token_id": int(getattr(cfg, "eos_token_id", None) or 151645),
            "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)),
            "rope_theta": float(getattr(cfg, "rope_theta", 1000000.0)),
            "has_qkv_bias": has_qkv_bias,
            "tie_word_embeddings": tie_emb,
        },
        cb4.cpu().numpy().astype(np.float16),
        cb8.cpu().numpy().astype(np.float16),
        signs_np,
        tok_blob,
    )

    print("Compressing model.embed_tokens.weight (VQ2 2.125 bpw)...", flush=True)
    emb_w = get_tensor("model.embed_tokens.weight")
    emb_bytes, emb_snr = vxq.compress_matrix(emb_w, vxq.TYPE_VQ2, cb4, cb8, signs, h256)
    writer.add_tensor("embed_tokens", vxq.TYPE_VQ2, emb_w.shape[0], emb_w.shape[1], emb_bytes)
    print(f"  embed_tokens: {len(emb_bytes)/1e6:.1f} MB | SNR={emb_snr:.2f} dB", flush=True)

    if use_hessian:
        hiddens = [
            torch.nn.functional.embedding(b, emb_w.float()).to(torch.bfloat16)
            for b in calib_batches
        ]
        rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
        pos = torch.arange(calib_seq_len, device=dev, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        cos_rope = torch.cos(freqs).unsqueeze(0).unsqueeze(0)
        sin_rope = torch.sin(freqs).unsqueeze(0).unsqueeze(0)
    del emb_w
    gc.collect()

    def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : head_dim // 2].float(), x[..., head_dim // 2 :].float()
        return torch.cat([x1 * cos_rope - x2 * sin_rope, x2 * cos_rope + x1 * sin_rope], dim=-1).to(x.dtype)

    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

    for li in range(num_layers):
        lt0 = time.time()
        lp = f"model.layers.{li}"
        ln1_w = get_tensor(f"{lp}.input_layernorm.weight").to(dev, dtype=torch.float32)
        ln2_w = get_tensor(f"{lp}.post_attention_layernorm.weight").to(dev, dtype=torch.float32)
        wq = get_tensor(f"{lp}.self_attn.q_proj.weight").to(dev, dtype=torch.bfloat16)
        wk = get_tensor(f"{lp}.self_attn.k_proj.weight").to(dev, dtype=torch.bfloat16)
        wv = get_tensor(f"{lp}.self_attn.v_proj.weight").to(dev, dtype=torch.bfloat16)
        wo = get_tensor(f"{lp}.self_attn.o_proj.weight").to(dev, dtype=torch.bfloat16)
        wg = get_tensor(f"{lp}.mlp.gate_proj.weight").to(dev, dtype=torch.bfloat16)
        wu = get_tensor(f"{lp}.mlp.up_proj.weight").to(dev, dtype=torch.bfloat16)
        wd = get_tensor(f"{lp}.mlp.down_proj.weight").to(dev, dtype=torch.bfloat16)
        bq = get_tensor(f"{lp}.self_attn.q_proj.bias").to(dev, dtype=torch.bfloat16) if has_qkv_bias else None
        bk = get_tensor(f"{lp}.self_attn.k_proj.bias").to(dev, dtype=torch.bfloat16) if has_qkv_bias else None
        bv = get_tensor(f"{lp}.self_attn.v_proj.bias").to(dev, dtype=torch.bfloat16) if has_qkv_bias else None

        h_qkv = h_o = h_gu = h_d = None
        if use_hessian:
            h_qkv = torch.zeros((hidden, hidden), dtype=torch.float32, device=dev)
            h_o = torch.zeros((hidden, hidden), dtype=torch.float32, device=dev)
            h_gu = torch.zeros((hidden, hidden), dtype=torch.float32, device=dev)
            h_d = torch.zeros((inter, inter), dtype=torch.float32, device=dev)
            new_hiddens = []
            with torch.no_grad():
                for x_cpu in hiddens:
                    x = x_cpu.to(dev)
                    xn = rms_norm(x, ln1_w, eps)
                    xr = vxq.apply_rht_256(xn.reshape(-1, hidden), signs, h256)
                    h_qkv.addmm_(xr.t(), xr)

                    q = torch.nn.functional.linear(xn, wq, bq).view(1, calib_seq_len, n_heads, head_dim).transpose(1, 2)
                    k = torch.nn.functional.linear(xn, wk, bk).view(1, calib_seq_len, n_kv, head_dim).transpose(1, 2)
                    v = torch.nn.functional.linear(xn, wv, bv).view(1, calib_seq_len, n_kv, head_dim).transpose(1, 2)
                    q = apply_rope(q)
                    k = apply_rope(k)
                    if n_kv != n_heads:
                        rep = n_heads // n_kv
                        k = k.repeat_interleave(rep, dim=1)
                        v = v.repeat_interleave(rep, dim=1)
                    attn_out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
                    attn_out = attn_out.transpose(1, 2).contiguous().view(1, calib_seq_len, hidden)
                    ar = vxq.apply_rht_256(attn_out.reshape(-1, hidden), signs, h256)
                    h_o.addmm_(ar.t(), ar)

                    x = x + torch.nn.functional.linear(attn_out, wo)
                    xn2 = rms_norm(x, ln2_w, eps)
                    x2r = vxq.apply_rht_256(xn2.reshape(-1, hidden), signs, h256)
                    h_gu.addmm_(x2r.t(), x2r)

                    mid = torch.nn.functional.silu(torch.nn.functional.linear(xn2, wg)) * torch.nn.functional.linear(xn2, wu)
                    mr = vxq.apply_rht_256(mid.reshape(-1, inter), signs, h256)
                    h_d.addmm_(mr.t(), mr)

                    x = x + torch.nn.functional.linear(mid, wd)
                    new_hiddens.append(x.cpu())
            hiddens = new_hiddens
            scale_h = 1.0 / (calib_samples * calib_seq_len)
            h_qkv.mul_(scale_h)
            h_o.mul_(scale_h)
            h_gu.mul_(scale_h)
            h_d.mul_(scale_h)

        writer.add_tensor(f"L{li}.ln1", vxq.TYPE_FP32, 1, hidden, ln1_w.cpu().numpy().astype(np.float32).tobytes())
        writer.add_tensor(f"L{li}.ln2", vxq.TYPE_FP32, 1, hidden, ln2_w.cpu().numpy().astype(np.float32).tobytes())
        if has_qkv_bias:
            writer.add_tensor(f"L{li}.bq", vxq.TYPE_FP16, 1, bq.numel(), bq.cpu().to(torch.float16).numpy().tobytes())
            writer.add_tensor(f"L{li}.bk", vxq.TYPE_FP16, 1, bk.numel(), bk.cpu().to(torch.float16).numpy().tobytes())
            writer.add_tensor(f"L{li}.bv", vxq.TYPE_FP16, 1, bv.numel(), bv.cpu().to(torch.float16).numpy().tobytes())

        # Ultra-compression mixed precision:
        #   - Layers 0 & last + tiny k/v projections: VQ2 (2.125 bpw) with Hessian GPTQ
        #   - All bulk layers (q, o, gate, up, down = 91% of 32.7B!): VQ15 (1.625 bpw, 4096-centroid H8-8D-VQ) with Hessian GPTQ!
        edge = (li == 0) or (li == num_layers - 1)
        layer_snrs = {}
        for short, mat, hess, use_vq2 in (
            ("wq", wq, h_qkv, edge),
            ("wk", wk, h_qkv, True),
            ("wv", wv, h_qkv, True),
            ("wo", wo, h_o, edge),
            ("wg", wg, h_gu, edge),
            ("wu", wu, h_gu, edge),
            ("wd", wd, h_d, edge),
        ):
            mode = vxq.TYPE_VQ2 if use_vq2 else vxq.TYPE_VQ15
            payload, snr = vxq.compress_matrix(mat, mode, cb4, cb8, signs, h256, hessian=hess)
            writer.add_tensor(f"L{li}.{short}", mode, mat.shape[0], mat.shape[1], payload)
            layer_snrs[short] = round(snr, 2)

        if li % 4 == 0 or li == num_layers - 1:
            print(
                f"  Layer {li:2d}/{num_layers-1} ({time.time()-lt0:.1f}s) | SNR(dB): "
                f"wq={layer_snrs['wq']} wo={layer_snrs['wo']} wg={layer_snrs['wg']} wd={layer_snrs['wd']}",
                flush=True,
            )
        del ln1_w, ln2_w, wq, wk, wv, wo, wg, wu, wd, bq, bk, bv, h_qkv, h_o, h_gu, h_d
        torch.cuda.empty_cache()

    fn_w = get_tensor("model.norm.weight").to(torch.float32)
    writer.add_tensor("final_norm", vxq.TYPE_FP32, 1, hidden, fn_w.numpy().astype(np.float32).tobytes())
    if not tie_emb:
        print("Compressing lm_head.weight (VQ4 4.25 bpw for sharp output logits)...", flush=True)
        lm_w = get_tensor("lm_head.weight")
        lm_bytes, lm_snr = vxq.compress_matrix(lm_w, vxq.TYPE_VQ4, cb4, cb8, signs, h256)
        writer.add_tensor("lm_head", vxq.TYPE_VQ4, lm_w.shape[0], lm_w.shape[1], lm_bytes)
        print(f"  lm_head: {len(lm_bytes)/1e6:.1f} MB | SNR={lm_snr:.2f} dB", flush=True)

    writer.finish()
    size_gb = out_path.stat().st_size / (1024**3)
    elapsed = time.time() - t0
    print(f"=== Finished {out_path.name}: {size_gb:.2f} GiB in {elapsed:.1f}s ===", flush=True)

    token = os.environ.get("HF_TOKEN")
    if hf_repo and token:
        api = HfApi(token=token)
        api.create_repo(hf_repo, exist_ok=True, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=out_name,
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Upload VortexQ v2 Ultra ({size_gb:.2f} GiB, ~1.7 bpw) {model_id}",
        )
        readme = (
            f"# {hf_repo.split('/')[-1]}\n\n"
            f"Compressed `{model_id}` (65.5 GB BF16 → **{size_gb:.2f} GiB**, **~9.5× compression**) using **VortexQ v2** "
            f"(from-scratch Block-256 Randomized Hadamard + 4,096-centroid Hadamard-8 Symmetry 8D Vector Quantization at `1.625 bpw` + "
            f"Hessian-aware Block-8 GPTQ error diffusion).\n\n"
            f"- **Fits on an 8 GB GPU** (and leaves ~5 GB free on a 12 GB RTX 3060!)\n"
            f"- **Format:** `.vxq` v2 (single mmap-able file with embedded BPE tokenizer)\n"
            f"- **Built with:** Gemini 4 Neon\n"
        )
        api.upload_file(
            path_or_fileobj=readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=hf_repo,
            repo_type="model",
            commit_message="Update README for VortexQ v2 Ultra",
        )
        print(f"Uploaded to https://huggingface.co/{hf_repo}/resolve/main/{out_name}", flush=True)

    return {
        "file": out_name,
        "size_gib": round(size_gb, 3),
        "elapsed_s": round(elapsed, 1),
        "hf_url": f"https://huggingface.co/{hf_repo}/resolve/main/{out_name}",
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen2.5-32B-Instruct",
    hf_repo: str = "yuanhau/Qwen2.5-32B-Instruct-VortexQ",
):
    res = compress_model_to_vxq.remote(model_id=model_id, hf_repo=hf_repo)
    print("RESULT:", res)
