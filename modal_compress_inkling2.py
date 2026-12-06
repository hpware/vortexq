"""Modal serverless VortexQ v3 High-Accuracy compressor for thinkingmachines/Inkling-2-Mini.

Decompresses native NVFP4 (L0..19) & MXFP8 (L20..23) MoE experts bit-exact to FP32, trains a
model-adapted 4D VQ codebook on Inkling-2-Mini's RHT-rotated weights, and packs:
  - ALL 24 MoE down_proj (w2) in VQ4 (4.25 bpw, ~19.8 dB SNR, RHT-128)
  - ALL 24 MoE gate_up_proj (w13) in VQ2 (2.125 bpw, ~10.3 dB SNR, RHT-256)
  - ALL attention projections, embed, and unembed in VQ4 (4.25 bpw, ~19.8 dB SNR)
  - ALL steering tensors (norms, sconv, attn_res, controllers, routers, softcap/clip scales) in exact FP32/FP16
Total output: ~9.05 GiB pure-VRAM .vxq (fits RTX 3060 12 GB with ~2 GiB headroom for 128K+ KV!).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("vortexq-inkling2-compress")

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
def compress_inkling2(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    hf_repo: str = "yuanhau/Inkling-2-Mini-VortexQ",
    out_name: str = "Inkling-2-Mini-vxq2-hq.vxq",
    all_vq2: bool = False,
) -> dict:
    import gc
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
    print(f"=== VortexQ v3 Compressing {model_id} on {torch.cuda.get_device_name(0)} ===", flush=True)

    local_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "tokenizer*", "tiktoken/*"],
        )
    )
    hf_cache_vol.commit()

    raw_cfg = json.loads((local_dir / "config.json").read_text())
    tc = raw_cfg["text_config"]
    num_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    moe_inter = int(tc["intermediate_size"])
    num_experts = int(tc["n_routed_experts"])
    top_k = int(tc["num_experts_per_tok"])
    vocab_size = int(tc["vocab_size"])
    local_layer_ids = set(int(x) for x in tc["local_layer_ids"])
    loop_cfg = tc["loop_config"]
    print(
        f"Arch: L={num_layers} H={hidden} E={num_experts}x{top_k} I={moe_inter} V={vocab_size} "
        f"loop={loop_cfg['core_start']}..{loop_cfg['core_end']}x{loop_cfg['num_passes']}",
        flush=True,
    )

    wmap = json.loads((local_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, object] = {}

    def has_tensor(name: str) -> bool:
        return name in wmap

    def get_tensor(name: str) -> torch.Tensor:
        fname = wmap[name]
        if fname not in handles:
            handles[fname] = safe_open(str(local_dir / fname), framework="pt", device="cpu")
        return handles[fname].get_tensor(name)

    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=dev,
    )

    @torch.no_grad()
    def dequant_experts(layer_idx: int, side: str) -> torch.Tensor:
        """Dequantize [E, rows, cols] NVFP4 (L0..19) or MXFP8 (L20..23) experts to FP32 on GPU."""
        prefix = f"model.llm.layers.{layer_idx}.mlp.experts.{side}_weight"
        w = get_tensor(prefix).to(dev)
        s = get_tensor(prefix + "_scale").to(dev)
        e_cnt, rows = w.shape[0], w.shape[1]
        if has_tensor(prefix + "_amax"):
            # NVFP4: uint8 packed nibbles (low = even, high = odd), float8_e4m3fn block-16 scales
            amax = get_tensor(prefix + "_amax").to(dev, dtype=torch.float32).reshape(-1)
            den = get_tensor(prefix + "_outer_scale_denominator").to(dev, dtype=torch.float32).reshape(-1)
            factor = amax / den
            if factor.numel() == 1:
                factor = factor.expand(e_cnt)
            codes = w.view(torch.uint8).long()
            s_f = s.to(torch.float32)
            vals = torch.stack((e2m1_lut[codes & 0xF], e2m1_lut[codes >> 4]), dim=-1)
            vals = vals.reshape(e_cnt, rows, s_f.shape[-1], 16)
            out = (vals * s_f.unsqueeze(-1) * factor.view(e_cnt, 1, 1, 1)).reshape(e_cnt, rows, -1)
        else:
            # MXFP8: float8_e4m3fn values, uint8 UE8M0 block-32 exponents
            s_u8 = s.view(torch.uint8).to(torch.float32)
            out = (
                w.to(torch.float32).reshape(e_cnt, rows, s_u8.shape[-1], 32)
                * torch.exp2(s_u8 - 127.0).unsqueeze(-1)
            ).reshape(e_cnt, rows, -1)
        if side == "w13":
            # Un-interleave [g0, u0, g1, u1, ...] -> [gate (0..I-1), up (I..2I-1)]
            out = out.reshape(e_cnt, rows // 2, 2, -1).transpose(1, 2).reshape(e_cnt, rows, -1).contiguous()
        return out

    signs_np = vxq.make_hadamard_signs(seed=20260405)
    signs = torch.from_numpy(signs_np).to(dev)
    h256 = vxq.hadamard_matrix_256(dev)

    # Train model-adapted 4D VQ codebook directly on Inkling-2-Mini's RHT-rotated MoE weights!
    print("Sampling Inkling-2-Mini RHT-rotated weights to train model-adapted 4D codebook...", flush=True)
    samples = []
    g_cpu = torch.Generator(device="cpu").manual_seed(42)
    for sample_l in (0, 6, 12, 17, 23):
        w_ex = dequant_experts(sample_l, "w13")  # [128, 2304, 2304]
        w_sub = w_ex[::8].reshape(-1, hidden)
        w_rot = vxq.apply_rht_256(w_sub, signs, h256)
        # Normalize per 128-group exactly as quantize_group_vq2 does
        wg = w_rot.reshape(-1, 128)
        sc = torch.sqrt((wg * wg).mean(dim=-1, keepdim=True)).clamp(min=1e-6)
        v4 = (wg / sc).reshape(-1, 4)
        idx_s = torch.randint(0, v4.shape[0], (262_144,), generator=g_cpu)
        samples.append(v4[idx_s.to(dev)])
        del w_ex, w_sub, w_rot, wg, v4
    x_cb = torch.cat(samples, dim=0)
    del samples
    perm = torch.randperm(x_cb.shape[0], device=dev)[:256]
    cb4 = x_cb[perm].clone()
    for _ in range(60):
        sums = torch.zeros_like(cb4)
        counts = torch.zeros(256, dtype=torch.float32, device=dev)
        c_t = cb4.t().contiguous()
        c_sq = (cb4 * cb4).sum(dim=-1)
        for st in range(0, x_cb.shape[0], 65536):
            xb = x_cb[st : st + 65536]
            idx = (c_sq.unsqueeze(0) - 2.0 * (xb @ c_t)).argmin(dim=-1)
            sums.index_add_(0, idx, xb)
            counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
        empty = counts < 1.0
        if empty.any():
            sums[empty] = x_cb[torch.randint(0, x_cb.shape[0], (int(empty.sum().item()),), device=dev)]
            counts[empty] = 1.0
        cb4 = sums / counts.unsqueeze(-1)
    cb4 = (cb4 / torch.sqrt((cb4 * cb4).mean()).clamp(min=1e-6)).to(torch.float16).to(torch.float32)
    del x_cb
    cb8 = vxq.train_gaussian_8d_sym_codebook(num_samples=262_144, iters=30, seed=123, device="cuda")

    tok_blob = vxq.pack_tokenizer_blob(local_dir)
    out_path = Path("/tmp") / out_name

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
            "max_position_embeddings": int(tc.get("model_max_length", 1048576)),
            "bos_token_id": int(raw_cfg.get("bos_token_id", 200001)),
            "eos_token_id": int(raw_cfg.get("eos_token_id", 200006)),
            "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
            "rope_theta": 10000.0,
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
        rows = t.shape[0] if t.ndim >= 2 else 1
        cols = arr.size // rows
        writer.add_tensor(name, vxq.TYPE_FP32, rows, cols, arr.tobytes())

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

    # Print exact steering shapes for CUDA engine verification
    for sk in (
        "model.llm.attn_res.attn_queries.0",
        "model.llm.attn_res.attn_queries.4",
        "model.llm.attn_res.mlp_queries.0",
        "model.llm.attn_res.output_query",
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.middle_cycle_cross_pass_kv_queries",
        "model.llm.layers.0.attn.k_sconv.weight",
        "model.llm.layers.0.attn.rel_logits_proj.proj",
        "model.llm.layers.0.attn.q_l2_clip.scale",
        "model.llm.layers.0.attn.rel_l2_clip.scale",
        "model.llm.layers.0.attn.attn_sink_proj.weight",
        "model.llm.layers.0.attn_sconv.weight",
        "model.llm.layers.5.attn.k_sconv.static_w",
        "model.llm.layers.5.attn.k_sconv.weight_proj",
        "model.llm.layers.6.controllers.attn.down_weight",
        "model.llm.layers.6.controllers.attn.forget_weight",
        "model.llm.layers.6.controllers.attn.gain_weight",
    ):
        if has_tensor(sk):
            t = get_tensor(sk)
            print(f"  SHAPE {sk}: {tuple(t.shape)} {t.dtype}", flush=True)

    # 1. Top-level embeddings, norms, attn_res, cross-pass queries
    print("Compressing embed & unembed (VQ4)...", flush=True)
    emb_snr = add_vq("embed", get_tensor("model.llm.embed.weight"), vxq.TYPE_VQ4)
    lm_snr = add_vq("unembed", get_tensor("model.llm.unembed.weight"), vxq.TYPE_VQ4)
    print(f"  embed SNR={emb_snr:.2f} dB | unembed SNR={lm_snr:.2f} dB", flush=True)

    add_f32("embed_norm", get_tensor("model.llm.embed_norm.weight"))
    add_f32("final_norm", get_tensor("model.llm.norm.weight"))
    add_f32("cross_pass_q", get_tensor("model.llm.middle_cycle_cross_pass_queries"))
    add_f32("cross_pass_kv_q", get_tensor("model.llm.middle_cycle_cross_pass_kv_queries"))
    add_f32("attn_res.out_q", get_tensor("model.llm.attn_res.output_query"))
    for i in range(num_layers):
        if has_tensor(f"model.llm.attn_res.attn_queries.{i}"):
            add_f32(f"attn_res.attn_q.{i}", get_tensor(f"model.llm.attn_res.attn_queries.{i}"))
        if has_tensor(f"model.llm.attn_res.mlp_queries.{i}"):
            add_f32(f"attn_res.mlp_q.{i}", get_tensor(f"model.llm.attn_res.mlp_queries.{i}"))

    # 2. All 24 layers
    gu_snrs, dn_snrs = [], []
    dn_mode = vxq.TYPE_VQ2 if all_vq2 else vxq.TYPE_VQ4
    for li in range(num_layers):
        lt0 = time.time()
        lp = f"model.llm.layers.{li}"
        is_local = li in local_layer_ids

        # Norms & sconv
        if has_tensor(f"{lp}.attn_norm.weight"):
            add_f32(f"L{li}.attn_norm", get_tensor(f"{lp}.attn_norm.weight"))
        for ntag in ("q_input_norm", "k_input_norm", "v_input_norm"):
            if has_tensor(f"{lp}.{ntag}.weight"):
                add_f32(f"L{li}.{ntag}", get_tensor(f"{lp}.{ntag}.weight"))
        add_f32(f"L{li}.mlp_norm", get_tensor(f"{lp}.mlp_norm.weight"))
        add_f32(f"L{li}.attn_sconv", get_tensor(f"{lp}.attn_sconv.weight"))
        add_f32(f"L{li}.mlp_sconv", get_tensor(f"{lp}.mlp_sconv.weight"))

        # Attention projections (VQ4) & small steering tensors (FP32)
        add_vq(f"L{li}.attn.wq", get_tensor(f"{lp}.attn.wq_du.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.attn.wk", get_tensor(f"{lp}.attn.wk_dv.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.attn.wv", get_tensor(f"{lp}.attn.wv_dv.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.attn.wo", get_tensor(f"{lp}.attn.wo_ud.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.attn.wr", get_tensor(f"{lp}.attn.wr_du.weight"), vxq.TYPE_VQ4)
        add_vq(f"L{li}.attn.gate", get_tensor(f"{lp}.attn.gate_attn.weight"), vxq.TYPE_VQ4)

        add_f32(f"L{li}.attn.sink", get_tensor(f"{lp}.attn.attn_sink_proj.weight"))
        add_f32(f"L{li}.attn.q_clip", get_tensor(f"{lp}.attn.q_l2_clip.scale"))
        add_f32(f"L{li}.attn.rel_clip", get_tensor(f"{lp}.attn.rel_l2_clip.scale"))
        add_f32(f"L{li}.attn.rel_proj", get_tensor(f"{lp}.attn.rel_logits_proj.proj"))
        if is_local:
            add_f32(f"L{li}.attn.k_sconv", get_tensor(f"{lp}.attn.k_sconv.weight"))
            add_f32(f"L{li}.attn.v_sconv", get_tensor(f"{lp}.attn.v_sconv.weight"))
        else:
            add_f32(f"L{li}.attn.k_sconv_static", get_tensor(f"{lp}.attn.k_sconv.static_w"))
            add_f32(f"L{li}.attn.k_sconv_proj", get_tensor(f"{lp}.attn.k_sconv.weight_proj"))
            add_f32(f"L{li}.attn.v_sconv_static", get_tensor(f"{lp}.attn.v_sconv.static_w"))
            add_f32(f"L{li}.attn.v_sconv_proj", get_tensor(f"{lp}.attn.v_sconv.weight_proj"))

        # Loop controllers (layers 6..17)
        for ctag in ("attn", "k", "mlp", "v"):
            if has_tensor(f"{lp}.controllers.{ctag}.down_weight"):
                add_f16(f"L{li}.ctrl.{ctag}.down", get_tensor(f"{lp}.controllers.{ctag}.down_weight"))
                add_f16(f"L{li}.ctrl.{ctag}.forget", get_tensor(f"{lp}.controllers.{ctag}.forget_weight"))
                add_f16(f"L{li}.ctrl.{ctag}.gain", get_tensor(f"{lp}.controllers.{ctag}.gain_weight"))

        # Router (exact FP16 weight + FP32 bias)
        add_f16(f"L{li}.moe.gate", get_tensor(f"{lp}.mlp.gate.weight"))
        add_f32(f"L{li}.moe.gate_bias", get_tensor(f"{lp}.mlp.gate.bias"))

        # 128 Routed Experts:
        #   w13 (gate_up): [128, 2304, 2304] -> VQ2 (2.125 bpw, RHT-256)
        #   w2  (down):    [128, 2304, 1152] -> VQ4 (4.250 bpw, RHT-128) [or VQ2 if all_vq2]
        gu = dequant_experts(li, "w13")
        snr_gu = add_vq(f"L{li}.moe.gu", gu, vxq.TYPE_VQ2)
        del gu
        dn = dequant_experts(li, "w2")
        snr_dn = add_vq(f"L{li}.moe.dn", dn, dn_mode)
        del dn
        gu_snrs.append(snr_gu)
        dn_snrs.append(snr_dn)

        if li % 4 == 0 or li == num_layers - 1:
            print(
                f"  Layer {li:2d}/{num_layers} ({'SWA' if is_local else 'GLB'}) | "
                f"gu(VQ2)={snr_gu:.2f} dB dn({'VQ2' if all_vq2 else 'VQ4'})={snr_dn:.2f} dB | {time.time()-lt0:.1f}s",
                flush=True,
            )
        torch.cuda.empty_cache()

    arch_bytes = json.dumps(tc).encode("utf-8")
    writer.add_tensor("arch_config", vxq.TYPE_FP32, 1, (len(arch_bytes) + 3) // 4, arch_bytes + b"\x00" * ((4 - len(arch_bytes) % 4) % 4))
    writer.finish()

    vxq_gb = out_path.stat().st_size / (1024**3)
    elapsed = time.time() - t0
    print(
        f"=== DONE in {elapsed:.1f}s | {out_name}: {vxq_gb:.3f} GiB | "
        f"avg gu SNR={sum(gu_snrs)/len(gu_snrs):.2f} dB | avg dn SNR={sum(dn_snrs)/len(dn_snrs):.2f} dB ===",
        flush=True,
    )

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
    print(f"Uploading {out_name} ({vxq_gb:.3f} GiB) to {hf_repo}...", flush=True)
    api.upload_file(
        path_or_fileobj=str(out_path),
        path_in_repo=out_name,
        repo_id=hf_repo,
        repo_type="model",
    )
    print(f"Uploaded cleanly to https://huggingface.co/{hf_repo}", flush=True)
    gc.collect()
    return {
        "out_name": out_name,
        "vxq_gib": round(vxq_gb, 3),
        "avg_gu_snr_db": round(sum(gu_snrs) / len(gu_snrs), 2),
        "avg_dn_snr_db": round(sum(dn_snrs) / len(dn_snrs), 2),
        "elapsed_s": round(elapsed, 1),
        "hf_repo": f"https://huggingface.co/{hf_repo}",
    }


@app.local_entrypoint()
def main(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    hf_repo: str = "yuanhau/Inkling-2-Mini-VortexQ",
    out_name: str = "Inkling-2-Mini-vxq2-hq.vxq",
    all_vq2: bool = False,
):
    res = compress_inkling2.remote(model_id=model_id, hf_repo=hf_repo, out_name=out_name, all_vq2=all_vq2)
    print("RESULT:", res)
