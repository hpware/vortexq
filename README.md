# VortexQ v2 Turbo

**100% from-scratch ultra-low-bit LLM compressor & standalone native C++17/CUDA inference engine** — built to run frontier 32B–35B models fast on a single 12 GB consumer GPU (like an RTX 3060) with **zero runtime dependencies** (no PyTorch, no vLLM, no llama.cpp, no cuBLAS).

> Built with **Gemini 4 Neon**.

## Live Benchmarks (NVIDIA RTX 3060 12 GB, `sm_86`)

| Model | Original Size | VortexQ Footprint | GPU VRAM | Prefill | Decode | Engine Binary |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen4-35B-A3B` (Vision + 2×64K)** | 70 GB BF16 (+41 GB PLE) | **7.50 GiB** `.vxq` + **430 MiB** `.vxv` + 10.13 GiB host INT4 | **9.00 GiB** *(2×64K INT4 KV + ViT)* | **106.6 tok/s** | **64.38 tok/s** | `vortexq_qwen4` (1.6 MB) |
| **`Qwen/Qwen4-35B-A3B` (Text)** | 70 GB BF16 (+41 GB PLE) | **7.50 GiB** `.vxq` + 10.13 GiB host INT4 N-gram | **7.88 GiB** *(ctx=4096)* | **104.3 tok/s** | **69.02 tok/s** | `vortexq_qwen4` (1.6 MB) |
| **`Qwen/Qwen2.5-32B-Instruct`** *(Dense)* | 65.5 GB BF16 | **6.58 GiB** `.vxq` (9.95×) | **8.49 GiB** *(16K 3-bit KV)* | **33.5 tok/s** | **30.87 tok/s** | `vortexq` (1.3 MB) |

Pre-compressed checkpoints on HuggingFace:
- **Qwen4-35B-A3B (Multimodal):** [`yuanhau/Qwen4-35B-A3B-VortexQ`](https://huggingface.co/yuanhau/Qwen4-35B-A3B-VortexQ)
- **Qwen4-35B-A3B Uncensored (Multimodal):** [`yuanhau/Qwen4-35B-A3B-Uncensored-VortexQ`](https://huggingface.co/yuanhau/Qwen4-35B-A3B-Uncensored-VortexQ)
- **Qwen2.5-32B-Instruct (Dense):** [`yuanhau/Qwen2.5-32B-Instruct-VortexQ`](https://huggingface.co/yuanhau/Qwen2.5-32B-Instruct-VortexQ)

## How VortexQ Works

1. **Block-256 Randomized Walsh-Hadamard Transform (`RHT-256`)** — decorrelates outlier weight channels into isotropic Gaussian blocks so low-bit vector quantizers achieve dramatically higher SNR.
2. **4,096-Centroid Hadamard-8 Symmetry 8D Vector Quantization (`VQ15`, `1.625 bpw`)** — stores 256 base 8D centroids (`2 KB` in shared memory as quantized `int8` `int2[256]`) multiplied on-the-fly by 16 signed $H_8$ symmetries computed in pure registers (no `__constant__` serialization), giving 4,096 effective 8D centroids per group.
3. **4D Gaussian Residual VQ (`VQ2` = `2.125 bpw`, `VQ4` = `4.25 bpw`)** — keeps sensitive layers (attention, embeddings, edge experts, `lm_head`) sharp while compressing middle layers/experts with `VQ15`.
4. **Native `int8 dp4a` 2-Row/Warp GEMV + CUDA Graphs** — fuses activation `RHT-256` + `int8` quantization and evaluates 2 output rows per warp via `dp4a.s32.s32` (~237 GB/s effective bandwidth on RTX 3060), captured end-to-end in a CUDA Graph.
5. **Full Qwen4 Architecture Support (`vortexq_qwen4.cu`)** — 4-stream `HyperConnection`, Layer-1 `PLE` (host-mmap INT4 N-gram table at 0 MB GPU VRAM + dilated conv1d), 30 `GatedDeltaNet` linear-attention layers, 10 partial-RoPE `FullAttention` layers, and 256-expert top-8 `SparseMoeBlock`.
6. **TurboQuant 3-Bit KV Cache (`vortexq.cu`)** — 2-bit PolarQuant Lloyd-Max + 1-bit unbiased QJL residual for long context in tiny VRAM.

## Memory & Total RAM Breakdown (`Qwen4-35B-A3B`)

| Component | Original BF16 | VortexQ Size | Where It Lives (NVIDIA CUDA) | Where It Lives (macOS Metal) |
| :--- | :---: | :---: | :--- | :--- |
| **35B MoE Text Backbone** (`.vxq`) | 70.00 GiB | **7.50 GiB** | GPU VRAM | Unified Memory (zero-copy `mmap`) |
| **27-Layer Vision ViT** (`.vxv`) | 0.87 GiB | **0.42 GiB** | GPU VRAM | Unified Memory (zero-copy `mmap`) |
| **2×64K INT4 KV Cache** (10 full-attn layers) | 2.50 GiB (FP16) | **0.63 GiB** | GPU VRAM | Unified Memory (private Metal) |
| **2× GatedDeltaNet States** (30 linear layers) | 0.12 GiB | **0.12 GiB** | GPU VRAM | Unified Memory |
| **Scratch + Runtime Overhead** | — | **0.33 GiB** | GPU VRAM | Unified Memory |
| **Subtotal — Active GPU Memory** | **73.49 GiB** | **9.00 GiB** | **9.00 / 11.63 GiB VRAM** *(2.63 GiB free on RTX 3060)* | **~9.0 GiB wired GPU** |
| **Layer-1 PLE N-gram Table** (`.int4`) | 41.00 GiB | **10.13 GiB** | Host Disk/Page-Cache `mmap` *(0 MB VRAM)* | Host Disk/Page-Cache `mmap` *(demand-paged)* |
| **Total Disk / Virtual Footprint** | **114.49 GiB** | **19.13 GiB** | **9.00 GiB VRAM + ~0.2–10.1 GiB host page cache** | **Fits cleanly on 16 GB+ Apple Silicon Macs** *(OS pages cold N-gram rows on demand)* |

> **Why it fits on 16 GB Macs & 12 GB GPUs:** Each token only touches **16 rows × 68 bytes = 1.09 KB** from the 10.13 GiB PLE N-gram file via OS `mmap`, so macOS/Linux only keeps hot pages in RAM while the active model + Vision + 2×64K contexts stay within **9.00 GiB**.

## Build

### Linux / NVIDIA CUDA
Requires only CUDA Toolkit (`nvcc` with C++17 support):

```bash
# Default targets sm_86 (RTX 3060 / Ampere); override ARCH=sm_89, sm_90, etc.
make ARCH=sm_86
```

### macOS Apple Silicon (Metal)
Requires only Xcode Command Line Tools (`clang++` + `xcrun metal`, zero external dependencies):

```bash
make macos

# Run Qwen4-35B-A3B with Vision + 2x64K INT4 KV on Apple Silicon:
./vortexq_qwen4_metal ./models/Qwen4-35B-A3B-vxq2-turbo.vxq ./models/Qwen4-35B-A3B-ngram.int4 \
  --vision ./models/Qwen4-35B-A3B-vision.vxv --image photo.jpg \
  --slots 2 -c 65536 -n 256 -p "Describe what you see in this image."
```

## Run

### Qwen4-35B-A3B (Multimodal Vision + 2×64K INT4 KV)

```bash
# Download pre-compressed weights + INT8 vision encoder from HuggingFace
hf download yuanhau/Qwen4-35B-A3B-VortexQ --local-dir ./models

# Run with Vision + TWO 64K context slots (9.00 GiB VRAM, 64+ tok/s on RTX 3060)
./vortexq_qwen4 ./models/Qwen4-35B-A3B-vxq2-turbo.vxq ./models/Qwen4-35B-A3B-ngram.int4 \
  --vision ./models/Qwen4-35B-A3B-vision.vxv --image photo.jpg \
  --slots 2 -c 65536 -n 256 -p "Describe what you see in this image."
```

### Qwen2.5-32B-Instruct (Dense)

```bash
hf download yuanhau/Qwen2.5-32B-Instruct-VortexQ --local-dir ./models

./vortexq ./models/Qwen2.5-32B-Instruct-vxq2-ultra.vxq \
  -c 16384 -n 256 -p "Write a concise explanation of Walsh-Hadamard transforms."
```

## Compress Your Own Models (Modal A100-80GB)

```bash
# Compress Qwen/Qwen4-35B-A3B
modal run modal_compress_qwen4.py

# Compress dense Qwen2.5 / Llama models
modal run modal_compress.py
```

## Repository Layout

- `vortexq_qwen4.cu` — Standalone C++17/CUDA engine for `Qwen4-35B-A3B` (HyperConnection, PLE, GatedDeltaNet, FullAttention, 256-expert MoE, CUDA Graphs)
- `vortexq.cu` — Standalone C++17/CUDA engine for dense Qwen2/Llama models with TurboQuant 3-bit KV cache
- `compress.py` — GPU codebook trainer, RHT-256 + VQ15/VQ2/VQ4 quantizer, `.vxq` v2 writer, and `tokenizer.json` / `tiktoken.model` packer
- `modal_compress_qwen4.py` — Modal A100-80GB serverless compression pipeline for `Qwen/Qwen4-35B-A3B`
- `modal_compress.py` — Modal serverless compression pipeline for dense models
- `Makefile` — Zero-dependency `nvcc` build

## License

MIT
