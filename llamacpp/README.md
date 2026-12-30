# PhaseAttn Native `llama.cpp` Vulkan & CUDA KV Cache Patches (`Qwen4-35B-A3B` Verified)

> **NVIDIA CUDA (`ggml-cuda`) users:** See [`CUDA_README.md`](CUDA_README.md) and [`phaseattn_llamacpp_cuda_7b923e60a.patch`](phaseattn_llamacpp_cuda_7b923e60a.patch) for the native `ggml-cuda` port rebased onto `llama.cpp v1.2.0` (`7b923e60a`), verified bit-exact on `2× RTX 5060 Ti 16 GB` (Blackwell `sm_120a`).

This directory contains the clean, self-contained patch against upstream `ggml-org/llama.cpp` (`commit 1579b0254`, v1.1.1) adding native ultra-low-bit `PhaseAttn` KV cache types and Partial-RoPE / QSA geometry handling across both CPU (`ggml-base`/`ggml-cpu`) and GPU (`ggml-vulkan`):

- **`phase_q3` (`3.25 bpe`, `4.92x` smaller than FP16):** 8-level optimal Gaussian Lloyd-Max (`64`-element blocks, `26` bytes/block, zero shared-memory LUT, LSQ optimal block scaling).
- **`phase_q2` (`2.25 bpe`, `7.11x` smaller than FP16):** 4-level optimal Gaussian Lloyd-Max (`64`-element blocks, `18` bytes/block, zero shared-memory LUT, LSQ optimal block scaling).
- **`phase_e8` (`1.125 bpe`, `14.22x` smaller than FP16):** Exact 240-root 8D **E8 Gosset Lattice** (`128`-element blocks, `18` bytes/block = 16 x `uint8` root indices, O(8) analytical Conway-Sloane encoder and zero-shmem analytical decoder).
- **Block-64 Partial-RoPE Subspace Decoupling (`n_rot_k = 64`):** Keeps Qwen4's `64` IMRoPE dimensions cleanly separated from its `192` stationary NoPE dimensions instead of smearing them with a `256x256` post-RoPE Hadamard matrix.
- **Protected & 8x Lossless Compact QSA Sparse Indexer (`PHASEATTN_COMPACT_IDX=1` in v5):** Automatically protects `qwen4exp`'s side indexer cache (`q8_0` default, configurable via `PHASEATTN_IDX_TYPE=q4_0|q8_0|phase_q3|f16`) AND in v5 (`phaseattn_llamacpp_vulkan_v5_1579b0254.patch`) compacts `mem_idx` 8x (`5.00 GiB -> 0.35 GiB q8_0` / `0.19 GiB q4_0` at 1M context) with bit-exact FP16 parity (`6.6228 == 6.6228`), bringing total 1M-token KV + Indexer VRAM down to **`1.59-2.45 GiB`** (`10.2x-15.7x` cut).
- **Native Zero-Re-Prefill KV-Invariant LoRA Cache Reuse (`v5` `llama-server`):** Automatically inspects `phaseattn.kv_invariant="true"` in GGUF adapter metadata inside `lora_should_clear_cache()` so `llama-server` preserves live KV + DeltaNet slots across Q/O specialist LoRA hot-swaps (`0` archive re-prefill tokens, `10.05x` faster 32K handoff on 35B).
- **Optional Identity-A Deferred Value Carrier Centering (`PHASEATTN_V_MEAN_FILE`):** Subtracts static per-layer Value carrier $\mu_V$ before Hadamard rotation and restores it once after inverse Hadamard unmixing (`20 KB` total for 10 layers).

## Apply & Build (Recommended v5 Patch)

```bash
git clone https://github.com/ggml-org/llama.cpp.git phase-attn-llamacpp
cd phase-attn-llamacpp
git checkout 1579b0254
git apply /path/to/phase-attn/llamacpp/phaseattn_llamacpp_vulkan_v5_1579b0254.patch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server llama-cli llama-perplexity llama-bench -j
```

## Recommended `PhaseQwen4-35B-A3B` Flags (AMD Radeon 8060S / Vulkan)

Download the drop-in model and standalone adapters from [`unifiedenergy11/PhaseQwen4-35B-A3B`](https://huggingface.co/unifiedenergy11/PhaseQwen4-35B-A3B):

```bash
# 1M-Token Context in 2.45 GiB VRAM (10.2x cut, 16/16 42K agent, 10/10 60K needle, 43.1 t/s):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q8_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ctk phase_q2 -ctv phase_e8

# Ultra-Low 1.59 GiB 1M-Token Context (15.7x cut, 1.125 bpe E8, 43.9 t/s):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q4_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ctk phase_e8 -ctv phase_e8

# Maximum Math & Coding Scratchpad Precision at 4.40 GiB / 1M (matches Q4_0 PPL at 37% less VRAM):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q8_0 \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ctk phase_q3 -ctv phase_q3
```

## Reproduce the 16-Turn Unconstrained Deep Agentic Tool-Calling Benchmark (`~42K` Context)

```bash
python benchmarks/bench_qwen4_agentic_toolcall.py \
  --llama-server /path/to/phase-attn-llamacpp/build/bin/llama-server \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  --configs stock_f16,stock_q2_0_naive,phase_q3,phase_q2_nocalib,phase_q2_e8
```
