# PhaseAttn v7.0 Native `llama.cpp` Vulkan KV Cache Patch (`Gemma 4 31B` + `Qwen4-35B-A3B` + Universal GQA/ISWA)

This directory contains the self-contained patch against upstream `ggml-org/llama.cpp` (`commit 1579b0254`) implementing **PhaseAttn Engine v7.0** across CPU (`ggml-base`/`ggml-cpu`) and GPU (`ggml-vulkan`):

- **NEW in v7.0 - Universal Biphasic FP16 Working-Memory Frontier + MMSE Key Temperature Equalization (`PHASEATTN_FRONTIER=512|1024`, `PHASEATTN_ARCH_K_GAIN`):** Lifted out of `qwen4exp` into shared `build_attn()` (all GQA models: Llama, Mistral, Qwen, etc.) and `build_attn_iswa_impl()` (all ISWA global layers: Gemma 4, etc.), with independent SWA KV type control (`PHASEATTN_SWA_TYPE=phase_q3|q4_0|q8_0|f16`).
- **NEW in v7.0 - Breakthrough #6 Gemma 4 Algebraic `K=V` Fusion (`PHASEATTN_GEMMA4_KEQV=1`):** Exploits Gemma 4's exact identity $Q_{\text{nope}}^\top K_{\text{nope}} = (Q_{\text{nope}} \odot \gamma_{K,\text{nope}})^\top V_{\text{nope}}$ across all `384` NeoX NoPE dims in global layers, unifying K and V into one overlapping `640`-dim `H64`-aligned buffer (`[K_rope(128) | V_nope(384) | V_rope_src(128)]`) for a **lossless `1.60x` pre-quantization cut** and zero-copy Vulkan FlashAttention via sub-block `v_misalign_blocks` packed into `p.mask_n_head_log2` bits `16..23`. Cuts `Gemma 4 31B` 256K KV VRAM from `21.172 GiB` (FP16) down to **`2.020 GiB` (`10.48x` total / `11.22x` global cut)** in `phase_q2` (`10/10` 16K swarm recall, `22/24` blind `CODE-EXEC-24` parity, `7.48 t/s` @ 32K) and **`1.166 GiB` (`0.928 GiB` global, `18.16x` / `21.56x` cut)** in `phase_e8`.
- **NEW in v7.0 - Breakthrough #7 Post-Restore Partial FP16 Frontier:** Dynamic `get_frontier_f0()` activates FP16 working memory on token #1 immediately after `.phasepkt` slot restore, fusing restored compressed archive `[0..f0-1]` with live FP16 working memory `[f0..n_kv-1]`.
- **Native PhaseAttn Formats:** `phase_q3` (`3.25 bpe`, `4.92x`), `phase_q2` (`2.25 bpe`, `7.11x`), and `phase_e8` (`1.125 bpe`, `14.22x`, exact 240-root Conway-Sloane E8 lattice).
- **Full Qwen4-35B-A3B v6 Feature Set Preserved (Zero Regression):** `PHASEATTN_COMPACT_IDX=1` (8x lossless QSA indexer + `CIDX` `.phasepkt` v5), `PHASEATTN_WATERFILL=qwen4_l35`, `PHASEATTN_V_MEAN_FILE`, KV-invariant LoRA hot-swap cache reuse (`phaseattn.kv_invariant`), and NVIDIA Vulkan `VK_NV_cooperative_matrix2` fallback guard (credit `@DimitrisKok`).

## Apply & Build (Recommended v7 Patch)

```bash
git clone https://github.com/ggml-org/llama.cpp.git phase-attn-llamacpp
cd phase-attn-llamacpp
git checkout 1579b0254
git apply /path/to/phase-attn/llamacpp/phaseattn_llamacpp_vulkan_v7_1579b0254.patch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server llama-cli llama-perplexity llama-bench -j
```

## Recommended `PhaseGemma4-31B` v7 Flags (`256K` Context, Zero Weight Retraining)

Model & Receipt #10: [`unifiedenergy11/PhaseGemma4-31B`](https://huggingface.co/unifiedenergy11/PhaseGemma4-31B)

```bash
# Flagship v7 (2.020 GiB 256K KV, 10.48x total / 11.22x global cut, 10/10 16K Swarm, 22/24 CODE-24, 7.48 t/s @ 32K):
PHASEATTN_GEMMA4_KEQV=1 PHASEATTN_SWA_TYPE=phase_q3 PHASEATTN_FRONTIER=512 \
  llama-server -m PhaseGemma4-31B-Q4_K_M.gguf -ngl 99 -fa on -c 262144 -b 1024 -ub 512 \
  -ctk phase_q2 -ctv phase_q2 --reasoning-budget 0

# Extreme Sub-GiB Global v7 (1.166 GiB total / 0.928 GiB global 256K KV, 18.16x / 21.56x cut, 22/24 CODE-24):
PHASEATTN_GEMMA4_KEQV=1 PHASEATTN_SWA_TYPE=phase_q3 PHASEATTN_FRONTIER=1024 \
  llama-server -m PhaseGemma4-31B-Q4_K_M.gguf -ngl 99 -fa on -c 262144 -b 1024 -ub 512 \
  -ctk phase_e8 -ctv phase_e8 --reasoning-budget 0
```

## Recommended `PhaseQwen4-35B-A3B` v7 / v6 Flags (`1M` Context)

Model & Receipts: [`unifiedenergy11/PhaseQwen4-35B-A3B`](https://huggingface.co/unifiedenergy11/PhaseQwen4-35B-A3B)

```bash
# Flagship (1M-Token Context in 2.594 GiB VRAM, 9.64x cut, 57/60 MATH, 22/24 CODE, 16/16 42K Agent, 44.5 t/s):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q8_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  PHASEATTN_WATERFILL=qwen4_l35 PHASEATTN_FRONTIER=512 \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ub 512 -ctk phase_q2 -ctv phase_e8

# Extreme 1.125-bit (1M-Token Context in 1.612 GiB VRAM, 15.51x cut, 56/60 MATH, 23/24 CODE, 10/10 60K Needle, 44.0 t/s):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q4_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  PHASEATTN_FRONTIER=1024 \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ub 512 -ctk phase_e8 -ctv phase_e8
```
