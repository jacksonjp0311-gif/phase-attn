# PhaseAttn v8.0 Native `llama.cpp` Vulkan KV Cache Patch (`Phase Memory Physics`: `Gemma 4 31B` + `Qwen4-35B-A3B` + Universal GQA/ISWA)

This directory contains the self-contained patch against upstream `ggml-org/llama.cpp` (`commit 1579b0254`) implementing **PhaseAttn Engine v8.0** across CPU (`ggml-base`/`ggml-cpu`) and GPU (`ggml-vulkan`):

- **NEW in v8.0 - Branchless `2 KB` Packed `int8x4` $E_8$ Vulkan LUT (`types.glsl`):** Replaces branchy analytical `phase_e8_decode4` with a `2,048`-byte (`512 x uint32`) L0 constant-cache table (`max_err = 1.19e-09`, zero warp divergence), doubling live `32K` `Gemma 4 31B` `K=V e8` decode speed **`2.10x` (`+109.7%`)** from `3.18 t/s -> 6.67 t/s` (`80.4%` of Stock FP16) and saving `517.4s` of bench wall time (`1,323.3s -> 806.0s`).
- **NEW in v8.0 - Two-Moment Free-Energy Partition-Bias Equalization (`PHASEATTN_ARCH_LSE_BIAS`):** Subtracts second-moment Gaussian noise partition inflation $\Delta b = -\frac{1-\alpha}{2\alpha}\sigma_0^2$ from `lse_a` prior to Split-KV online-softmax merge (zero extra VRAM bytes). Lifts pure `0.928 GiB` global 256K `Gemma 4 31B` (`1.125`-bit E8, `21.56x` global cut) from `7/10` -> **`10/10` (`0` edits, 100% spelling-perfect, `7.95 t/s` @ 16K)** at `PHASEATTN_ARCH_LSE_BIAS=-3.0` to `-4.5`, and lowers `PhaseQwen4-35B` `32K` sparse QSA WT-2 PPL (`7.2600 -> 7.2147`) at `-0.5`.
- **Universal Biphasic FP16 Working-Memory Frontier + MMSE Key Temperature Equalization (`PHASEATTN_FRONTIER=512|1024`, `PHASEATTN_ARCH_K_GAIN`):** Active across shared `build_attn()` (all GQA models) and `build_attn_iswa_impl()` (all ISWA global layers), with independent SWA KV type control (`PHASEATTN_SWA_TYPE=phase_q3|q4_0|q8_0|f16`) and **Breakthrough #7** Post-Restore Token-#1 Partial FP16 Frontier activation.
- **Breakthrough #6 - Gemma 4 Algebraic `K=V` Fusion (`PHASEATTN_GEMMA4_KEQV=1`):** Exploits $Q_{\text{nope}}^\top K_{\text{nope}} = (Q_{\text{nope}} \odot \gamma_{K,\text{nope}})^\top V_{\text{nope}}$ across all `384` exact NeoX NoPE dims into one `H64`-aligned `640`-dim buffer (`1.60x` lossless cut before quantization) with zero-copy Vulkan sub-block `v_offset` (`mask_n_head_log2` bits `16..23`).
- **Native PhaseAttn Formats:** `phase_q3` (`3.25 bpe`, `4.92x`), `phase_q2` (`2.25 bpe`, `7.11x`), and `phase_e8` (`1.125 bpe`, `14.22x`).
- **Full Qwen4-35B-A3B v6 Feature Set Preserved (Zero Regression):** `PHASEATTN_COMPACT_IDX=1` (8x lossless QSA indexer + `CIDX` `.phasepkt` v5), `PHASEATTN_WATERFILL=qwen4_l35`, `PHASEATTN_V_MEAN_FILE`, KV-invariant LoRA hot-swap (`phaseattn.kv_invariant`), and NVIDIA Vulkan `VK_NV_cooperative_matrix2` fallback guard (credit `@DimitrisKok`).

## Apply & Build (Recommended v8.0 Patch)

```bash
git clone https://github.com/ggml-org/llama.cpp.git phase-attn-llamacpp
cd phase-attn-llamacpp
git checkout 1579b0254
git apply /path/to/phase-attn/llamacpp/phaseattn_llamacpp_vulkan_v8_1579b0254.patch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server llama-cli llama-perplexity llama-bench -j
```

## Recommended `PhaseGemma4-31B` v8.0 Flags (`256K` Context, Zero Weight Retraining)

Model, Receipt #10/#11, & 6-Page White Paper: [`unifiedenergy11/PhaseGemma4-31B`](https://huggingface.co/unifiedenergy11/PhaseGemma4-31B)

```bash
# Flagship v8 (2.020 GiB 256K KV, 10.48x total / 11.22x global cut, 10/10 16K Swarm, 22/24 CODE-24, 7.48 t/s @ 32K):
PHASEATTN_GEMMA4_KEQV=1 PHASEATTN_SWA_TYPE=phase_q3 PHASEATTN_FRONTIER=512 \
  llama-server -m PhaseGemma4-31B-Q4_K_M.gguf -ngl 99 -fa on -c 262144 -b 1024 -ub 512 \
  -ctk phase_q2 -ctv phase_q2 --reasoning-budget 0

# Extreme Sub-GiB Global v8 (0.928 GiB global / 1.166 GiB total 256K KV, 21.56x glb cut, 10/10 Exact, 6.67 t/s @ 32K):
PHASEATTN_GEMMA4_KEQV=1 PHASEATTN_SWA_TYPE=phase_q3 PHASEATTN_FRONTIER=1024 PHASEATTN_ARCH_LSE_BIAS=-4.5 \
  llama-server -m PhaseGemma4-31B-Q4_K_M.gguf -ngl 99 -fa on -c 262144 -b 1024 -ub 512 \
  -ctk phase_e8 -ctv phase_e8 --reasoning-budget 0
```

## Recommended `PhaseQwen4-35B-A3B` v8 / v6 Flags (`1M` Context)

Model & Receipts: [`unifiedenergy11/PhaseQwen4-35B-A3B`](https://huggingface.co/unifiedenergy11/PhaseQwen4-35B-A3B)

```bash
# Flagship (1M-Token Context in 2.594 GiB VRAM, 9.64x cut, 57/60 MATH, 22/24 CODE, 16/16 42K Agent, 44.5 t/s):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q8_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  PHASEATTN_WATERFILL=qwen4_l35 PHASEATTN_FRONTIER=512 \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ub 512 -ctk phase_q2 -ctv phase_e8

# Extreme 1.125-bit v8 (1M-Token Context in 1.612 GiB VRAM, 15.51x cut, 56/60 MATH, 23/24 CODE, 7.2147 32K PPL):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q4_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  PHASEATTN_FRONTIER=1024 PHASEATTN_ARCH_LSE_BIAS=-0.5 \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ub 512 -ctk phase_e8 -ctv phase_e8
```
