# PhaseAttn v6.0 Native `llama.cpp` Vulkan KV Cache Patch (`Qwen4-35B-A3B` Verified)

This directory contains the self-contained patch against upstream `ggml-org/llama.cpp` (`commit 1579b0254`) adding ultra-low-bit `PhaseAttn` KV cache formats, Biphasic Working-Memory Frontier + MMSE Key Temperature Equalization, Layer-35 Synthesis-Bus Water-Filling, 8x Lossless Compact QSA Indexing, Compact QSA `CIDX` state serialization, and Zero-Re-Prefill KV-Invariant LoRA Cache Reuse across both CPU (`ggml-base`/`ggml-cpu`) and GPU (`ggml-vulkan`):

- **`phase_q3` (`3.25 bpe`, `4.92x` smaller than FP16):** 8-level optimal Gaussian Lloyd-Max (`64`-element blocks, `26` bytes/block, zero shared-memory LUT, LSQ optimal block scaling).
- **`phase_q2` (`2.25 bpe`, `7.11x` smaller than FP16):** 4-level optimal Gaussian Lloyd-Max (`64`-element blocks, `18` bytes/block, zero shared-memory LUT, LSQ optimal block scaling).
- **`phase_e8` (`1.125 bpe`, `14.22x` smaller than FP16):** Exact 240-root 8D **E8 Gosset Lattice** (`128`-element blocks, `18` bytes/block = 16 x `uint8` root indices, O(8) analytical Conway-Sloane encoder and zero-shmem analytical decoder).
- **Biphasic Working-Memory Frontier (`PHASEATTN_FRONTIER=512|1024`, new in v6):** Keeps the most recent `W` tokens in a `10-20 MiB` lossless FP16 circular ring buffer fused with the quantized 1M archive via exact `ggml_flash_attn_ext_lse` Split-KV online softmax merge (`0.000000` Layer-3 CPU diff, `-0.0024` unfused Vulkan 32K parity).
- **MMSE Key Temperature Equalization Law (`PHASEATTN_ARCH_K_GAIN`, automatic in v6):** Automatically equalizes archive `kq_scale` per layer by `k_a->type` (`1.0172x` for `phase_q3`, `1.0630x` for `phase_q2`, `1.4704x` for `phase_e8`) to cure the $(1 - \text{NMSE}_K)$ MMSE logit attenuation bias against the FP16 frontier (lifts `1.125b` `60K Long-Needle` from `1/10` to `10/10` and drops 32K WT-2 PPL by `-0.51`).
- **Per-Layer Depth Water-Filling (`PHASEATTN_WATERFILL=qwen4_l35` / `PHASEATTN_LAYER_TYPES`, new in v6):** Upgrades Layer 35 (the lone high-rank synthesis bus) to `phase_q3/phase_q2` for `+0.132 GiB` @ 1M (`2.594 GiB` total), hitting **`57/60` `MATH-60`**, **`22/24` `CODE-24`**, **`16/16` 42K Agent (`22/22` hops)**, and **`6.7772`** (`g=1.063`) / **`6.7166`** (`g=1.13`) 32K WT-2 PPL.
- **8x Lossless Compact QSA Sparse Indexer + `CIDX` Serialization (`PHASEATTN_COMPACT_IDX=1`):** Bit-exact FP16 parity (`6.6228 == 6.6228`), cutting 1M-context indexer VRAM from `5.00 GiB -> 0.35 GiB q8_0` / `0.19 GiB q4_0`, and serializing directly via `CIDX` (`0x43494458`) in v6 to cut 32K 35B `.phasepkt` v5 wire packets in half (`267.07 MB -> 132.26 MB`).
- **Native Zero-Re-Prefill KV-Invariant LoRA Cache Reuse (`llama-server`):** Inspects `phaseattn.kv_invariant="true"` in GGUF adapter metadata inside `lora_should_clear_cache()` to preserve live KV + DeltaNet slots across Q/O specialist LoRA hot-swaps (`0` archive re-prefill, `10/10` recall).
- **Optional Identity-A Deferred Value Carrier Centering (`PHASEATTN_V_MEAN_FILE`):** Subtracts static per-layer Value carrier $\mu_V$ before Hadamard rotation and restores it once after inverse Hadamard unmixing (`20 KB` total).
- **NVIDIA Vulkan (`VK_NV_cooperative_matrix2`) Compatibility (Fixes Issue #2, credit `@DimitrisKok`):** Both `v5` and `v6` patches guard `FA_COOPMAT2` in `get_fa_tuning_params()` (and `ggml_backend_vk_device_supports_op()`) for `phase_q3`, `phase_q2`, `phase_e8`, and `q2_0`, keeping `coopmat2` active for matrix multiplies and the FP16 frontier while routing quantized PhaseAttn FlashAttention cleanly to `FA_COOPMAT1` / `FA_SCALAR` with zero `GGML_VK_DISABLE_*` overrides needed.

## Apply & Build (Recommended v6 Patch)

```bash
git clone https://github.com/ggml-org/llama.cpp.git phase-attn-llamacpp
cd phase-attn-llamacpp
git checkout 1579b0254
git apply /path/to/phase-attn/llamacpp/phaseattn_llamacpp_vulkan_v6_1579b0254.patch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server llama-cli llama-perplexity llama-bench -j
```

## Recommended `PhaseQwen4-35B-A3B` v6 Flags (AMD Radeon 8060S / Vulkan)

Download the drop-in model and standalone adapters from [`unifiedenergy11/PhaseQwen4-35B-A3B`](https://huggingface.co/unifiedenergy11/PhaseQwen4-35B-A3B):

```bash
# Flagship v6: 1M-Token Context in 2.594 GiB VRAM (9.64x cut, 57/60 MATH, 22/24 CODE, 16/16 42K Agent, 44.5 t/s):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q8_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  PHASEATTN_WATERFILL=qwen4_l35 PHASEATTN_FRONTIER=512 \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ub 512 -ctk phase_q2 -ctv phase_e8

# Extreme 1.125-bit v6: 1M-Token Context in 1.612 GiB VRAM (15.51x cut, 56/60 MATH, 23/24 CODE, 10/10 60K Needle, 44.0 t/s):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q4_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  PHASEATTN_FRONTIER=1024 \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -fa on -c 1048576 -ub 512 -ctk phase_e8 -ctv phase_e8
```

## Reproduce the `.phasepkt` v5 Swarm Handoff & 16-Turn Agentic Benchmarks

```bash
# Live 35B .phasepkt v5 (132.26 MB @ 32K, 1.65s restore, 0 re-prefill, 10/10 recall):
python benchmarks/run_phase_qwen4_swarm_v5_demo.py \
  --server /path/to/phase-attn-llamacpp/build/bin/llama-server \
  --model /path/to/PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --lora /path/to/PhaseQwen4-35B-QO-Swarm-Specialist.gguf \
  --vmean /path/to/phase_qwen4_vmean_noleak.bin \
  --dn-mode q8_0 --frontier 512

# Live 16-Turn Unconstrained Deep Agentic Tool-Calling Benchmark (~42K Context, 0 GBNF):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_WATERFILL=qwen4_l35 PHASEATTN_FRONTIER=512 \
python benchmarks/bench_qwen4_agentic_toolcall.py \
  --llama-server /path/to/phase-attn-llamacpp/build/bin/llama-server \
  --model /path/to/PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --configs stock_f16,phase_q2_e8
```
