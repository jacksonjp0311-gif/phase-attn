# PhaseAttn Native `llama.cpp` Vulkan KV Cache Patch (`Qwen4-35B-A3B` Verified)

This directory contains the clean, self-contained patch against upstream `ggml-org/llama.cpp` (`commit 1579b0254`, v1.1.1) adding native ultra-low-bit `PhaseAttn` KV cache types and Partial-RoPE / QSA geometry handling across both CPU (`ggml-base`/`ggml-cpu`) and GPU (`ggml-vulkan`):

- **`phase_q3` (`3.25 bpe`, `4.92x` smaller than FP16):** 8-level optimal Gaussian Lloyd-Max (`64`-element blocks, `26` bytes/block, zero shared-memory LUT, LSQ optimal block scaling).
- **`phase_q2` (`2.25 bpe`, `7.11x` smaller than FP16):** 4-level optimal Gaussian Lloyd-Max (`64`-element blocks, `18` bytes/block, zero shared-memory LUT, LSQ optimal block scaling).
- **`phase_e8` (`1.125 bpe`, `14.22x` smaller than FP16):** Exact 240-root 8D **E8 Gosset Lattice** (`128`-element blocks, `18` bytes/block = 16 x `uint8` root indices, O(8) analytical Conway-Sloane encoder and zero-shmem analytical decoder).
- **Block-64 Partial-RoPE Subspace Decoupling (`n_rot_k = 64`):** Keeps Qwen4's `64` IMRoPE dimensions cleanly separated from its `192` stationary NoPE dimensions instead of smearing them with a `256x256` post-RoPE Hadamard matrix.
- **Protected QSA Sparse Indexer (`mem_idx`):** Automatically protects `qwen4exp`'s side indexer cache (`q8_0` default, configurable via `PHASEATTN_IDX_TYPE=q4_0|q8_0|phase_q3|f16`) so ultra-low-bit main KV caches never degrade block-sparse needle selection.
- **Optional Identity-A Deferred Value Carrier Centering (`PHASEATTN_V_MEAN_FILE`):** Subtracts static per-layer Value carrier $\mu_V$ before Hadamard rotation and restores it once after inverse Hadamard unmixing (`20 KB` total for 10 layers).

## Apply & Build

```bash
git clone https://github.com/ggml-org/llama.cpp.git phase-attn-llamacpp
cd phase-attn-llamacpp
git checkout 1579b0254
git apply /path/to/phase-attn/llamacpp/phaseattn_llamacpp_vulkan_1579b0254.patch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server llama-cli llama-perplexity llama-bench -j
```

## Recommended `Qwen4-35B-A3B` Flags (AMD Radeon 8060S / Vulkan)

```bash
# Near-lossless (+0.0063 WikiText-2 PPL vs FP16, 4.92x less KV VRAM, 5/5 128K recall):
llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -fa on -c 262144 -ctk phase_q3 -ctv phase_q3

# Maximum 128K speed (+17.3% faster than FP16 at 128K, 7.11x less Main KV, 5/5 128K recall):
llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -fa on -c 262144 -ctk phase_q2 -ctv phase_q2

# Full 1M-Token Context on a 64 GB Laptop (25.0 GB FP16 -> 3.52 GB total KV + Indexer, 5/5 128K recall, 16/16 unconstrained 42K agentic tool calls):
PHASEATTN_IDX_TYPE=q4_0 llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -fa on -c 1048576 -ctk phase_q2 -ctv phase_e8
```

## Reproduce the 16-Turn Unconstrained Deep Agentic Tool-Calling Benchmark (`~42K` Context)

```bash
python benchmarks/bench_qwen4_agentic_toolcall.py \
  --llama-server /path/to/phase-attn-llamacpp/build/bin/llama-server \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  --configs stock_f16,stock_q2_0_naive,phase_q3,phase_q2_nocalib,phase_q2_e8
```
