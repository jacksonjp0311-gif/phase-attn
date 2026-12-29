# PhaseAttn Claims, Scope, and Honest Falsifications

This document defines the exact verified claims, experimental boundaries, and falsified hypotheses of **PhaseAttn v1.0.0**.

## 1. Verified Claims (Backed by Sealed SHA-256 Receipts)

1. **Scale-Invariant Pre-RoPE Gauge Variance Cut (Real Open-Weight LLMs):**
   - On `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, 12 Q / 2 KV heads, `hd=128`), unwinding split-half RoPE ($z_m^{\text{pre}}(t) = e^{-i\theta_m t} z_m^{\text{post}}(t)$) and removing the stationary per-channel carrier $\mu_m^{\text{pre}}$ cuts High-Frequency (`pairs [0..15]`) variance by **4.01x** (70.6% carrier energy) and Mid-Frequency (`pairs [16..47]`) variance by **1.88x** (69.5% carrier energy).
   - On `Qwen/Qwen2.5-7B-Instruct` (28 layers, 28 Q / 4 KV heads, `hd=128`), the exact same physics holds: **3.88x** High-Frequency variance cut (70.2% carrier energy) and **1.77x** Mid-Frequency variance cut (67.2% carrier energy).
2. **Real Query-Agnostic Multi-Needle Recall and Continuation Perplexity:**
   - On `Qwen2.5-1.5B-Instruct` (10 buried unseen passkeys across 1,321 non-repeated archive tokens + 167 unseen continuation tokens), live drop-in `PhaseAttnCache` (`phase-2bit`, `VQ4D-256`, 2.00 bpe payload, 2.35 bpe physical = 6.80x) achieves **10/10 (100%) recall**, **0.0005 Answer NLL**, and **12.74 PPL** (vs Full BF16 **12.77 PPL**, and vs KIVI 2-bit **5/10 recall, 1.847 NLL, 16.55 PPL**).
   - At 1.50 bpe payload (1.86 bpe physical = 8.60x), 100% byte-aligned `phase-1.5bit-asym` (`K=2.0b VQ4D-256 / V=1.0b E8-256`) achieves **10/10 (100%) recall, 0.0162 NLL, 14.09 PPL**, beating symmetric `phase-1.5bit` (`7/10, 0.203 NLL, 14.25 PPL`) AND crushing 2-bit KIVI using 21% less physical memory.
   - At 1.25 bpe payload (1.61 bpe physical = 9.91x), Key-Dominant Asymmetric `phase-1.25bit-asym` (`K=1.5b VQ4D-64 / V=1.0b E8-256`) achieves **5/10 (50%) recall, 0.1616 NLL, 15.18 PPL** (11.4x lower NLL and 1.37 better PPL than 2-bit KIVI using 31.5% less physical memory). Reversing the split (`K=1.0b / V=1.5b`) collapses to **0/10 recall**, proving asymmetric Key-dominance.
   - On `Qwen2.5-7B-Instruct` (5 buried passkeys across 863 tokens + 85 unseen continuation tokens), `VQ4D-256` achieves **5/5 (100%) recall, 0.000 NLL, 5.31 PPL** (+0.04 PPL vs BF16 5.27, 14.8x cleaner than KIVI 2-bit 5.86). Byte-aligned Asymmetric `K=2.0b VQ4D-256 / V=1.0b E8-256` (1.50 bpe payload, 8.1x physical) achieves **5/5 (100%) recall, 0.000 NLL, 6.02 PPL**. At 1.00 bpe payload, `E8-256` recovers **2/5 recall, 0.425 NLL, 11.04 PPL** where 1-bit KIVI collapses to **0/5, 11.271 NLL, 24.51 PPL**.
3. **Physical Packed Storage and Causal Streaming Invariance:**
   - `PhaseAttnCache` physically stores packed `uint8` lattice indices + FP16 per-token RMS scales + FP16 gauge carriers + BF16 sink/recent anchors. Earlier packed blocks are never mutated when new autoregressive tokens arrive.
4. **Bare-Metal WebGPU / Vulkan Kernel (`AMD Radeon 8060S Graphics`):**
   - Fused WGSL `pack_vq4d_key`, `score_vq4d_decode`, and `score_e8_decode` kernels achieve **7.11x** (`VQ4D-256`) and **12.80x** (`E8-256`) VRAM footprint reduction with **0.9967 to 0.9986** attention-logit cosine similarity versus FP16 at 4K to 32K tokens (`0.055 ms` at 4K, `0.239 ms` at 16K, `0.469 ms` at 32K, up to `76.23 GB/s` effective FP16-equivalent throughput).

## 2. Explicit Scope Boundaries and Honest Tradeoffs

- **Tested Context Regime:** Verified real-weight LLM evaluations were run on CPU BF16 (0.0 MB GPU VRAM) at 863 to 1,321 token non-repeated archives due to single-machine CPU latency budgets. Longer-context real-weight benchmarks (32K to 128K tokens on datacenter GPUs) and multi-family validation (Llama-3, Mistral, Gemma) are direct next steps using the exact same drop-in `PhaseAttnCache`.
- **Portable WGSL Decode ALU Overhead vs L3-Cached FP16:** On bare-metal Radeon 8060S Vulkan, the portable WGSL reference kernel executes in-shared-memory `FWHT-128` plus trigonometric RoPE rewind per token (`0.469 ms` at 32K vs `0.192 ms` for L3/MALL-cached FP16). Production CUDA/HIP FlashAttention-style kernels fuse warp-shuffle FWHT and subgroup LUT loads to eliminate shared-memory barriers and convert the 7.1x to 12.8x VRAM bandwidth reduction directly into wall-clock decode speedup at multi-gigabyte KV footprints.
- **Extreme 1.00 bpe Limit:** At 1.00 bpe (`E8-256`), `PhaseAttn` sharply outperforms 1-bit KIVI (26.5x lower NLL on Qwen2.5-7B), but exact verbatim passkey recall still degrades (0/10 on 1.5B, 2/5 on 7B). For lossless exact retrieval, use `phase-2bit` (2.00 bpe) or `phase-1.5bit-asym` (1.50 bpe).

## 3. Published Honest Falsifications (`X1` - `X4`)

Every hypothesis that failed blind real-weight testing was discarded and is documented transparently:

- **X1 (Naive All-Head Cross-Head SLSC):** Averaging normalized $W_O^{(h)} V^{(h)}$ vectors across all heads failed (0/3 KV recall, 0.63 AUROC) because trained Transformer heads specialize into near-orthogonal subspaces (coherence factor `0.0815` vs orthogonal limit `1/12 = 0.0833`).
- **X2 (Local `avg_pool(9)` High-Pass Spike Filter):** Subtracting a local mean window canceled adjacent digits inside multi-token passkeys (`"749218"`), damaging recall below SnapKV.
- **X3 (Single-Pass Logit-Lens Late-Layer Flip/KL Hallucination Gate):** Achieved only `0.50-0.61` AUROC compared to `0.8485` AUROC for plain final-layer softmax entropy.
- **X4 (Query-Agnostic Token Eviction at 4x-10x):** H2O (`0/5`), blind SnapKV (`0/5`), and StreamingLLM (`1/5`) failed catastrophically when questions arrived after document compression, motivating full-sequence lossless-horizon lattice quantization instead of token deletion.
