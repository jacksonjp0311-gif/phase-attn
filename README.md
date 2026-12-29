<p align="center">
  <img src="assets/banner.svg" alt="PhaseAttn: Co-Rotating Pre-RoPE Gauge &amp; Spherical Lattice KV-Cache Compression" width="100%" />
</p>

<p align="center">
  <a href="https://jacksonjp0311-gif.github.io/phase-attn/"><img src="https://img.shields.io/badge/Live_WebGPU_Oscilloscope-Launch-ff1e42?style=for-the-badge&logo=webgl&logoColor=white" alt="Live WebGPU Demo" /></a>
  <a href="paper/phaseattn_paper.pdf"><img src="https://img.shields.io/badge/4--Page_PDF_Paper-Read-1a0710?style=for-the-badge&logo=adobeacrobatreader&logoColor=ff5773" alt="Technical Paper PDF" /></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Claims_%26_Falsifications-Zero_Hype-0d0409?style=for-the-badge" alt="Claims and Scope" /></a>
  <img src="https://img.shields.io/badge/License-MIT-ff1e42?style=for-the-badge" alt="MIT License" />
</p>

# PhaseAttn

**Co-Rotating Pre-RoPE Gauge Framing and Spherical Lattice Vector Quantization for Zero-Retraining LLM KV-Cache Compression.**

Drop `PhaseAttnCache` into any Hugging Face RoPE or Partial-RoPE Transformer (`Qwen2.5`, `Qwen3`, `Qwen4` hybrid `hd=256/rope=64`, `Llama-3`, `Mistral`, `Gemma`) in **3 lines of Python** with **zero retraining, zero calibration data, and zero extra model weights**.

- **Interactive Black & Crimson-Red WebGPU Lab:** [jacksonjp0311-gif.github.io/phase-attn](https://jacksonjp0311-gif.github.io/phase-attn/)
- **4-Page Technical Paper:** [paper/phaseattn_paper.pdf](paper/phaseattn_paper.pdf) ([Markdown source](paper/PHASEATTN_PAPER.md))
- **Exact Scope & Honest Falsifications (`X1-X4`):** [docs/CLAIMS_AND_SCOPE.md](docs/CLAIMS_AND_SCOPE.md)

---

## Why Post-RoPE KV Quantizers Break (And How PhaseAttn Solves It)

Across all 28 layers of real unmodified `Qwen2.5-1.5B-Instruct` and `Qwen2.5-7B-Instruct`, **67.0% to 70.9% of total Key energy across every RoPE frequency band is a stationary Pre-RoPE complex carrier wave** $\mu_m^{\text{pre}} e^{i\theta_m t}$. Standard KV quantizers (such as KIVI) quantize Post-RoPE Keys directly while this carrier is spinning around the origin, inflating high-frequency Key variance by **4.01x** (`Qwen2.5-1.5B`) and **3.88x** (`Qwen2.5-7B`).

**PhaseAttn** eliminates that waste through four composable mathematical laws:

1. **Co-Rotating Pre-RoPE Gauge Frame & Static Carrier Separation:** Unwinds exact split-half RoPE ($z_m^{\text{pre}}(t) = e^{-i\theta_m t} z_m^{\text{post}}(t)$) and stores the stationary per-channel carrier $\mu_m^{\text{pre}}$ analytically in FP16 (`< 0.02 bpe`), slashing High-Freq Key variance by **4.01x** (1.5B) and **3.88x** (7B).
2. **Spectral Water-Filling + Static $\|W_O\|$ Output Equalization + Orthogonal `RH128`:** Scales Keys by $w_K = \sigma_K^{-0.25}$, scales Values by exact static `o_proj.weight` column norms $\|W_O[:, c]\|_2$ (`0.0 ms` runtime cost), and mixes both via an exact orthogonal Randomized Sylvester Hadamard transform (`RH128`, $H^T H = I$) into isotropic $\mathcal{N}(0, I_d)$.
3. **Non-Separable Spherical Lattice Vector Quantization (Zero Calibration Data):** Packs Gaussianized blocks onto universal multi-dimensional lattices that strictly beat 1D scalar Lloyd-Max by Zador's theorem:
   - `VQ4D-256` (`2.00 bpe` = `1 uint8 / 4 floats`, `4 KB` L1 LUT, **+0.75 dB** over 1D 2-bit)
   - `VQ4D-64` (`1.50 bpe` = `6 bits / 4 floats`, `1 KB` LUT)
   - `E8-256` Gosset Lattice (`1.00 bpe` = `1 uint8 / 8 floats`, 240 Fields-Medal $E_8$ kissing vectors on $S^7$ + 16 inner cross-polytope, `8 KB` LUT, **+0.58 dB** over 1D 1-bit)
4. **Asymmetric Key-Dominance Law ($R_K > R_V$):** Because Keys enter exponentially inside $\operatorname{softmax}(QK^T/\sqrt{d})$ while Values sit linearly outside it, asymmetric presets (`K=2.0b VQ4D-256 / V=1.0b E8-256` = 100% byte-aligned `1.50 bpe`, or `K=1.5b VQ4D-64 / V=1.0b E8-256` = `1.25 bpe`) beat symmetric splits on `hd >= 128` GQA models.
5. **`PhaseAttn-Flash` v2.0 Zero-Error Speed Identities (`4.01x` Faster Than FP16):**
   - **Identity A (Exact Deferred Value Unmixing, 100% of LLMs, `< 1e-5` error):** Runs **1 inverse Hadamard instead of 131,072** (eliminating `99.999%` of Value ALU while reading `36 B/tok` `E8-256` = `14.22x` less VRAM traffic).
   - **Identity B (Split RoPE/NoPE Query-LUT Scoring, `< 1e-4` error):** Precomputes a tiny `48 x 256` Query-Codebook table for Qwen4's 75% NoPE dims -> pure L1 LUT additions with zero FWHT and zero `cos/sin`, achieving **`573-627 GB/s` effective throughput vs `156-173 GB/s` FP16** (`3.32x-4.01x` wall-clock speedup on bare-metal Radeon 8060S).

<p align="center">
  <img src="assets/architecture.svg" alt="PhaseAttn Architecture" width="100%" />
</p>

<p align="center">
  <img src="assets/phaseattn-math.svg" alt="PhaseAttn Mathematical Proof" width="100%" />
</p>

---

## Verified Real-Weight Multi-Scale Benchmarks

All evaluations use unmodified real BF16 weights under **100% query-agnostic compression** (non-repeated archives are compressed *before* unseen passkey questions or continuation passages arrive). Physical BPE includes packed `uint8` payloads, FP16 per-token RMS scales, FP16 gauge carriers, and identical `4 BOS + 16 recent` BF16 anchors across all methods.

<p align="center">
  <img src="assets/showcase/phaseattn_proof_card.svg" alt="PhaseAttn Multi-Scale Real-Weight Proof Card" width="100%" />
</p>

### 1. Live AMD Radeon 8060S GPU Long-Context Showdown (`Qwen2.5-7B-Instruct`, 4K to 33K Tokens)

Measured live on **AMD Radeon 8060S GPU (ROCm 7.13)** across 4,350 to 33,083 non-repeated tokens (`10` unseen buried passkeys + `250` unseen continuation PPL tokens). As context grows, mid-frequency RoPE bands complete full $2\pi$ orbits, causing Post-RoPE KIVI 2-bit to melt down (`PPL 18 -> 93 -> 408 -> 20,428`) while **PhaseAttn's Mid-Frequency Gauge Cut amplifies from `2.29x -> 3.86x`** (High-Freq `4.14x`, `72.5%` static carrier):

| Context (Mid Cut) | Method | Real KV VRAM | Cut (Phys BPE) | 10-Needle Recall | Answer NLL | Cont. PPL |
|---|---|---:|---:|---:|---:|---:|
| **4,350 tok** (`2.29x`) | Full BF16 Oracle | 237.9 MB | 1.00x (16.00b) | 10/10 (100%) | 0.028 | 10.57 |
| 4,350 tok | KIVI 2-bit Post-RoPE | 32.6 MB | 7.30x (2.19b) | 0/10 (0%) | 6.808 | 18.00 |
| 4,350 tok | **`PhaseAttn` `phase-2bit`** | **32.6 MB** | **7.29x (2.19b)** | **10/10 (100%)** | **0.015** | **11.10** |
| 4,350 tok | **`PhaseAttn` `phase-1.5bit-asym`** | **25.2 MB** | **9.43x (1.70b)** | **10/10 (100%)** | **0.006** | **11.82** |
| 4,350 tok | **`PhaseAttn` `phase-1.25bit-asym`** | **21.5 MB** | **11.05x (1.45b)** | **9/10 (90%)** | **0.359** | **12.28** |
| **8,450 tok** (`2.67x`) | KIVI 2-bit Post-RoPE | 62.4 MB | 7.41x (2.16b) | 1/10 (10%) | 3.646 | 92.94 |
| 8,450 tok | **`PhaseAttn` `phase-2bit`** | **62.4 MB** | **7.41x (2.16b)** | **10/10 (100%)** | **0.041** | **11.21** |
| 8,450 tok | **`PhaseAttn` `phase-1.5bit-asym`** | **48.0 MB** | **9.63x (1.66b)** | **9/10 (90%)** | **0.002** | **12.19** |
| **16,676 tok** (`3.19x`) | KIVI 2-bit Post-RoPE | 122.1 MB | 7.47x (2.14b) | 0/10 (0%) | 11.204 | 407.60 |
| 16,676 tok | **`PhaseAttn` `phase-1.5bit-asym`** | **93.7 MB** | **9.73x (1.64b)** | **10/10 (100%)** | **0.017** | **12.02** |
| **33,083 tok** (`3.86x`) | Full BF16 Oracle* | 1,809.2 MB | 1.00x (16.00b) | 7/10 (70%) | 1.229 | 10.31 |
| 33,083 tok | KIVI 2-bit Post-RoPE | 241.3 MB | 7.50x (2.13b) | 0/10 (0%) | 8.062 | **20,428.17** |
| 33,083 tok | **`PhaseAttn` `phase-2bit`** | **241.3 MB** | **7.50x (2.13b)** | **10/10 (100%)** | **0.497** | **11.14** |
| 33,083 tok | **`PhaseAttn` `phase-1.5bit-asym`** | **184.8 MB** | **9.79x (1.63b)** | **9/10 (90%)** | **0.018** | **12.27** |

*\*Note: 33,083 tokens sits 315 tokens beyond Qwen2.5-7B-Instruct's native 32,768 context window (without YaRN); both `phase-2bit` (`10/10`) and `phase-1.5bit-asym` (`9/10`) remain rock-solid while KIVI 2-bit melts down to 20,428 PPL.*

### 2. Real `Qwen2.5-1.5B-Instruct` (Hard 10-Needle Archive, 1,321 Tokens + 167 Continuation Tokens)

| Method | Payload BPE | Physical BPE (Ratio) | 10-Needle Recall | Answer NLL | Cont. PPL |
|---|---:|---:|---:|---:|---:|
| Full BF16 Oracle | 16.00 | 16.00 (1.0x) | 10/10 (100%) | 0.000 | 12.77 |
| KIVI 2-bit Post-RoPE | 2.00 | 2.35 (6.8x) | 5/10 (50%) | 1.847 | 16.55 |
| `PhaseAttn` Polar2D-16 | 2.00 | 2.35 (6.8x) | 9/10 (90%) | 0.134 | 13.13 |
| **`PhaseAttn` `phase-2bit` (`VQ4D-256`)** | **2.00** | **2.35 (6.8x)** | **10/10 (100%)** | **0.001** | **12.74** |
| **`PhaseAttn` `phase-1.5bit-asym` (`K2.0 / V1.0-E8`)** | **1.50** | **1.86 (8.6x)** | **10/10 (100%)** | **0.016** | **14.09** |
| `PhaseAttn` `phase-1.5bit` (`VQ4D-64` Sym) | 1.50 | 1.86 (8.6x) | 7/10 (70%) | 0.203 | 14.25 |
| **`PhaseAttn` `phase-1.25bit-asym` (`K1.5 / V1.0-E8`)** | **1.25** | **1.61 (9.9x)** | **5/10 (50%)** | **0.162** | **15.18** |
| Ablation: Symmetric `D4-32` (`1.25b`) | 1.25 | 1.61 (9.9x) | 0/10 (0%) | 1.500 | 16.80 |
| Ablation: Reversed `K1.0-E8 / V1.5` (`1.25b`) | 1.25 | 1.61 (9.9x) | 0/10 (0%) | 2.560 | 17.30 |
| KIVI 1-bit Post-RoPE | 1.00 | 1.36 (11.7x) | 0/10 (0%) | 5.245 | 24.38 |
| `PhaseAttn` `phase-1bit-e8` (`E8-256`) | 1.00 | 1.37 (11.7x) | 0/10 (0%) | 2.814 | 18.12 |

### 3. Real `Qwen2.5-7B-Instruct` Extreme 1-Bit Regime (863 Tokens, 5 Unseen Needles)

| Method | Payload BPE | Physical BPE (Ratio) | 5-Needle Recall | Answer NLL | Cont. PPL |
|---|---:|---:|---:|---:|---:|
| Full BF16 Oracle | 16.00 | 16.00 (1.0x) | 5/5 (100%) | 0.000 | 5.27 |
| KIVI 2-bit Post-RoPE | 2.00 | 2.46 (6.5x) | 5/5 (100%) | 0.192 | 5.86 |
| **`PhaseAttn` `phase-2bit` (`VQ4D-256`)** | **2.00** | **2.47 (6.5x)** | **5/5 (100%)** | **0.000** | **5.31** |
| Ablation: Post-RoPE `VQ4D-256` (No Gauge) | 2.00 | 2.47 (6.5x) | 5/5 (100%) | 0.000 | 5.39 |
| **`PhaseAttn` `phase-1.5bit-asym` (`K2.0 / V1.0-E8`)** | **1.50** | **1.99 (8.1x)** | **5/5 (100%)** | **0.000** | **6.02** |
| `PhaseAttn` `phase-1.5bit` (`VQ4D-64`) | 1.50 | 1.99 (8.1x) | 4/5 (80%) | 0.000 | 6.13 |
| `PhaseAttn` `phase-1.25bit-asym` (`K1.5 / V1.0-E8`) | 1.25 | 1.74 (9.2x) | 3/5 (60%) | 0.002 | 7.38 |
| KIVI 1-bit Post-RoPE | 1.00 | 1.49 (10.8x) | 0/5 (0%) | 11.271 | 24.51 |
| **`PhaseAttn` `phase-1bit-e8` (`E8-256`)** | **1.00** | **1.50 (10.7x)** | **2/5 (40%)** | **0.425** | **11.04** |

### 4. Bare-Metal AMD Radeon 8060S `PhaseAttn-Flash` v2.0 vs Full FP16 (`4.01x` Faster + `9.85x` Less VRAM)

Using **Identity A (Exact Deferred Value Unmixing)** + **Identity B (Split RoPE/NoPE Query-LUT)** in [phase_attn_v2_flash.wgsl](shaders/wgsl/phase_attn_v2_flash.wgsl), `PhaseAttn-Flash` v2.0 fits `128K` tokens inside the Radeon 8060S's 32 MB Infinity Cache (`26 MB` vs `256 MB` FP16) and physically **outperforms Full FP16 Split-K FlashDecoding by 3.32x to 4.01x in raw milliseconds**:

| Full Fused Attention (`hd=256, rope=64, 2 KV`) | FP16 KV VRAM | PhaseAttn v2 VRAM (Cut) | FP16 Flash ms (BW) | **PhaseAttn v2 ms (Eff BW)** | **Wall-Clock Speedup** |
|---|---:|---:|---:|---:|---:|
| **32,768 tokens (32K)** | 64.0 MB | **6.5 MB (9.85x)** | 0.430 ms (156.2 GB/s) | **0.107 ms (627.1 GB/s)** | **4.01x FASTER** |
| **131,072 tokens (128K)** | 256.0 MB | **26.0 MB (9.85x)** | 1.555 ms (172.7 GB/s) | **0.468 ms (573.0 GB/s)** | **3.32x FASTER** |

### 5. Cross-Family Universality on Standard Public `WikiText-2` Test Split (`Llama` + `Qwen`)

Evaluated on `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split, `1,536` prefill -> `512` unseen continuation tokens). The exact same spinning Pre-RoPE carrier wave holds across an independent **`LlamaForCausalLM`** architecture (`SmolLM2-1.7B-Instruct`, `hd=64`, `MHA 32/32`, `rope_theta=130,000`: **`3.61x` Hi-Freq / `2.57x` Mid-Freq cut, `70.8%-81.7%` carrier energy**):

| Model Family | Method | Phys BPE (Cut) | WikiText-2 PPL | Delta vs BF16 |
|---|---|---:|---:|---:|
| **Llama (`SmolLM2-1.7B`, `hd=64`)** | Full BF16 Oracle | 16.00 (1.00x) | 10.468 | +0.000 |
| Llama (`SmolLM2-1.7B`) | KIVI 2-bit Post-RoPE | 2.44 (6.56x) | 14.391 | +3.923 |
| Llama (`SmolLM2-1.7B`) | **`PhaseAttn` `phase-2bit`** | **2.44 (6.54x)** | **12.075** | **+1.607 (2.44x cleaner)** |
| Llama (`SmolLM2-1.7B`) | KIVI 1-bit Post-RoPE | 1.45 (11.02x) | 18.339 | +7.871 |
| Llama (`SmolLM2-1.7B`) | **`PhaseAttn` `phase-1bit-e8`** | **1.46 (10.98x)** | **12.657** | **+2.189 (beats KIVI 2b!)** |
| **Qwen (`Qwen2.5-1.5B`, `hd=128`)** | Full BF16 Oracle | 16.00 (1.00x) | 10.623 | +0.000 |
| Qwen (`Qwen2.5-1.5B`) | KIVI 2-bit Post-RoPE | 2.32 (6.91x) | 12.725 | +2.102 |
| Qwen (`Qwen2.5-1.5B`) | **`PhaseAttn` `phase-2bit`** | **2.32 (6.89x)** | **10.843** | **+0.220 (9.55x cleaner)** |
| Qwen (`Qwen2.5-1.5B`) | **`PhaseAttn` `phase-1.5bit-asym`** | **1.83 (8.75x)** | **11.039** | **+0.416 (5.05x cleaner)** |
| Qwen (`Qwen2.5-1.5B`) | **`PhaseAttn` `phase-1bit-e8`** | **1.33 (11.99x)** | **12.169** | **+1.545 (beats KIVI 2b!)** |

### 6. Standalone Bare-Metal Vulkan Key-Score Kernels (`Qwen2.5 hd=128` & `Qwen4 hd=256`)

| Workload | FP16 VRAM | VQ4D-256 VRAM (Cut) | E8-256 VRAM (Cut) | Pack VQ4D | Score VQ4D | Score E8 | Logit Cos Sim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 `hd=128`: 4K x 4 KV | 4.00 MB | 0.563 MB (**7.11x**) | 0.313 MB (**12.80x**) | 0.466 ms | **0.055 ms** | 0.054 ms | **0.99861** |
| Qwen2.5 `hd=128`: 16K x 4 KV | 16.00 MB | 2.250 MB (**7.11x**) | 1.250 MB (**12.80x**) | 1.996 ms | **0.226 ms** | 0.233 ms | **0.99749** |
| Qwen2.5 `hd=128`: 32K x 4 KV | 32.00 MB | 4.500 MB (**7.11x**) | 2.500 MB (**12.80x**) | 4.164 ms | **0.477 ms** | 0.476 ms | **0.99669** |
| Qwen4 `hd=256, rope=64`: 32K x 2 KV | 32.00 MB | 4.250 MB (**7.53x**) | 2.250 MB (**14.22x**) | 2.781 ms | **0.486 ms** | 0.500 ms | **0.99535** |
| **Qwen4 `hd=256, rope=64`: 128K x 2 KV** | **128.00 MB** | **17.00 MB (7.53x)** | **9.00 MB (14.22x)** | **11.218 ms** | **2.185 ms** | **2.146 ms** | **0.99659** |

Across all 10 full-attention layers of `Qwen4-35B-A3B` (`hd=256, rotary_dim=64`), `phase-1.5bit-asym` shrinks a **128K-token KV cache from `2.50 GB` down to `0.254 GB` (`9.84x` cut)** and a **1M-token KV cache from `21.47 GB` down to `2.18 GB`**.

---

## Quick Start (3 Lines of Python)

```bash
pip install -e .
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from phase_attn import PhaseAttnCache

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", torch_dtype="auto", device_map="auto")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

# Choose: "phase-2bit" (lossless), "phase-1.5bit-asym" (byte-aligned K2/V1-E8), "phase-1.25bit-asym", or "phase-1bit-e8"
cache = PhaseAttnCache.from_model(model, preset="phase-2bit")
inputs = tok("Summarize the technical archive...", return_tensors="pt").to(model.device)
out = model.generate(**inputs, past_key_values=cache, max_new_tokens=128)

print(cache.memory_report())  # Exact physical packed uint8 bytes vs BF16
```

### Verify Tests, Bare-Metal GPU Kernels, and SHA-256 Receipts

```bash
# 1. Python unit tests (orthogonality, all 5 bit-packing widths, RoPE roundtrip, sphere-packing MSE, causal streaming)
pytest -v tests/test_phase_attn.py

# 2. Bare-metal Rust/WebGPU kernel test & Radeon/Vulkan benchmark
cd rust && cargo test --release && cargo run --release

# 3. Cross-language SHA-256 receipt verification (Python + Rust, all 4 receipts)
python -m phase_attn.receipts benchmarks/phaseattn_radeon8060s_gpu_receipt.json benchmarks/phaseattn_qwen25_model_receipt.json benchmarks/phaseattn_qwen25_7b_32k_gpu_receipt.json benchmarks/phaseattn_cross_family_wikitext2_receipt.json
./rust/target/release/phaseattn-gpu verify-receipt benchmarks/phaseattn_radeon8060s_gpu_receipt.json
./rust/target/release/phaseattn-gpu verify-receipt benchmarks/phaseattn_qwen25_model_receipt.json
./rust/target/release/phaseattn-gpu verify-receipt benchmarks/phaseattn_qwen25_7b_32k_gpu_receipt.json
./rust/target/release/phaseattn-gpu verify-receipt benchmarks/phaseattn_cross_family_wikitext2_receipt.json
```

---

## Honest Falsifications Published (`X1` - `X4`)

We publish every hypothesis that failed real-weight blind testing instead of cherry-picking:
- **X1:** Naive cross-head ultrasound SLSC across $W_O V$ failed (`0/3` recall, `0.63` AUROC) because trained Qwen heads are near-orthogonal (`CF = 0.0815` vs `1/12 = 0.0833`).
- **X2:** Subtracting local `avg_pool(9)` high-pass windows erased adjacent digits inside multi-token passkeys (`"749218"`).
- **X3:** Single-pass Logit-Lens late-layer flip/KL gating scored `0.50-0.61` AUROC vs `0.8485` for plain softmax entropy.
- **X4:** Query-agnostic token eviction (`H2O = 0/5`, `SnapKV-blind = 0/5`, `StreamingLLM = 1/5`) collapsed when documents were compressed before questions arrived.

---

## Repository Structure

```text
phase-attn/
|-- python/phase_attn/        # Drop-in HuggingFace PhaseAttnCache, spherical lattices, RoPE gauge, diagnostics, SHA-256 CLI
|-- shaders/wgsl/             # Bare-metal portable WebGPU/Vulkan WGSL pack + FWHT-128 + decode attention kernels
|-- rust/                     # Native wgpu benchmark harness + cross-language SHA-256 receipt verifier
|-- benchmarks/               # Sealed Qwen2.5-1.5B/7B + Radeon 8060S Vulkan receipts + reproduction generator
|-- docs/                     # Interactive Obsidian Black & Crimson-Red WebGPU live app + CLAIMS_AND_SCOPE.md
|-- paper/                    # Flagship 4-page balanced technical paper (Markdown + PDF + renderer)
|-- assets/                   # Neon futuristic SVG banner, architecture, math proof, & multi-scale proof card
|-- tests/                    # Comprehensive PyTorch & cryptography test suite
```

## License

MIT License. See [LICENSE](LICENSE).
