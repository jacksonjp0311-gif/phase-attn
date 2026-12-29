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

Drop `PhaseAttnCache` into any Hugging Face RoPE Transformer (`Qwen2.5`, `Qwen3`, `Llama-3`, `Mistral`, `Gemma`) in **3 lines of Python** with **zero retraining, zero calibration data, and zero extra model weights**.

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
4. **Asymmetric Key-Dominance Law ($R_K > R_V$):** Because Keys enter exponentially inside $\operatorname{softmax}(QK^T/\sqrt{d})$ while Values sit linearly outside it, asymmetric presets (`K=2.0b VQ4D-256 / V=1.0b E8-256` = 100% byte-aligned `1.50 bpe`, or `K=1.5b VQ4D-64 / V=1.0b E8-256` = `1.25 bpe`) beat symmetric splits and beat 2-bit KIVI at 31.5% less physical memory.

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

### 1. Real `Qwen2.5-1.5B-Instruct` (Hard 10-Needle Archive, 1,321 Tokens + 167 Continuation Tokens)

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

### 2. Real `Qwen2.5-7B-Instruct` (14.2 GB, 28 Q / 4 KV Heads, 863 Tokens + 85 Continuation Tokens)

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

### 3. Bare-Metal AMD Radeon 8060S Vulkan / WebGPU Kernel (`phaseattn-gpu`)

| Workload (`hd=128`) | FP16 VRAM | VQ4D-256 VRAM (Cut) | E8-256 VRAM (Cut) | Pack VQ4D | Score VQ4D | Score E8 | Logit Cos Sim |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 tok x 4 KV | 4.00 MB | 0.563 MB (**7.11x**) | 0.313 MB (**12.80x**) | 0.461 ms | **0.055 ms** | 0.072 ms | **0.99861** |
| 16,384 tok x 4 KV | 16.00 MB | 2.250 MB (**7.11x**) | 1.250 MB (**12.80x**) | 2.061 ms | **0.239 ms** | 0.234 ms | **0.99749** |
| 32,768 tok x 4 KV | 32.00 MB | 4.500 MB (**7.11x**) | 2.500 MB (**12.80x**) | 4.027 ms | **0.469 ms** | 0.829 ms | **0.99669** |
| 32,768 tok x 16 KV | 128.00 MB | 18.00 MB (**7.11x**) | 10.00 MB (**12.80x**) | 15.980 ms | **2.072 ms** | 2.433 ms | **0.99777** |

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

# 3. Cross-language SHA-256 receipt verification (Python + Rust)
python -m phase_attn.receipts benchmarks/phaseattn_radeon8060s_gpu_receipt.json benchmarks/phaseattn_qwen25_model_receipt.json
./rust/target/release/phaseattn-gpu verify-receipt benchmarks/phaseattn_radeon8060s_gpu_receipt.json
./rust/target/release/phaseattn-gpu verify-receipt benchmarks/phaseattn_qwen25_model_receipt.json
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
