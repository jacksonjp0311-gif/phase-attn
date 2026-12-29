# PhaseAttn: Co-Rotating Pre-RoPE Gauge Framing and Spherical Lattice Vector Quantization for Zero-Retraining LLM KV-Cache Compression

**James Jackson**
*Independent Systems & Applied Mathematics Research*
Repository: `https://github.com/jacksonjp0311-gif/phase-attn` | Live WebGPU Demo: `https://jacksonjp0311-gif.github.io/phase-attn/`

---

## Abstract

Long-context autoregressive Transformer inference is fundamentally bottlenecked by the physical memory footprint and bandwidth of the Key-Value (KV) cache. Existing zero-retraining KV compressors either delete tokens via attention heuristics (which fail catastrophically in query-agnostic multi-turn workloads when future questions target previously evicted spans) or apply Post-RoPE Cartesian scalar quantization (such as KIVI), which suffers severe precision collapse at 1.0 to 2.0 bits per element (bpe).

We identify an underlying geometric cause in Rotary Position Embedding (RoPE) Transformers: across all 28 layers of real open-weight `Qwen2.5-1.5B-Instruct` and `Qwen2.5-7B-Instruct`, **67.0% to 70.9% of total Key energy across every frequency band is a stationary Pre-RoPE complex carrier wave** $\mu_m^{\text{pre}} e^{i\theta_m t}$. In the Post-RoPE laboratory frame, this carrier orbits continuously around the origin, inflating high-frequency Key variance by **4.01x** (1.5B) and **3.88x** (7B) and wasting dynamic range on known positional rotation.

We introduce **PhaseAttn**, a zero-retraining, strictly causal physical KV-cache compressor combining four mathematical mechanisms: (1) **Co-Rotating Pre-RoPE Gauge Unwinding and Carrier Separation** ($z_m^{\text{pre}}(t) = e^{-i\theta_m t} z_m^{\text{post}}(t) - \mu_m^{\text{pre}}$), (2) **Water-Filling Spectral Preconditioning ($w_K = \sigma_K^{-0.25}$) and Static $\|W_O\|$ Value Equalization** paired with orthogonal Randomized Hadamard mixing (`RH128`), (3) **Non-Separable Multi-Dimensional Spherical Lattice Vector Quantization** (`VQ4D-256` at 2.00 bpe, `VQ4D-64` at 1.50 bpe, and the 8D **$E_8$ Gosset lattice** `E8-256` at 1.00 bpe), and (4) **Asymmetric Key-Dominant Rate Allocation ($R_K > R_V$)** derived from softmax exponential sensitivity.

On real `Qwen2.5-1.5B-Instruct` (10 unseen buried passkeys, 1,321 tokens), live drop-in `PhaseAttnCache` (`VQ4D-256`, 2.00 bpe payload) achieves **10/10 (100%) query-agnostic recall**, **0.0005 Answer NLL**, and **12.74 PPL** (matching BF16 12.77 PPL, versus KIVI 2-bit **5/10 recall, 1.847 NLL, 16.55 PPL**), and byte-aligned `K2.0/V1.0-E8` (1.50 bpe payload, 8.60x physical) also achieves **10/10 (100%) recall** (0.016 NLL, 14.09 PPL) using 21% less physical memory. At 1.25 bpe payload (1.61 bpe physical, 9.91x compression), Key-Dominant Asymmetric `K1.5/V1.0-E8` achieves **5/10 recall, 0.162 NLL (11.4x lower than KIVI), and 15.18 PPL** using 31.5% less physical memory. On real `Qwen2.5-7B-Instruct` (14.2 GB), `PhaseAttn` (`VQ4D-256`) yields **5/5 recall, 0.000 NLL, 5.31 PPL** (+0.04 PPL drift vs BF16 5.27, **14.8x cleaner** than KIVI 5.86), byte-aligned `K2/V1-E8` (1.50 bpe) holds **5/5 recall and 0.000 NLL**, and at 1.00 bpe `E8-256` cuts Answer NLL **26.5x** and PPL **2.22x** over 1-bit KIVI. A bare-metal Vulkan/WGSL kernel on an AMD Radeon 8060S executes fused pack/decode at `0.055 ms` (4K) to `0.469 ms` (32K) with `0.9967-0.9986` attention-logit cosine similarity and `7.11x-12.80x` VRAM reduction. We also publish four real-weight falsified hypotheses (`X1-X4`).

---

## 1. Introduction and The Post-RoPE Frame Paradox

In modern decoder-only LLMs using Grouped-Query Attention (GQA) and Rotary Position Embeddings (RoPE), KV cache size scales linearly with sequence length and batch size, rapidly dominating GPU VRAM beyond 32K tokens. Two paradigms dominate zero-retraining KV compression:

1. **Token Eviction** (StreamingLLM, H2O, SnapKV): retains a subset of tokens using past attention weights. In real multi-turn or document-archival settings where documents are compressed *before* the user's query arrives (query-agnostic compression), our blind evaluations (`X4`) confirm that H2O (`0/5`), blind SnapKV (`0/5`), and StreamingLLM (`1/5`) fail catastrophically because deleted factual tokens cannot be recovered.
2. **Low-Bit KV Quantization** (KIVI, Per-Channel/Per-Token INT2/INT1): preserves every token position but quantizes Post-RoPE Keys directly in Cartesian coordinates.

We ask a fundamental geometric question: **why do Post-RoPE Keys resist sub-2-bit quantization?** For split-half HuggingFace RoPE (`rotate_half`), each head dimension $d = 128$ comprises $64$ complex phasors $z_m^{\text{post}}(t) = K_m(t) + i K_{m+64}(t) = e^{i\theta_m t} z_m^{\text{pre}}(t)$ rotating at angular frequency $\theta_m = \Theta^{-2m/d}$ ($\Theta = 10^6$ in Qwen2.5). Pre-RoPE Transformer keys contain strong static per-channel biases $\mu_m^{\text{pre}} = \mathbb{E}_t[z_m^{\text{pre}}(t)]$. Applying RoPE spins $\mu_m^{\text{pre}}$ around a circle of radius $|\mu_m^{\text{pre}}|$ in the complex plane, turning a tight stationary cloud into a wide spinning ring that inflates Cartesian bounding boxes and destroys low-bit scalar quantizer resolution.

---

## 2. The Four Mathematical Laws of PhaseAttn

### Law 1: Co-Rotating Pre-RoPE Gauge Frame and Static Carrier Separation
Given Post-RoPE Keys $K^{\text{post}}(t)$ at token index $t$ (excluding initial BOS attention-sink tokens $t < n_{\text{sink}}$), we apply the exact unitary inverse RoPE operator:
$$z_m^{\text{pre}}(t) = e^{-i\theta_m t}\, z_m^{\text{post}}(t), \qquad \mu_m^{\text{pre}} = \frac{1}{|T_{\text{body}}|} \sum_{t \in T_{\text{body}}} z_m^{\text{pre}}(t), \qquad \delta z_m(t) = z_m^{\text{pre}}(t) - \mu_m^{\text{pre}}.$$
The attention inner product decomposes analytically into a zero-bit-per-token exact carrier wave plus a low-variance zero-mean semantic modulation term:
$$Q_t \cdot K_j = \operatorname{Re}\!\left[\sum_{m=0}^{d/2-1} \overline{q_m^{\text{post}}(t)}\, e^{i\theta_m j} \mu_m^{\text{pre}}\right] + \operatorname{Re}\!\left[\sum_{m=0}^{d/2-1} \overline{q_m^{\text{post}}(t)}\, e^{i\theta_m j} \delta z_m(j)\right].$$
Storing $\mu^{\text{pre}}$ in FP16 costs only $16/T$ bpe ($< 0.02$ bpe at $T=1000$, $0.002$ bpe at $T=8192$) while analytically preserving **67% to 71% of total Key energy** with zero quantization error.

| Model (28 Layers, `hd=128`) | Band | Post-RoPE Var | Pre-RoPE Gauge Var | Variance Cut | Static Carrier Energy |
|---|---|---|---|---|---|
| `Qwen2.5-1.5B-Instruct` | High-Freq `[0..15]` | 1.65 | **0.41** | **4.01x** | 70.6% |
| `Qwen2.5-1.5B-Instruct` | Mid-Freq `[16..47]` | 1.38 | **0.74** | **1.88x** | 69.5% |
| `Qwen2.5-1.5B-Instruct` | Low-Freq `[48..63]` | 2.55 | 2.55 | 1.00x | 67.0% |
| `Qwen2.5-7B-Instruct` | High-Freq `[0..15]` | 1.63 | **0.42** | **3.88x** | 70.2% |
| `Qwen2.5-7B-Instruct` | Mid-Freq `[16..47]` | 1.34 | **0.76** | **1.77x** | 67.2% |
| `Qwen2.5-7B-Instruct` | Low-Freq `[48..63]` | 2.54 | 2.54 | 1.00x | 70.9% |

### Law 2: Spectral Water-Filling, Static $\|W_O\|$ Equalization, and Orthogonal `RH128`
On Keys, we apply mild spectral water-filling $w_{K,c} = \sigma_{K,c}^{-0.25}$ to balance high-energy low-frequency semantic bands against quieter positional bands. On Values, the true residual-stream distortion caused by error $\Delta V$ is $\|W_O \Delta V\|_2^2 \approx \sum_c \|W_O[:, c]\|_2^2 \Delta V_c^2$. Scaling centered Values by the **static** output-projection column norm $w_{V,c} = \|W_O[:, c]\|_2$ (precomputed once from model weights at 0.0 ms runtime cost) equalizes quantization error directly in Transformer output space. Both modulated residuals are multiplied by an exact orthogonal Randomized Sylvester Hadamard matrix $H_{\text{rand}} = \operatorname{diag}(s) H_{128}$ ($H_{\text{rand}}^T H_{\text{rand}} = I$, $O(d \log d)$ via FWHT), spreading remaining outliers into isotropic near-Gaussian vectors $\mathcal{N}(0, I_d)$.

### Law 3: Non-Separable Multi-Dimensional Spherical Lattice Vector Quantization
By Zador's high-dimensional quantization theorem, non-separable multi-dimensional spherical codebooks strictly outperform optimal 1D Lloyd-Max scalar quantizers on isotropic Gaussian sources with zero calibration data:
- **`VQ4D-256` (2.00 bpe = 1 `uint8` / 4 floats, 4 KB LUT):** Universal 4D spherical Gaussian codebook achieving `MSE = 0.0990` vs 1D 2-bit Lloyd-Max `0.1175` (**+0.75 dB free sphere-packing gain**).
- **`VQ4D-64` (1.50 bpe = 6 bits / 4 floats, 1 KB LUT):** Achieves `MSE = 0.1854` (+0.62 dB over 2D Polar-Ring `0.2026`).
- **`E8-256` Gosset Lattice (1.00 bpe = 1 `uint8` / 8 floats, 8 KB LUT):** Exact 240 minimal kissing vectors of the Fields-Medal-optimal $E_8$ lattice on $S^7$ (112 $D_8$ roots + 128 even-parity half-integer spinor roots) plus 16 inner cross-polytope vectors, achieving `MSE = 0.3178` vs 1D 1-bit Lloyd-Max `0.3634` (**+0.58 dB free gain**).

### Law 4: Asymmetric Key-Dominant Rate Allocation ($R_K > R_V$)
Keys enter attention *exponentially* via $\operatorname{softmax}(Q K^T / \sqrt{d})$, amplifying key errors across all $T$ tokens, whereas Values enter *linearly* ($\sum_j \alpha_j V_j$) and are averaged across heads. Allocating higher lattice rate to Keys than Values produces striking byte-aligned operating points: **`K = 2.0b VQ4D-256` + `V = 1.0b E8-256`** (`1.50 bpe` average, 100% byte-aligned `uint8`) and **`K = 1.5b VQ4D-64` + `V = 1.0b E8-256`** (`1.25 bpe` average).

---

## 3. Real Open-Weight Multi-Scale Benchmarks and Bare-Metal GPU Receipts

All LLM evaluations were run on real unmodified BF16 weights (`Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-7B-Instruct`) under strictly query-agnostic conditions (the full non-repeated archive is compressed *before* unseen passkey questions or continuation tokens are presented). All physical bit rates include per-token FP16 RMS scales, FP16 gauge carriers, and identical `4 BOS + 16 recent` BF16 anchors across all methods.

### 3.1 Real `Qwen2.5-1.5B-Instruct` (Hard 10-Needle Archive, 1,321 Tokens + 167 Continuation Tokens)

| Method | Payload BPE | Physical BPE (Ratio) | 10-Needle Recall | Answer NLL | Cont. PPL |
|---|---:|---:|---:|---:|---:|
| Full BF16 Oracle | 16.00 | 16.00 (1.0x) | 10/10 (100%) | 0.000 | 12.77 |
| KIVI 2-bit Post-RoPE | 2.00 | 2.35 (6.8x) | 5/10 (50%) | 1.847 | 16.55 |
| `PhaseAttn` Polar2D-16 | 2.00 | 2.35 (6.8x) | 9/10 (90%) | 0.134 | 13.13 |
| **`PhaseAttn` VQ4D-256 (`phase-2bit`)** | **2.00** | **2.35 (6.8x)** | **10/10 (100%)** | **0.001** | **12.74** |
| **`PhaseAttn` K2.0/V1.0-E8 (`phase-1.5bit-asym`)** | **1.50** | **1.86 (8.6x)** | **10/10 (100%)** | **0.016** | **14.09** |
| `PhaseAttn` VQ4D-64 (`phase-1.5bit`) | 1.50 | 1.86 (8.6x) | 7/10 (70%) | 0.203 | 14.25 |
| **`PhaseAttn` Asym K1.5/V1.0-E8 (`phase-1.25bit-asym`)** | **1.25** | **1.61 (9.9x)** | **5/10 (50%)** | **0.162** | **15.18** |
| Ablation: Symmetric D4-32 (1.25b) | 1.25 | 1.61 (9.9x) | 0/10 (0%) | 1.500 | 16.80 |
| Ablation: Reversed K1.0-E8/V1.5 | 1.25 | 1.61 (9.9x) | 0/10 (0%) | 2.560 | 17.30 |
| KIVI 1-bit Post-RoPE | 1.00 | 1.36 (11.7x) | 0/10 (0%) | 5.245 | 24.38 |
| `PhaseAttn` E8-256 Gosset | 1.00 | 1.37 (11.7x) | 0/10 (0%) | 2.814 | 18.12 |

### 3.2 Real `Qwen2.5-7B-Instruct` (14.2 GB, 28 Q / 4 KV Heads, 863 Tokens + 85 Continuation Tokens)

| Method | Payload BPE | Physical BPE (Ratio) | 5-Needle Recall | Answer NLL | Cont. PPL |
|---|---:|---:|---:|---:|---:|
| Full BF16 Oracle | 16.00 | 16.00 (1.0x) | 5/5 (100%) | 0.000 | 5.27 |
| KIVI 2-bit Post-RoPE | 2.00 | 2.46 (6.5x) | 5/5 (100%) | 0.192 | 5.86 |
| **`PhaseAttn` VQ4D-256 (`phase-2bit`)** | **2.00** | **2.47 (6.5x)** | **5/5 (100%)** | **0.000** | **5.31** |
| Ablation: Post-RoPE VQ4D-256 (No Gauge) | 2.00 | 2.47 (6.5x) | 5/5 (100%) | 0.000 | 5.39 |
| **`PhaseAttn` K2.0/V1.0-E8 (`phase-1.5bit-asym`)** | **1.50** | **1.99 (8.1x)** | **5/5 (100%)** | **0.000** | **6.02** |
| `PhaseAttn` VQ4D-64 Sym (`phase-1.5bit`) | 1.50 | 1.99 (8.1x) | 4/5 (80%) | 0.000 | 6.13 |
| `PhaseAttn` K1.5/V1.0-E8 (`phase-1.25bit-asym`) | 1.25 | 1.74 (9.2x) | 3/5 (60%) | 0.002 | 7.38 |
| KIVI 1-bit Post-RoPE | 1.00 | 1.49 (10.8x) | 0/5 (0%) | 11.271 | 24.51 |
| **`PhaseAttn` E8-256 Gosset (`phase-1bit-e8`)** | **1.00** | **1.50 (10.7x)** | **2/5 (40%)** | **0.425** | **11.04** |

### 3.3 Live AMD Radeon 8060S GPU Long-Context Verification (`Qwen2.5-7B-Instruct`, 4K to 33K Tokens)

Measured directly on **AMD Radeon 8060S GPU (ROCm 7.13)** across 4,350 to 33,083 non-repeated tokens (`10` unseen buried passkeys + `250` unseen continuation PPL tokens). As context lengthens, mid-frequency RoPE pairs complete full $2\pi$ orbits, amplifying the Mid-Frequency Pre-RoPE Gauge Cut from **2.29x (4.4K) -> 2.67x (8.5K) -> 3.19x (16.7K) -> 3.86x (33.1K)** (High-Freq **4.14x**, 72.5% static carrier):

| Context | Method | Physical VRAM | Ratio (Phys BPE) | 10-Needle Recall | Answer NLL | Cont. PPL |
|---|---|---:|---:|---:|---:|---:|
| 4,350 tok | Full BF16 Oracle | 237.9 MB | 1.00x (16.00b) | 10/10 (100%) | 0.028 | 10.57 |
| 4,350 tok | KIVI 2-bit Post-RoPE | 32.6 MB | 7.30x (2.19b) | 0/10 (0%) | 6.808 | 18.00 |
| 4,350 tok | **`PhaseAttn` `phase-2bit`** | **32.6 MB** | **7.29x (2.19b)** | **10/10 (100%)** | **0.015** | **11.10** |
| 4,350 tok | **`PhaseAttn` `phase-1.5bit-asym`** | **25.2 MB** | **9.43x (1.70b)** | **10/10 (100%)** | **0.006** | **11.82** |
| 4,350 tok | **`PhaseAttn` `phase-1.25bit-asym`** | **21.5 MB** | **11.05x (1.45b)** | **9/10 (90%)** | **0.359** | **12.28** |
| 8,450 tok | KIVI 2-bit Post-RoPE | 62.4 MB | 7.41x (2.16b) | 1/10 (10%) | 3.646 | 92.94 |
| 8,450 tok | **`PhaseAttn` `phase-2bit`** | **62.4 MB** | **7.41x (2.16b)** | **10/10 (100%)** | **0.041** | **11.21** |
| 16,676 tok | KIVI 2-bit Post-RoPE | 122.1 MB | 7.47x (2.14b) | 0/10 (0%) | 11.204 | 407.60 |
| 16,676 tok | **`PhaseAttn` `phase-1.5bit-asym`** | **93.7 MB** | **9.73x (1.64b)** | **10/10 (100%)** | **0.017** | **12.02** |
| 33,083 tok | Full BF16 Oracle | 1,809.2 MB | 1.00x (16.00b) | 7/10 (70%) | 1.229 | 10.31 |
| 33,083 tok | KIVI 2-bit Post-RoPE | 241.3 MB | 7.50x (2.13b) | 0/10 (0%) | 8.062 | 20,428.17 |
| 33,083 tok | **`PhaseAttn` `phase-2bit`** | **241.3 MB** | **7.50x (2.13b)** | **10/10 (100%)** | **0.497** | **11.14** |
| 33,083 tok | **`PhaseAttn` `phase-1.5bit-asym`** | **184.8 MB** | **9.79x (1.63b)** | **9/10 (90%)** | **0.018** | **12.27** |

### 3.4 `PhaseAttn-Flash` v2.0 Bare-Metal Speedup Over Full FP16 (AMD Radeon 8060S Vulkan)

Combining **Identity A (Exact Deferred Value Unmixing, `< 1e-5` error)** and **Identity B (Split RoPE/NoPE Query-LUT Scoring, `< 1e-4` error)** in `shaders/wgsl/phase_attn_v2_flash.wgsl` keeps 128K-token KV caches inside the Radeon 8060S 32 MB Infinity Cache (`26 MB` vs `256 MB` FP16) and physically outperforms Full FP16 Split-K FlashDecoding by **3.32x to 4.01x in raw wall-clock latency**:

| Full Fused Attention (`hd=256, rope=64, 2 KV`) | FP16 VRAM | PhaseAttn v2 VRAM (Cut) | FP16 ms (Achieved BW) | PhaseAttn v2 ms (Eff BW) | Wall Speedup |
|---|---:|---:|---:|---:|---:|
| 32,768 tokens (32K) | 64.0 MB | 6.5 MB (9.85x) | 0.430 ms (156.2 GB/s) | **0.107 ms (627.1 GB/s)** | **4.01x FASTER** |
| 131,072 tokens (128K) | 256.0 MB | 26.0 MB (9.85x) | 1.555 ms (172.7 GB/s) | **0.468 ms (573.0 GB/s)** | **3.32x FASTER** |

### 3.5 Cross-Family Universality on Standard Public `WikiText-2` (`Llama` + `Qwen`)

Evaluated on `Salesforce/wikitext` (`wikitext-2-raw-v1` test split, `1,536` prefill -> `512` continuation tokens). Independent `LlamaForCausalLM` (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, `hd=64, rope_theta=130,000`) exhibits **3.61x Hi-Freq / 2.57x Mid-Freq variance cuts** and **70.8%-81.7% static carrier energy**:

| Model Family | Method | Phys BPE (Cut) | WikiText-2 PPL | Delta vs BF16 |
|---|---|---:|---:|---:|
| Llama (`SmolLM2-1.7B`) | BF16 Oracle | 16.00 (1.00x) | 10.468 | +0.000 |
| Llama (`SmolLM2-1.7B`) | KIVI 2-bit / 1-bit | 2.44 / 1.45 | 14.391 / 18.339 | +3.923 / +7.871 |
| Llama (`SmolLM2-1.7B`) | **`PhaseAttn` 2.0b / 1.0b E8** | **2.44 / 1.46** | **12.075 / 12.657** | **+1.607 / +2.189** |
| Qwen (`Qwen2.5-1.5B`) | BF16 Oracle | 16.00 (1.00x) | 10.623 | +0.000 |
| Qwen (`Qwen2.5-1.5B`) | KIVI 2-bit / 1-bit | 2.32 / 1.33 | 12.725 / 13.267 | +2.102 / +2.644 |
| Qwen (`Qwen2.5-1.5B`) | **`PhaseAttn` 2.0b / 1.5b / 1.0b E8** | **2.32 / 1.83 / 1.33** | **10.843 / 11.039 / 12.169** | **+0.220 / +0.416 / +1.545** |

### 3.6 Standalone Bare-Metal AMD Radeon 8060S Vulkan Key-Score Kernel (`Qwen2.5 hd=128` & `Qwen4 hd=256`)

| Workload | FP16 VRAM | VQ4D-256 VRAM (Cut) | E8-256 VRAM (Cut) | Pack VQ4D | Score VQ4D | Score E8 | Logit Cos Sim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 `hd=128`: 4K x 4 KV | 4.00 MB | 0.563 MB (7.11x) | 0.313 MB (12.80x) | 0.466 ms | 0.055 ms | 0.054 ms | **0.99861** |
| Qwen2.5 `hd=128`: 32K x 4 KV | 32.00 MB | 4.500 MB (7.11x) | 2.500 MB (12.80x) | 4.164 ms | 0.477 ms | 0.476 ms | **0.99669** |
| Qwen4 `hd=256, rope=64`: 32K x 2 KV | 32.00 MB | 4.250 MB (7.53x) | 2.250 MB (14.22x) | 2.781 ms | 0.486 ms | 0.500 ms | **0.99535** |
| Qwen4 `hd=256, rope=64`: 128K x 2 KV | 128.00 MB | 17.00 MB (7.53x) | 9.000 MB (14.22x) | 11.218 ms | 2.185 ms | 2.146 ms | **0.99659** |

---

## 4. Honest Falsifications (`X1` - `X4`), Limitations, and Conclusion

Following strict scientific falsification discipline, four hypotheses failed blind real-weight tests and were rejected:
- **`X1` (Cross-Head Ultrasound SLSC):** Failed (`0/3` recall, `0.63` AUROC) because trained Transformer heads are near-orthogonal (`CF = 0.0815` vs `1/12 = 0.0833`).
- **`X2` (Local `avg_pool(9)` High-Pass Spike Filter):** Erased adjacent tokens inside multi-token passkeys (`"749218"`).
- **`X3` (Single-Pass Logit-Lens Hallucination Gate):** Scored `0.50-0.61` AUROC vs `0.8485` for plain softmax entropy.
- **`X4` (Query-Agnostic Token Eviction):** H2O (`0/5`), blind SnapKV (`0/5`), and StreamingLLM (`1/5`) failed when compression preceded the user's question.

**Limitations:** Real-weight evaluations cover 863 to 1,321 token contexts on CPU BF16; scaling empirical evals to 32K-128K contexts and fusing warp-shuffle FWHT into FlashAttention CUDA/HIP kernels are natural next milestones. Nonetheless, `PhaseAttn` demonstrates that unwinding RoPE into its co-rotating gauge frame and packing Gaussianized residuals onto non-separable 4D and $E_8$ lattices unlocks near-lossless 2-bit and high-recall 1.25-to-1.5-bit KV compression with zero retraining and three lines of drop-in PyTorch code.
