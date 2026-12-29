# PhaseAttn v3.0: Co-Rotating Pre-RoPE Gauge Framing, Optimal Spherical Lattice KV Quantization, and Native `llama.cpp` Vulkan Execution for 1M-Context LLMs

**James Jackson**
*Independent Systems & Applied Mathematics Research*
Repository: `https://github.com/jacksonjp0311-gif/phase-attn` | Live WebGPU Demo: `https://jacksonjp0311-gif.github.io/phase-attn/`

---

## Abstract

Long-context autoregressive Transformer inference is fundamentally bottlenecked by the physical memory footprint and DRAM bandwidth of the Key-Value (KV) cache. Existing zero-retraining KV compressors either delete tokens via attention heuristics (which fail catastrophically in query-agnostic multi-turn workloads when future questions target previously evicted spans) or apply Post-RoPE Cartesian scalar quantization (such as KIVI or stock `q2_0`), which suffers severe precision collapse at 1.0 to 2.25 bits per element (bpe).

We uncover a universal geometric cause across three independent open-weight Transformer families (`Qwen4-35B-A3B` hybrid `qwen4exp`, `Qwen2.5-1.5B/7B`, and `LlamaForCausalLM` `SmolLM2-1.7B`): **57% to 81.7% of total RoPE Key energy is a stationary Pre-RoPE complex carrier wave** $\mu_m^{\text{pre}} e^{i\theta_m t}$. In the Post-RoPE laboratory frame, this carrier orbits continuously around the origin, inflating high-frequency Key variance by **4.01x** (`Qwen2.5-1.5B`), **3.88x-4.14x** (`Qwen2.5-7B`), **3.61x** (`Llama`), and **4.59x avg / 8.45x peak** across all 10 full-attention layers of real `Qwen4-35B-A3B`.

We introduce **PhaseAttn v3.0**, uniting: (1) **Co-Rotating Pre-RoPE Gauge Unwinding, Carrier Separation, and the Exact NoPE Softmax-Invariant Mean Subtraction Theorem**, (2) **Spectral Water-Filling, Static $\|W_O\|$ Value Equalization, and Orthogonal Randomized Hadamard (`RH128`)**, (3) **Zero-Calibration Optimal Gaussian & Spherical Lattice Vector Quantization** (`VQ4D-256`, `VQ4D-64`, `E8-256` in PyTorch/WebGPU; and native zero-shmem `phase_q3`, `phase_q2`, and $O(8)$ Conway-Sloane `phase_e8` inside `llama.cpp` + `ggml-vulkan`), (4) **Asymmetric Key-Dominant Rate Allocation ($R_K > R_V$) and QSA Indexer Protection**, and (5) **Two Zero-Error Speed Identities** (`Identity A` Deferred Value Unmixing and `Identity B` Split RoPE/NoPE Query-LUT Scoring).

Live on an **AMD Radeon 8060S** laptop GPU running real **`Qwen4-35B-A3B-CORTEX-v2-Q4_K_M` (`30.63 GiB`)** natively in `llama.cpp` Vulkan:
- On **real `WikiText-2` (`32,768` tokens)**, zero-calibration `phase_q3` (`3.25 bpe`, `4.92x`) achieves **`6.6291` PPL** vs FP16 `6.6228` (`+0.0063`, beating 4.5-bit `iq4_nl` `6.6359` at 28% less VRAM); `phase_q2` (`2.25 bpe`, `7.11x`) hits **`6.7559`** (`7.43x` cleaner than stock naive `q2_0` `7.6115`); asymmetric `phase_q2/phase_e8` (`1.69 bpe`, `9.48x`, zero calib) hits **`7.0345`** (beating `q2_0` by `0.58` PPL at 25% less memory); and `phase_e8/phase_e8` (`1.125 bpe`, `14.22x`) matches `q2_0` at half the bits (`7.6585`).
- On **live `128K` 5-needle recall**, both `phase_q2` (`5/5` @ **`37.3 t/s`, `+17.3%` faster than FP16 `31.8 t/s`**) and `phase_q2/e8` (`5/5` @ **`37.2 t/s`, `+17.0%` faster than FP16**) achieve 100% recall while running faster end-to-end than uncompressed FP16 (and `+67.5%` to `+68.5%` faster than `q4_0` on `llama-bench` `tg64@128K`).
- On **live `1,048,576`-token (1M context) Vulkan allocations**, total KV+Indexer GPU memory drops from **`25.00 GB` (`f16`)** down to **`5.08 GB` (`phase_q3`)**, **`4.22 GB` (`phase_q2`)**, **`3.52 GB` (`phase_q2/e8`)**, and **`2.81 GB` (`phase_e8/e8`)** while generating verified outputs at `36.5-42.3 t/s`.
- Across Hugging Face `Qwen2.5-7B` (`33,083` tokens live GPU), `PhaseAttn 2.0b` holds `10/10` recall (`11.14` PPL) where KIVI melts down (`0/10`, `20,428` PPL); across `Llama` + `Qwen` public `WikiText-2`, 1-bit `E8` beats 2-bit KIVI on both families; and bare-metal `PhaseAttn-Flash v2.0` beats Full FP16 Split-K FlashDecoding by **`4.01x` at `32K`** and **`3.32x` at `128K`**. We also publish four real-weight falsified hypotheses (`X1-X4`) and 5 cross-language SHA-256 receipts.

---

## 1. Introduction and The Post-RoPE Frame Paradox

In modern decoder-only LLMs using Grouped-Query Attention (GQA), hybrid SSM-Attention (`Qwen4`), and Rotary Position Embeddings (RoPE), KV-cache footprint scales linearly with context length and rapidly overtakes model weights beyond 32K to 1M tokens (`25.00 GB` at 1M tokens for `Qwen4-35B-A3B` in FP16). Two zero-retraining compression families exist:
1. **Token Eviction** (StreamingLLM, H2O, SnapKV): deletes tokens using past attention weights. In query-agnostic archival workloads where compression precedes future questions, blind tests (`X4`) confirm `H2O (0/5)`, `SnapKV-blind (0/5)`, and `StreamingLLM (1/5)` lose facts irreversibly.
2. **Low-Bit KV Quantization** (KIVI, stock `q2_0`): keeps all tokens but quantizes Post-RoPE Keys directly in Cartesian coordinates, suffering precision collapse at 1.0 to 2.25 bpe.

Each RoPE pair $z_m^{\text{post}}(t) = e^{i\theta_m t} z_m^{\text{pre}}(t)$ spins a strong static Pre-RoPE channel bias $\mu_m^{\text{pre}}$ around a circle of radius $|\mu_m^{\text{pre}}|$. Quantizing the spinning ring wastes dynamic range on known positional rotation.

---

## 2. The Mathematical Laws of PhaseAttn

### Law 1: Co-Rotating Pre-RoPE Gauge Frame & Exact NoPE Mean Subtraction Theorem
Unwinding split-half RoPE yields $z_m^{\text{pre}}(t) = e^{-i\theta_m t} z_m^{\text{post}}(t)$ and zero-mean modulation $\delta z_m(t) = z_m^{\text{pre}}(t) - \mu_m^{\text{pre}}$, separating 57%-82% of Key energy into an exact FP16 carrier (`< 0.02 bpe`). On Partial-RoPE models such as `Qwen4-35B-A3B` (`64` IMRoPE + `192` NoPE), any static mean $\mu_{\text{NoPE}}$ added uniformly across tokens $j$ produces a constant shift $Q_{\text{NoPE}} \cdot \mu_{\text{NoPE}}$ inside $\operatorname{softmax}$ that **cancels identically**, verified on real `Qwen4-35B-A3B` tensors to **`out_cos = 1.00000000`**, **`rel_l2 = 7.46e-07`**, and **`attn_kl = 1.54e-09`**.

| Model (Real Weights) | Band / Tensor | Variance Cut | Static Carrier Energy |
|---|---|---|---|
| `Qwen4-35B-A3B` (10 Full-Attn Layers, `hd=256`) | RoPE Hi / Mid `[0..63]` | **4.59x** (8.45x L3) / **3.01x** | 57.2% |
| `Qwen4-35B-A3B` (10 Full-Attn Layers) | Value (`V`) / QSA Indexer | Cross-article cos `0.905` | **35.7%** (54.7% L19) / **40.8%** |
| `Qwen2.5-7B-Instruct` (`33,083` tok live GPU) | Hi `[0..15]` / Mid `[16..47]` | **4.14x** / **3.86x** | 72.5% |
| `Qwen2.5-1.5B-Instruct` (28 Layers, `hd=128`) | Hi `[0..15]` / Mid `[16..47]` | **4.01x** / **1.88x** | 70.6% |
| `Llama` (`SmolLM2-1.7B`, `hd=64, theta=130K`) | Hi / Mid | **3.61x** / **2.57x** | 70.8% - 81.7% |

### Law 2: Spectral Water-Filling, Static $\|W_O\|$ Equalization, Orthogonal `RH128`, & Identity A/B
Scaling Keys by $w_K = \sigma_K^{-0.25}$, scaling Values by static `o_proj.weight` column norms $\|W_O[:, c]\|_2$ (`0.0 ms` runtime cost), and mixing via orthogonal `RH128` yields isotropic $\mathcal{N}(0, I_d)$ residuals. **Identity A (Deferred Value Unmixing)** factors the inverse linear map outside the softmax sum (`1` inverse transform per head instead of `T`, cutting 99.999% of Value ALU, plus exact deferred Value carrier restoration `out += mu_V`). **Identity B (Split RoPE/NoPE Query-LUT)** precomputes a `48 x 256` Query-Codebook table for Qwen4's 75% NoPE dims, replacing per-token FWHT and trig with L1 LUT additions.

### Law 3 & 4: Spherical Lattice VQ, Native `llama.cpp` Kernels, Asymmetric $R_K > R_V$, & QSA Protection
- **Hugging Face / WebGPU:** `VQ4D-256` (`2.00 bpe`, `+0.75 dB` over 1D 2-bit), `VQ4D-64` (`1.50 bpe`), and `E8-256` (`1.00 bpe`, `+0.58 dB` over 1D 1-bit).
- **Native `llama.cpp` Vulkan (`llamacpp/phaseattn_llamacpp_vulkan_1579b0254.patch`):** Zero-shared-memory `phase_q3` (`3.25 bpe`, `4.92x`, 8-level optimal Gaussian Lloyd-Max + LSQ scale), `phase_q2` (`2.25 bpe`, `7.11x`, 4-level optimal Gaussian Lloyd-Max + LSQ scale), and `phase_e8` (`1.125 bpe`, `14.22x`, exact 240-root $E_8$ Gosset lattice via $O(8)$ Conway-Sloane encoder + zero-shmem analytical decoder), with Block-64 Partial-RoPE subspace decoupling and automatic QSA Indexer protection (`mem_idx` floored at `q8_0`/`q4_0`/`phase_q3`, preventing the 2-bit/1-bit pool recall drop `92.7% -> 76.9% -> 55.8%`).

---

## 3. Native `llama.cpp` Vulkan Verification on Real `Qwen4-35B-A3B` (`30.63 GiB`)

All runs executed natively on **AMD Radeon 8060S (Vulkan 1.4, RDNA 3.5, `KHR_coopmat`, `int_dot`)** using unmodified `Qwen4-35B-A3B-CORTEX-v2-Q4_K_M` (`1,048,576` context). Zero-leakage `mu_V` (`20,608` bytes) was calibrated on 507 independent non-WikiText tokens.

### 3.1 Real `WikiText-2` (`32,768` Tokens), `32K`/`128K` 5-Needle Recall, & `llama-bench` Speed

| Method (`-ctk / -ctv`) | Main BPE (Cut) | WikiText-2 PPL (Delta) | 32K Recall | 128K Recall (Gen t/s) | `tg64@128K` | 1M Total KV+Idx (Gen) |
|---|---:|---:|---:|---:|---:|---:|
| Stock `f16 / f16` | 16.00 (1.00x) | 6.6228 (+0.000) | 5/5 (40.7) | 5/5 (31.8 t/s) | 33.27 t/s | 25.00 GB (40.7 t/s) |
| Stock `q4_0 / q4_0` | 4.50 (3.56x) | 6.6267 (+0.004) | 5/5 (41.3) | - | 21.63 t/s | 7.03 GB (38.7 t/s) |
| Stock `iq4_nl / iq4_nl` | 4.50 (3.56x) | 6.6359 (+0.013) | - | - | - | - |
| Stock `q2_0` naive | 2.25 (7.11x) | 7.6115 (+0.989) | 4/5 FAIL | - | - | - |
| **`phase_q3 / phase_q3`** (`0-cal`) | **3.25 (4.92x)** | **6.6291 (+0.006)** | **5/5 (35.9)** | **5/5 (21.0\*)** | **34.82 t/s** | **5.08 GB** (`42.3 t/s`) |
| **`phase_q3 / phase_q2`** (`0-cal`) | **2.75 (5.82x)** | **6.6984 (+0.076)** | - | - | - | - |
| **`phase_q2 / phase_q2`** (`+mu_V`) | **2.25 (7.11x)** | **6.7559 (+0.133)** | **5/5 (36.1)** | **5/5 (37.3 t/s, +17.3%)** | **36.24 t/s** | **4.22 GB** (`38.0 t/s`) |
| **`phase_q2 / phase_e8`** (`0-cal`) | **1.69 (9.48x)** | **7.0345 (+0.412)** | **5/5 (34.2)** | **5/5 (37.2 t/s, +17.0%)** | **36.45 t/s** | **3.52 GB** (`36.5 t/s`) |
| **`phase_e8 / phase_e8`** (`+mu_V`) | **1.125 (14.22x)** | **7.6585 (+1.036)** | **5/5 (33.5)** | - | - | **2.81 GB** (`42.3 t/s`) |

---

## 4. Multi-Scale Hugging Face (`33K` GPU, `Llama` + `Qwen` `WikiText-2`) & `PhaseAttn-Flash` v2.0

### 4.1 Live Radeon 8060S GPU `Qwen2.5-7B-Instruct` (`4,350` to `33,083` Tokens)
As context grows from `863` -> `33,083` tokens, mid-frequency RoPE bands complete full $2\pi$ orbits, amplifying Mid-Freq Gauge Cut monotonically (`1.77x -> 2.29x -> 2.67x -> 3.19x -> 3.86x`). At **`33,083` tokens** (`1,809 MB` BF16), KIVI 2-bit collapses (`0/10`, `20,428.17` PPL), while **`phase-2bit` (`241 MB`, `7.50x`) holds `10/10` (`11.14` PPL)** and **`phase-1.5bit-asym` (`185 MB`, `9.79x`) holds `9/10` (`0.018` NLL, `12.27` PPL)**.

### 4.2 `PhaseAttn-Flash` v2.0 Bare-Metal Speedup Over Full FP16 (`AMD Radeon 8060S`)
- **32K tokens (`64.0 MB` -> `6.5 MB`, `9.85x`):** **`0.107 ms` (`627.1 GB/s` eff)** vs FP16 `0.430 ms` (`156.2 GB/s`) = **`4.01x` faster**.
- **128K tokens (`256.0 MB` -> `26.0 MB`, `9.85x`):** **`0.468 ms` (`573.0 GB/s` eff)** vs FP16 `1.555 ms` (`172.7 GB/s`) = **`3.32x` faster**.

### 4.3 Cross-Family Public `WikiText-2` (`Llama` + `Qwen`) & `1.5B`/`7B` Ablations
- **`Llama` (`SmolLM2-1.7B`, `hd=64`):** BF16 `10.468`, KIVI 2-bit `14.391`, **`phase-2bit` `12.075`**, **`phase-1bit-e8` (`11.0x`) `12.657`** (beats KIVI 2-bit!).
- **`Qwen2.5-1.5B` (`hd=128`):** BF16 `10.623`, KIVI 2-bit `12.725`, **`phase-2bit` `10.843` (`9.55x` cleaner)**, **`phase-1.5bit-asym` `11.039`**, **`phase-1bit-e8` (`12.0x`) `12.169`** (beats KIVI 2-bit!).
- **`Qwen2.5-1.5B` 10-Needle (`1,321` tok):** `phase-2bit` (`10/10`, `12.74` PPL) & `phase-1.5bit-asym` (`10/10`, `14.09` PPL) beat KIVI 2-bit (`5/10`, `16.55` PPL). On `Qwen2.5-7B`, `phase-1bit-e8` cuts Answer NLL `26.5x` over 1-bit KIVI (`0.425` vs `11.271`).

---

## 5. Honest Falsifications (`X1` - `X4`), Scope Notes, and Conclusion

- **`X1` (Cross-Head Ultrasound SLSC):** Failed (`0/3` recall, `0.63` AUROC) because trained heads are near-orthogonal (`CF = 0.0815` vs `1/12`).
- **`X2` (Local `avg_pool(9)` Spike Filter):** Erased adjacent passkey digits (`"749218"`).
- **`X3` (Single-Pass Logit-Lens Gate):** Scored `0.50-0.61` AUROC vs `0.8485` for plain softmax entropy.
- **`X4` (Query-Agnostic Token Eviction):** H2O (`0/5`), SnapKV-blind (`0/5`), StreamingLLM (`1/5`) failed irreversibly on buried facts.
- **Transparent Scope Notes:** (1) On `Qwen4-35B-A3B`, QSA `mem_idx` must stay at `>= 3.25b` (`phase_q3`/`q4_0`/`q8_0`) to preserve sparse pool recall; (2) zero-calibration `phase_q2/e8` (`7.0345`) slightly beats `+mu_V` (`7.0677`), while `+mu_V` improves `phase_q2` (`6.7707 -> 6.7559`); (3) asymmetric `K2/V1-E8` targets `hd >= 128` GQA models rather than `hd=64` MHA.

**Conclusion:** `PhaseAttn v3.0` proves from first-principles geometry through bare-metal `llama.cpp` Vulkan silicon that unwinding RoPE into its co-rotating frame and quantizing onto optimal Gaussian & Conway-Sloane $E_8$ lattices makes **1M-context 35B LLM inference run faster than FP16 in under `5 GB` of KV memory on a laptop GPU**. All code, the 23-file `llama.cpp` patch, tests, and 5 cross-language SHA-256 receipts are MIT open-source.
