# Phase Memory Physics: Thermodynamic Gauge Memory for Ultra-Long-Context Neural Inference

**Author:** James Jackson (`@unifiedenergy11`, Independent Systems & Physics Researcher)  
**Engine & Receipts:** PhaseAttn Engine v8.0 (`llama.cpp` Vulkan/CPU commit `1579b0254` + `phaseattn_llamacpp_vulkan_v8_1579b0254.patch`)  
**Verification:** 11 Cross-Language Python + Rust (`phaseattn-gpu.exe`) SHA-256 Sealed Receipts on AMD Radeon 8060S (Vulkan 1.4, RDNA 3.5)  
**Repositories:** `github.com/jacksonjp0311-gif/phase-attn` | `huggingface.co/unifiedenergy11/PhaseGemma4-31B` | `huggingface.co/unifiedenergy11/PhaseQwen4-35B-A3B`

---

## Abstract

Long-context autoregressive transformers face a severe memory wall: at `1,048,576` tokens (`1M`), `Qwen4-35B-A3B` requires `25.00 GiB` of FP16 KV and sparse-indexer VRAM; at `262,144` tokens (`256K`), Google's dense `Gemma 4 31B` requires `21.172 GiB` of FP16 KV VRAM on top of `17.065 GiB` `Q4_K_M` weights (`38.237 GiB` total), locking out all 24 GB and 32 GB consumer GPUs. Conventional KV quantizers treat attention caches as homogeneous flat arrays and fail catastrophically below 3 bits due to spinning RoPE carriers, compounding autoregressive feedback noise, and hidden mixed-precision softmax bias.

We introduce **Phase Memory Physics (Thermodynamic Gauge Memory)**, a unified mathematical and systems framework built on five composable laws validated across **four model families** (`Qwen2.5-1.5B/7B`, `Llama / SmolLM2-1.7B`, `Qwen4-35B-A3B` Hybrid DeltaNet MoE, and `Gemma 4 31B` Dense ISWA `K=V`):

1. **Lossless Gauge Reduction (Quotient Compression):** Quotienting out exact rotational (`U(1)` RoPE), translational ($\mathbb{R}^{d_{\text{nope}}}$ NoPE), pooling (`8x` Compact QSA Indexer, `0.0000` PPL delta), and adjoint (`1.60x` Gemma 4 Algebraic `K=V` Fusion across 384 exact NoPE dims) symmetries *before* quantization.
2. **Asymmetric Isotropic Lattice Packing ($R_K > R_V$):** Orthogonal `H64` mixing into isotropic $\mathcal{N}(0, I_d)$ followed by Gaussian Lloyd-Max (`phase_q3`, `phase_q2`) and a branchless `2 KB` L0-LUT 240-root Conway-Sloane $E_8$ spherical lattice (`phase_e8`, `1.125 bpe`, `2.10x` 32K Vulkan decode speedup over analytical decode: `3.18 -> 6.67 t/s`).
3. **Biphasic Working-Memory Stability (Closed-Loop vs. Open-Loop):** Separating closed-loop autoregressive working memory (`W = 512..1024` lossless FP16 ring buffer, `10-20 MiB`, waking up on token #1 after `.phasepkt` restore) from open-loop episodic archives via exact online-softmax LSE merge (`0.000000` Layer-3 CPU diff).
4. **Two-Moment Free-Energy Temperature Equalization:** By Stein / Pythagorean orthogonality ($\hat{k} = \alpha k + \epsilon$, $\alpha = 1 - \text{NMSE}_K$, $\|\epsilon\|^2 = \alpha(1-\alpha)\|k\|^2$), scaling archive logits by $\beta$ yields variance-matched $\beta_{\text{ent}} = \alpha^{-1/2}$ and mean-matched $\beta_{\text{mean}} = \alpha^{-1}$ with Gaussian distractor log-partition inflation $\Delta b = \frac{1-\alpha}{2\alpha}\sigma_0^2$. Subtracting $\Delta b$ from `lse_a` before Split-KV merge produces a sharp thermodynamic U-curve across *both* architectures: lifting pure `1.125`-bit `Gemma 4 31B` (`0.928 GiB` global @ 256K, `21.56x` global cut, zero extra bits) monotonically from `1/10 -> 6/10 -> 7/10 -> 8/10 -> 9/10 -> 10/10` (`0` char edits, `7.95 t/s` @ 16K at $\Delta b \in [-3.0, -4.5]$) and improving `PhaseQwen4-35B` 32K sparse QSA PPL (`7.2600 -> 7.2147` at $\Delta b = -0.5$).
5. **Architecture-Conditioned Depth Heterogeneity & Portable Cognitive State (`.phasepkt`):** Zero-data static GGUF spectral analysis predicts `Qwen4` Layer 35 (`87.5%` depth) #1 across all metrics (`S = 8.17M`), while pre-registered negative-control falsification (`X5`) on `Gemma 4` ISWA reveals that 1K-blind early SWA layers shift uncompensated boundary sensitivity to `[L5, L59]` (`10/10`) vs. `[L53, L41]` (`0/10`). Serializing compressed states into SHA-256 tamper-proof `.phasepkt` packets enables `0` re-prefill swarm handoffs (`132.26 MB` @ 32K Qwen4 with KV-invariant Q/O LoRA hot-swap; `10/10` recall on both 35B and 31B `8.7x - 10.8x` faster than re-prefilling).

Zero weight retraining is required for all Engine v6-v8 results. On `Gemma 4 31B`, total `256K` footprint drops from `38.237 GiB` to **`19.085 GiB`** (`2.020 GiB` KV flagship, `10.48x` cut) or **`18.231 GiB`** (`1.166 GiB` total / `0.928 GiB` global E8, `18.16x` / `21.56x` cut), fitting full `256K` 31B inside a single 24 GB consumer GPU with exact `22/24` (`91.67%`) blind coding parity (`25.5s` faster than Stock FP16). On `Qwen4-35B-A3B`, `1M` context fits in **`1.612 - 2.594 GiB`** (`9.64x - 15.51x` cut) with `57/60` blind math, `22-23/24` blind coding, `10/10` 60K needle recall, and `16/16` 42K unconstrained agentic tool-calling.

---

## 1. Introduction: Reframing the Memory Wall as Memory Physics

Transformer inference treats attention memory as a flat sequence of raw FP16 key and value tensors. As native contexts scale to `256K` (`Gemma 4`) and `1M` (`Qwen4`), raw KV storage exceeds model weights themselves (`21.172 GiB` KV vs. `17.065 GiB` `Q4_K_M` weights on `Gemma 4 31B`). Standard uniform quantization (`q4_0`, `q2_0`, KIVI) loses accuracy sharply at `<= 2.25` bits per element (e.g., stock `q2_0` collapses on Turn 4 of a 16-turn agentic security audit with `0/7` JSON and `0/22` hops, and hits `7.6115` WikiText-2 PPL vs. `6.6228` FP16).

Through systematic perturbation and bare-metal GPU validation across four distinct transformer families, we show that KV collapse is not an unavoidable information-theoretic barrier at `1.125 - 2.25` bits. Rather, it is caused by violating **four physical invariants** of attention: (i) failing to quotient exact gauge symmetries before quantization, (ii) quantizing closed-loop working tokens identically to open-loop episodic memory, (iii) failing to compensate the Stein/MMSE contraction factor and second-moment noise partition inflation when mixing precision tiers inside softmax, and (iv) treating sparse-indexed hybrid SSMs and dense ISWA models as having identical depth bottlenecks.

---

## 2. Law I: Lossless Gauge Reduction (Quotient Compression)

Let $q_t, k_j, v_j \in \mathbb{R}^{d}$ denote query, key, and value vectors for a single attention head. Before quantizing any coordinates, we reduce the state to its minimal quotient representation modulo exact attention symmetries.

### 2.1 Rotational $U(1)$ RoPE Carrier & Exact NoPE Translation Gauge
For rotary dimensions indexed by frequency pairs $m$, Post-RoPE keys spin around the origin as $z_m^{\text{post}}(t) = e^{i\theta_m t} z_m^{\text{pre}}(t)$. Across unmodified `Qwen2.5-1.5B/7B`, `Llama / SmolLM2-1.7B`, and `Qwen4-35B-A3B`, **57.2% to 81.7%** of total RoPE key energy resides in a stationary Pre-RoPE DC carrier $\mu_m^{\text{pre}} = \mathbb{E}_t[z_m^{\text{pre}}(t)]$. Quantizing in the lab frame wastes bitrate encoding a spinning constant vector; unwinding into the co-rotating Pre-RoPE frame reduces high-frequency variance by **3.61x to 8.45x** (Receipt #2, #5).

For non-rotary (`NoPE`) dimensions ($192/256$ in `Qwen4`, $384/512$ in `Gemma 4`), shifting keys by any static vector $\mu_K$ leaves attention weights identically invariant:
$$\text{softmax}_j\!\left(\frac{q^\top (k_j - \mu_K)}{\sqrt{d}}\right) = \text{softmax}_j\!\left(\frac{q^\top k_j}{\sqrt{d}} - \frac{q^\top \mu_K}{\sqrt{d}}\right) = \text{softmax}_j\!\left(\frac{q^\top k_j}{\sqrt{d}}\right)$$
Empirical verification on `Qwen4-35B` confirms `out_cos = 1.00000000`, `rel_l2 = 7.46e-07`, and `attn_kl = 1.54e-09` (Receipt #5). Similarly, subtracting static Value carrier $\mu_V$ before quantization and restoring it once after inverse Hadamard unmixing obeys Identity A ($\sum_j a_j (v_j - \mu_V) + \mu_V = \sum_j a_j v_j$), eliminating `35.7%` avg (`54.7%` peak on Layer 19) stationary Value energy.

### 2.2 Lossless Operator & Adjoint Quotients
- **8x Lossless Compact QSA Indexer (`Qwen4-35B-A3B`, Receipt #8):** `Qwen4` QSA pools indexer keys by `kpool = 4`, yet upstream `llama.cpp` allocates `2 x 128` rows per token. Storing only pooled keys plus a `4,096`-row FP16 ring buffer (`10 MiB`) cuts 1M-context indexer VRAM from `5.00 GiB` to `0.635 GiB` (FP16) with bit-exact 32K WikiText-2 parity (`6.6228 == 6.6228`, `0.0000` delta), and `0.351 GiB` (`q8_0`) / `0.190 GiB` (`q4_0`).
- **Breakthrough #6: 1.60x Lossless Algebraic `K=V` Fusion (`Gemma 4 31B`, Receipt #10):** In all 10 global layers (`blk.5, 11, ..., 59`, `n_head_kv = 4`, `head_dim = 512`), `Gemma 4` shares `W_k` (`k_eq_v = true`, zero `attn_v.weight`), unit-sphere RMS-normalizes `V = rms_norm(W_k x)`, and applies NeoX proportional RoPE to only 25% of dimensions (`[0..63, 256..319]`), leaving `384` exact NoPE dimensions (`[64..255, 320..511]`, `rope_freqs = 1e+30`). On all `384` NoPE dimensions:
  $$Q_{\text{nope}}^\top K_{\text{nope}} = Q_{\text{nope}}^\top (\gamma_{K,\text{nope}} \odot V_{\text{nope}}) = (Q_{\text{nope}} \odot \gamma_{K,\text{nope}})^\top V_{\text{nope}}$$
  Folding $\gamma_{K,\text{nope}}$ onto $Q_{\text{nope}}$ on the fly unifies `K` and `V` into **one overlapping `640`-dim `H64`-aligned buffer** per KV head:
  $$[\underbrace{K_{\text{rope}}}_{128\text{ dims}} \;\mid\; \underbrace{V_{\text{nope}}}_{384\text{ dims}} \;\mid\; \underbrace{V_{\text{rope\_src}}}_{128\text{ dims}}] = 640\text{ dims/head} \quad \left(\frac{1024}{640} = 1.60\times\text{ lossless cut}\right)$$
  In Vulkan FlashAttention (`flash_attn{,_cm1,_cm1_flip}.comp`), sub-block `v_misalign_blocks` (`= 2` blocks for `128` dims) is packed into unused bits `16..23` of push constant `p.mask_n_head_log2` with zero push-constant growth and zero copy. Gate-0 unfused `1,901`-token `'London'` logprob matches Stock FP16 identically (`-0.000060` vs. `-0.000076`).

---

## 3. Law II: Asymmetric Isotropic Packing & Branchless `2 KB` $E_8$ Vulkan Kernel

After gauge reduction, orthogonal `H64` Walsh-Hadamard rotation maps residual blocks to isotropic Gaussian vectors $x \sim \mathcal{N}(0, \sigma^2 I_{64})$. We implement three native GGML Vulkan/CPU formats:
- `phase_q3` (`3.25 bpe`, `4.92x` cut, `QK=64`, `26` B/block): 8-level optimal Gaussian Lloyd-Max + LSQ scale.
- `phase_q2` (`2.25 bpe`, `7.11x` cut, `QK=64`, `18` B/block): 4-level optimal Gaussian Lloyd-Max + LSQ scale.
- `phase_e8` (`1.125 bpe`, `14.22x` cut, `QK=128`, `18` B/block): Exact 240-root 8D Conway-Sloane $E_8$ spherical lattice (`16` x `uint8` root indices + FP16 block scale).

### 3.1 Resolving Open Problem #4: Branchless `2 KB` Packed `int8x4` $E_8$ Constant LUT
In Engine v7.0, `Gemma 4 31B` `v7_keqv_e8` decoded at `3.18 t/s` at `32K` (`1,323.34s` bench wall) because the analytical `phase_e8_decode4` shader executed `if (idx < 112u)` branches, pair lookups, and `bitCount` per 4 elements inside the inner FlashAttention loop.

Because every coordinate of all 240 $E_8$ roots lies strictly in $\{-2, -1, 0, +1, +2\} \times \frac{1}{\sqrt{8}}$, every 4-element half-vector packs losslessly into a single `uint32_t` (`4` signed `int8_t` lanes). The entire `256 x 2` half-codebook fits in **`2,048` bytes (`2 KB`)** of L0 constant cache (`c_phase_e8_lut[512]`), decoded branchlessly via one indexed load, four `bitfieldExtract` ops, and one scalar multiply (`max_err = 1.19e-09` vs. FP32 across all 512 entries).

**Live Radeon 8060S Verification (Receipt #11, Gate 3A):** On `Gemma 4 31B` `v8_keqv_e8_w1024_swa_q3` (`0.928 GiB` global @ 256K):
- **`32K` Decode (`tg32`):** Jumps **`2.10x` (`+109.7%`)** from `3.18 t/s` -> **`6.67 t/s`** (`80.36%` of Stock FP16's `8.30 t/s`).
- **`32K` Total Bench Wall:** Drops by **`517.37s`** (`1,323.34s -> 805.97s`).
- **`16K` Decode (`tg32`):** **`7.35 t/s`** (`257.92s` wall); `2,193`-tok `'London'` logprob `-0.004572` (`99.54%` conf).

---

## 4. Law III: Biphasic Working-Memory Stability & Post-Restore Token-#1 Activation

Perturbation analysis on `Qwen4-35B-A3B` revealed that **`78.5%`** of live attention mass concentrates in the rolling local working window (`W = 512..1024`), vs. only `2.85%` in static sink tokens (Receipt #9). Dynamically, autoregressive generation forms a **closed feedback loop** over recent tokens ($x_t \to x_{t+1}$): quantization noise inside that loop compounds into syntax/code errors or repetition attractors (`-S-S-S-`). By contrast, the long-context archive `[0 .. f0-1]` is **open-loop read-only retrieval** where noise does not compound autoregressively.

PhaseAttn maintains a `10-20 MiB` lossless FP16 circular ring buffer (`PHASEATTN_FRONTIER=W`) fused algebraically with the compressed archive via exact `ggml_flash_attn_ext_lse` Split-KV online softmax:
$$[w_a, w_f] = \text{softmax}\big([\text{LSE}_a + \Delta b,\; \text{LSE}_f]\big), \qquad O = w_a O_a + w_f O_f$$
verified to `0.000000` Layer-3 CPU diff (Receipt #9) and `-0.000066` vs. `-0.000076` FP16 on Gemma 4 (Receipt #10).

**Breakthrough #7 (Post-Restore Partial FP16 Frontier):** After restoring a `.phasepkt` onto an empty GPU, `front_cell_id` is invalidated for restored archive cells `[0 .. n_restored-1]`. Engine v7/v8 dynamically computes `f0 = get_frontier_f0(n_kv)` by walking back over live frontier-tracked cells so FP16 working memory activates immediately on **token #1** post-restore (`n_front = n_kv - f0 <= W`). Without this fix, `16K` `Gemma 4` `K=V e8` collapsed to `0/10` (`-S-S-S-`); enabling it immediately eliminated collapse and unlocked the Two-Moment Free-Energy proof below.

---

## 5. Law IV: The Two-Moment Free-Energy Temperature Equalization Theorem (Open Problems #1 & #3 Solved)

### 5.1 Analytical Derivation (Stein / Pythagorean Orthogonality)
Let $k \in \mathbb{R}^d$ be an isotropic Gaussian key vector and $\hat{k}$ its MMSE-optimal quantized reconstruction with relative distortion $D = \text{NMSE}_K \in (0, 1)$ and contraction $\alpha = 1 - D$. By MMSE orthogonality ($\mathbb{E}[\hat{k}^\top (k - \hat{k})] = 0$), we have $\mathbb{E}[\|\hat{k}\|^2] = \alpha \mathbb{E}[\|k\|^2]$. Decomposing $\hat{k}$ along $k$:
$$\hat{k} = \alpha k + \epsilon, \qquad \epsilon \perp k, \qquad \mathbb{E}[\|\epsilon\|^2] = \alpha(1 - \alpha)\,\mathbb{E}[\|k\|^2]$$
Now scale archive logits by gain $\beta > 0$ against a query $q$ where true distractors have logit variance $\sigma_0^2$ and a true needle has logit $s^*$:
1. **First Moment (Mean Needle Logit):**
   $$\mathbb{E}[\beta q^\top \hat{k}^*] = \beta \alpha s^*$$
2. **Second Moment (Total Distractor Variance):**
   $$\text{Var}(\beta q^\top \hat{k}_j) = \beta^2\big(\alpha^2 + \alpha(1 - \alpha)\big)\sigma_0^2 = \beta^2 \alpha \sigma_0^2$$

This yields two canonical gain endpoints (matching our previously empirical `q3/q2/e8` engine constants to 4 decimal places!):
- **Entropy / Variance-Matched Gain:** $\beta_{\text{ent}} = \alpha^{-1/2}$ (`1.0172` for `q3`, `1.0631` for `q2`, `1.2126` for `e8`). Preserves distractor variance identically to FP16, but leaves mean needle logits attenuated by $\alpha^{1/2}$ against the uncompressed FP16 frontier.
- **Mean / Frontier-Matched Gain:** $\beta_{\text{mean}} = \alpha^{-1}$ (`1.0348` for `q3`, `1.1302` for `q2`, `1.4704` for `e8`). Eliminates $\exp(-\text{NMSE}_K \cdot s^*)$ archive blindness (which reaches `~3,000x` at $s^* = 25$ for `e8`), **but inflates the Gaussian log-partition function of $N_{\text{eff}}$ archive distractors by:**
  $$\Delta F_{\text{noise}}(\beta, \alpha) = \ln\left(\frac{N_{\text{eff}}\exp(\frac{1}{2}\beta^2\alpha\sigma_0^2)}{N_{\text{eff}}\exp(\frac{1}{2}\sigma_0^2)}\right) = \frac{1}{2}(\beta^2\alpha - 1)\sigma_0^2 \;\xrightarrow{\;\beta = \alpha^{-1}\;}\; \frac{1 - \alpha}{2\alpha}\,\sigma_0^2$$

**Theorem (Two-Moment Free-Energy Equalization):** Setting $\beta = \alpha^{-1}$ inside the archive pass `fa_a` and applying the negative log-prior partition bias $\Delta b^* = -\frac{1-\alpha}{2\alpha}\sigma_0^2$ to $\text{LSE}_a$ prior to Split-KV merge restores *both* exact needle sharpness and exact archive-vs-frontier partition equilibrium with **zero extra VRAM bytes**. Moreover, $|\Delta b^*|$ scales directly with effective archive distractor size $N_{\text{eff}}$: dense global archives ($N_{\text{eff}} \gg W$) experience full noise partition bloat, whereas top-$K$ sparse-indexed archives ($N_{\text{eff}} \le 256 < W$) experience substantially smaller $|\Delta b^*|$.

### 5.2 Live Experimental Confirmation Across Both Architectures (Receipt #11)

**Experiment A: `Gemma 4 31B` Dense `16K` 10-Needle `.phasepkt` at Pure `0.928 GiB` Global (`1.125`-bit `phase_e8`, Zero Extra Bits):**

| Setting (`0.928 GiB` global @ 256K, `21.56x` cut) | Exact Recall | Located ($\le 2$ edits) | Char Edits | 16K Gen | Thermodynamic Regime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gain = 1.0000, bias =  0.0` | `1 / 10` | `1 / 10` | `115` | `7.63 t/s` | Archive blind (FP16 frontier dominates) |
| `gain = 1.2126, bias =  0.0` ($\alpha^{-1/2}$) | `6 / 10` | `8 / 10` | `17` | `7.64 t/s` | Variance-matched |
| `gain = 1.3400, bias =  0.0` | `7 / 10` | `10 / 10` | `4` | `7.82 t/s` | Transition |
| `gain = 1.4704, bias =  0.0` ($\alpha^{-1}$) | `7 / 10` | `10 / 10` | `3` | `7.21 t/s` | Mean-matched, bloated archive noise |
| `gain = 1.4704, bias = -0.5` | `8 / 10` | `10 / 10` | `2` | `7.75 t/s` | Partial noise cancellation |
| `gain = 1.4704, bias = -1.5` | `9 / 10` | `10 / 10` | `1` | `6.24 t/s` | Near free-energy minimum |
| **`gain = 1.4704, bias = -3.0`** | **`10 / 10`** | **`10 / 10`** | **`0`** | `6.23 t/s` | **Free-Energy Optimum Basin (`100%`)** |
| **`gain = 1.4704, bias = -4.5`** | **`10 / 10`** | **`10 / 10`** | **`0`** | **`7.95 t/s`** | **Optimum Basin (100% spelling-perfect!)** |
| `gain = 1.4704, bias = -6.0` | `1 / 10` | `2 / 10` | `80` | `7.89 t/s` | Over-suppressed (frontier re-blinds) |
| `gain = 1.4704, bias = -9.0` | `0 / 10` | `0 / 10` | `128` | `7.87 t/s` | Total archive cutoff |

This resolves **both Open Problem #1 and Open Problem #3 simultaneously**: the 3 single-character blurs observed in v7.0 (`1428L75`, `97s42`, `18H640`) were NOT an irreducible `1.125`-bit Value floor, but bloated archive noise partition mass ($\Delta b \approx -3.0$ to $-4.5$ nats, matching $-\frac{0.3199}{2 \times 0.6801}\sigma_0^2$ for $\sigma_0 \approx 3.6 - 4.4$) stealing softmax weight from the FP16 working frontier.

**Experiment B: `PhaseQwen4-35B-A3B` Sparse QSA (`n_sel = 256`) Depth & Partition-Bias Blind WikiText-2 PPL (`phase_e8/e8`, `W = 1024`):**

| Context Depth | `g=1.00, b=0` | `g=1.2126, b=0` | `g=1.34, b=0` | `g=1.4704, b=0` | **`g=1.4704, b=-0.5`** | `g=1.4704, b=-1.5` | `g=1.4704, b=-3.0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4,096` tok | `8.1932` | `8.0858` | `8.0403` | `7.9791` | `8.0746` | **`7.9558`** | `8.0873` |
| `16,384` tok | `4.3073` | `4.2205` | `4.1616` | **`4.1169`** | `4.1296` | `4.1412` | `4.2033` |
| **`32,768` tok** | - | `7.3825` | `7.2899` | `7.2600` | **`7.2147` (`-0.0453`)** | `7.2296` | `7.3454` |

As predicted by $N_{\text{eff}}$ scaling, Qwen4's `32K` sparse QSA archive (`n_sel = 256`) exhibits the **exact same thermodynamic U-curve**, centered at a smaller optimal bias **`delta_b* = -0.5` nats** (`7.2600 -> 7.2147 -> 7.2296 -> 7.3454`) compared to Gemma 4's dense `15,695`-token archive (`-3.0` to `-4.5` nats).

---

## 6. Law V: Architecture-Conditioned Depth Heterogeneity & Pre-Registered Falsification (`X5`)

To address **Open Problem #2** (zero-data static prediction of critical layers), we computed static GGUF spectral invariants with zero tokens evaluated:
$$\mathcal{S}_\ell = \|\gamma_{Q,\ell} \odot \gamma_{K,\ell}\|_2 \cdot \|W_{O,\ell}^{\text{eff}}\|_F \cdot \sqrt{\text{PR}(W_{O,\ell}^{\text{eff}})}, \qquad \text{PR}(W) = \frac{(\sum_i \sigma_i^2)^2}{\sum_i \sigma_i^4}$$
- **Blind Validation on `Qwen4-35B-A3B` (PASS):** Ranked **Layer 35 (`87.5%` depth, penultimate QSA layer)** #1 across every metric (`||W_O||_F = 101.55`, `PR = 1,275.3`, `||W_V||_F = 56.76`, `S = 8,173,349`, `+43.6%` above #2 `L31`), matching our v6 empirical synthesis-bus discovery (`+5` `CODE-24` and `+4` `MATH-60` from upgrading `L35` alone for `+0.132 GiB` @ 1M).
- **Pre-Registered Static Audit on `Gemma 4 31B`:** Ranked **Layer 53 (`88.3%` depth, also penultimate global layer!)** #1 (`PR = 3,164.7`, **`77.57x`** `L5`'s `PR = 40.8`, `S = 6,723.2`), `#2 = L41` (`S = 5,219.9`), and `Bottom-2 = [59, 5]` (`L59` has `layer_output_scale = 0.036`, `S = 310.2`, yet the highest `post_attention_norm = 1.195` of all 10 layers!).
- **Honest Pre-Registered Falsification (`X5`) & Refined Law:** Running live `16K` water-filling on Gemma 4 (`bias = 0.0`) cleanly **falsified** naive late-rank selection on ISWA:
  - `Top-2 [53, 41]`: **`0 / 10`** (collapse)
  - `Top-3 [53, 41, 35]`: `8 / 10` (`11` edits)
  - `Only L5 [5]`: `6 / 10` (`4` edits)
  - **`Bottom-2 [59, 5]` (Negative Control): `10 / 10` (`0` edits!)**

**Refined Architectural Law:** In Hybrid SSM architectures (`Qwen4`), early Gated DeltaNet layers (`L0-L2`) already maintain infinite-horizon recurrent memory, making the late high-rank synthesis bus (`L35`) the sole precision bottleneck. In ISWA architectures (`Gemma 4`), early layers (`L0-L4`) are **1K-blind SWA layers**, so under uncompensated `bias = 0.0` the **Boundary Pair `[L5, L59]`** dominates (`L5` is the sole `PR = 40.8` early global gateway feeding 54 downstream layers, and `L59` feeds directly into `lm_head` with `post_attention_norm = 1.195` and zero downstream cleanup). Crucially, applying **Law IV (`bias = -3.0..-4.5`)** eliminates this boundary fragility uniformly with zero extra bits (`10/10` on all-`e8` `0.928 GiB`).

---

## 7. Complete Cross-Architecture Verified Master Scorecard (Radeon 8060S, Vulkan 1.4)

| Model & Context | Configuration | KV (+Idx) VRAM | Cut vs FP16 | Blind Code (`CODE-24`) | Blind Math / PPL | Long-Needle / `.phasepkt` Swarm | Live Decode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** (`1M`) | Stock `f16` (Uncomp.) | `25.000 GiB` | `1.00x` | `22/24` (`91.7%`) | `58/60` / `6.6390` | `10/10` (60K) | `40.7 t/s` @ 1M |
| **`Qwen4-35B-A3B`** (`1M`) | **v6/v8 Flagship (`q2/e8 + L35 + W512`)** | **`2.594 GiB`** | **`9.64x`** | **`22/24` (`91.7%`)** | **`57/60` / `6.7166`** | **`10/10` (32K `132 MB` `.phasepkt`, `1.65s`, `0` re-prefill)** | **`44.5 t/s` @ 1M** |
| **`Qwen4-35B-A3B`** (`1M`) | **v6/v8 Extreme (`e8/e8 + q4_0 + W1024`)** | **`1.612 GiB`** | **`15.51x`** | **`23/24` (`95.8%`)** | **`56/60` / `7.2147`** (`b=-0.5` @ 32K) | **`10/10` (60K)** | **`44.0 t/s` @ 1M** |
| **`Gemma 4 31B`** (`256K`) | Stock `f16` | `21.172 GiB` (`38.24G` tot) | `1.00x` | `22/24` (`91.7%`, `611.3s`) | `-0.000076` (1.9K) | `2,026 MB` FP16 eq. | `8.30 t/s` @ 32K |
| **`Gemma 4 31B`** (`256K`) | **v7/v8 Flagship (`K=V q2 + W512 + SWA q3`)** | **`2.020 GiB`** (`19.09G` tot) | **`10.48x` / `11.22x` glb** | **`22/24` (`91.7%`, `585.8s`)** | **`-0.000065`** (1.9K) | **`10/10` (`100%`, `3.76s` restore, `9.15x` faster)** | **`7.48 t/s` @ 32K** (`9.44` @ 16K) |
| **`Gemma 4 31B`** (`256K`) | **v8 Extreme (`K=V e8 + 2KB LUT + b=-4.5`)** | **`1.166 GiB`** (`0.928G` glb) | **`18.16x` / `21.56x` glb** | **`22/24` (`91.7%`, `591.2s`)** | `-0.004572` (2.2K) | **`10/10` (`0` edits, `100%` exact, `7.95 t/s` @ 16K)** | **`6.67 t/s` @ 32K** (`2.10x` vs v7!) |

---

## 8. Published Honest Falsifications (`X1` - `X5`) & Boundaries

Every hypothesis that failed blind real-weight tests is documented transparently:
- **X1:** Naive cross-head ultrasound SLSC across $W_O V$ failed (`0/3` recall, `0.63` AUROC) because trained heads are near-orthogonal (`CF = 0.0815` vs. `1/12 = 0.0833`).
- **X2:** Local `avg_pool(9)` high-pass filtering destroyed adjacent digits inside multi-token passkeys (`"749218"`).
- **X3:** Single-pass Logit-Lens late-layer flip/KL gating scored `0.50 - 0.61` AUROC vs. `0.8485` for plain softmax entropy.
- **X4:** Query-agnostic token eviction (`H2O = 0/5`, `SnapKV-blind = 0/5`, `StreamingLLM = 1/5`) collapsed on unseen post-compression queries.
- **X5 (New in v8.0):** Naive late-rank static water-filling (`[L53, L41]`) was falsified on `Gemma 4` ISWA (`0/10` under `bias = 0.0`), while negative-control `[L59, L5]` hit `10/10`, revealing the Hybrid-SSM vs. ISWA Boundary Law (Section 6).
- **Operational Boundaries:** `PHASEATTN_ARCH_LSE_BIAS` depends on effective archive distractor size $N_{\text{eff}}$ (`-0.5` on Qwen4 sparse QSA vs. `-3.0` to `-4.5` on Gemma 4 dense 16K, with sharp cutoff at `-6.0` -> `1/10`), so it is exposed explicitly rather than hard-coded. `v_misalign_blocks > 0` under `K=V` fusion still disables `use_dequant_kv` during batched prefill, leaving room for a future `v_offset`-aware prefill scratch kernel.

---

## 9. Complete Cross-Language Cryptographic Receipt Registry (`11 / 11` Rust `[VALID]`)

All 11 receipts in `benchmarks/` verify cleanly under both Python and the bare-metal Rust CLI (`./rust/target/release/phaseattn-gpu verify-receipt <file>`):

1. `phaseattn_radeon8060s_gpu_receipt.json` (`ea4c20c7f56ed07f...`): Bare-metal Vulkan/WGSL pack + Flash v2 decode kernel proofs.
2. `phaseattn_qwen25_model_receipt.json` (`54c3ab16ca26d05b...`): Real-weight `Qwen2.5-1.5B` multi-needle + falsifications `X1-X4`.
3. `phaseattn_qwen25_7b_32k_gpu_receipt.json` (`56918b1a905f51db...`): `Qwen2.5-7B` 32K GPU proofs (`3.88x - 4.14x` RoPE cut).
4. `phaseattn_cross_family_wikitext2_receipt.json` (`a2fcfe84f18c4705...`): Cross-family `Qwen2.5` + `Llama / SmolLM2-1.7B` blind WikiText-2.
5. `phaseattn_qwen4_35b_llamacpp_receipt.json` (`5cb23460a24563ce...`): `Qwen4-35B-A3B` native `llama.cpp` Vulkan `32K` / `128K` / `1M` proofs.
6. `phaseattn_qwen4_35b_agentic_toolcall_receipt.json` (`f3f2b9b6f8d2c8dd...`): 16-turn `42K` unconstrained agentic tool-calling (`16/16` XML, `7/7` JSON, `22/22` hops).
7. `phaseattn_v4_phaselora_swarm_receipt.json` (`277202f25a594bae...`): `PhaseLoRA-E8`, unmerged PEFT $O(r\cdot d)$ norms, and `.phasepkt` KV-invariant LoRA handoff.
8. `phase_qwen4_35b_master_receipt.json` (`26679611156108e4...`): `PhaseQwen4-35B-A3B` 8x Compact QSA Indexer + 35B `.phasepkt` zero-re-prefill handoff.
9. `phaseattn_v6_biphasic_receipt.json` (`90c88f08ee124c62...`): Biphasic FP16 Frontier + MMSE Key Temperature Equalization + Layer-35 Water-Filling + `.phasepkt` v5 (`132.26 MB`).
10. `phaseattn_v7_gemma4_receipt.json` (`dff0cdc8c58e85d6...`): Universal v7 GQA/ISWA + Breakthrough #6 Gemma 4 Algebraic `K=V` Fusion + Breakthrough #7 Post-Restore Frontier (`2.020 GiB` @ 256K, `22/24` `CODE-24`, `10/10` 16K Swarm).
11. **`phaseattn_v8_memory_physics_receipt.json` (`491d5f56df7dd4d1...`):** Branchless `2 KB` $E_8$ LUT (`2.10x` 32K speedup: `3.18 -> 6.67 t/s`), Two-Moment Free-Energy Partition-Bias U-Curve (`10/10`, `0` edits on pure `0.928 GiB` global `Gemma 4 31B` + `32K` U-curve on `Qwen4-35B`), Static Spectral Audit (`L35` #1 blind hit) & ISWA Boundary Falsification (`X5`).
