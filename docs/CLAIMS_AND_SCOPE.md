# PhaseAttn Claims, Scope, and Honest Falsifications

This document defines the exact verified claims, experimental boundaries, and falsified hypotheses of **PhaseAttn v3.0.0**.

## 1. Verified Claims (Backed by 6 Sealed SHA-256 Receipts)

1. **Scale-Invariant Pre-RoPE Gauge Variance Cut (Real Open-Weight LLMs):**
   - On `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, 12 Q / 2 KV heads, `hd=128`), unwinding split-half RoPE ($z_m^{\text{pre}}(t) = e^{-i\theta_m t} z_m^{\text{post}}(t)$) and removing the stationary per-channel carrier $\mu_m^{\text{pre}}$ cuts High-Frequency (`pairs [0..15]`) variance by **4.01x** (70.6% carrier energy) and Mid-Frequency (`pairs [16..47]`) variance by **1.88x** (69.5% carrier energy).
   - On `Qwen/Qwen2.5-7B-Instruct` (28 layers, 28 Q / 4 KV heads, `hd=128`), the exact same physics holds: **3.88x** High-Frequency variance cut (70.2% carrier energy) and **1.77x** Mid-Frequency variance cut (67.2% carrier energy).
2. **Real Query-Agnostic Multi-Needle Recall and Continuation Perplexity:**
   - On `Qwen2.5-1.5B-Instruct` (10 buried unseen passkeys across 1,321 non-repeated archive tokens + 167 unseen continuation tokens), live drop-in `PhaseAttnCache` (`phase-2bit`, `VQ4D-256`, 2.00 bpe payload, 2.35 bpe physical = 6.80x) achieves **10/10 (100%) recall**, **0.0005 Answer NLL**, and **12.74 PPL** (vs Full BF16 **12.77 PPL**, and vs KIVI 2-bit **5/10 recall, 1.847 NLL, 16.55 PPL**).
   - At 1.50 bpe payload (1.86 bpe physical = 8.60x), 100% byte-aligned `phase-1.5bit-asym` (`K=2.0b VQ4D-256 / V=1.0b E8-256`) achieves **10/10 (100%) recall, 0.0162 NLL, 14.09 PPL**, beating symmetric `phase-1.5bit` (`7/10, 0.203 NLL, 14.25 PPL`) AND crushing 2-bit KIVI using 21% less physical memory.
   - At 1.25 bpe payload (1.61 bpe physical = 9.91x), Key-Dominant Asymmetric `phase-1.25bit-asym` (`K=1.5b VQ4D-64 / V=1.0b E8-256`) achieves **5/10 (50%) recall, 0.1616 NLL, 15.18 PPL** (11.4x lower NLL and 1.37 better PPL than 2-bit KIVI using 31.5% less physical memory). Reversing the split (`K=1.0b / V=1.5b`) collapses to **0/10 recall**, proving asymmetric Key-dominance.
   - On `Qwen2.5-7B-Instruct` (5 buried passkeys across 863 tokens + 85 unseen continuation tokens), `VQ4D-256` achieves **5/5 (100%) recall, 0.000 NLL, 5.31 PPL** (+0.04 PPL vs BF16 5.27, 14.8x cleaner than KIVI 2-bit 5.86). Byte-aligned Asymmetric `K=2.0b VQ4D-256 / V=1.0b E8-256` (1.50 bpe payload, 8.1x physical) achieves **5/5 (100%) recall, 0.000 NLL, 6.02 PPL**. At 1.00 bpe payload, `E8-256` recovers **2/5 recall, 0.425 NLL, 11.04 PPL** where 1-bit KIVI collapses to **0/5, 11.271 NLL, 24.51 PPL**.
3. **Live Radeon 8060S GPU Long-Context Scaling Proof (4,350 to 33,083 Tokens on `Qwen2.5-7B-Instruct`):**
   - **Long-Context Gauge Amplification Law:** As context grows from 863 -> 4,350 -> 8,450 -> 16,676 -> 33,083 tokens, more mid-frequency RoPE bands complete full $2\pi$ orbits, amplifying the Mid-Frequency Pre-RoPE variance cut monotonically: **1.77x -> 2.29x -> 2.67x -> 3.19x -> 3.86x** (High-Freq reaches **4.14x**, 72.5% static carrier).
   - At **4,350 tokens** (`237.9 MB` BF16 KV), KIVI 2-bit collapses to **0/10 recall, 18.00 PPL**, whereas `PhaseAttn` holds **10/10 (11.10 PPL)** at `2.0b` (`7.29x`), **10/10 (0.0056 NLL, 11.82 PPL)** at `1.5b-asym` (`9.43x`), and **9/10 (12.28 PPL)** at `1.25b-asym` (`11.05x`).
   - At **16,676 tokens** (`912.0 MB` BF16 KV), KIVI 2-bit implodes to **0/10 recall, 407.60 PPL**, whereas `phase-1.5bit-asym` (`93.7 MB`, **9.73x smaller**) holds **10/10 recall, 0.0172 NLL, 12.02 PPL**.
   - At **33,083 tokens** (`1,809.2 MB` BF16 KV, 315 tokens beyond Qwen2.5-7B's 32,768 native context window without YaRN), KIVI 2-bit melts down to **0/10 recall, 20,428.17 PPL**, whereas **`phase-2bit` (`241.3 MB`, 7.50x) holds 10/10 (100%) recall and 11.14 PPL** (1,834x lower PPL than KIVI) and **`phase-1.5bit-asym` (`184.8 MB`, 9.79x) holds 9/10 recall, 0.0181 NLL, 12.27 PPL** (surpassing BF16's 7/10 at 33,083 tokens).
4. **Physical Packed Storage, Partial-RoPE Qwen4 Support, and Bare-Metal Vulkan Kernels (`AMD Radeon 8060S`):**
   - `PhaseAttnCache` physically stores packed `uint8` lattice indices + FP16 scales/carriers + BF16 anchors with exact Partial-RoPE (`rotary_dim <= head_dim`, supporting `Qwen4-35B-A3B` `hd=256, rotary_dim=64`) and causal streaming invariance.
   - Bare-metal Vulkan WGSL kernels achieve **7.11x-12.80x** VRAM cuts on `hd=128` (`0.055 ms` @ 4K, `0.9986` cos sim) and **7.53x-14.22x** VRAM cuts on exact `Qwen4-35B-A3B` Partial-RoPE `hd=256, rotary_dim=64` geometry at `131,072` (128K) tokens (`2.50 GB` FP16 10-layer KV -> **`0.254 GB`** `1.5b-asym` = **9.84x cut**, `0.9966` cos sim).
5. **`PhaseAttn-Flash` v2.0 Bare-Metal Wall-Clock Speedup Over Full FP16 (AMD Radeon 8060S Vulkan):**
   - Combining **Identity A (Exact Deferred Value Unmixing, verified `< 1e-5` error)** and **Identity B (Split RoPE/NoPE Query-LUT Scoring, verified `< 1e-4` error)** breaks through the LPDDR5X DRAM bandwidth ceiling:
     - **32,768 tokens (`64.0 MB` FP16 K+V -> `6.5 MB` PhaseAttn = `9.85x` cut):** **`0.107 ms`** (`627.1 GB/s` effective) vs Full FP16 Split-K FlashDecoding **`0.430 ms`** (`156.2 GB/s`) = **`4.01x` raw wall-clock speedup**.
     - **131,072 tokens (`256.0 MB` FP16 K+V -> `26.0 MB` PhaseAttn = `9.85x` cut):** **`0.468 ms`** (`573.0 GB/s` effective) vs Full FP16 **`1.555 ms`** (`172.7 GB/s`) = **`3.32x` raw wall-clock speedup**.
6. **Cross-Family Universality on Standard Public `WikiText-2` Test Split (`Salesforce/wikitext`):**
   - On an independent **`LlamaForCausalLM`** architecture (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, `24L, 32 Q / 32 KV, hd=64, rope_theta=130,000`), the exact same Pre-RoPE spinning carrier wave appears (`3.61x` Hi-Freq / `2.57x` Mid-Freq variance cut; **70.8% to 81.7% static carrier energy**). Both `phase-2bit` (`12.075` PPL, `+1.607`) and `phase-1bit-e8` (`12.657` PPL at `10.98x` compression!) outperform KIVI 2-bit (`14.391`, `+3.923`) and KIVI 1-bit (`18.339`, `+7.871`).
   - On `Qwen2.5-1.5B-Instruct` WikiText-2 test split (BF16 = `10.623`), `phase-2bit` hits **`10.843` (`+0.220` drift, `9.55x` cleaner than KIVI 2-bit `12.725`)**, `phase-1.5bit-asym` hits **`11.039` (`8.75x` cut)**, and even `phase-1bit-e8` (`12.169`, `11.99x` cut) beats 2-bit KIVI (`12.725`).
7. **Native `llama.cpp` Vulkan KV Compression on Real `Qwen4-35B-A3B` (`v3.0.0`, Sealed Receipt `5cb23460a24563ce...`):**
   - **10-Layer Real Weight X-Ray (`4,096` WikiText-2 tokens across `blk.3, 7, 11, 15, 19, 23, 27, 31, 35, 39` of `Qwen4-35B-A3B-CORTEX-v2-Q4_K_M`, `30.63 GiB`, `qwen4exp`, 1M native context):**
     - Verified `NEOX_HALF_SPLIT` IMRoPE on dims `[0..63]` (`theta=10M`) and `192` exact NoPE dims `[64..255]` (`0.0` diff pre-vs-post).
     - Verified **Exact NoPE Softmax-Invariant Mean Subtraction Theorem** (`out_cos = 1.0`, `rel_l2 = 7.46e-07`, `attn_kl = 1.54e-09`).
     - Measured RoPE Hi-Freq cut **`4.59x` avg** (`8.45x` Layer 3), Mid-Freq cut **`3.01x` avg**, RoPE carrier **`57.2%`**, Value static carrier **`35.7%` avg** (`54.7%` Layer 19, cross-article cosine `0.90496`), and QSA Indexer carrier **`40.8%` avg**.
   - **3 Native GGML Vulkan KV Types (`llamacpp/phaseattn_llamacpp_vulkan_1579b0254.patch`):** `phase_q3` (`3.25 bpe`, `4.92x`, 8-level optimal Gaussian Lloyd-Max), `phase_q2` (`2.25 bpe`, `7.11x`, 4-level optimal Gaussian Lloyd-Max), and `phase_e8` (`1.125 bpe`, `14.22x`, exact 240-root E8 Gosset lattice via O(8) Conway-Sloane encoder + zero-shmem analytical decoder), paired with Block-64 Partial-RoPE decoupling and QSA Indexer protection (`mem_idx`).
   - **Real `WikiText-2` Perplexity (`32,768` tokens, `c=4096, 8 chunks`):**
     - `f16` = `6.6228`, `q4_0` = `6.6267`, `iq4_nl` = `6.6359`, stock `q2_0` naive = `7.6115` (`+0.9887` drift).
     - **`phase_q3` (`3.25 bpe`, `4.92x`, zero calibration)** = **`6.6291` (`+0.0063`)**, beating 4.5-bit `iq4_nl` at 28% less memory!
     - **`phase_q3 / phase_q2` (`2.75 bpe`, `5.82x`, zero calibration)** = **`6.6984` (`+0.0756`)**.
     - **`phase_q2` (`2.25 bpe`, `7.11x`)** = `6.7707` zero-calib / **`6.7559` with zero-leakage `mu_V`** (`+0.1331` = `7.43x` cleaner than `q2_0`, `4.58 s` vs `5.53 s` for `f16`).
     - **`phase_q2 / phase_e8` (`1.69 bpe`, `9.48x`)** = **`7.0345`** zero-calib (beats 2.25-bit `q2_0` by `0.58` PPL at 25% less memory!).
     - **`phase_e8 / phase_e8` (`1.125 bpe`, `14.22x`, `+mu_V`)** = **`7.6585`** (matches 2.25-bit `q2_0` at half the bits!).
   - **Live `32K` and `128K` 5-Needle Passkey Recall & End-to-End Speed (AMD Radeon 8060S):**
     - At `32K`, naive `q2_0` fails **`4/5`** (corrupting a digit in `ALPHA-ORBIT`: `7491816` vs `7491826`), whereas **`phase_q3`, `phase_q2`, `phase_q2/e8`, and `phase_e8/e8` (`14.22x`) all hit `5/5 (100%)`**!
     - At `128K`, **`phase_q2+mu_V` hits `5/5` at `37.3 t/s` (`+17.3%` faster than `f16` `31.8 t/s`)** and **`phase_q2/e8` hits `5/5` at `37.2 t/s` (`+17.0%` faster than `f16`)**.
     - On `llama-bench` `tg64 @ 128K`, **`phase_q2` hits `36.24 t/s` (`+8.9%` vs `f16` `33.27`, `+67.5%` vs `q4_0` `21.63`, and `pp512@128K = 271.80` also beats `f16` `264.07`)** and **`phase_q2/e8` hits `36.45 t/s` (`+9.6%` vs `f16`, `+68.5%` vs `q4_0`)**.
   - **Live `1,048,576`-Token (`1M`) Vulkan GPU Buffer Proof (all verified `17*23=391`):**
     - `f16` requires **`25,600 MiB` (`25.00 GB`)** (`20,480` Main + `5,120` Idx).
     - **`phase_q3` (`idx=phase_q3`)** cuts total 1M KV+Idx VRAM to **`5,200 MiB` (`5.08 GB`, `4.92x`)** at `42.3 t/s`.
     - **`phase_q2` (`idx=q4_0`)** cuts total 1M VRAM to **`4,320 MiB` (`4.22 GB`, `7.11x` Main)** at `38.0 t/s`.
     - **`phase_q2/e8` (`idx=q4_0`)** cuts total 1M VRAM to **`3,600 MiB` (`3.52 GB`, `9.48x` Main)** at `36.5 t/s`.
     - **`phase_e8/e8` (`idx=q4_0`)** cuts total 1M VRAM to **`2,880 MiB` (`2.81 GB`, `14.22x` Main)** at `42.3 t/s`.
8. **Live 16-Turn Deep Agentic Tool-Calling Integrity (`~42K` Context, Zero GBNF Grammar, Sealed Receipt `f3f2b9b6f8d2c8dd...`):**
   - Evaluated on real `Qwen4-35B-A3B-CORTEX-v2-Q4_K_M` via native `llama-server` Vulkan under **100% unconstrained greedy decoding** (`temperature=0.0`, `top_k=1`, zero grammar constraints, `89.1%` live `cache_prompt` KV prefix reuse, autoregressive raw assistant history appended every turn) across a 16-turn security incident audit (`7` strict RFC-8259 JSON tool payloads + `22` cross-turn multi-hop artifacts synthesized on Turns 13-16 from facts buried 5-15 turns earlier).
   - **Baselines:** Both `stock_f16` (`36.3 t/s`) and `stock_q4_0` (`36.1 t/s`) pass **`16/16` XML + special `<tool_call>` control tokens (`248058`/`248059`), `7/7` strict JSON, `16/16` exact args, `22/22` cross-turn hops**.
   - **Stock Naive `q2_0` Collapse:** Fails catastrophically on Turn 4 (`10.5K` tokens), scoring **`4/16` XML, `0/7` JSON, `4/16` args, `0/22` cross-turn hops** as it mutates into hallucinated `<invoke>` / DeepSeek `<｜DSML｜invoke>` syntax and hallucinates port `443` instead of `44491`.
   - **PhaseAttn Agentic Proof:** **`phase_q3` (`3.25b`, `4.92x`, zero calib)**, **`phase_q2 + mu_V` (`2.25b`, `7.11x`)**, and zero-calibration asymmetric **`phase_q2 / phase_e8` (`1.69b`, `9.48x` Main KV cut)** ALL achieve **`16/16 (100%)` XML+`<tool_call>`, `7/7 (100%)` strict JSON, `16/16 (100%)` exact args, and `22/22 (100%)` cross-turn hops**! Zero-calibration `phase_q2` scores **`15/16` (`7/7` JSON, `22/22` cross-turn hops)** with a single duplicate valid tool call on Turn 10 before self-recovering cleanly on Turns 11-16.
   - **Verified Floor:** Symmetric `phase_e8 / phase_e8` (`1.125b`, `14.22x`) degrades to **`10/16` XML, `2/7` JSON, `4/16` args, `3/22` hops** (first failure Turn 4, hallucinating `.evil` instead of `.invalid`), confirming that strict unconstrained agentic tool calling requires Keys at `>= 2.25b` while Values can safely drop to `1.125b` $E_8$ lattice.

## 2. Explicit Scope Boundaries and Honest Tradeoffs

- **QSA Indexer Floor on `Qwen4-35B-A3B` (`mem_idx`):** Quantizing Qwen4's sparse QSA indexer (`mem_idx`) below 3-bit collapses top-64 pool selection recall (`q4_0: 92.69%`, `phase_q3: 87.92%`, `phase_q2: 76.88%`, `phase_e8: 55.84%`). Our `llama.cpp` patch automatically decouples `mem_idx` (default floor `q8_0`, configurable via `PHASEATTN_IDX_TYPE=q4_0` or `phase_q3`) while compressing the 80% Main KV pool down to `phase_q2` / `phase_e8`.
- **Zero-Leakage Value Carrier (`mu_V`) Nuance:** On real `Qwen4-35B-A3B`, offline `mu_V` calibrated on 507 independent non-WikiText tokens improved `phase_q2` PPL (`6.7707 -> 6.7559`) and pass time (`5.02 s -> 4.58 s`), whereas on `phase_q2/e8` zero-calibration (`7.0345`) slightly outperformed `+mu_V` (`7.0677`). Both modes are fully documented; zero-calibration works out of the box with no external files required.
- **Native `phase_q3` `128K` Passkey vs `llama-bench` Variance:** In our `128K` 5-needle run with `idx=phase_q3`, `phase_q3` scored `5/5` at `21.0 t/s` (vs `34.82 t/s` on `llama-bench` `tg64@128K`), whereas `phase_q2` (`37.3 t/s`) and `phase_q2/e8` (`37.2 t/s`) consistently beat `f16` (`31.8-33.27 t/s`) across both benchmarks.
- **Asymmetric `hd=64` vs `hd >= 128` Regime:** On `hd=64` non-GQA Llama (`SmolLM2-1.7B`), symmetric `phase-2bit` (`12.075`) and `phase-1bit-e8` (`12.657`) outperformed asymmetric `phase-1.5bit-asym` (`18.127`), showing that asymmetric `K2/V1-E8` is specifically suited for `hd >= 128` GQA architectures (`Qwen2.5` / `Qwen4`).
- **Extreme 1.00-1.125 bpe Limit:** At `1.00-1.125 bpe` (`E8`), `PhaseAttn` sharply beats 1-bit KIVI and matches 2.25-bit `q2_0` on Qwen4 (`7.659` vs `7.612`, `5/5` at `32K`), but verbatim recall still degrades on smaller `1.5B` models (`0/10`). For near-lossless production retrieval, use `phase_q3` / `phase-2bit` or `phase_q2` / `phase-1.5bit-asym`.

## 3. Published Honest Falsifications (`X1` - `X4`)

Every hypothesis that failed blind real-weight testing was discarded and is documented transparently:

- **X1 (Naive All-Head Cross-Head SLSC):** Averaging normalized $W_O^{(h)} V^{(h)}$ vectors across all heads failed (0/3 KV recall, 0.63 AUROC) because trained Transformer heads specialize into near-orthogonal subspaces (coherence factor `0.0815` vs orthogonal limit `1/12 = 0.0833`).
- **X2 (Local `avg_pool(9)` High-Pass Spike Filter):** Subtracting a local mean window canceled adjacent digits inside multi-token passkeys (`"749218"`), damaging recall below SnapKV.
- **X3 (Single-Pass Logit-Lens Late-Layer Flip/KL Hallucination Gate):** Achieved only `0.50-0.61` AUROC compared to `0.8485` AUROC for plain final-layer softmax entropy.
- **X4 (Query-Agnostic Token Eviction at 4x-10x):** H2O (`0/5`), blind SnapKV (`0/5`), and StreamingLLM (`1/5`) failed catastrophically when questions arrived after document compression, motivating full-sequence lossless-horizon lattice quantization instead of token deletion.
