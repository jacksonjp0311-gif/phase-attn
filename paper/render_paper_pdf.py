"""Render the balanced 4-page University / NeurIPS-style PhaseAttn v3.0 Technical Paper PDF via Edge headless."""

from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "paper" / "phaseattn_paper.pdf"
TMP_HTML = ROOT / "paper" / "_paper_render.html"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def svg_data_uri(rel_path: str) -> str:
    raw = (ROOT / rel_path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def build_html() -> str:
    fig_arch = svg_data_uri("assets/architecture.svg")
    fig_math = svg_data_uri("assets/phaseattn-math.svg")
    fig_proof = svg_data_uri("assets/showcase/phaseattn_proof_card.svg")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>PhaseAttn v3.0 Technical Paper</title>
<style>
  @page {{
    size: letter;
    margin: 0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #141114;
    font-size: 8.05pt;
    line-height: 1.31;
    margin: 0;
    padding: 0;
  }}
  .page {{
    width: 8.5in;
    height: 11.0in;
    padding: 0.40in 0.46in 0.36in 0.46in;
    page-break-after: always;
    position: relative;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .page:last-child {{ page-break-after: auto; }}
  .title-banner {{
    background: linear-gradient(135deg, #070206 0%, #19050e 65%, #0c0308 100%);
    color: #f8f3f5;
    padding: 11px 15px 9px;
    border-radius: 8px;
    border-left: 5px solid #ff1e42;
    margin-bottom: 7px;
  }}
  .venue {{
    font-family: Consolas, monospace;
    font-size: 7.0pt;
    letter-spacing: 0.7px;
    color: #ff6b82;
    text-transform: uppercase;
    margin-bottom: 3px;
  }}
  h1 {{
    font-size: 13.8pt;
    line-height: 1.15;
    margin: 0 0 4px;
    font-weight: 800;
    color: #ffffff;
  }}
  .authors {{
    font-size: 7.9pt;
    color: #dcc8cf;
  }}
  .authors span {{ color: #ff7c91; font-family: Consolas, monospace; font-size: 7.2pt; }}
  .abstract-box {{
    background: #faf5f7;
    border: 1px solid #e7cfd6;
    border-left: 3.5px solid #d61335;
    border-radius: 5px;
    padding: 6.5px 9.5px;
    margin-bottom: 7px;
    font-size: 7.75pt;
    line-height: 1.29;
  }}
  .abstract-box strong.abs-h {{
    font-family: Consolas, monospace;
    color: #b80b2a;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    font-size: 7.4pt;
  }}
  .cols {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 13px;
    align-items: start;
  }}
  .cols > div {{
    min-width: 0;
  }}
  h2 {{
    font-size: 9.4pt;
    color: #a60a26;
    border-bottom: 1.3px solid #e7cfd6;
    padding-bottom: 2px;
    margin: 5.5px 0 4px;
    letter-spacing: 0.2px;
  }}
  h3 {{
    font-size: 8.3pt;
    color: #1f1419;
    margin: 4.5px 0 3px;
  }}
  p {{ margin: 0 0 4.2px; text-align: justify; }}
  .eq {{
    font-family: Consolas, monospace;
    font-size: 7.15pt;
    background: #14060c;
    color: #ffe8ed;
    padding: 4.5px 7px;
    border-radius: 5px;
    border-left: 3px solid #ff1e42;
    margin: 3.5px 0 4.5px;
    line-height: 1.32;
    white-space: pre-wrap;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.0pt;
    margin: 3.5px 0 5.5px;
  }}
  th, td {{
    border: 1px solid #e2ccd3;
    padding: 2.5px 4.0px;
    text-align: left;
  }}
  th {{
    background: #16050d;
    color: #ffffff;
    font-family: Consolas, monospace;
    font-size: 6.6pt;
  }}
  tr.hi td {{
    background: #fff0f3;
    font-weight: 700;
    color: #8f0620;
  }}
  .fig {{
    margin: 4.5px 0 6px;
    border: 1px solid #d9bec7;
    border-radius: 6px;
    overflow: hidden;
    background: #070206;
  }}
  .fig img {{
    display: block;
    width: 100%;
    max-height: 2.55in;
    object-fit: contain;
    background: #060205;
  }}
  .fig.compact img {{
    max-height: 2.15in;
  }}
  .fig-cap {{
    background: #f9f3f5;
    color: #2b2126;
    font-size: 7.0pt;
    padding: 3.5px 7px;
    border-top: 1px solid #e2ccd3;
  }}
  .fig-cap strong {{ color: #a60a26; }}
  ul {{ margin: 2px 0 4.5px 14px; padding: 0; }}
  li {{ margin-bottom: 2.4px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    margin: 3.5px 0 6.5px;
  }}
  .kpi-box {{
    background: #11040a;
    color: #ffffff;
    border-radius: 6px;
    border-top: 2.5px solid #ff1e42;
    padding: 5px 6px;
    text-align: center;
  }}
  .kpi-box .lbl {{ font-family: Consolas, monospace; font-size: 6.3pt; color: #c7a6b0; text-transform: uppercase; }}
  .kpi-box .val {{ font-family: Consolas, monospace; font-size: 10.4pt; font-weight: 800; color: #ff6982; margin: 1px 0; }}
  .kpi-box .sub {{ font-size: 6.35pt; color: #e7d8dd; }}
  .code-block {{
    font-family: Consolas, monospace;
    font-size: 6.7pt;
    background: #11050b;
    color: #f9e4e9;
    padding: 5px 7px;
    border-radius: 6px;
    border: 1px solid #4a1426;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    line-height: 1.28;
    margin: 3.5px 0 4.5px;
  }}
  .pfoot {{
    margin-top: auto;
    padding-top: 4px;
    border-top: 1px solid #e7cfd6;
    display: flex;
    justify-content: space-between;
    font-family: Consolas, monospace;
    font-size: 6.8pt;
    color: #7d6770;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page">
  <div class="title-banner">
    <div class="venue">PhaseAttn Technical Report v3.0.0 | Native llama.cpp Vulkan on Real Qwen4-35B-A3B (128K +17.3% vs FP16, 1M Context)</div>
    <h1>PhaseAttn: Co-Rotating Pre-RoPE Gauge Framing &amp; Spherical Lattice KV Compression for Native 1M-Context LLMs</h1>
    <div class="authors">James Jackson &nbsp;|&nbsp; <span>github.com/jacksonjp0311-gif/phase-attn</span> &nbsp;|&nbsp; <span>Live WebGPU: jacksonjp0311-gif.github.io/phase-attn</span></div>
  </div>

  <div class="abstract-box">
    <strong class="abs-h">Abstract.</strong> Autoregressive long-context inference in Rotary Position Embedding (RoPE) Transformers is bottlenecked by KV-cache capacity and DRAM bandwidth. Across three independent open-weight families: real <strong>Qwen4-35B-A3B</strong> (<code>qwen4exp</code> hybrid 30 SSM + 10 QSA full-attn, <code>hd=256</code>, 1M native ctx), <strong>Qwen2.5-1.5B/7B</strong>, and <strong>LlamaForCausalLM</strong> (<code>SmolLM2-1.7B</code>, <code>hd=64</code>), we prove a universal geometric law: <strong>57% to 81.7% of total RoPE Key energy is a stationary Pre-RoPE complex carrier wave</strong> whose spin inflates Post-RoPE variance by up to <strong>4.59x avg (8.45x peak on Qwen4 Layer 3)</strong>. We present <strong>PhaseAttn v3.0</strong>, combining Co-Rotating Pre-RoPE Gauge unwinding, the Exact NoPE Softmax-Invariant Mean Subtraction Theorem (<code>cos=1.0, rel_l2=7.46e-7</code>), water-filling + static <code>||W_O||</code> equalization, spherical lattice VQ (<code>VQ4D-256</code>, <code>E8-256</code>), and three native zero-shmem <code>llama.cpp</code> Vulkan KV formats: <code>phase_q3</code> (3.25b, 4.92x), <code>phase_q2</code> (2.25b, 7.11x), and analytical Conway-Sloane <code>phase_e8</code> (1.125b, 14.22x) with automatic QSA Indexer protection. Live on an <strong>AMD Radeon 8060S</strong> running real <strong>Qwen4-35B-A3B (30.63 GiB)</strong>, zero-calib <code>phase_q3</code> hits <strong>6.6291 vs 6.6228 FP16</strong> on 32,768-token WikiText-2 (beating 4.5b <code>iq4_nl</code>), <code>phase_q2</code> and <code>phase_q2/e8</code> hit <strong>5/5 (100%) recall at 128K at 37.3 t/s (+17.3% faster than FP16 31.8 t/s!)</strong>, and live <strong>1,048,576-token (1M)</strong> KV+Indexer VRAM drops from <strong>25.00 GB -&gt; 2.81 to 5.08 GB</strong>. Bare-metal <code>PhaseAttn-Flash v2.0</code> beats Full FP16 by <strong>4.01x at 32K</strong> and <strong>3.32x at 128K</strong>.
  </div>

  <div class="kpi-row">
    <div class="kpi-box"><div class="lbl">Qwen4 128K Recall</div><div class="val">5/5 (+17.3%)</div><div class="sub">37.3 t/s phase_q2 vs 31.8 FP16</div></div>
    <div class="kpi-box"><div class="lbl">Qwen4 1M KV VRAM</div><div class="val">2.8 - 5.1 GB</div><div class="sub">Down from 25.00 GB FP16</div></div>
    <div class="kpi-box"><div class="lbl">Qwen4 3.25b WT-2</div><div class="val">6.629 vs 6.623</div><div class="sub">Beats 4.5b iq4_nl (-28% RAM)</div></div>
    <div class="kpi-box"><div class="lbl">Flash v2 vs FP16</div><div class="val">4.01x / 3.32x</div><div class="sub">627 GB/s eff @ 32K (9.85x cut)</div></div>
  </div>

  <div class="cols">
    <div>
      <h2>1. Introduction &amp; The Post-RoPE Frame Paradox</h2>
      <p>Serving modern LLMs over 128K to 1M token contexts pushes KV-cache memory beyond model weights (<code>25.00 GB</code> in FP16 for <code>Qwen4-35B-A3B</code> at 1M tokens). Existing zero-retraining mitigations split into token-eviction methods (StreamingLLM, H2O, SnapKV), which collapse to 0/5 - 1/5 query-agnostic recall when documents are compressed before questions arrive (Falsification X4), and Post-RoPE scalar quantization (KIVI, stock <code>q2_0</code>), which degrades sharply at 1.0 to 2.25 bpe.</p>
      <p>Inspecting real split-half RoPE Keys reveals the root cause: each RoPE pair z_m(t) = K_m(t) + i K_{{m+r/2}}(t) rotates a strong static Pre-RoPE bias mu_m by exp(i theta_m t). Quantizing this spinning orbit wastes dynamic range on known positional rotation, stretching bounding boxes and inflating variance by 3.6x to 8.45x before any semantic signal is encoded.</p>

      <h2>2. Law 1: Co-Rotating Pre-RoPE Gauge &amp; NoPE Invariance</h2>
      <p>Unwinding split-half RoPE separates the stationary complex carrier wave from zero-mean semantic modulation:</p>
      <div class="eq">z_pre(t, m) = exp(-i * theta_m * t) * z_post(t, m)
mu_pre(m)   = E_t[z_pre(t, m)]     (FP16, &lt; 0.02 bpe)
delta_z(t)  = z_pre(t, m) - mu_pre(m)</div>
      <p><strong>Exact NoPE Softmax-Invariant Mean Subtraction Theorem:</strong> On Partial-RoPE models like <code>Qwen4-35B-A3B</code> (64 IMRoPE + 192 NoPE), subtracting any constant mean mu_NoPE across keys shifts all logits by a token-independent scalar Q_NoPE . mu_NoPE that cancels identically inside <code>softmax</code>. Verified on real Qwen4 Layer 3-39 tensors: <code>out_cos = 1.00000000</code>, <code>rel_l2 = 7.46e-07</code>, <code>attn_kl = 1.54e-09</code>.</p>
    </div>

    <div>
      <h2>2.1 Real-Weight 3-Family Spectral X-Ray Proof</h2>
      <p>Table 1 proves the exact same spinning carrier physics across <code>Qwen4-35B-A3B</code> (4,096 WikiText-2 tokens across all 10 full-attention layers), <code>Qwen2.5-7B</code> (33K live GPU), <code>Qwen2.5-1.5B</code>, and independent <code>Llama</code>:</p>
      <table>
        <thead><tr><th>Model (Real Open Weights)</th><th>Band / Tensor</th><th>Var Cut</th><th>Carrier</th></tr></thead>
        <tbody>
          <tr class="hi"><td>Qwen4-35B (10L, hd=256)</td><td>RoPE Hi [0..63]</td><td>4.59x (8.45x L3)</td><td>57.2%</td></tr>
          <tr><td>Qwen4-35B (10L, hd=256)</td><td>RoPE Mid / Val V</td><td>3.01x / cos 0.905</td><td>35.7% (54.7% L19)</td></tr>
          <tr><td>Qwen4-35B (10L, QSA)</td><td>Indexer (128-d)</td><td>Protect &gt;= 3.25b</td><td>40.8%</td></tr>
          <tr class="hi"><td>Qwen2.5-7B (33K GPU)</td><td>Hi / Mid RoPE</td><td>4.14x / 3.86x</td><td>72.5%</td></tr>
          <tr><td>Qwen2.5-1.5B (28L)</td><td>Hi / Mid RoPE</td><td>4.01x / 1.88x</td><td>70.6%</td></tr>
          <tr class="hi"><td>Llama (SmolLM2, hd=64)</td><td>Hi / Mid RoPE</td><td>3.61x / 2.57x</td><td>70.8% - 81.7%</td></tr>
        </tbody>
      </table>

      <h2>2.2 Law 2: Water-Filling, Static ||W_O||, &amp; Identity A/B</h2>
      <p>Keys undergo spectral water-filling w_K = sigma_K^(-0.25); Values undergo static output-projection column equalization w_V = ||W_O[:, c]||_2 (0.0 ms runtime cost), followed by orthogonal Randomized Hadamard mixing (RH128) into isotropic N(0, I_d):</p>
      <div class="eq">U_K = ((K_pre - mu_K) * sigma_K^-0.25) @ RH128
U_V = ((V     - mu_V) * ||W_O[:, c]||) @ RH128</div>
      <p><strong>Identity A (Deferred Value Unmixing):</strong> Because softmax weights sum to 1, both inverse RH128 and Value carrier restoration (<code>out += mu_V</code>) factor outside the T-token sum, cutting 99.999% of Value ALU. <strong>Identity B (Query-LUT):</strong> Precomputes a 48x256 NoPE Query-Codebook table for zero-FWHT, zero-trig scoring.</p>
    </div>
  </div>
  <div class="pfoot"><span>PhaseAttn Technical Paper v3.0.0</span><span>Page 1 of 4</span></div>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page">
  <h2>3. Laws 3 &amp; 4: Spherical Lattice VQ, Native llama.cpp Vulkan Kernels, &amp; QSA Protection</h2>
  <div class="fig compact">
    <img src="{fig_arch}" alt="PhaseAttn Architecture" />
    <div class="fig-cap"><strong>Figure 1.</strong> End-to-end PhaseAttn KV-cache architecture. Keys unwind into the Co-Rotating Pre-RoPE Gauge frame (or Block-64 decoupled RoPE/NoPE in llama.cpp); Values undergo static ||W_O|| / carrier centering; residuals pack onto optimal Gaussian or 4D / E8 spherical lattices.</div>
  </div>

  <div class="cols">
    <div>
      <h3>Law 3: Native llama.cpp Vulkan &amp; Spherical Lattices</h3>
      <p>We ship two complementary backends with zero retraining and zero calibration data required:</p>
      <ul>
        <li><strong>Native <code>llama.cpp</code> Vulkan (23-file patch, 0 shmem):</strong>
          <code>phase_q3</code> (QK=64, 26 B = <strong>3.25 bpe, 4.92x</strong>, 8-level optimal Gaussian Lloyd-Max + LSQ scale);
          <code>phase_q2</code> (QK=64, 18 B = <strong>2.25 bpe, 7.11x</strong>, 4-level optimal Gaussian Lloyd-Max + LSQ scale);
          <code>phase_e8</code> (QK=128, 18 B = <strong>1.125 bpe, 14.22x</strong>, exact 240-root E8 Gosset 8D lattice via O(8) Conway-Sloane encoder + zero-shmem analytical decoder).</li>
        <li><strong>Drop-In PyTorch / WebGPU:</strong> <code>VQ4D-256</code> (2.00b, <strong>+0.75 dB</strong>), <code>VQ4D-64</code> (1.50b), and <code>E8-256</code> (1.00b, <strong>+0.58 dB</strong>).</li>
      </ul>
      <p><strong>Block-64 Partial-RoPE Decoupling:</strong> Setting QK=64 on <code>phase_q3/q2</code> isolates Qwen4's 64 IMRoPE dims in block 0 and 192 NoPE dims in blocks 1-3, preventing RoPE outliers from corrupting NoPE scales.</p>
    </div>
    <div>
      <h3>Law 4: Asymmetric R_K &gt; R_V &amp; QSA Indexer Protection</h3>
      <p>Keys sit inside exponential <code>softmax(QK^T / sqrt(d))</code> while Values sit linearly outside it. Allocating higher precision to Keys (<code>phase_q2 / phase_e8</code> in <code>llama.cpp</code>; <code>K2.0 / V1.0-E8</code> in PyTorch) yields 9.5x compression with 100% passkey recall, while reversing the split collapses to 0/10 recall.</p>
      <p><strong>QSA Indexer Floor Discovery:</strong> On real <code>Qwen4-35B-A3B</code>, quantizing the sparse QSA indexer (<code>mem_idx</code>) below 3-bit drops top-64 pool recall (<code>q4_0: 92.7%</code>, <code>phase_q3: 87.9%</code>, <code>phase_q2: 76.9%</code>, <code>phase_e8: 55.8%</code>). Our patch protects <code>mem_idx</code> automatically while compressing 80% of KV VRAM up to 14.22x.</p>
      <div class="code-block"># Native Qwen4-35B 1M Context in 4.22 GB KV (+17.3% vs FP16 @ 128K):
PHASEATTN_IDX_TYPE=q4_0 llama-cli -m Qwen4-35B-Q4_K_M.gguf \\
  -c 1048576 -fa on -ctk phase_q2 -ctv phase_q2 -ngl 99
# Or Drop-in HuggingFace (3 lines):
cache = PhaseAttnCache.from_model(model, preset="phase-2bit")</div>
    </div>
  </div>

  <div class="fig compact">
    <img src="{fig_math}" alt="PhaseAttn Mathematical Proof" />
    <div class="fig-cap"><strong>Figure 2.</strong> Left: Real Qwen Pre-RoPE Gauge variance reduction across RoPE bands. Top right: Universal N(0, I) sphere-packing distortion gains for Polar2D-16, VQ4D-256 (+0.75 dB), and E8-256 Gosset (+0.58 dB). Bottom right: Controlled proof of the Asymmetric Key-Dominance Law at exact 1.25 bpe budget.</div>
  </div>
  <div class="pfoot"><span>PhaseAttn Technical Paper v3.0.0</span><span>Page 2 of 4</span></div>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page">
  <h2>4. Real Qwen4-35B-A3B Native llama.cpp Vulkan Verification (WikiText-2, 128K, &amp; 1M)</h2>
  <p>Measured live on <strong>AMD Radeon 8060S (Vulkan 1.4, RDNA 3.5, 64 GB unified VRAM)</strong> running unmodified <code>Qwen4-35B-A3B-CORTEX-v2-Q4_K_M</code> (30.63 GiB). Zero-leakage <code>mu_V</code> (20,608 B) was calibrated on 507 independent non-WikiText tokens. Every 1M-context allocation ran end-to-end (<code>rc=0</code>, verified <code>17*23=391</code>).</p>

  <div class="fig">
    <img src="{fig_proof}" alt="PhaseAttn v3.0 Multi-Scale Proof Card" />
    <div class="fig-cap"><strong>Figure 3.</strong> Master v3.0 proof card: (1) Real Qwen4-35B-A3B native llama.cpp Vulkan WikiText-2, 128K 5-needle recall (+17.3% faster than FP16), and live 1M-token VRAM cuts (25.0 GB -&gt; 2.81-5.08 GB); (2) Drop-in 33K GPU &amp; Llama/Qwen WikiText-2; (3) PhaseAttn-Flash v2.0 4.01x bare-metal speedup.</div>
  </div>

  <div class="cols">
    <div>
      <h3>4.1 Real Qwen4-35B Native Vulkan (WT-2, 128K, 1M)</h3>
      <table>
        <thead><tr><th>Method (-ctk/-ctv)</th><th>BPE (Cut)</th><th>WT-2 PPL</th><th>32K/128K</th><th>128K Spd</th><th>1M VRAM</th></tr></thead>
        <tbody>
          <tr><td>Stock f16</td><td>16.0 (1.0x)</td><td>6.6228</td><td>5/5 / 5/5</td><td>31.8 t/s</td><td>25.00 GB</td></tr>
          <tr><td>Stock q4_0 / iq4</td><td>4.50 (3.6x)</td><td>6.627/6.636</td><td>5/5 / -</td><td>21.6* t/s</td><td>7.03 GB</td></tr>
          <tr><td>Stock q2_0 naive</td><td>2.25 (7.1x)</td><td>7.6115</td><td>4/5 FAIL</td><td>-</td><td>-</td></tr>
          <tr class="hi"><td>phase_q3 (0-cal)</td><td>3.25 (4.9x)</td><td>6.6291</td><td>5/5 / 5/5</td><td>34.8* t/s</td><td>5.08 GB</td></tr>
          <tr><td>phase_q3/q2 (0c)</td><td>2.75 (5.8x)</td><td>6.6984</td><td>-</td><td>-</td><td>-</td></tr>
          <tr class="hi"><td>phase_q2 (+mu_V)</td><td>2.25 (7.1x)</td><td>6.7559</td><td>5/5 / 5/5</td><td>37.3 t/s</td><td>4.22 GB</td></tr>
          <tr class="hi"><td>phase_q2/e8 (0c)</td><td>1.69 (9.5x)</td><td>7.0345</td><td>5/5 / 5/5</td><td>37.2 t/s</td><td>3.52 GB</td></tr>
          <tr class="hi"><td>phase_e8 (+mu_V)</td><td>1.13 (14.2x)</td><td>7.6585</td><td>5/5 / -</td><td>42.3** t/s</td><td>2.81 GB</td></tr>
        </tbody>
      </table>
      <p><strong>Key Result:</strong> Zero-calib <code>phase_q3</code> beats 4.5-bit <code>iq4_nl</code> at 28% less memory. At 128K, <code>phase_q2</code> (+17.3%) &amp; <code>phase_q2/e8</code> (+17.0%) beat FP16 live (and beat <code>q4_0</code> by +68.5% on <code>llama-bench tg64*</code>; <code>**</code> = live 1M gen speed). Naive <code>q2_0</code> corrupts passkey digits at 32K where <code>phase_e8</code> (14.22x) scores 5/5.</p>
    </div>

    <div>
      <h3>4.2 Live GPU Qwen2.5-7B (4K -&gt; 33K Tokens)</h3>
      <table>
        <thead><tr><th>Ctx (Mid Cut)</th><th>Method</th><th>VRAM (Cut)</th><th>Recall</th><th>NLL</th><th>PPL</th></tr></thead>
        <tbody>
          <tr><td>4.4K (2.29x)</td><td>KIVI 2-bit</td><td>33M (7.3x)</td><td>0/10</td><td>6.808</td><td>18.00</td></tr>
          <tr class="hi"><td>4.4K (2.29x)</td><td>Phase 2.0b</td><td>33M (7.3x)</td><td>10/10</td><td>0.015</td><td>11.10</td></tr>
          <tr class="hi"><td>4.4K (2.29x)</td><td>Phase 1.5b</td><td>25M (9.4x)</td><td>10/10</td><td>0.006</td><td>11.82</td></tr>
          <tr><td>8.5K (2.67x)</td><td>KIVI 2-bit</td><td>62M (7.4x)</td><td>1/10</td><td>3.646</td><td>92.94</td></tr>
          <tr class="hi"><td>8.5K (2.67x)</td><td>Phase 2.0b</td><td>62M (7.4x)</td><td>10/10</td><td>0.041</td><td>11.21</td></tr>
          <tr><td>16.7K (3.19x)</td><td>KIVI 2-bit</td><td>122M (7.5x)</td><td>0/10</td><td>11.20</td><td>407.6</td></tr>
          <tr class="hi"><td>16.7K (3.19x)</td><td>Phase 1.5b</td><td>94M (9.7x)</td><td>10/10</td><td>0.017</td><td>12.02</td></tr>
          <tr><td>33.1K (3.86x)</td><td>BF16 Oracle</td><td>1809M (1x)</td><td>7/10</td><td>1.229</td><td>10.31</td></tr>
          <tr><td>33.1K (3.86x)</td><td>KIVI 2-bit</td><td>241M (7.5x)</td><td>0/10</td><td>8.062</td><td>20428</td></tr>
          <tr class="hi"><td>33.1K (3.86x)</td><td>Phase 2.0b</td><td>241M (7.5x)</td><td>10/10</td><td>0.497</td><td>11.14</td></tr>
          <tr class="hi"><td>33.1K (3.86x)</td><td>Phase 1.5b</td><td>185M (9.8x)</td><td>9/10</td><td>0.018</td><td>12.27</td></tr>
        </tbody>
      </table>
      <p><strong>Long-Context Gauge Amplification:</strong> Mid-Freq Gauge Cut rises 1.77x -&gt; 3.86x from 863 to 33,083 tokens while KIVI melts down to 20,428 PPL.</p>
    </div>
  </div>
  <div class="pfoot"><span>PhaseAttn Technical Paper v3.0.0</span><span>Page 3 of 4</span></div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page">
  <h2>5. PhaseAttn-Flash v2.0 Bare-Metal Speedup Over Full FP16 (Radeon 8060S Vulkan)</h2>
  <p>Combining <strong>Identity A (Exact Deferred Value Unmixing)</strong> and <strong>Identity B (Split RoPE/NoPE Query-LUT Scoring)</strong> in <code>shaders/wgsl/phase_attn_v2_flash.wgsl</code> shrinks 128K KV storage from 256 MB to 26 MB (fitting inside the 32 MB Infinity Cache) and beats Full FP16 Split-K FlashDecoding by <strong>3.32x to 4.01x in raw wall-clock latency</strong> (573-627 GB/s effective vs 156-173 GB/s FP16):</p>

  <table>
    <thead><tr><th>Full Fused Decode (hd=256, rope=64, 2 KV)</th><th>FP16 VRAM</th><th>PhaseAttn v2 (Cut)</th><th>FP16 ms (Achieved BW)</th><th>PhaseAttn v2 ms (Eff BW)</th><th>Wall Speedup</th></tr></thead>
    <tbody>
      <tr class="hi"><td>32,768 tokens (32K, 128 splits)</td><td>64.0 MB</td><td>6.5 MB (9.85x)</td><td>0.430 ms (156.2 GB/s)</td><td>0.107 ms (627.1 GB/s)</td><td>4.01x FASTER</td></tr>
      <tr class="hi"><td>131,072 tokens (128K, 256 splits)</td><td>256.0 MB</td><td>26.0 MB (9.85x)</td><td>1.555 ms (172.7 GB/s)</td><td>0.468 ms (573.0 GB/s)</td><td>3.32x FASTER</td></tr>
    </tbody>
  </table>

  <div class="cols">
    <div>
      <h2>6. Cross-Family WikiText-2 &amp; 1-Bit Ablations</h2>
      <table>
        <thead><tr><th>Model / Method</th><th>Phys (Cut)</th><th>WT-2 PPL</th><th>Delta / NLL</th></tr></thead>
        <tbody>
          <tr><td>Llama (SmolLM2) BF16</td><td>16.0b (1.0x)</td><td>10.468</td><td>+0.000</td></tr>
          <tr><td>Llama KIVI 2-bit / 1-bit</td><td>2.44 / 1.45</td><td>14.39 / 18.34</td><td>+3.92 / +7.87</td></tr>
          <tr class="hi"><td>Llama Phase 2.0b</td><td>2.44b (6.5x)</td><td>12.075</td><td>+1.607</td></tr>
          <tr class="hi"><td>Llama Phase 1.0b E8</td><td>1.46b (11x)</td><td>12.657</td><td>+2.189 (&gt;KIVI2)</td></tr>
          <tr><td>Qwen2.5-1.5B BF16</td><td>16.0b (1.0x)</td><td>10.623</td><td>+0.000</td></tr>
          <tr><td>Qwen2.5 KIVI 2-bit</td><td>2.32b (6.9x)</td><td>12.725</td><td>+2.102</td></tr>
          <tr class="hi"><td>Qwen2.5 Phase 2.0b</td><td>2.32b (6.9x)</td><td>10.843</td><td>+0.220 (9.6x)</td></tr>
          <tr class="hi"><td>Qwen2.5 Phase 1.5b / E8</td><td>1.83 / 1.33</td><td>11.04 / 12.17</td><td>+0.42 / +1.55</td></tr>
          <tr><td>Qwen2.5-7B KIVI 1-bit</td><td>1.49b (10.8x)</td><td>24.51</td><td>11.27 NLL (0/5)</td></tr>
          <tr class="hi"><td>Qwen2.5-7B Phase 1b E8</td><td>1.50b (10.7x)</td><td>11.04</td><td>0.425 (26.5x!)</td></tr>
        </tbody>
      </table>
      <p><strong>Universality Confirmed:</strong> Independent <code>LlamaForCausalLM</code> (<code>hd=64</code>) shows 3.61x Hi / 2.57x Mid variance cuts (82% carrier), and 1-bit <code>E8</code> beats 2-bit KIVI on both Llama and Qwen2.5. On Qwen2.5-1.5B (10-Ndl), <code>phase-1.5bit-asym</code> hits 10/10 recall using 21% less RAM than KIVI.</p>
    </div>

    <div>
      <h2>7. Published Honest Falsifications &amp; Scope Notes</h2>
      <ul>
        <li><strong>X1 (Cross-Head SLSC):</strong> Failed (0/3 recall, 0.63 AUROC); trained heads sit near-orthogonal (CF=0.0815 vs 1/12).</li>
        <li><strong>X2 (Local avg_pool(9) Spike):</strong> Erased adjacent passkey digits ("749218").</li>
        <li><strong>X3 (Logit-Lens Gate):</strong> 0.50-0.61 AUROC vs 0.8485 for plain softmax entropy.</li>
        <li><strong>X4 (Query-Agnostic Eviction):</strong> H2O (0/5), SnapKV-blind (0/5), StreamingLLM (1/5) lost buried facts permanently.</li>
        <li><strong>Transparent Scope Notes:</strong> (a) Qwen4 QSA <code>mem_idx</code> requires &gt;= 3.25b floor to protect sparse pool recall; (b) zero-calib <code>phase_q2/e8</code> (7.035) slightly beats <code>+mu_V</code> (7.068), while <code>+mu_V</code> helps <code>phase_q2</code> (6.771 -&gt; 6.756); (c) on <code>hd=64</code> MHA Llama, symmetric <code>phase-2bit</code> &amp; <code>E8</code> beat <code>1.5b-asym</code>.</li>
      </ul>

      <h2>8. Conclusion &amp; Reproducibility</h2>
      <p><code>PhaseAttn v3.0</code> proves across real <strong>Qwen4-35B-A3B</strong>, <code>Qwen2.5</code>, and <code>Llama</code> that Co-Rotating Pre-RoPE Gauge framing plus optimal Gaussian &amp; Conway-Sloane E8 lattices delivers <strong>1M-context 35B inference in 2.81-5.08 GB KV VRAM</strong>, <strong>+17.3% end-to-end speedup over FP16 at 128K</strong>, and <strong>4.01x bare-metal Flash speedup</strong>. All code, the 23-file <code>llama.cpp</code> patch, tests, and 5 SHA-256 receipts are MIT open-source.</p>
    </div>
  </div>

  <h2>9. Sealed Cross-Language SHA-256 Receipts &amp; Exact Verification Commands</h2>
  <p>Every table in this paper is backed by canonical SHA-256 JSON receipts independently verified by both Python (<code>python -m phase_attn.receipts</code>) and native Rust (<code>phaseattn-gpu verify-receipt</code>). Anyone can rebuild our native <code>llama.cpp</code> Vulkan binaries from upstream commit <code>1579b0254</code> and audit all five receipts directly:</p>
  <table>
    <thead><tr><th>Sealed Receipt File (<code>benchmarks/</code>)</th><th>Verified Hardware / Scope</th><th>SHA-256 Prefix (Py + Rust)</th></tr></thead>
    <tbody>
      <tr class="hi"><td><code>phaseattn_qwen4_35b_llamacpp_receipt.json</code></td><td>Real Qwen4-35B-A3B Native Vulkan: 10L X-Ray, WT-2, 32K/128K, 1M GPU</td><td><code>5cb23460a24563ce...</code></td></tr>
      <tr><td><code>phaseattn_radeon8060s_gpu_receipt.json</code></td><td>Radeon 8060S Flash v2 (4.01x @ 32K, 3.32x @ 128K) + WGSL Key-Score</td><td><code>ea4c20c7f56ed07f...</code></td></tr>
      <tr><td><code>phaseattn_qwen25_7b_32k_gpu_receipt.json</code></td><td>Live Radeon 8060S Qwen2.5-7B 4K -&gt; 33,083 tok (10/10 vs KIVI 20428)</td><td><code>56918b1a905f51db...</code></td></tr>
      <tr><td><code>phaseattn_cross_family_wikitext2_receipt.json</code></td><td>Cross-Family Public WikiText-2 (Llama SmolLM2-1.7B + Qwen2.5-1.5B)</td><td><code>a2fcfe84f18c4705...</code></td></tr>
      <tr><td><code>phaseattn_qwen25_model_receipt.json</code></td><td>Qwen2.5-1.5B (10-Needle) &amp; Qwen2.5-7B (1-Bit E8) Ablation Matrix</td><td><code>54c3ab16ca26d05b...</code></td></tr>
    </tbody>
  </table>
  <div class="code-block"># 1. Build Native PhaseAttn llama.cpp Vulkan (upstream commit 1579b0254):
git clone https://github.com/ggml-org/llama.cpp &amp;&amp; cd llama.cpp &amp;&amp; git checkout 1579b0254
git apply /path/to/phase-attn/llamacpp/phaseattn_llamacpp_vulkan_1579b0254.patch
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release &amp;&amp; cmake --build build --config Release -j

# 2. Verify all 10 Python unit tests + all 5 cross-language SHA-256 receipts (Python &amp; Rust):
pytest -v tests/test_phase_attn.py
python -m phase_attn.receipts benchmarks/*.json
./rust/target/release/phaseattn-gpu verify-receipt benchmarks/phaseattn_qwen4_35b_llamacpp_receipt.json</div>
  <div class="pfoot"><span>PhaseAttn Technical Paper v3.0.0 | MIT License | 5 SHA-256 Sealed Receipts</span><span>Page 4 of 4</span></div>
</div>

</body>
</html>
"""


def main() -> int:
    TMP_HTML.write_text(build_html(), encoding="utf-8")
    cmd = [
        str(EDGE),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        TMP_HTML.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    TMP_HTML.unlink(missing_ok=True)
    if res.returncode != 0 or not OUT_PDF.exists():
        print("PDF render failed:", res.stderr, file=sys.stderr)
        return 1
    print(f"Rendered {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
