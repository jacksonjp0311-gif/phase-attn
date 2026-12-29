"""Render the balanced 4-page University / NeurIPS-style PhaseAttn Technical Paper PDF via Edge headless."""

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
<title>PhaseAttn Technical Paper</title>
<style>
  @page {{
    size: letter;
    margin: 0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #141114;
    font-size: 8.15pt;
    line-height: 1.32;
    margin: 0;
    padding: 0;
  }}
  .page {{
    width: 8.5in;
    height: 11.0in;
    padding: 0.42in 0.48in 0.38in 0.48in;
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
    padding: 12px 16px 10px;
    border-radius: 8px;
    border-left: 5px solid #ff1e42;
    margin-bottom: 8px;
  }}
  .venue {{
    font-family: Consolas, monospace;
    font-size: 7.1pt;
    letter-spacing: 0.8px;
    color: #ff6b82;
    text-transform: uppercase;
    margin-bottom: 3px;
  }}
  h1 {{
    font-size: 14.2pt;
    line-height: 1.15;
    margin: 0 0 5px;
    font-weight: 800;
    color: #ffffff;
  }}
  .authors {{
    font-size: 8pt;
    color: #dcc8cf;
  }}
  .authors span {{ color: #ff7c91; font-family: Consolas, monospace; font-size: 7.3pt; }}
  .abstract-box {{
    background: #faf5f7;
    border: 1px solid #e7cfd6;
    border-left: 3.5px solid #d61335;
    border-radius: 5px;
    padding: 7px 10px;
    margin-bottom: 8px;
    font-size: 7.9pt;
    line-height: 1.3;
  }}
  .abstract-box strong.abs-h {{
    font-family: Consolas, monospace;
    color: #b80b2a;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    font-size: 7.6pt;
  }}
  .cols {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    align-items: start;
  }}
  h2 {{
    font-size: 9.6pt;
    color: #a60a26;
    border-bottom: 1.3px solid #e7cfd6;
    padding-bottom: 2px;
    margin: 6px 0 4px;
    letter-spacing: 0.2px;
  }}
  h3 {{
    font-size: 8.5pt;
    color: #1f1419;
    margin: 5px 0 3px;
  }}
  p {{ margin: 0 0 4.5px; text-align: justify; }}
  .eq {{
    font-family: Consolas, monospace;
    font-size: 7.3pt;
    background: #14060c;
    color: #ffe8ed;
    padding: 5px 7px;
    border-radius: 5px;
    border-left: 3px solid #ff1e42;
    margin: 4px 0 5px;
    line-height: 1.34;
    white-space: pre-wrap;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.2pt;
    margin: 4px 0 6px;
  }}
  th, td {{
    border: 1px solid #e2ccd3;
    padding: 2.8px 4.5px;
    text-align: left;
  }}
  th {{
    background: #16050d;
    color: #ffffff;
    font-family: Consolas, monospace;
    font-size: 6.8pt;
  }}
  tr.hi td {{
    background: #fff0f3;
    font-weight: 700;
    color: #8f0620;
  }}
  .fig {{
    margin: 5px 0 7px;
    border: 1px solid #d9bec7;
    border-radius: 6px;
    overflow: hidden;
    background: #070206;
  }}
  .fig img {{
    display: block;
    width: 100%;
    max-height: 2.65in;
    object-fit: contain;
    background: #060205;
  }}
  .fig-cap {{
    background: #f9f3f5;
    color: #2b2126;
    font-size: 7.1pt;
    padding: 4px 7px;
    border-top: 1px solid #e2ccd3;
  }}
  .fig-cap strong {{ color: #a60a26; }}
  ul {{ margin: 2px 0 5px 14px; padding: 0; }}
  li {{ margin-bottom: 2.8px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    margin: 4px 0 7px;
  }}
  .kpi-box {{
    background: #11040a;
    color: #ffffff;
    border-radius: 6px;
    border-top: 2.5px solid #ff1e42;
    padding: 5px 7px;
    text-align: center;
  }}
  .kpi-box .lbl {{ font-family: Consolas, monospace; font-size: 6.4pt; color: #c7a6b0; text-transform: uppercase; }}
  .kpi-box .val {{ font-family: Consolas, monospace; font-size: 10.6pt; font-weight: 800; color: #ff6982; margin: 1px 0; }}
  .kpi-box .sub {{ font-size: 6.5pt; color: #e7d8dd; }}
  .code-block {{
    font-family: Consolas, monospace;
    font-size: 7.0pt;
    background: #11050b;
    color: #f9e4e9;
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid #4a1426;
    white-space: pre;
    line-height: 1.32;
    margin: 4px 0 5px;
  }}
  .pfoot {{
    margin-top: auto;
    padding-top: 4px;
    border-top: 1px solid #e7cfd6;
    display: flex;
    justify-content: space-between;
    font-family: Consolas, monospace;
    font-size: 6.9pt;
    color: #7d6770;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page">
  <div class="title-banner">
    <div class="venue">PhaseAttn Technical Report v1.1.0 | Zero-Retraining LLM KV-Cache Physics &amp; Live 33K GPU Verification</div>
    <h1>PhaseAttn: Co-Rotating Pre-RoPE Gauge Framing and Spherical Lattice Vector Quantization for Sub-2-Bit LLM KV Caches</h1>
    <div class="authors">James Jackson &nbsp;|&nbsp; <span>github.com/jacksonjp0311-gif/phase-attn</span> &nbsp;|&nbsp; <span>Live WebGPU: jacksonjp0311-gif.github.io/phase-attn</span></div>
  </div>

  <div class="abstract-box">
    <strong class="abs-h">Abstract.</strong> Autoregressive long-context inference in Rotary Position Embedding (RoPE) Transformers is constrained by KV-cache memory capacity and bandwidth. Existing zero-retraining methods either evict tokens (failing catastrophically in query-agnostic multi-turn workloads) or quantize Post-RoPE Keys directly in Cartesian coordinates (e.g., KIVI), collapsing as context grows. Across all 28 layers of unmodified <strong>Qwen2.5-1.5B-Instruct</strong> and <strong>Qwen2.5-7B-Instruct</strong>, we uncover a scale-invariant geometric law: <strong>67% to 72.5% of total Key energy is a stationary Pre-RoPE complex carrier wave</strong> whose spin inflates Post-RoPE variance by <strong>4.14x (High-Freq)</strong> and <strong>3.86x (Mid-Freq)</strong> at 33,083 tokens. We introduce <strong>PhaseAttn</strong>, a strictly causal drop-in physical KV compressor uniting (1) Co-Rotating Pre-RoPE Gauge unwinding (supporting both full RoPE and Qwen4 Partial-RoPE <code>hd=256, rope=64</code>), (2) water-filling and static <code>||W_O||</code> output equalization with orthogonal <code>RH128/256</code>, (3) non-separable spherical lattice VQ (<code>VQ4D-256</code>, <code>VQ4D-64</code>, and 8D <code>E8-256</code> Gosset), and (4) Asymmetric Key-Dominant rate allocation (R_K &gt; R_V). Live on an <strong>AMD Radeon 8060S GPU</strong> from 4,350 to <strong>33,083 tokens</strong> on real <code>Qwen2.5-7B-Instruct</code>, KIVI 2-bit melts down (0/10 recall, <strong>20,428.17 PPL</strong>), whereas <code>PhaseAttn 2.0b</code> holds <strong>10/10 (100%) recall and 11.14 PPL</strong> (7.50x cut) and byte-aligned <code>1.5b-asym</code> shrinks <strong>1,809 MB -&gt; 185 MB (9.79x cut)</strong> at <strong>9/10 recall, 0.018 NLL</strong>. Bare-metal Vulkan WGSL kernels verify <strong>7.53x to 14.22x VRAM cuts</strong> on exact <code>Qwen4-35B-A3B</code> 128K Partial-RoPE geometry (0.9966 cos sim).
  </div>

  <div class="kpi-row">
    <div class="kpi-box"><div class="lbl">33K Pre-RoPE Cut</div><div class="val">4.14x / 3.86x</div><div class="sub">Hi &amp; Mid Cut (72.5% carrier)</div></div>
    <div class="kpi-box"><div class="lbl">33K GPU 10-Needle</div><div class="val">10/10 vs 0/10</div><div class="sub">11.14 vs KIVI 20,428 PPL</div></div>
    <div class="kpi-box"><div class="lbl">33K KV VRAM Cut</div><div class="val">9.79x (185 MB)</div><div class="sub">1,809 MB -&gt; 185 MB (9/10)</div></div>
    <div class="kpi-box"><div class="lbl">Qwen4 128K WGSL</div><div class="val">7.53x - 14.2x</div><div class="sub">2.50 GB -&gt; 0.25 GB (0.9966)</div></div>
  </div>

  <div class="cols">
    <div>
      <h2>1. Introduction &amp; Post-RoPE Frame Paradox</h2>
      <p>Serving large language models over 32K to 512K token contexts pushes KV-cache VRAM beyond model weights. Existing zero-retraining mitigations split into token-eviction schemes (StreamingLLM, H2O, SnapKV) and Post-RoPE scalar quantization (KIVI). In real document-archival and multi-turn chat workloads where context must be compressed <em>before</em> future user questions are known (query-agnostic compression), our blind real-weight tests confirm that eviction methods collapse to 0/5 - 1/5 passkey recall (Falsification X4) because evicted facts are irreversibly lost.</p>
      <p>Full-sequence quantization preserves every token position, yet Post-RoPE Cartesian quantizers suffer catastrophic precision loss at 1.0 to 2.0 bpe. Inspecting real split-half RoPE Keys reveals why: each 128-dim head consists of 64 complex phasors z_m(t) = K_m(t) + i K_{{m+64}}(t) rotated by exp(i theta_m t). Pre-RoPE Transformer Keys carry massive per-channel DC biases mu_m. Under RoPE, this stationary bias orbits rapidly around the origin, stretching high-frequency bounding boxes by up to 1.67x and inflating variance by 4.01x before any semantic signal is encoded.</p>

      <h2>2. Law 1: Co-Rotating Pre-RoPE Gauge Frame</h2>
      <p>Excluding the initial 4 BOS attention-sink tokens (kept exact BF16), we unwind exact split-half RoPE into the stationary Pre-RoPE frame and separate the static carrier wave from zero-mean modulation:</p>
      <div class="eq">z_pre(t, m) = exp(-i * theta_m * t) * z_post(t, m)
mu_pre(m)   = E_t[z_pre(t, m)]     (FP16, &lt; 0.02 bpe!)
delta_z(t)  = z_pre(t, m) - mu_pre(m)</div>
      <p>The attention logit splits exactly into an analytic zero-bit-per-token carrier wave plus a dramatically tighter zero-mean modulation dot product:</p>
      <div class="eq">Q_t . K_j = Re[sum conj(q_m) e^(i theta_m j) mu_pre(m)]
          + Re[sum conj(q_m) e^(i theta_m j) delta_z(j, m)]</div>
    </div>

    <div>
      <h2>2.1 Empirical Gauge Physics Proof (Real Weights)</h2>
      <p>Table 1 reports exact variance and carrier energy measured across all 28 layers of unmodified <code>Qwen2.5-1.5B-Instruct</code> and <code>Qwen2.5-7B-Instruct</code> (4.7x scale jump). The carrier physics is nearly invariant across model scale:</p>
      <table>
        <thead><tr><th>Model (28L)</th><th>RoPE Band</th><th>Post Var</th><th>Pre Var</th><th>Cut</th><th>Carrier</th></tr></thead>
        <tbody>
          <tr class="hi"><td>Qwen2.5-1.5B</td><td>Hi [0..15]</td><td>1.65</td><td>0.41</td><td>4.01x</td><td>70.6%</td></tr>
          <tr><td>Qwen2.5-1.5B</td><td>Mid [16..47]</td><td>1.38</td><td>0.74</td><td>1.88x</td><td>69.5%</td></tr>
          <tr><td>Qwen2.5-1.5B</td><td>Lo [48..63]</td><td>2.55</td><td>2.55</td><td>1.00x</td><td>67.0%</td></tr>
          <tr class="hi"><td>Qwen2.5-7B</td><td>Hi [0..15]</td><td>1.63</td><td>0.42</td><td>3.88x</td><td>70.2%</td></tr>
          <tr><td>Qwen2.5-7B</td><td>Mid [16..47]</td><td>1.34</td><td>0.76</td><td>1.77x</td><td>67.2%</td></tr>
          <tr><td>Qwen2.5-7B</td><td>Lo [48..63]</td><td>2.54</td><td>2.54</td><td>1.00x</td><td>70.9%</td></tr>
        </tbody>
      </table>

      <h2>2.2 Law 2: Water-Filling, Static ||W_O||, &amp; RH128</h2>
      <p>On Keys, scaling delta_K by w_K = sigma_K^(-0.25) balances high-variance low-frequency semantic channels against fine positional channels. On Values, output-space error scales as ||W_O delta_V||^2 = sum ||W_O[:, c]||^2 delta_V_c^2. Preconditioning centered Values by the <strong>static</strong> RMS column norm w_V = ||W_O[:, c]||_2 (computed once from <code>o_proj.weight</code> at 0.0 ms runtime cost) equalizes distortion in the residual stream. Multiplying both by an orthogonal Randomized Sylvester Hadamard transform RH128 (RH^T RH = I) eliminates residual coordinate outliers and yields isotropic Gaussian blocks N(0, I_d).</p>
      <div class="eq">U_K = ((K_pre - mu_K) * sigma_K^-0.25) @ RH128
U_V = ((V     - mu_V) * ||W_O[:, c]||) @ RH128</div>
      <p>During causal streaming decode, (mu_K, w_K, mu_V) freeze on the first prefill flush; every newly generated token compresses causally in O(d log d) without ever modifying prior packed bytes.</p>
    </div>
  </div>
  <div class="pfoot"><span>PhaseAttn Technical Paper v1.1.0</span><span>Page 1 of 4</span></div>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page">
  <h2>3. Laws 3 &amp; 4: Spherical Lattice VQ and Asymmetric Key-Dominance</h2>
  <div class="fig">
    <img src="{fig_arch}" alt="PhaseAttn Architecture" />
    <div class="fig-cap"><strong>Figure 1.</strong> End-to-end PhaseAttn physical KV-cache compression architecture. Keys unwind into the stationary Co-Rotating Pre-RoPE Gauge frame; Values undergo static ||W_O|| output-space equalization; both pass through orthogonal RH128 and pack into byte-aligned VQ4D-256 (1 byte/4f), VQ4D-64 (6 bits/4f), or E8-256 Gosset lattice (1 byte/8f) uint8 storage.</div>
  </div>

  <div class="cols">
    <div>
      <h3>Law 3: Non-Separable Spherical Lattice VQ</h3>
      <p>Once Gaussianized into isotropic N(0, I_d) blocks and normalized by a single FP16 per-token RMS scale (0.125 bpe overhead, half of KIVI's 0.25 bpe min/max), Zador's sphere-packing theorem guarantees strictly lower MSE than 1D scalar quantization with zero training data:</p>
      <ul>
        <li><strong>VQ4D-256 (2.00 bpe = 1 uint8 / 4 floats):</strong> 256-centroid universal N(0, I_4) codebook (4 KB L1 LUT, zero bit-shifting). Cuts synthetic Gaussian MSE from 0.1175 (1D Lloyd-Max) to <strong>0.0990 (+0.75 dB free gain)</strong>.</li>
        <li><strong>VQ4D-64 (1.50 bpe = 6 bits / 4 floats):</strong> 64-centroid 4D spherical codebook (1 KB LUT, 24 packed bytes / 128-dim token). Cuts MSE to <strong>0.1854</strong> (+0.62 dB over 2D Polar-Ring 0.2026).</li>
        <li><strong>E8-256 Gosset Lattice (1.00 bpe = 1 uint8 / 8 floats):</strong> Exact 240 first-shell kissing vectors of the Fields-Medal-optimal E8 lattice on S^7 (112 D8 roots + 128 even-parity spinor roots) plus 16 inner cross-polytope vectors (8 KB LUT). Cuts MSE from 0.3634 (1D 1-bit) to <strong>0.3178 (+0.58 dB free gain)</strong>.</li>
      </ul>
    </div>
    <div>
      <h3>Law 4: Asymmetric Key-Dominant Rate Split (R_K &gt; R_V)</h3>
      <p>Keys sit inside the nonlinear exponential <code>softmax(Q K^T / sqrt(d))</code>, where small coordinate errors induce exponential routing mistakes across all T tokens. Values sit linearly outside softmax and are averaged across heads via W_O. Consequently, optimal KV bit allocation is strictly asymmetric (R_K &gt; R_V).</p>
      <p>At an identical 1.25 bpe budget on Qwen2.5-1.5B, symmetric D4-32 (K1.25/V1.25) and reversed K1.0-E8/V1.5 both score <strong>0/10 recall</strong>, whereas Key-Dominant <strong>K1.5 VQ4D-64 / V1.0 E8-256</strong> jumps to <strong>6/10 recall (0.158 NLL, 15.12 PPL)</strong>, beating 2-bit KIVI with 31.5% less RAM. Similarly, <code>phase-1.5bit-asym</code> (K=2.0b VQ4D-256, V=1.0b E8-256) keeps both K and V 100% byte-aligned while scoring 5/5 (0.000 NLL) on Qwen2.5-7B.</p>
      <div class="code-block">from phase_attn import PhaseAttnCache
cache = PhaseAttnCache.from_model(model, preset="phase-2bit")
out = model.generate(**inputs, past_key_values=cache)
print(cache.memory_report())  # Verified physical uint8 bytes</div>
    </div>
  </div>

  <div class="fig">
    <img src="{fig_math}" alt="PhaseAttn Mathematical Proof" />
    <div class="fig-cap"><strong>Figure 2.</strong> Left: Real Qwen2.5 Pre-RoPE Gauge variance reduction across 64 complex RoPE bands. Top right: Universal N(0, I) sphere-packing distortion gains for Polar2D-16, VQ4D-256 (+0.75 dB), and E8-256 Gosset (+0.58 dB). Bottom right: Controlled proof of the Asymmetric Key-Dominance Law at exact 1.25 bpe budget.</div>
  </div>
  <div class="pfoot"><span>PhaseAttn Technical Paper v1.1.0</span><span>Page 2 of 4</span></div>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page">
  <h2>4. Multi-Scale Real-Weight LLM Verification &amp; Hardware Receipts</h2>
  <p>We evaluate all presets end-to-end on real unmodified BF16 open weights (CPU reference, 0.0 MB GPU VRAM) using strictly non-repeated scientific/technical archives compressed <em>before</em> unseen multi-token passkey questions and unseen continuation passages are presented. All physical BPE figures account honestly for packed payloads, per-token FP16 RMS scales, FP16 gauge carriers, and identical 4 BOS + 16 recent BF16 anchors.</p>

  <div class="fig">
    <img src="{fig_proof}" alt="PhaseAttn Multi-Scale Proof Card" />
    <div class="fig-cap"><strong>Figure 3.</strong> Multi-scale real-weight verification across Qwen2.5-1.5B-Instruct (10 unseen needles, 1,321 tokens) and Qwen2.5-7B-Instruct (14.2 GB, 5 unseen needles, 863 tokens), paired with bare-metal AMD Radeon 8060S Vulkan WGSL kernel latency and cosine-similarity receipts.</div>
  </div>

  <div class="cols">
    <div>
      <h3>4.1 Live Radeon 8060S GPU: Qwen2.5-7B (4K -&gt; 33K)</h3>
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
      <p><strong>Long-Context Gauge Amplification:</strong> As context grows from 863 to 33,083 tokens, mid-frequency RoPE bands complete full 2pi orbits, growing Mid-Freq variance cut from 1.77x to <strong>3.86x</strong> while KIVI melts down to 20,428 PPL.</p>
    </div>

    <div>
      <h3>4.2 Drop-In 1.5B (10-Ndl) &amp; 7B 1-Bit Regime</h3>
      <table>
        <thead><tr><th>Model / Method</th><th>Payld</th><th>Phys (Cut)</th><th>Recall</th><th>NLL</th><th>PPL</th></tr></thead>
        <tbody>
          <tr><td>1.5B BF16 Oracle</td><td>16.0b</td><td>16.0 (1.0x)</td><td>10/10</td><td>0.000</td><td>12.77</td></tr>
          <tr><td>1.5B KIVI 2-bit</td><td>2.00b</td><td>2.35 (6.8x)</td><td>5/10</td><td>1.847</td><td>16.55</td></tr>
          <tr class="hi"><td>1.5B Phase 2.0b</td><td>2.00b</td><td>2.35 (6.8x)</td><td>10/10</td><td>0.001</td><td>12.74</td></tr>
          <tr class="hi"><td>1.5B Phase 1.5b Asym</td><td>1.50b</td><td>1.86 (8.6x)</td><td>10/10</td><td>0.016</td><td>14.09</td></tr>
          <tr><td>1.5B Phase 1.5b Sym</td><td>1.50b</td><td>1.86 (8.6x)</td><td>7/10</td><td>0.203</td><td>14.25</td></tr>
          <tr><td>1.5B Phase 1.25b</td><td>1.25b</td><td>1.61 (9.9x)</td><td>5/10</td><td>0.162</td><td>15.18</td></tr>
          <tr><td>7B BF16 (863t)</td><td>16.0b</td><td>16.0 (1.0x)</td><td>5/5</td><td>0.000</td><td>5.27</td></tr>
          <tr><td>7B KIVI 2-bit</td><td>2.00b</td><td>2.46 (6.5x)</td><td>5/5</td><td>0.192</td><td>5.86</td></tr>
          <tr class="hi"><td>7B Phase 2.0b</td><td>2.00b</td><td>2.47 (6.5x)</td><td>5/5</td><td>0.000</td><td>5.31</td></tr>
          <tr><td>7B KIVI 1-bit</td><td>1.00b</td><td>1.49 (10.8x)</td><td>0/5</td><td>11.27</td><td>24.51</td></tr>
          <tr class="hi"><td>7B Phase 1.0b E8</td><td>1.00b</td><td>1.50 (10.7x)</td><td>2/5</td><td>0.425</td><td>11.04</td></tr>
        </tbody>
      </table>
      <p>On Qwen2.5-1.5B, byte-aligned <code>phase-1.5bit-asym</code> hits <strong>10/10 recall</strong> using 21% less RAM than KIVI. On Qwen2.5-7B at 1.0b, <code>E8-256</code> cuts Answer NLL <strong>26.5x</strong> over 1-bit KIVI.</p>
    </div>
  </div>
  <div class="pfoot"><span>PhaseAttn Technical Paper v1.1.0</span><span>Page 3 of 4</span></div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page">
  <h2>5. Bare-Metal Vulkan / WebGPU Kernel Benchmarks (Radeon 8060S)</h2>
  <p>We implement fused Pre-RoPE Gauge unwinding, double-buffered 7-barrier shared-memory <code>FWHT-128</code>, and on-the-fly lattice decode attention scoring in portable WGSL (<code>shaders/wgsl/phase_attn_kv.wgsl</code>) compiled via Rust <code>wgpu</code> on bare-metal <strong>AMD Radeon(TM) 8060S Graphics (Vulkan)</strong>. All receipts are canonically SHA-256 sealed and cross-verified by both Rust and Python CLIs.</p>

  <table>
    <thead><tr><th>Workload / Geometry</th><th>FP16 VRAM</th><th>VQ4D-256 (Cut)</th><th>E8-256 (Cut)</th><th>Pack VQ4D</th><th>Score FP16</th><th>Score VQ4D</th><th>Score E8</th><th>VQ4D Cos Sim</th></tr></thead>
    <tbody>
      <tr><td>Qwen2.5 hd=128: 4K x 4 KV</td><td>4.00 MB</td><td>0.563 MB (7.11x)</td><td>0.313 MB (12.8x)</td><td>0.466 ms</td><td>0.026 ms</td><td>0.055 ms</td><td>0.054 ms</td><td>0.99861</td></tr>
      <tr><td>Qwen2.5 hd=128: 32K x 4 KV</td><td>32.00 MB</td><td>4.500 MB (7.11x)</td><td>2.500 MB (12.8x)</td><td>4.164 ms</td><td>0.185 ms</td><td>0.477 ms</td><td>0.476 ms</td><td>0.99669</td></tr>
      <tr><td>Qwen4 hd=256 rope=64: 32K x 2 KV</td><td>32.00 MB</td><td>4.250 MB (7.53x)</td><td>2.250 MB (14.2x)</td><td>2.781 ms</td><td>0.196 ms</td><td>0.486 ms</td><td>0.500 ms</td><td>0.99535</td></tr>
      <tr class="hi"><td>Qwen4 hd=256 rope=64: 128K x 2 KV</td><td>128.00 MB</td><td>17.00 MB (7.53x)</td><td>9.000 MB (14.2x)</td><td>11.218 ms</td><td>1.138 ms</td><td>2.185 ms</td><td>2.146 ms</td><td>0.99659</td></tr>
    </tbody>
  </table>

  <div class="cols">
    <div>
      <h2>6. Published Honest Falsifications (X1 - X4)</h2>
      <p>Every candidate idea that failed blind real-weight validation on Qwen2.5 was discarded rather than tuned into overfitting:</p>
      <ul>
        <li><strong>X1 (Naive Cross-Head Ultrasound SLSC):</strong> Computing cross-head coherence across W_O V scored 0/3 KV recall and 0.63 AUROC because trained Qwen heads occupy near-orthogonal subspaces (CF = 0.0815 vs orthogonal baseline 1/12 = 0.0833).</li>
        <li><strong>X2 (Local avg_pool(9) High-Pass Spike Filter):</strong> Subtracting local token averages canceled adjacent digits inside multi-token passkeys (e.g., "749218"), degrading recall below SnapKV.</li>
        <li><strong>X3 (Single-Pass Logit-Lens Hallucination Gate):</strong> Measuring late-layer top-1 flips and KL drift scored only 0.50 to 0.61 AUROC on high-confidence errors, losing decisively to plain final-layer softmax entropy (0.8485 AUROC).</li>
        <li><strong>X4 (Query-Agnostic Token Eviction):</strong> At 4x to 10x compression before questions arrive, H2O (0/5), blind SnapKV (0/5), and StreamingLLM (1/5) lost buried passkeys permanently, proving full-sequence compression is mandatory for archival KV caches.</li>
      </ul>
    </div>

    <div>
      <h2>7. Scope Boundaries &amp; Future Work</h2>
      <ul>
        <li><strong>Portable WGSL vs Warp-Shuffle CUDA/HIP:</strong> Our portable WGSL kernel honestly reports 0.469 ms vs 0.192 ms (L3-cached FP16) at 32K due to 7 workgroup shared-memory barriers in FWHT-128 and per-token cos/sin. Implementing subgroup warp-shuffle FWHT in FlashAttention CUDA/HIP eliminates shared-memory barriers and converts the 7.1x to 12.8x VRAM traffic cut directly into wall-clock decode speedup at multi-GB contexts.</li>
        <li><strong>Context Horizon &amp; Native llama.cpp Engine:</strong> Real-weight GPU benchmarks are verified up to <strong>33,083 tokens live on AMD Radeon 8060S</strong> (Qwen2.5-7B), and Qwen4 Partial-RoPE (hd=256, rotary_dim=64) is verified up to 128K in Vulkan WGSL. Wiring PhaseAttn natively inside <code>llama.cpp</code> C++/Vulkan flash-attention shaders for live 1M-context Qwen4 GGUF generation is the next milestone.</li>
        <li><strong>1.00 bpe Retrieval Floor:</strong> At 1.00 bpe, <code>E8-256</code> improves NLL 26.5x over 1-bit KIVI on Qwen2.5-7B, but exact passkey recall remains partial (2/5). Use <code>phase-2bit</code> or <code>phase-1.5bit-asym</code> for lossless exact recall.</li>
      </ul>

      <h2>8. Conclusion &amp; Reproducibility</h2>
      <p>By respecting the exact U(1) rotational symmetry of RoPE, removing the 70% static carrier wave in the Co-Rotating Pre-RoPE Gauge frame, equalizing residual-stream error via static ||W_O|| norms, and packing Gaussianized vectors onto 4D and E8 spherical lattices with Key-Dominant asymmetry, <strong>PhaseAttn</strong> transforms sub-2-bit KV quantization from brittle approximation into a near-lossless drop-in cache. All source code, 8 PyTorch unit tests, Rust GPU tests, and 3 SHA-256 receipts are open-source under MIT.</p>
    </div>
  </div>
  <div class="pfoot"><span>PhaseAttn Technical Paper v1.1.0 | MIT License | 3 SHA-256 Sealed Receipts</span><span>Page 4 of 4</span></div>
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
