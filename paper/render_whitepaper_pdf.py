r"""Render the 7-page flagship 'Phase Memory Physics' White Paper PDF (Engine v9.0) via Edge Headless (CPU-only)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "paper" / "phase_memory_physics_whitepaper.pdf"
TMP_HTML = ROOT / "paper" / "_whitepaper_render.html"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def svg_fig1_free_energy_ucurve() -> str:
    # Dual-panel SVG: Left = Gemma 4 31B 16K 0.928 GiB global E8 exact recall U-curve;
    # Right = PhaseQwen4-35B 32K sparse QSA PPL U-curve
    g4_pts = [
        ("g1.0", 1, 115),
        ("g1.21", 6, 17),
        ("g1.34", 7, 4),
        ("b0", 7, 3),
        ("b-0.5", 8, 2),
        ("b-1.5", 9, 1),
        ("b-3.0", 10, 0),
        ("b-4.5", 10, 0),
        ("b-6.0", 1, 80),
        ("b-9.0", 0, 128),
    ]
    # Left plot area: x in [52..340], y in [34..152] (y=152 -> 0/10, y=34 -> 10/10)
    lx0, lx1, ly0, ly1 = 48, 348, 34, 152
    l_coords = []
    for i, (lbl, hit, _ed) in enumerate(g4_pts):
        px = lx0 + i * (lx1 - lx0) / (len(g4_pts) - 1)
        py = ly1 - (hit / 10.0) * (ly1 - ly0)
        l_coords.append((px, py, lbl, hit))
    l_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in l_coords)
    l_dots = []
    for x, y, lbl, hit in l_coords:
        fill = "#ff1e42" if hit == 10 else "#1a1418"
        r = "4.2" if hit == 10 else "3.0"
        l_dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="#ffffff" stroke-width="1"/>')
        l_dots.append(f'<text x="{x:.1f}" y="{ly1 + 13}" text-anchor="middle" font-size="6.4" fill="#3a2f34">{lbl}</text>')
        dy = -7 if hit < 10 else -8
        if lbl == "b-9.0":
            dy = -6
        l_dots.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" font-size="6.5" font-weight="700" fill="{"#c91032" if hit == 10 else "#2a2025"}">{hit}</text>')

    # Right plot: PhaseQwen4 32K sparse QSA PPL U-curve
    q4_pts = [
        ("g1.21", 7.3825),
        ("g1.34", 7.2899),
        ("b0.0", 7.2600),
        ("b-0.5*", 7.2147),
        ("b-1.5", 7.2296),
        ("b-3.0", 7.3454),
    ]
    rx0, rx1, ry0, ry1 = 426, 686, 34, 152
    pmin, pmax = 7.18, 7.42
    r_coords = []
    for i, (lbl, ppl) in enumerate(q4_pts):
        px = rx0 + i * (rx1 - rx0) / (len(q4_pts) - 1)
        py = ry1 - ((ppl - pmin) / (pmax - pmin)) * (ry1 - ry0)
        r_coords.append((px, py, lbl, ppl))
    r_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in r_coords)
    r_dots = []
    for x, y, lbl, ppl in r_coords:
        best = abs(ppl - 7.2147) < 1e-4
        fill = "#ff1e42" if best else "#1a1418"
        r = "4.2" if best else "3.0"
        r_dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="#ffffff" stroke-width="1"/>')
        r_dots.append(f'<text x="{x:.1f}" y="{ry1 + 13}" text-anchor="middle" font-size="6.8" fill="#3a2f34">{lbl}</text>')
        r_dots.append(f'<text x="{x:.1f}" y="{y - 7:.1f}" text-anchor="middle" font-size="6.5" font-weight="700" fill="{"#c91032" if best else "#2a2025"}">{ppl:.3f}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 192" width="100%">
  <rect x="0" y="0" width="710" height="192" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <!-- Left Panel -->
  <text x="198" y="16" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.6" font-weight="700" fill="#18080e">A. Gemma 4 31B Dense 16K (0.928 GiB Global E8, 0 Extra Bits)</text>
  <rect x="{lx0}" y="{ly0}" width="{lx1-lx0}" height="{ly1-ly0}" fill="#ffffff" stroke="#e6d6dc"/>
  <rect x="{l_coords[6][0]-10:.1f}" y="{ly0}" width="{l_coords[7][0]-l_coords[6][0]+20:.1f}" height="{ly1-ly0}" fill="#ffe8ee" opacity="0.82"/>
  <text x="{(l_coords[6][0]+l_coords[7][0])/2:.1f}" y="{ly1-14}" text-anchor="middle" font-family="Consolas, monospace" font-size="6.1" font-weight="700" fill="#b80b2a">10/10 BASIN</text>
  <text x="{(l_coords[6][0]+l_coords[7][0])/2:.1f}" y="{ly1-5}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.8" font-weight="700" fill="#b80b2a">(0 EDITS)</text>
  <line x1="{lx0}" y1="{ly0+(ly1-ly0)*0.5:.1f}" x2="{lx1}" y2="{ly0+(ly1-ly0)*0.5:.1f}" stroke="#eee2e6" stroke-dasharray="3,2"/>
  <polyline points="{l_poly}" fill="none" stroke="#c91032" stroke-width="2.1"/>
  {''.join(l_dots)}
  <text x="16" y="96" text-anchor="middle" transform="rotate(-90 16 96)" font-family="Segoe UI, Arial" font-size="7.2" fill="#4a3840">Exact Recall (/10)</text>
  <text x="198" y="182" text-anchor="middle" font-family="Consolas, monospace" font-size="6.8" fill="#5e4952">Archive Gain (g) and Partition Bias (b = delta_b) | Dense N_eff = 15,695</text>

  <!-- Right Panel -->
  <text x="556" y="16" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.6" font-weight="700" fill="#18080e">B. PhaseQwen4-35B Sparse QSA 32K (n_sel=256, WT-2 PPL)</text>
  <rect x="{rx0}" y="{ry0}" width="{rx1-rx0}" height="{ry1-ry0}" fill="#ffffff" stroke="#e6d6dc"/>
  <rect x="{r_coords[3][0]-14:.1f}" y="{ry0}" width="28" height="{ry1-ry0}" fill="#ffe8ee" opacity="0.75"/>
  <text x="{r_coords[3][0]:.1f}" y="{ry0+11}" text-anchor="middle" font-family="Consolas, monospace" font-size="6.2" font-weight="700" fill="#b80b2a">MIN PPL</text>
  <line x1="{rx0}" y1="{ry0+(ry1-ry0)*0.5:.1f}" x2="{rx1}" y2="{ry0+(ry1-ry0)*0.5:.1f}" stroke="#eee2e6" stroke-dasharray="3,2"/>
  <polyline points="{r_poly}" fill="none" stroke="#c91032" stroke-width="2.1"/>
  {''.join(r_dots)}
  <text x="394" y="96" text-anchor="middle" transform="rotate(-90 394 96)" font-family="Segoe UI, Arial" font-size="7.2" fill="#4a3840">32K WT-2 PPL (Lower=Better)</text>
  <text x="556" y="182" text-anchor="middle" font-family="Consolas, monospace" font-size="6.8" fill="#5e4952">Optimum |delta_b*| scales with N_eff: 0.5 (Sparse) vs 3.0-4.5 (Dense)</text>
</svg>"""


def svg_fig2_spectral_depth() -> str:
    # Left: Qwen4 static_bus_score across 10 QSA layers; Right: Gemma 4 PR(W_O) across 10 global layers
    q_data = [
        ("L3", 2.02), ("L7", 2.11), ("L11", 2.45), ("L15", 2.96), ("L19", 3.62),
        ("L23", 4.42), ("L27", 4.18), ("L31", 5.69), ("L35*", 8.17), ("L39", 5.36),
    ]
    g_data = [
        ("L5*", 41), ("L11", 105), ("L17", 162), ("L23", 421), ("L29", 450),
        ("L35", 1749), ("L41", 1943), ("L47", 2486), ("L53", 3165), ("L59*", 2243),
    ]
    lx0, ly0, ly1 = 44, 30, 144
    bw, gap = 22, 8
    l_bars = []
    for i, (lbl, val) in enumerate(q_data):
        x = lx0 + i * (bw + gap)
        h = (val / 8.8) * (ly1 - ly0)
        y = ly1 - h
        col = "#ff1e42" if lbl == "L35*" else "#4d3c44"
        l_bars.append(f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{h:.1f}" rx="2" fill="{col}"/>')
        l_bars.append(f'<text x="{x+bw/2:.1f}" y="{ly1+11}" text-anchor="middle" font-size="6.5" font-weight="{"700" if lbl=="L35*" else "400"}" fill="#2b1e24">{lbl}</text>')
        l_bars.append(f'<text x="{x+bw/2:.1f}" y="{y-3:.1f}" text-anchor="middle" font-size="6.0" fill="{"#b80b2a" if lbl=="L35*" else "#4a3840"}">{val:.1f}</text>')

    rx0 = 400
    r_bars = []
    for i, (lbl, val) in enumerate(g_data):
        x = rx0 + i * (bw + gap)
        h = max(3.0, (val / 3450.0) * (ly1 - ly0))
        y = ly1 - h
        col = "#ff1e42" if lbl in ("L5*", "L59*") else ("#8f1d34" if lbl == "L53" else "#4d3c44")
        r_bars.append(f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{h:.1f}" rx="2" fill="{col}"/>')
        r_bars.append(f'<text x="{x+bw/2:.1f}" y="{ly1+11}" text-anchor="middle" font-size="6.5" font-weight="{"700" if "*" in lbl else "400"}" fill="#2b1e24">{lbl}</text>')
        r_bars.append(f'<text x="{x+bw/2:.1f}" y="{y-3:.1f}" text-anchor="middle" font-size="5.8" fill="{"#b80b2a" if "*" in lbl else "#4a3840"}">{val}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 176" width="100%">
  <rect x="0" y="0" width="710" height="176" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="192" y="16" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.4" font-weight="700" fill="#18080e">A. Qwen4-35B Static Score S (Millions) -> Blind #1 Hit: L35</text>
  <line x1="{lx0-4}" y1="{ly1}" x2="{lx0+10*(bw+gap)}" y2="{ly1}" stroke="#c9b4bc"/>
  {''.join(l_bars)}
  <text x="192" y="169" text-anchor="middle" font-family="Consolas, monospace" font-size="6.6" fill="#5e4952">Hybrid DeltaNet (early SSM global memory) -> Late Synthesis Bus L35 dominates</text>

  <text x="548" y="16" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.4" font-weight="700" fill="#18080e">B. Gemma 4 31B Effective Rank PR(W_O) -> ISWA Boundary [L5, L59]</text>
  <line x1="{rx0-4}" y1="{ly1}" x2="{rx0+10*(bw+gap)}" y2="{ly1}" stroke="#c9b4bc"/>
  {''.join(r_bars)}
  <text x="548" y="169" text-anchor="middle" font-family="Consolas, monospace" font-size="6.6" fill="#5e4952">1K-blind SWA L0-L4 -> L5 gateway (PR=41) + L59 lm_head (pn=1.195) hit 10/10</text>
</svg>"""


def svg_fig3_vram_and_lut() -> str:
    # Horizontal bar comparison: Left = VRAM (256K Gemma4 & 1M Qwen4); Right = 32K Decode Speed (Gemma 4)
    vram_rows = [
        ("Qwen4 1M FP16", 25.00, "#6e6268", "25.00 GiB (1.0x)"),
        ("Qwen4 1M v6 Flag", 2.594, "#c91032", "2.59 GiB (9.64x)"),
        ("Qwen4 1M v6 E8", 1.612, "#ff1e42", "1.61 GiB (15.51x)"),
        ("Gemma4 256K FP16", 21.172, "#6e6268", "21.17 GiB (1.0x)"),
        ("Gemma4 256K v7/8 q2", 2.020, "#c91032", "2.02 GiB (10.48x)"),
        ("Gemma4 256K v8 E8", 1.166, "#ff1e42", "1.17 GiB (18.16x; 0.93G glb)"),
    ]
    l_svg = []
    for i, (lbl, val, col, txt) in enumerate(vram_rows):
        y = 32 + i * 21
        w = max(8.0, (val / 25.5) * 165.0)
        l_svg.append(f'<text x="10" y="{y+10}" font-family="Consolas, monospace" font-size="7.1" fill="#22181c">{lbl}</text>')
        l_svg.append(f'<rect x="128" y="{y}" width="{w:.1f}" height="13" rx="2.5" fill="{col}"/>')
        l_svg.append(f'<text x="{133+w:.1f}" y="{y+10}" font-family="Consolas, monospace" font-size="6.9" font-weight="700" fill="#18080e">{txt}</text>')

    spd_rows = [
        ("Stock FP16 (21.2G)", 8.30, "#6e6268", "8.30 t/s (750s wall)"),
        ("v7/v8 K=V q2 (2.02G)", 7.48, "#c91032", "7.48 t/s (739s wall*)"),
        ("v7 K=V E8 (branchy)", 3.18, "#9b8b92", "3.18 t/s (1323s wall)"),
        ("v8 K=V E8 (2KB LUT)", 6.67, "#ff1e42", "6.67 t/s (2.10x jump!)"),
    ]
    r_svg = []
    for i, (lbl, val, col, txt) in enumerate(spd_rows):
        y = 38 + i * 28
        w = (val / 9.2) * 102.0
        r_svg.append(f'<text x="392" y="{y+11}" font-family="Consolas, monospace" font-size="7.0" fill="#22181c">{lbl}</text>')
        r_svg.append(f'<rect x="506" y="{y}" width="{w:.1f}" height="15" rx="2.5" fill="{col}"/>')
        r_svg.append(f'<text x="{511+w:.1f}" y="{y+11}" font-family="Consolas, monospace" font-size="6.7" font-weight="700" fill="{"#b80b2a" if col=="#ff1e42" else "#18080e"}">{txt}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 166" width="100%">
  <rect x="0" y="0" width="710" height="166" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="192" y="17" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.4" font-weight="700" fill="#18080e">A. Live Extreme-Context GPU KV VRAM (1M Qwen4 &amp; 256K Gemma 4)</text>
  {''.join(l_svg)}
  <line x1="380" y1="12" x2="380" y2="156" stroke="#e4ccd3"/>
  <text x="546" y="17" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.4" font-weight="700" fill="#18080e">B. Gemma 4 31B Live 32K Decode (2 KB E8 LUT: 2.10x Jump)</text>
  {''.join(r_svg)}
</svg>"""


def svg_fig4_thermometer_and_fractal() -> str:
    # Left Panel: Frontier Thermometer phi_f vs live dLSE(e8, g=1.4704) across 31B & 26B-A4B layers
    # Showing the knife-edge phi_f = +1.0 phase boundary separating L47/L53/L59 from all 17 aligned layers!
    pts = [
        ("31B L59", -0.24, 0.844, True),
        ("31B L53", -0.12, 2.733, True),
        ("31B L47",  0.63, 2.241, True),
        ("26B L5",   1.03, 0.368, False),
        ("26B L23",  1.07, 0.967, False),
        ("26B L29",  1.28, 0.386, False),
        ("31B L29",  1.46,-0.169, False),
        ("31B L11",  1.52, 0.898, False),
        ("26B L11",  1.85, 0.239, False),
        ("26B L17",  1.98, 0.604, False),
        ("31B L41",  2.19, 0.909, False),
        ("31B L17",  2.22, 0.582, False),
        ("31B L5",   2.59, 0.678, False),
        ("31B L35",  2.71, 0.650, False),
        ("26B L17*", 2.85,-0.145, False),
        ("31B L23",  2.98,-0.163, False),
    ]
    lx0, lx1, ly0, ly1 = 44, 344, 32, 148
    xmin, xmax = -0.6, 3.2
    ymin, ymax = -0.4, 3.0
    def sx(v): return lx0 + (v - xmin) / (xmax - xmin) * (lx1 - lx0)
    def sy(v): return ly1 - (v - ymin) / (ymax - ymin) * (ly1 - ly0)
    bx = sx(1.0)
    l_dots = []
    for lbl, pf, dl, is_cone in pts:
        cx, cy = sx(pf), sy(dl)
        fill = "#ff1e42" if is_cone else "#2b1e24"
        r = "4.0" if is_cone else "2.8"
        l_dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="#fff" stroke-width="0.8"/>')
        if is_cone:
            if lbl == "31B L53":
                l_dots.append(f'<text x="{cx+6:.1f}" y="{cy+2:.1f}" font-family="Consolas, monospace" font-size="6.1" font-weight="700" fill="#b80b2a">{lbl} ({dl:+.2f})</text>')
            elif lbl == "31B L47":
                l_dots.append(f'<text x="{cx+6:.1f}" y="{cy+2:.1f}" font-family="Consolas, monospace" font-size="6.1" font-weight="700" fill="#b80b2a">{lbl} ({dl:+.2f})</text>')
            else:
                l_dots.append(f'<text x="{cx+6:.1f}" y="{cy+2:.1f}" font-family="Consolas, monospace" font-size="6.1" font-weight="700" fill="#b80b2a">{lbl} ({dl:+.2f})</text>')

    # Right Panel: Gemma 4 26B-A4B 3-Tier Fractal Pareto Dominance (Speed + Code Wall vs Stock FP16)
    bars = [
        ("16K Stock FP16 (5.29G)", 33.28, "#6e6268", "33.28 t/s"),
        ("16K 2-Tier E8 (0.29G)",  29.82, "#8f1d34", "29.82 t/s"),
        ("16K 3-Tier Frac (0.30G)",38.26, "#ff1e42", "38.26 t/s (+15.0%!)"),
        ("32K Stock FP16 (5.29G)", 31.04, "#6e6268", "31.04 t/s"),
        ("32K 3-Tier Frac (0.30G)",32.01, "#ff1e42", "32.01 t/s (+3.1%!)"),
        ("128K .phasepkt (222MB)", 22.05, "#c91032", "22.05 t/s (1.73s rest!)"),
    ]
    r_svg = []
    for i, (lbl, val, col, txt) in enumerate(bars):
        y = 32 + i * 20
        w = (val / 42.0) * 118.0
        r_svg.append(f'<text x="388" y="{y+10}" font-family="Consolas, monospace" font-size="6.7" fill="#22181c">{lbl}</text>')
        r_svg.append(f'<rect x="514" y="{y}" width="{w:.1f}" height="12.5" rx="2.5" fill="{col}"/>')
        r_svg.append(f'<text x="{518+w:.1f}" y="{y+10}" font-family="Consolas, monospace" font-size="6.5" font-weight="700" fill="{"#b80b2a" if col=="#ff1e42" else "#18080e"}">{txt}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 176" width="100%">
  <rect x="0" y="0" width="710" height="176" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="194" y="16" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.2" font-weight="700" fill="#18080e">A. Frontier Thermometer Boundary (phi_f vs Live dLSE on 31B &amp; 26B)</text>
  <rect x="{lx0}" y="{ly0}" width="{lx1-lx0}" height="{ly1-ly0}" fill="#ffffff" stroke="#e6d6dc"/>
  <rect x="{lx0}" y="{ly0}" width="{bx-lx0:.1f}" height="{ly1-ly0}" fill="#ffe8ee" opacity="0.72"/>
  <line x1="{bx:.1f}" y1="{ly0}" x2="{bx:.1f}" y2="{ly1}" stroke="#ff1e42" stroke-width="1.3" stroke-dasharray="3,2"/>
  <line x1="{lx0}" y1="{sy(0.47):.1f}" x2="{lx1}" y2="{sy(0.47):.1f}" stroke="#d4bcc4" stroke-dasharray="2,2"/>
  <text x="{lx0+4}" y="{ly1-6}" font-family="Consolas, monospace" font-size="5.9" font-weight="700" fill="#b80b2a">ANTI-ALIGNED CONE (&lt;1.0)</text>
  <text x="{bx+8:.1f}" y="{ly0+11}" font-family="Consolas, monospace" font-size="6.0" fill="#4a3840">ALIGNED PHASE (~+0.47 nats)</text>
  {''.join(l_dots)}
  <text x="15" y="92" text-anchor="middle" transform="rotate(-90 15 92)" font-family="Segoe UI, Arial" font-size="7.0" fill="#4a3840">Live dLSE (nats)</text>
  <text x="194" y="166" text-anchor="middle" font-family="Consolas, monospace" font-size="6.6" fill="#5e4952">Exact FP16 Frontier Excess phi_f = LSE_f - ln(n_front) | 100% Separation @ 1.0</text>

  <line x1="376" y1="12" x2="376" y2="164" stroke="#e4ccd3"/>
  <text x="544" y="16" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.2" font-weight="700" fill="#18080e">B. Gemma 4 26B-A4B 3-Tier Fractal Speed (Beats Stock FP16!)</text>
  {''.join(r_svg)}
  <text x="544" y="166" text-anchor="middle" font-family="Consolas, monospace" font-size="6.5" fill="#5e4952">256K KV: 0.299 GiB (17.7x cut) | CODE-24: 22/24 in 182.9s (20% faster!)</text>
</svg>"""


def build_html() -> str:
    fig1 = svg_fig1_free_energy_ucurve()
    fig2 = svg_fig2_spectral_depth()
    fig3 = svg_fig3_vram_and_lut()
    fig4 = svg_fig4_thermometer_and_fractal()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Phase Memory Physics: Thermodynamic Gauge Memory White Paper</title>
<style>
  @page {{
    size: letter;
    margin: 0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #161114;
    font-size: 8.3pt;
    line-height: 1.34;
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
    background: linear-gradient(135deg, #060205 0%, #1d0510 62%, #0a0308 100%);
    color: #f8f2f4;
    padding: 13px 16px 11px;
    border-radius: 8px;
    border-left: 5px solid #ff1e42;
    margin-bottom: 9px;
  }}
  .venue {{
    font-family: Consolas, monospace;
    font-size: 7.2pt;
    letter-spacing: 0.8px;
    color: #ff6b84;
    text-transform: uppercase;
    margin-bottom: 4px;
  }}
  h1 {{
    font-size: 14.6pt;
    line-height: 1.15;
    margin: 0 0 5px;
    font-weight: 800;
    color: #ffffff;
  }}
  .subtitle {{
    font-size: 8.4pt;
    color: #e8d4dc;
    margin-bottom: 5px;
  }}
  .authors {{
    font-size: 7.6pt;
    color: #cfbac2;
  }}
  .authors span {{ color: #ff7c91; font-family: Consolas, monospace; font-size: 7.2pt; }}
  .abstract-box {{
    background: #faf5f7;
    border: 1px solid #e6ced6;
    border-left: 3.5px solid #d61335;
    border-radius: 5px;
    padding: 7.5px 10.5px;
    margin-bottom: 9px;
    font-size: 7.85pt;
    line-height: 1.32;
  }}
  .abstract-box .abs-h {{
    font-family: Consolas, monospace;
    color: #b80b2a;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    font-size: 7.5pt;
  }}
  .cols {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 15px;
  }}
  h2 {{
    font-size: 9.8pt;
    color: #16060b;
    border-bottom: 1.4px solid #e8cfd7;
    padding-bottom: 2px;
    margin: 8px 0 5px;
    font-weight: 800;
  }}
  h2 .sec-num {{ color: #d61335; font-family: Consolas, monospace; margin-right: 4px; }}
  h3 {{
    font-size: 8.5pt;
    color: #9e0c27;
    margin: 6px 0 3px;
    font-weight: 700;
  }}
  p {{ margin: 0 0 5px; text-align: justify; }}
  ul, ol {{ margin: 2px 0 5px; padding-left: 16px; }}
  li {{ margin-bottom: 2.5px; }}
  .eq-box {{
    background: #fbf6f8;
    border: 1px solid #e8d2d9;
    border-left: 3px solid #ff1e42;
    border-radius: 4px;
    padding: 5px 8px;
    margin: 5px 0;
    font-family: Consolas, monospace;
    font-size: 7.25pt;
    color: #18080e;
    line-height: 1.35;
    white-space: pre-wrap;
  }}
  .theorem-box {{
    background: #fff5f7;
    border: 1.2px solid #e5a9b7;
    border-radius: 5px;
    padding: 6.5px 9px;
    margin: 6px 0;
    font-size: 7.9pt;
  }}
  .theorem-box .th-title {{
    font-family: Consolas, monospace;
    font-size: 7.4pt;
    font-weight: 700;
    color: #b80b2a;
    text-transform: uppercase;
    margin-bottom: 3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 7px;
    font-size: 7.25pt;
  }}
  th {{
    background: #18060d;
    color: #ffffff;
    font-family: Consolas, monospace;
    font-weight: 700;
    padding: 3.5px 5px;
    text-align: left;
    border: 1px solid #381421;
  }}
  td {{
    padding: 3px 5px;
    border: 1px solid #e5d2d8;
    vertical-align: top;
  }}
  tr.hi td {{
    background: #fff0f3;
    font-weight: 700;
  }}
  .code-block {{
    background: #0c0508;
    color: #f6e7ec;
    font-family: Consolas, monospace;
    font-size: 6.95pt;
    line-height: 1.32;
    padding: 6px 8px;
    border-radius: 5px;
    border-left: 3px solid #ff1e42;
    margin: 5px 0;
    white-space: pre-wrap;
  }}
  .fig-wrap {{
    margin: 6px 0 7px;
  }}
  .fig-cap {{
    font-size: 7.2pt;
    color: #4b3940;
    margin-top: 2px;
    line-height: 1.28;
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    margin: 4px 0 8px;
  }}
  .kpi {{
    background: #14050b;
    color: #ffffff;
    border-radius: 5px;
    padding: 6px 8px;
    border-top: 2.5px solid #ff1e42;
  }}
  .kpi .v {{ font-size: 11.2pt; font-weight: 800; color: #ffffff; }}
  .kpi .l {{ font-family: Consolas, monospace; font-size: 6.4pt; color: #ff8298; margin-top: 1px; }}
  .kpi .s {{ font-size: 6.4pt; color: #cbb6be; }}
  code {{
    font-family: Consolas, monospace;
    font-size: 7.3pt;
    background: #f5ebef;
    padding: 0.5px 3px;
    border-radius: 2.5px;
    color: #8f0c25;
  }}
  .pfoot {{
    margin-top: auto;
    padding-top: 5px;
    border-top: 1px solid #e5d2d8;
    display: flex;
    justify-content: space-between;
    font-family: Consolas, monospace;
    font-size: 6.8pt;
    color: #6b565e;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page">
  <div class="title-banner">
    <div class="venue">Technical White Paper &bull; PhaseAttn Engine v9.0 &bull; 12 Cross-Language Rust SHA-256 Receipts</div>
    <h1>Phase Memory Physics: Self-Calibrating Thermodynamic Gauge Memory &amp; 3-Tier Fractal Hierarchy</h1>
    <div class="subtitle">Lossless Attention Quotients, Branchless 2 KB E8 Lattices, Zero-Flag REM-Thermometer Equilibrium, and L1/L2/L3 Fractal KV Memory Faster Than Uncompressed FP16</div>
    <div class="authors">James Jackson (<span>@unifiedenergy11</span>) &bull; Live Hardware Proofs: AMD Radeon 8060S (Vulkan 1.4, RDNA 3.5) &bull; <span>github.com/jacksonjp0311-gif/phase-attn</span></div>
  </div>

  <div class="kpi-strip">
    <div class="kpi"><div class="v">0.299 GiB</div><div class="l">26B-A4B 256K 3-TIER KV</div><div class="s">17.7x cut (16.08G tot), +15% vs FP16!</div></div>
    <div class="kpi"><div class="v">40 / 40</div><div class="l">ZERO-FLAG AUTO-BIAS</div><div class="s">0 edits on 31B+26B, 7.2148 Qwen4 PPL</div></div>
    <div class="kpi"><div class="v">1.73 sec</div><div class="l">128K .phasepkt RESTORE</div><div class="s">954x faster than prefill, 22.05 t/s</div></div>
    <div class="kpi"><div class="v">1.61-2.59G</div><div class="l">QWEN4-35B 1M CONTEXT</div><div class="s">9.64x-15.51x cut, 57/60 MATH, 23/24 CODE</div></div>
  </div>

  <div class="abstract-box">
    <span class="abs-h">Abstract.</span> Long-context autoregressive transformers face a severe memory wall: at 1,048,576 tokens (1M), <code>Qwen4-35B-A3B</code> requires 25.00 GiB of FP16 KV and sparse-indexer VRAM; at 262,144 tokens (256K), Google's dense <code>Gemma 4 31B</code> requires 21.172 GiB KV (38.237 GiB total) and sparse MoE <code>Gemma 4 26B-A4B</code> requires 5.293 GiB KV (21.077 GiB total). Conventional uniform KV quantizers fail catastrophically below 3 bits due to spinning RoPE carriers, compounding autoregressive noise, and mixed-precision softmax bias. We formulate <strong>Phase Memory Physics (Thermodynamic Gauge Memory)</strong>, a unified <strong>seven-law</strong> theory validated with zero retraining across five models spanning four families (<code>Qwen2.5</code>, <code>Llama</code>, <code>Qwen4-35B-A3B</code>, <code>Gemma 4 31B</code>, and <code>Gemma 4 26B-A4B</code>) and cryptographically sealed across <strong>12 cross-language Python + Rust SHA-256 receipts</strong>. Combining lossless gauge reduction (8x Compact QSA + 1.60x K=V Fusion), branchless 2 KB E8 lattices (2.10x 32K speedup, exact H64 subset E8 symmetry), a lossless FP16 working frontier, our zero-flag <strong>REM-Thermometer Self-Calibrating Law</strong> (40/40 exact across 31B + 26B-A4B and 7.2148 PPL on Qwen4), and <strong>3-Tier Fractal Memory</strong> (<code>FP16[512] -&gt; phase_q2[8192] -&gt; phase_e8[256K]</code>), <code>PhaseGemma4-26B-A4B</code> runs full 256K in <strong>0.299 GiB total KV</strong> (17.70x cut) while beating uncompressed Stock FP16 on 16K decode (+15.0%, 38.26 t/s), 32K decode (+3.1%, 32.01 t/s), and blind <code>CODE-EXEC-24</code> wall time (22/24 in 182.9s, 20.0% faster), restoring a <strong>128K (122,261-tok) <code>.phasepkt</code> in 1.73s (954.1x faster)</strong>.
  </div>

  <div class="cols">
    <div>
      <h2><span class="sec-num">1.</span>Introduction: The Memory Wall as Physics</h2>
      <p>Modern inference engines treat key-value (KV) caches as flat, homogeneous FP16 arrays. When context reaches 256K to 1M tokens, KV storage surpasses the model weights themselves. Naive low-bit quantization collapses rapidly: stock <code>q2_0</code> destroys <code>Qwen4-35B</code> on Turn 4 of an unconstrained 16-turn agentic audit (0/7 strict JSON, 0/22 multi-hop links, +0.989 WikiText-2 PPL drift).</p>
      <p>Across 12 bare-metal GPU receipts on an AMD Radeon 8060S (Vulkan 1.4), we show that sub-2-bit KV failure is not an irreducible information wall. Instead, attention memory obeys <strong>seven governing physical laws</strong>: (I) lossless gauge/adjoint reduction, (II) asymmetric isotropic lattice packing (R_K &gt; R_V), (III) biphasic working-memory separation, (IV) two-moment thermodynamic equalization, (V) architecture-conditioned depth bottlenecks and portable <code>.phasepkt</code> packets, (VI) zero-flag REM-Thermometer self-calibration, and (VII) 3-Tier Fractal Memory hierarchies.</p>

      <h2><span class="sec-num">2.</span>Law I: Lossless Gauge Reduction</h2>
      <p>Before quantizing a single bit, attention tensors contain exact symmetry quotients and algebraic redundancies whose removal is mathematically lossless.</p>
      <h3>2.1 Co-Rotating Pre-RoPE Gauge &amp; Exact NoPE Shift</h3>
      <p>Under RoPE, keys spin as z_m^post(t) = exp(i*theta_m*t) * z_m^pre(t). Across real <code>Qwen2.5</code>, <code>Llama</code>, and <code>Qwen4-35B</code> weights, <strong>57.2% to 81.7%</strong> of RoPE key energy is a stationary Pre-RoPE DC carrier mu_m^pre. Unwinding into the co-rotating frame cuts high-frequency key variance by <strong>3.61x to 8.45x</strong> (Receipts #2, #5).</p>
      <p>On non-rotary (NoPE) dimensions (192/256 in Qwen4; 384/512 in Gemma 4), subtracting any static mean mu_K adds a constant shift (-q^T mu_K / sqrt(d)) to all logits, which softmax cancels identically (verified on Qwen4: <code>out_cos = 1.00000000</code>, <code>attn_kl = 1.54e-09</code>). Likewise, Value carrier subtraction obeys Identity A: sum_j a_j(v_j - mu_V) + mu_V = sum_j a_j v_j, eliminating 35.7% avg (54.7% peak on Layer 19) stationary Value energy.</p>
    </div>

    <div>
      <h3>2.2 Operator Quotients: 8x Compact QSA &amp; 1.60x Algebraic K=V Fusion</h3>
      <p><strong>8x Lossless Compact QSA Indexer (Qwen4, Receipt #8):</strong> Qwen4 pools sparse indexer keys by <code>kpool=4</code>, yet upstream <code>llama.cpp</code> allocates 2x128 rows per token, wasting 87.5% of indexer VRAM. Storing pooled keys plus a 4,096-row FP16 ring (10 MiB) cuts 1M indexer VRAM from 5.00 GiB to 0.635 GiB FP16 with bit-exact 32K WikiText-2 parity (<code>6.6228 == 6.6228</code>, 0.0000 diff), and 0.351 GiB (<code>q8_0</code>) / 0.190 GiB (<code>q4_0</code>).</p>
      <p><strong>Breakthrough #6: Gemma 4 Algebraic K=V Fusion (Receipt #10):</strong> In all 10 global 256K layers of <code>Gemma 4 31B</code> (<code>blk.5, 11, ..., 59</code>, H_kv=4, d=512), weights share K and V (<code>k_eq_v = true</code>, zero <code>attn_v.weight</code>), V is unit-sphere RMS-normalized, and NeoX proportional RoPE rotates only 25% of dims (<code>[0..63, 256..319]</code>), leaving <strong>384 exact NoPE dims</strong> (<code>rope_freqs = 1e+30</code>). Applying the adjoint identity:</p>
      <div class="eq-box">Q_nope^T K_nope = Q_nope^T (gamma_K_nope * V_nope) = (Q_nope * gamma_K_nope)^T V_nope
Unified H64 Layout: [ K_rope (128) | V_nope (384) | V_rope_src (128) ] = 640 dims/head
Lossless Pre-Quant Cut: 1024 / 640 = 1.60x (exact multiple of 64 for H64 blocks!)</div>
      <p>In Vulkan FlashAttention (<code>flash_attn{{,_cm1,_cm1_flip}}.comp</code>), sub-block <code>v_misalign_blocks</code> (= 2 blocks for 128 dims) packs into unused bits 16..23 of <code>p.mask_n_head_log2</code> (zero push-constant growth, zero buffer copy) across <code>f16</code>, <code>phase_q3</code>, <code>phase_q2</code>, and <code>phase_e8</code>. Gate-0 unfused 1,901-token logprob matches Stock FP16 identically (<code>-0.000060</code> vs. <code>-0.000076</code>).</p>

      <h2><span class="sec-num">3.</span>Law II: Isotropic Packing &amp; 2 KB E8 LUT</h2>
      <p>Orthogonal <code>H64</code> Walsh-Hadamard mixing transforms residuals into isotropic N(0, sigma^2 I_64). We implement three zero-calibration native GGML formats: <code>phase_q3</code> (3.25 bpe, 4.92x, 8-level Lloyd-Max), <code>phase_q2</code> (2.25 bpe, 7.11x, 4-level Lloyd-Max), and <code>phase_e8</code> (1.125 bpe, 14.22x, exact 240-root Conway-Sloane E8 spherical lattice).</p>
    </div>
  </div>

  <div class="pfoot"><span>Phase Memory Physics White Paper (Engine v9.0) | James Jackson</span><span>Page 1 of 7</span></div>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page">
  <div class="cols">
    <div>
      <h3>3.1 Cracking Open Problem #4: Branchless 2 KB Packed E8 LUT</h3>
      <p>In Engine v7.0, <code>Gemma 4 31B</code> <code>v7_keqv_e8</code> decoded at only <code>3.18 t/s</code> at 32K (1,323.34s bench wall) despite reading 18.16x less KV memory than FP16. Profiling isolated the bottleneck to warp-divergent branching (<code>if (idx &lt; 112u)</code> + pair lookups + <code>bitCount</code>) inside <code>phase_e8_decode4</code> executed per 4 elements of K and V across 32K x 512 dims.</p>
      <p><strong>Exact Algebraic Packing:</strong> Every coordinate of all 240 E8 roots belongs to <code>{{-2, -1, 0, +1, +2}} * (1/sqrt(8))</code>. Thus every 4-element half-vector packs losslessly into one <code>uint32_t</code> (4 signed <code>int8_t</code> lanes). The entire 256 x 2 codebook fits in <strong>2,048 bytes (2 KB)</strong> of L0 GPU constant cache (<code>max_err = 1.19e-09</code> across all 512 entries):</p>
      <div class="code-block">vec4 phase_e8_decode4(uint idx, uint half4) {{
    const uint p = c_phase_e8_lut[(idx &lt;&lt; 1) | half4];
    return vec4(
        float(bitfieldExtract(int(p),  0, 8)),
        float(bitfieldExtract(int(p),  8, 8)),
        float(bitfieldExtract(int(p), 16, 8)),
        float(bitfieldExtract(int(p), 24, 8))
    ) * 0.3535533905932738;
}}</div>
      <p><strong>Live 32K Radeon 8060S Verification (Receipt #11, Gate 3A):</strong> Eliminating branch divergence doubled 32K decode speed by <strong>2.10x (+109.7%)</strong> from <code>3.18 t/s</code> to <strong><code>6.67 t/s</code></strong> (80.36% of Stock FP16's 8.30 t/s) while cutting total 32K bench wall time by <strong>517.37s</strong> (1,323.34s -&gt; 805.97s). At 16K, decode hits <code>7.35 t/s</code> (257.92s wall) with exact <code>'London'</code> parity (<code>-0.004572</code>, 99.54% confidence).</p>
    </div>

    <div>
      <h2><span class="sec-num">4.</span>Law III: Biphasic Working Memory</h2>
      <p>Perturbation analysis on <code>Qwen4-35B</code> (Receipt #9) proved that <strong>78.5% of live attention mass</strong> resides in the rolling local working frontier (W = 512..1024 tokens), vs. only 2.85% in static sinks. Autoregressive generation forms a <strong>closed feedback loop</strong> over recent tokens (x_t -&gt; x_(t+1)): quantization noise inside this loop compounds exponentially into syntax failure or repetition collapse. Long-range archive lookups [0..f0-1] are <strong>open-loop read-only</strong> and tolerate 10x-21x compression without compounding.</p>
      <p>Engine v7/v8 lifts our <code>10-20 MiB</code> lossless FP16 ring buffer (<code>PHASEATTN_FRONTIER=W</code>) into shared <code>build_attn()</code> (all GQA) and <code>build_attn_iswa_impl()</code> (all ISWA global layers), fused algebraically with the quantized archive via exact <code>ggml_flash_attn_ext_lse</code> Split-KV online softmax (<code>0.000000</code> Layer-3 CPU diff):</p>
      <div class="eq-box">[w_a, w_f] = softmax([LSE_a + delta_b,  LSE_f])
O_merged   = w_a * O_a + w_f * O_f</div>
      <h3>4.1 Breakthrough #7: Post-Restore Token-#1 Frontier</h3>
      <p>When restoring a <code>.phasepkt</code> onto a wiped GPU, <code>front_cell_id</code> is cleared for restored archive cells [0..n_restored-1]. Previously this left <code>fmode = 0</code> until W new tokens accumulated, causing 16K Gemma 4 E8 to collapse into <code>-S-S-S-</code> (0/10 recall). Engine v7/v8 dynamically walks backwards in <code>get_frontier_f0(n_kv)</code> over live frontier-tracked cells so FP16 working memory activates on <strong>token #1 post-restore</strong> (n_front = n_kv - f0 &lt;= W), immediately eliminating collapse with zero extra <code>.phasepkt</code> bytes.</p>
    </div>
  </div>

  <div class="fig-wrap">
    {fig3}
    <div class="fig-cap"><strong>Figure 1.</strong> (A) Live extreme-context KV VRAM on Radeon 8060S: <code>Qwen4-35B</code> 1M context drops from 25.00 GiB to 1.61-2.59 GiB; <code>Gemma 4 31B</code> 256K drops from 21.17 GiB to 2.02 GiB (flagship, fitting 31B+256K in 19.09 GiB on a 24 GB GPU) and 1.17 GiB total / 0.928 GiB global E8 (21.56x global cut). (B) Branchless 2 KB E8 LUT doubles Gemma 4 32K decode speed (3.18 -&gt; 6.67 t/s, 2.10x).</div>
  </div>

  <h2><span class="sec-num">5.</span>Law IV: The Two-Moment Free-Energy Temperature Equalization Theorem</h2>
  <div class="theorem-box">
    <div class="th-title">Theorem 1 (Stein / Pythagorean Two-Moment Equalization for Mixed-Precision Attention)</div>
    Let k be an isotropic Gaussian key vector and k_hat its optimal MMSE quantizer with distortion D = NMSE_K and contraction alpha = 1 - D. By MMSE orthogonality E[k_hat^T (k - k_hat)] = 0, we have E[||k_hat||^2] = alpha E[||k||^2], yielding the exact orthogonal decomposition <code>k_hat = alpha * k + eps</code> with <code>eps perp k</code> and <code>||eps||^2 = alpha(1 - alpha)||k||^2</code>. Scaling archive logits by beta &gt; 0 against query q (true needle logit s*, distractor variance sigma_0^2) gives:
    <div class="eq-box">First Moment (Mean Needle Logit):   E[beta * q^T k_hat*] = beta * alpha * s*
Second Moment (Distractor Variance): Var(beta * q^T k_hat_j) = beta^2 * (alpha^2 + alpha*(1-alpha)) * sigma_0^2 = beta^2 * alpha * sigma_0^2
Dual Canonical Gains:                beta_ent = alpha^(-1/2) [Variance-Matched]  |  beta_mean = alpha^(-1) [Mean-Matched]
Gaussian Noise Partition Inflation:  Delta_F(beta=alpha^-1) = ((1 - alpha) / (2 * alpha)) * sigma_0^2  (for dense N_eff &gt;&gt; W)</div>
    Applying <code>beta = alpha^(-1)</code> inside the archive pass <code>fa_a</code> while adding negative log-prior partition bias <code>delta_b* = -Delta_F</code> to <code>LSE_a</code> prior to Split-KV merge simultaneously eliminates the <code>exp(-NMSE_K * s*)</code> archive suppression (~3,000x at s*=25 for E8) AND cancels bloated distractor partition mass stealing softmax weight from the FP16 frontier, with <strong>zero extra VRAM bytes</strong>.
  </div>

  <div class="pfoot"><span>Phase Memory Physics White Paper (Engine v9.0) | James Jackson</span><span>Page 2 of 7</span></div>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page">
  <h2><span class="sec-num">5.2</span>Live Experimental Proof of the Free-Energy U-Curve (Open Problems #1 &amp; #3 Solved)</h2>
  <p>Theorem 1 makes two razor-sharp quantitative predictions: (1) on a <strong>dense global archive</strong> (<code>Gemma 4 31B</code>, 15,695 tokens, <code>phase_e8</code> alpha = 0.6801, <code>(1-alpha)/(2*alpha) = 0.2352</code>), mean-matched gain <code>1.4704</code> without partition bias leaves bloated archive noise mass that causes slight Value blurs (7/10 exact), and subtracting <code>delta_b* ~ -3.0 to -4.5</code> (matching sigma_0 ~ 3.6-4.4) should lift recall monotonically to <strong>10/10 (0 edits)</strong> before sharp over-suppression beyond -6.0; (2) on a <strong>sparse top-K archive</strong> (<code>PhaseQwen4-35B</code> QSA, <code>n_sel = 256</code>), pruned distractor count N_eff reduces optimal <code>|delta_b*|</code> to ~0.5 nats.</p>

  <div class="fig-wrap">
    {fig1}
    <div class="fig-cap"><strong>Figure 2.</strong> Direct live Radeon 8060S confirmation of Theorem 1 across two unrelated architectures (Receipt #11). (A) Pure 0.928 GiB global 256K <code>Gemma 4 31B</code> (1.125-bit E8, zero extra bits) marches monotonically from 1/10 (115 edits) -&gt; 6/10 -&gt; 7/10 -&gt; 8/10 -&gt; 9/10 -&gt; <strong>10/10 (0 edits, 100% spelling-perfect at delta_b = -3.0 to -4.5, 7.95 t/s)</strong>, then drops to 1/10 at -6.0 and 0/10 at -9.0. (B) <code>PhaseQwen4-35B</code> sparse QSA (n_sel=256) at 32K exhibits the identical U-curve centered at smaller <code>delta_b* = -0.5</code> (PPL 7.2600 -&gt; 7.2147 -&gt; 7.2296 -&gt; 7.3454).</div>
  </div>

  <div class="cols">
    <div>
      <h3>Gemma 4 31B 16K Pure 1.125b E8 Sweep (0.928 GiB Global)</h3>
      <table>
        <thead><tr><th>Gain / Bias</th><th>Exact</th><th>Loc.</th><th>Edits</th><th>16K t/s</th><th>Regime</th></tr></thead>
        <tbody>
          <tr><td><code>1.000 /  0.0</code></td><td>1/10</td><td>1/10</td><td>115</td><td>7.63</td><td>Archive blind</td></tr>
          <tr><td><code>1.213 /  0.0</code></td><td>6/10</td><td>8/10</td><td>17</td><td>7.64</td><td>Var-matched</td></tr>
          <tr><td><code>1.340 /  0.0</code></td><td>7/10</td><td>10/10</td><td>4</td><td>7.82</td><td>Transition</td></tr>
          <tr><td><code>1.470 /  0.0</code></td><td>7/10</td><td>10/10</td><td>3</td><td>7.21</td><td>Mean-matched</td></tr>
          <tr><td><code>1.470 / -0.5</code></td><td>8/10</td><td>10/10</td><td>2</td><td>7.75</td><td>Bias canceling</td></tr>
          <tr><td><code>1.470 / -1.5</code></td><td>9/10</td><td>10/10</td><td>1</td><td>6.24</td><td>Near optimum</td></tr>
          <tr class="hi"><td><code>1.470 / -3.0</code></td><td>10/10</td><td>10/10</td><td>0</td><td>6.23</td><td>Optimum basin</td></tr>
          <tr class="hi"><td><code>1.470 / -4.5</code></td><td>10/10</td><td>10/10</td><td>0</td><td>7.95</td><td>100% Exact!</td></tr>
          <tr><td><code>1.470 / -6.0</code></td><td>1/10</td><td>2/10</td><td>80</td><td>7.89</td><td>Over-suppressed</td></tr>
          <tr><td><code>1.470 / -9.0</code></td><td>0/10</td><td>0/10</td><td>128</td><td>7.87</td><td>Total cutoff</td></tr>
        </tbody>
      </table>
      <p><strong>Key Discovery (Open Problem #3 Dissolved):</strong> The 3 single-character blurs observed in v7.0 (<code>1428L75</code>, <code>97s42</code>, <code>18H640</code>) were not an irreducible 1.125-bit Value floor. Subtracting <code>delta_b = -3.0 to -4.5</code> from <code>LSE_a</code> eliminated every single edit (<strong>10/10 exact, 0 edits, 0 extra VRAM bytes</strong>).</p>
    </div>

    <div>
      <h3>PhaseQwen4-35B Sparse QSA Depth Sweep (WT-2 PPL)</h3>
      <table>
        <thead><tr><th>Depth</th><th>g=1.00</th><th>g=1.21</th><th>g=1.47, b=0</th><th>b=-0.5</th><th>b=-1.5</th><th>b=-3.0</th></tr></thead>
        <tbody>
          <tr><td><code>4K</code></td><td>8.1932</td><td>8.0858</td><td>7.9791</td><td>8.0746</td><td><strong>7.9558</strong></td><td>8.0873</td></tr>
          <tr><td><code>16K</code></td><td>4.3073</td><td>4.2205</td><td><strong>4.1169</strong></td><td>4.1296</td><td>4.1412</td><td>4.2033</td></tr>
          <tr class="hi"><td><code>32K</code></td><td>-</td><td>7.3825</td><td>7.2600</td><td><strong>7.2147</strong></td><td>7.2296</td><td>7.3454</td></tr>
        </tbody>
      </table>
      <p>Notice how both canonical constants in v6.0 emerge naturally from Theorem 1: for <code>phase_q3</code> (alpha=0.9664) and <code>phase_q2</code> (alpha=0.8848), <code>alpha^(-1/2)</code> gives <code>1.0172</code> and <code>1.0631</code> (preserving exact distractor entropy while alpha^(1/2) = 0.941 remains near unity); for <code>phase_e8</code> (alpha=0.6801), <code>alpha^(-1) = 1.4704</code> cures the 3,000x suppression while <code>delta_b*</code> removes the second-moment partition bloat.</p>
      <p>Because optimal <code>|delta_b*|</code> scales with effective archive distractor count N_eff (0.5 nats for QSA sparse 256 vs. 3.0-4.5 nats for Gemma 4 dense 15.7K, with sharp cutoff above 6.0), Engine v8.0 exposes <code>PHASEATTN_ARCH_LSE_BIAS</code> cleanly rather than hard-coding one universal bias.</p>
    </div>
  </div>

  <div class="pfoot"><span>Phase Memory Physics White Paper (Engine v9.0) | James Jackson</span><span>Page 3 of 7</span></div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page">
  <h2><span class="sec-num">6.</span>Law V: Static Spectral Anatomy &amp; Pre-Registered Falsification (X5)</h2>
  <p>To test whether critical high-sensitivity layers can be predicted purely from static GGUF weights with zero tokens evaluated (Open Problem #2), we computed the static synthesis-bus score across all 10 full-attention layers of both <code>Qwen4-35B-A3B</code> and <code>Gemma 4 31B</code>:</p>
  <div class="eq-box">S_l = ||gamma_Q,l * gamma_K,l||_2 * ||W_O,l^(eff)||_F * sqrt(PR(W_O,l^(eff))),    PR(W) = (sum_i sigma_i^2)^2 / (sum_i sigma_i^4)</div>

  <div class="fig-wrap">
    {fig2}
    <div class="fig-cap"><strong>Figure 3.</strong> Zero-data static GGUF spectral audit (Receipt #11). (A) On <code>Qwen4-35B-A3B</code>, the penultimate QSA layer <strong>L35 (87.5% depth)</strong> ranks #1 across every static metric (<code>||W_O||_F=101.55</code>, <code>PR=1275.3</code>, <code>||W_V||_F=56.76</code>, <code>S=8.17M</code>, +43.6% above #2 L31). (B) On <code>Gemma 4 31B</code>, penultimate global layer <strong>L53 (88.3% depth)</strong> also hits peak rank (<code>PR=3164.7</code>, 77.57x L5's <code>40.8</code>), while live negative-control testing falsified late-rank water-filling on ISWA and revealed the <code>[L5, L59]</code> boundary pair.</div>
  </div>

  <div class="cols">
    <div>
      <h3>6.1 Pre-Registered Live Water-Filling Test (Gemma 4 31B)</h3>
      <p>Before running any GPU water-filling test on Gemma 4, we pre-registered <code>Top-2 = [53, 41]</code> (highest S_l) vs. negative control <code>Bottom-2 = [59, 5]</code> (lowest S_l: L5 has PR=40.8; L59 has <code>layer_output_scale = 0.036</code>) at identical VRAM (1.099 GiB global @ 256K = 18.20x global cut, uncompensated <code>bias = 0.0</code>):</p>
      <table>
        <thead><tr><th>Config (256K Global)</th><th>Upgraded</th><th>Exact</th><th>Loc.</th><th>Edits</th><th>16K t/s</th></tr></thead>
        <tbody>
          <tr><td>Uniform All-E8 (0.928G)</td><td>None</td><td>7/10</td><td>10/10</td><td>3</td><td>7.21</td></tr>
          <tr><td>Pre-Reg Top-2 (1.099G)</td><td><code>53, 41</code></td><td><strong>0/10</strong></td><td>0/10</td><td>131</td><td>7.70</td></tr>
          <tr><td>Pre-Reg Top-3 (1.184G)</td><td><code>53, 41, 35</code></td><td>8/10</td><td>9/10</td><td>11</td><td>7.90</td></tr>
          <tr><td>Early-Only L5 (1.013G)</td><td><code>5</code></td><td>6/10</td><td>10/10</td><td>4</td><td>7.89</td></tr>
          <tr class="hi"><td>Neg-Ctrl Bot-2 (1.099G)</td><td><code>59, 5</code></td><td><strong>10/10</strong></td><td>10/10</td><td><strong>0</strong></td><td>7.88</td></tr>
          <tr class="hi"><td>All-E8 + Law IV (0.928G)</td><td>None (b=-4.5)</td><td><strong>10/10</strong></td><td>10/10</td><td><strong>0</strong></td><td>7.95</td></tr>
        </tbody>
      </table>
    </div>

    <div>
      <h3>6.2 Refined Law: Hybrid-SSM vs. ISWA Boundary Physics</h3>
      <p>Our negative control worked exactly as scientific discipline demands, falsifying naive late-rank transfer (<strong>Falsification X5</strong>) and uncovering why Hybrid SSM and ISWA models differ:</p>
      <ul>
        <li><strong>Hybrid SSM (Qwen4):</strong> Layers L0-L2 are Gated DeltaNet recurrent SSMs that already carry global context from token 0, and L3 has broad rank (PR=1070.7). Thus late high-rank synthesis bus <strong>L35</strong> is the sole bottleneck (+5 CODE-24, +4 MATH-60 from +0.132 GiB).</li>
        <li><strong>ISWA (Gemma 4):</strong> Layers L0-L4 are 1K-blind SWA layers. Thus <strong>L5</strong> (PR=40.8, 77.6x narrower than L53) is the sole early global gateway feeding 54 downstream layers, and <strong>L59</strong> feeds directly into <code>lm_head</code> with the highest <code>post_attention_norm</code> (1.195) and zero downstream cleanup.</li>
        <li><strong>Unification:</strong> Applying Law IV (<code>delta_b = -3.0 to -4.5</code>) eliminates this ISWA boundary sensitivity uniformly at <strong>0.928 GiB</strong> without upgrading any layers.</li>
      </ul>
    </div>
  </div>

  <h2><span class="sec-num">7.</span>Portable Cognitive State: Zero-Re-Prefill <code>.phasepkt</code> Swarm Memory</h2>
  <div class="cols">
    <div>
      <p>Mainstream multi-agent pipelines exchange raw text transcripts, paying O(N^2) prefill repeatedly. PhaseAttn serializes compressed GPU KV (+ Q8_0 DeltaNet + Compact QSA <code>CIDX</code> on Qwen4) into zero-pickle, SHA-256 verified binary <code>.phasepkt</code> packets with 1-bit tamper rejection.</p>
      <p>In <code>llama-server</code>, <code>lora_should_clear_cache()</code> inspects <code>phaseattn.kv_invariant="true"</code> in GGUF adapter metadata: when a specialist adapter modifies only <code>attn_q</code> and <code>attn_output</code> (0 K/V/SSM tensors), live GPU slots survive LoRA hot-swaps untouched.</p>
    </div>
    <div>
      <ul>
        <li><strong>Qwen4-35B 32K <code>.phasepkt</code> v5 (Receipt #9):</strong> <code>132.26 MB</code> wire size (2.02x smaller than v5 raw, 5.91x vs FP16 KV), wiped GPU Slot 0, hot-swapped to <code>PhaseQwen4-35B-QO-Swarm-Specialist.gguf</code>, restored in <strong>1.65s</strong>, answered with <code>0</code> archive re-prefill tokens and <strong>10/10 recall</strong> (8.67x faster).</li>
        <li><strong>Gemma 4 31B 16K <code>.phasepkt</code> (Receipts #10, #11):</strong> Wiped GPU Slot 0, restored in <strong>3.26-3.76s</strong> with Token-#1 FP16 Frontier active, achieving <strong>10/10 exact recall</strong> in both Flagship q2 (9.15x faster, 9.44 t/s) and Extreme 0.928 GiB E8 + <code>bias=-4.5</code> (7.95 t/s, 0 edits).</li>
      </ul>
    </div>
  </div>

  <div class="pfoot"><span>Phase Memory Physics White Paper (Engine v9.0) | James Jackson</span><span>Page 4 of 7</span></div>
</div>

<!-- ==================== PAGE 5 (NEW IN v9.0: LAWS VI & VII) ==================== -->
<div class="page">
  <h2><span class="sec-num">7.1</span>Law VI (v9.0): Sylvester-Gosset Symmetry &amp; Zero-Flag REM-Thermometer Equilibrium</h2>
  <p>Two mathematical breakthroughs eliminate the final manual parameter (<code>PHASEATTN_ARCH_LSE_BIAS</code>) across all architectures (Receipt #12): (1) <strong>Exact <code>H64 subset E8</code> Symmetry:</strong> because H64 = H8 tensor H8 and every row of H8 has even sign parity, <strong>64/64 rows of H64 map onto exact Type-B E8 roots on all 8 sub-blocks (alpha = 1.0000)</strong>, preserving single-channel outliers/sinks intact; (2) <strong>Direct Live LSE Silicon Probes (<code>PHASEATTN_DIAG_LSE=1</code>):</strong> measuring exact per-head <code>dLSE = LSE_a(quant, beta) - LSE_a(FP16)</code> across <code>Gemma 4 26B-A4B</code> (2K-16K), <code>Gemma 4 31B</code> (4K), and <code>Qwen4-35B</code> (4K-16K) confirmed <code>phase_q2</code> variance matching to <strong>+0.0042 nats</strong> (26B 16K) and <strong>-0.049 nats</strong> (Qwen4 16K), and revealed why 31B needed -3.5 nats while 26B-A4B broke at -3.5 (0/10 @ 32K).</p>

  <div class="theorem-box">
    <div class="th-title">Law VI (Frontier Thermometer Phase Boundary &amp; Zero-Flag REM Self-Calibration)</div>
    Sorting all 20 global layers across Gemma 4 31B and 26B-A4B by exact FP16 frontier excess energy <code>phi_f(h) = LSE_f(h) - ln(n_front)</code> yields a 100% clean phase boundary at <code>phi_f = +1.0</code>: all 17 aligned layers stay near annealed <code>eta = beta^2 * alpha - 1</code> (+0.4704 nats for E8), whereas anti-aligned negative-cone layers (<code>phi_f &lt; 1.0</code>: 31B <code>L47: +2.24 / max +8.78</code>, <code>L53: +2.73 / max +5.23</code>, <code>L59: +0.84</code>) suffer archive hijack. Combining Stein excess <code>eta</code>, Derrida's REM extreme-value factor <code>sqrt(2 ln N_eff)</code>, and live <code>phi_f(h)</code> gives Engine v9.0's <strong>zero-flag default</strong> (4 tiny GPU ops, zero extra KV passes):
    <div class="eq-box">delta_b_auto(h) = -clamp( eta * [ 1.5 + sqrt(2 * ln(N_eff)) * ReLU(1.8 - phi_f(h)) ],  0.0,  4.8 )</div>
  </div>

  <div class="fig-wrap">
    {fig4}
    <div class="fig-cap"><strong>Figure 4.</strong> Engine v9.0 discoveries (Receipt #12). (A) Exact FP16 frontier thermometer <code>phi_f</code> cleanly isolates 31B's anti-aligned negative-cone blowup layers (<code>L47, L53, L59</code>) from all 17 aligned layers of 31B and 26B-A4B. (B) 3-Tier Fractal Memory on <code>Gemma 4 26B-A4B</code> cuts 256K KV 17.7x (5.293 -&gt; 0.299 GiB) while beating Stock FP16 on 16K decode (+15.0%, 38.26 vs 33.28 t/s), 32K decode (+3.1%, 32.01 vs 31.04 t/s), and blind CODE-24 wall time (-20.0%).</div>
  </div>

  <div class="cols">
    <div>
      <h3>Blind 3-Model Zero-Flag Verification (Default ON)</h3>
      <table>
        <thead><tr><th>Model &amp; Task (Pure 1.125b E8)</th><th>b = 0.0</th><th>Oracle</th><th>v9 Zero-Flag</th></tr></thead>
        <tbody>
          <tr class="hi"><td><strong>Gemma 4 31B</strong> 16K (0.93G glb)</td><td>7/10 (3 ed)</td><td>10/10 (-3.5)</td><td><strong>10/10 (0 ed, 8.72 t/s)</strong></td></tr>
          <tr class="hi"><td><strong>Gemma 4 26B</strong> 16K (0.23G glb)</td><td>10/10</td><td>0/10 @ -3.5!</td><td><strong>10/10 (0 ed, 32.0 t/s)</strong></td></tr>
          <tr class="hi"><td><strong>Gemma 4 26B</strong> 32K (0.23G glb)</td><td>10/10</td><td>0/10 @ -3.5!</td><td><strong>10/10 (0 ed, 29.3 t/s)</strong></td></tr>
          <tr class="hi"><td><strong>Gemma 4 26B</strong> 64K (0.23G glb)</td><td>10/10</td><td>7/10 @ -3.5!</td><td><strong>10/10 (0 ed, 25.2 t/s)</strong></td></tr>
          <tr class="hi"><td><strong>Qwen4-35B</strong> 32K WT-2 PPL</td><td>7.2600</td><td>7.2147 (-0.5)</td><td><strong>7.2148 (0.0001 diff!)</strong></td></tr>
        </tbody>
      </table>
    </div>

    <div>
      <h2><span class="sec-num">7.2</span>Law VII (v9.0): 3-Tier Fractal Memory</h2>
      <p>Chaining <strong>L1 FP16 (512 tok) -&gt; L2 <code>phase_q2</code> Ring (8,192 tok, zero-copy quantized ring mask <code>self_mid_mask</code>) -&gt; L3 <code>phase_e8</code> Deep Archive (256K+)</strong> via exact 3-way online-softmax merge creates an L1/L2/L3 neural cache hierarchy. On <code>Gemma 4 26B-A4B</code> (UD-Q4_K_M, 15.784 GiB, 5 global K=V layers x 2 KV heads):</p>
      <ul>
        <li><strong>256K KV VRAM:</strong> <strong>0.299 GiB</strong> total (245.3 MiB global = 20.87x cut, 60.9 MiB SWA) -&gt; <strong>16.083 GiB total model + 256K KV</strong>.</li>
        <li><strong>Split-K Speedup &amp; Cliff Immunity:</strong> Beats Stock FP16 at 16K (+15.0%) and 32K (+3.1%); saves 4 lost needles under -3.5 stress (2-Tier 6/10 -&gt; 3-Tier <strong>10/10 @ 37.43 t/s</strong>).</li>
        <li><strong>128K (122,261 tok) Swarm:</strong> 221.9 MiB SHA-256 <code>.phasepkt</code> restores in <strong>1.73s (954.1x faster than 1,650.6s prefill)</strong> with <strong>10/10 located / 9/10 exact (1 char edit)</strong> @ <strong>22.05 t/s</strong>.</li>
      </ul>
    </div>
  </div>

  <div class="pfoot"><span>Phase Memory Physics White Paper (Engine v9.0) | James Jackson</span><span>Page 5 of 7</span></div>
</div>

<!-- ==================== PAGE 6 ==================== -->
<div class="page">
  <h2><span class="sec-num">8.</span>Cross-Architecture Verified Master Scorecard (Live Radeon 8060S, Vulkan 1.4)</h2>
  <p>All metrics below were measured end-to-end on unmodified real model weights on a single ASUS ROG Flow Z13 (AMD Ryzen AI MAX+ 395, Radeon 8060S 64 GB unified VRAM, Vulkan 1.4) with zero weight retraining for Engine v6-v9.</p>

  <table>
    <thead>
      <tr>
        <th>Model &amp; Context</th>
        <th>Configuration</th>
        <th>KV (+Idx) VRAM</th>
        <th>Cut vs FP16</th>
        <th>Blind CODE-24</th>
        <th>Blind Math / PPL</th>
        <th>Swarm / Long-Needle</th>
        <th>Live Speed</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Qwen4-35B</strong> (1M)</td>
        <td>Stock <code>f16</code></td>
        <td>25.000 GiB</td>
        <td>1.00x</td>
        <td>22/24 (91.7%)</td>
        <td>58/60 / 6.6390</td>
        <td>10/10 (60K)</td>
        <td>40.7 t/s @ 1M</td>
      </tr>
      <tr class="hi">
        <td><strong>Qwen4-35B</strong> (1M)</td>
        <td>v6-v9 Flagship (<code>q2/e8+L35+W512</code>)</td>
        <td><strong>2.594 GiB</strong></td>
        <td><strong>9.64x</strong></td>
        <td><strong>22/24 (91.7%)</strong></td>
        <td><strong>57/60 / 6.7166</strong></td>
        <td><strong>10/10</strong> (32K 132MB, 1.65s)</td>
        <td><strong>44.5 t/s @ 1M</strong></td>
      </tr>
      <tr class="hi">
        <td><strong>Qwen4-35B</strong> (1M)</td>
        <td>v9 Extreme (<code>e8/e8+q4+auto</code>)</td>
        <td><strong>1.612 GiB</strong></td>
        <td><strong>15.51x</strong></td>
        <td><strong>23/24 (95.8%)</strong></td>
        <td><strong>56/60 / 7.2148</strong>*</td>
        <td><strong>10/10</strong> (60K)</td>
        <td><strong>44.0 t/s @ 1M</strong></td>
      </tr>
      <tr>
        <td><strong>Gemma 4 31B</strong> (256K)</td>
        <td>Stock <code>f16</code> (38.24G tot)</td>
        <td>21.172 GiB</td>
        <td>1.00x</td>
        <td>22/24 (611.3s)</td>
        <td>-0.000076 (1.9K)</td>
        <td>2,026 MB FP16 eq.</td>
        <td>8.30 t/s @ 32K</td>
      </tr>
      <tr class="hi">
        <td><strong>Gemma 4 31B</strong> (256K)</td>
        <td>v7-v9 Flagship (<code>K=V q2+W512</code>)</td>
        <td><strong>2.020 GiB</strong> (19.09G)</td>
        <td><strong>10.48x / 11.22x</strong></td>
        <td><strong>22/24 (585.8s)</strong></td>
        <td><strong>-0.000065</strong></td>
        <td><strong>10/10</strong> (3.76s, 9.15x)</td>
        <td><strong>7.48 t/s @ 32K</strong></td>
      </tr>
      <tr class="hi">
        <td><strong>Gemma 4 31B</strong> (256K)</td>
        <td>v9 Extreme (<code>K=V e8+LUT+auto</code>)</td>
        <td><strong>1.166 GiB</strong> (0.93G glb)</td>
        <td><strong>18.16x / 21.56x</strong></td>
        <td><strong>22/24 (591.2s)</strong></td>
        <td>-0.004572</td>
        <td><strong>10/10 (0 ed, 0-flag!)</strong></td>
        <td><strong>6.67 @ 32K</strong> (9.18 3T)</td>
      </tr>
      <tr>
        <td><strong>Gemma 4 26B</strong> (256K)</td>
        <td>Stock <code>f16</code> (21.08G tot)</td>
        <td>5.293 GiB</td>
        <td>1.00x</td>
        <td>22/24 (228.4s)</td>
        <td>Baseline</td>
        <td>1,650.6s 128K pf</td>
        <td>33.28 @ 16K / 31.04 @ 32K</td>
      </tr>
      <tr class="hi">
        <td><strong>Gemma 4 26B</strong> (256K)</td>
        <td>v9 Flagship (<code>K=V q2+W512</code>)</td>
        <td><strong>0.505 GiB</strong> (16.29G)</td>
        <td><strong>10.48x / 11.22x</strong></td>
        <td><strong>22/24 (189.4s)</strong></td>
        <td>dLSE=+0.004</td>
        <td><strong>10/10 (0 ed)</strong></td>
        <td>25.83 @ 16K / 27.51 @ 32K</td>
      </tr>
      <tr class="hi">
        <td><strong>Gemma 4 26B</strong> (256K)</td>
        <td><strong>v9 3-Tier Fractal (<code>L1/L2/L3+auto</code>)</strong></td>
        <td><strong>0.299 GiB</strong> (0.24G glb)</td>
        <td><strong>17.70x / 20.87x</strong></td>
        <td><strong>22/24 (182.9s, -20%!)</strong></td>
        <td><strong>30/30 @ 16-64K</strong></td>
        <td><strong>9/10 ex, 10/10 loc @ 128K (1.73s!)</strong></td>
        <td><strong>38.26 @ 16K / 32.01 @ 32K</strong></td>
      </tr>
    </tbody>
  </table>
  <p style="font-size:7.0pt; color:#5a464e; margin-top:-3px;">*Zero-flag default REM-Thermometer auto-bias hits 7.2148 PPL on Qwen4 32K (0.0001 from manual oracle 7.2147) and 10/10 (0 edits) on Gemma 4 31B (16K) and 26B-A4B (16K/32K/64K). On 16-Turn 42K Agentic Audit (0 GBNF), Qwen4 Flagship holds 16/16 XML, 7/7 JSON, 22/22 hops @ 39.4 t/s vs Stock q2_0 Turn-4 collapse.</p>

  <div class="cols">
    <div>
      <h2><span class="sec-num">9.</span>Honest Falsifications (X1-X5) &amp; Scope</h2>
      <p>Publishing failed hypotheses enforces scientific discipline and prevents hidden regressions:</p>
      <ul>
        <li><strong>X1 (SLSC Cross-Head Coherence):</strong> Naive ultrasound SLSC across W_O V failed (0/3 recall, 0.63 AUROC) because trained heads are near-orthogonal (CF = 0.0815 vs 1/12 = 0.0833).</li>
        <li><strong>X2 (Local High-Pass Filtering):</strong> Subtracting <code>avg_pool(9)</code> destroyed adjacent digits inside multi-token passkeys (<code>"749218"</code>).</li>
        <li><strong>X3 (Logit-Lens Flip Gating):</strong> Single-pass late-layer flip/KL scored 0.50-0.61 AUROC vs 0.8485 for plain softmax entropy.</li>
        <li><strong>X4 (Blind Token Eviction):</strong> Query-agnostic eviction (H2O 0/5, SnapKV-blind 0/5, StreamingLLM 1/5) collapsed when documents were compressed before questions arrived.</li>
        <li><strong>X5 (ISWA Late-Rank Water-Filling):</strong> Pre-registered Gemma 4 Top-2 <code>[53, 41]</code> collapsed (0/10 at <code>b=0.0</code>), whereas negative-control <code>[59, 5]</code> hit 10/10, revealing the Hybrid-SSM vs. ISWA Boundary Law (now solved uniformly with zero flags by Law VI).</li>
      </ul>
    </div>

    <div>
      <h3>Operational Hardware &amp; Mathematical Boundaries</h3>
      <ul>
        <li><strong>128K Ultra-Long 1.125-Bit Floor:</strong> At 122,261 tokens in 0.226 GiB global E8 (256K eq.), <code>Gemma 4 26B-A4B</code> locates all 10/10 needles and recovers 9/10 exact (1 single char edit) on both live 3-Tier (21.57 t/s) and cold 1.73s <code>.phasepkt</code> restore (22.05 t/s).</li>
        <li><strong>Dense 31B Live 3-Tier vs 2-Tier W=1024:</strong> On 31B 16K live 3-Tier (W=512, M=8192), decode speeds up +7.5% (9.18 t/s) and prefill drops 30s (200.7s) with 9/10 exact; 2-Tier E8 with W=1024 and zero-flag <code>auto</code> hits 10/10 (0 edits).</li>
        <li><strong>Prefill Scratch Alignment under K=V:</strong> While 2 KB E8 LUT + 3-Tier Fractal beat Stock FP16 decode on 26B-A4B (+15.0% @ 16K), <code>v_misalign_blocks &gt; 0</code> still disables <code>use_dequant_kv</code> during batched prefill.</li>
        <li><strong>Multi-Slot &amp; Ablation Override:</strong> Biphasic/3-Tier rings require <code>n_stream == 1</code> and <code>n_ubatch &lt;= W_front</code>. Setting <code>PHASEATTN_ARCH_LSE_BIAS=0</code> cleanly disables zero-flag <code>auto</code> for ablations.</li>
      </ul>
    </div>
  </div>

  <div class="pfoot"><span>Phase Memory Physics White Paper (Engine v9.0) | James Jackson</span><span>Page 6 of 7</span></div>
</div>

<!-- ==================== PAGE 7 ==================== -->
<div class="page">
  <h2><span class="sec-num">10.</span>Reproducible Build &amp; Zero-Flag Engine v9.0 CLI Recipes</h2>
  <div class="code-block"># 1. Build PhaseAttn Engine v9.0 on upstream llama.cpp (commit 1579b0254, Vulkan/CPU/CUDA):
git clone https://github.com/ggml-org/llama.cpp.git phase-attn-llamacpp &amp;&amp; cd phase-attn-llamacpp
git checkout 1579b0254 &amp;&amp; git apply /path/to/phase-attn/llamacpp/phaseattn_llamacpp_vulkan_v9_1579b0254.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server llama-cli llama-bench llama-perplexity -j

# 2. Gemma 4 26B-A4B 3-Tier Fractal 256K in 0.299 GiB KV (16.08 GiB tot, beats FP16 @ 16K/32K/CODE-24, ZERO bias flag!):
PHASEATTN_GEMMA4_KEQV=1 PHASEATTN_SWA_TYPE=phase_q3 PHASEATTN_FRONTIER=512 PHASEATTN_MID_TIER=8192 PHASEATTN_MID_TYPE=phase_q2 \
  llama-server -m gemma-4-26B-A4B-it-UD-Q4_K_M.gguf -c 262144 -b 512 -ub 512 -fa on -ngl 99 -ctk phase_e8 -ctv phase_e8 --reasoning-budget 0

# 3. Gemma 4 31B Extreme Sub-GiB Global 256K (0.928 GiB glb, 21.56x cut, 10/10 Exact, ZERO bias flag!):
PHASEATTN_GEMMA4_KEQV=1 PHASEATTN_SWA_TYPE=phase_q3 PHASEATTN_FRONTIER=1024 \
  llama-server -m PhaseGemma4-31B-Q4_K_M.gguf -c 262144 -b 1024 -ub 512 -fa on -ngl 99 -ctk phase_e8 -ctv phase_e8 --reasoning-budget 0

# 4. PhaseQwen4-35B-A3B Flagship 1M Context in 2.594 GiB KV+Idx (57/60 MATH, 22/24 CODE, 16/16 42K Agent):
PHASEATTN_COMPACT_IDX=1 PHASEATTN_IDX_TYPE=q8_0 PHASEATTN_V_MEAN_FILE=phase_qwen4_vmean_noleak.bin \
  PHASEATTN_WATERFILL=qwen4_l35 PHASEATTN_FRONTIER=512 \
  llama-server -m PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -c 1048576 -ub 512 -fa on -ngl 99 -ctk phase_q2 -ctv phase_e8</div>

  <h2><span class="sec-num">11.</span>Complete Cryptographic Receipt Registry (12 / 12 Python + Rust <code>[VALID]</code>)</h2>
  <p>Every quantitative claim in this white paper is independently verifiable via canonical SHA-256 JSON receipts checked by both Python (<code>pytest -q</code>) and bare-metal Rust (<code>./rust/target/release/phaseattn-gpu verify-receipt &lt;receipt&gt;</code>):</p>
  <table>
    <thead><tr><th>#</th><th>Sealed Receipt File (<code>benchmarks/</code>)</th><th>Verified Hardware &amp; Experimental Scope</th><th>Rust SHA-256 Prefix</th></tr></thead>
    <tbody>
      <tr class="hi"><td>12</td><td><code>phaseattn_v9_fractal_thermodynamics_receipt.json</code></td><td>v9.0: H64 subset E8, Live LSE Probes, Zero-Flag REM-Thermometer (40/40+7.2148), 3-Tier Fractal &amp; 26B-A4B (0.299G @ 256K, 128K 1.73s)</td><td><code>9bcf1cbbf39d06e3...</code></td></tr>
      <tr class="hi"><td>11</td><td><code>phaseattn_v8_memory_physics_receipt.json</code></td><td>v8.0: 2 KB E8 LUT (2.10x @ 32K), Free-Energy U-Curve (10/10 @ 0.928G + Qwen4 32K), Static Audit &amp; X5</td><td><code>491d5f56df7dd4d1...</code></td></tr>
      <tr class="hi"><td>10</td><td><code>phaseattn_v7_gemma4_receipt.json</code></td><td>v7.0: Universal GQA/ISWA, Gemma 4 K=V Fusion (2.02G @ 256K), Post-Restore Frontier, 22/24 Code, 10/10 Swarm</td><td><code>dff0cdc8c58e85d6...</code></td></tr>
      <tr><td>9</td><td><code>phaseattn_v6_biphasic_receipt.json</code></td><td>v6.0: Biphasic Frontier, MMSE Equalization, L35 Water-Filling (57/60 MATH, 22-23/24 CODE), .phasepkt v5 (132MB)</td><td><code>90c88f08ee124c62...</code></td></tr>
      <tr><td>8</td><td><code>phase_qwen4_35b_master_receipt.json</code></td><td>v5.0: PhaseQwen4-35B 8x Compact QSA Indexer (6.6228==6.6228), Exact-H64 PhaseLoRA, 35B .phasepkt Handoff</td><td><code>26679611156108e4...</code></td></tr>
      <tr><td>7</td><td><code>phaseattn_v4_phaselora_swarm_receipt.json</code></td><td>v4.0: PhaseLoRA-E8 (3.88x cleaner @ 12x), Unmerged PEFT O(r*d) norms, GGUF --lora, KV-Invariant Swarm</td><td><code>277202f25a594bae...</code></td></tr>
      <tr><td>6</td><td><code>phaseattn_qwen4_35b_agentic_toolcall_receipt.json</code></td><td>v3.0: Real Qwen4-35B 16-Turn 42K Unconstrained Agentic Audit (16/16 XML, 7/7 JSON, 22/22 hops vs q2_0)</td><td><code>f3f2b9b6f8d2c8dd...</code></td></tr>
      <tr><td>5</td><td><code>phaseattn_qwen4_35b_llamacpp_receipt.json</code></td><td>v3.0: Qwen4-35B Native Vulkan 10L X-Ray, NoPE 1.54e-9 KL, WT-2, 128K +17.3%, 1M Live GPU Allocation</td><td><code>5cb23460a24563ce...</code></td></tr>
      <tr><td>4</td><td><code>phaseattn_cross_family_wikitext2_receipt.json</code></td><td>v2.0: Cross-Family Blind WikiText-2 (Llama SmolLM2-1.7B + Qwen2.5-1.5B, 3.61x-4.01x RoPE variance cut)</td><td><code>a2fcfe84f18c4705...</code></td></tr>
      <tr><td>3</td><td><code>phaseattn_qwen25_7b_32k_gpu_receipt.json</code></td><td>v2.0: Live Radeon 8060S Qwen2.5-7B 4K -&gt; 33,083 tok (10/10 recall vs KIVI 20,428 PPL collapse)</td><td><code>56918b1a905f51db...</code></td></tr>
      <tr><td>2</td><td><code>phaseattn_qwen25_model_receipt.json</code></td><td>v1.0: Real-Weight Qwen2.5-1.5B/7B Multi-Needle, E8 Lattice, &amp; Honest Falsifications X1-X4</td><td><code>54c3ab16ca26d05b...</code></td></tr>
      <tr><td>1</td><td><code>phaseattn_radeon8060s_gpu_receipt.json</code></td><td>v1.0/v2.0: Bare-Metal Rust/WGSL Radeon 8060S Pack + Flash v2 Decode Kernel (4.01x @ 32K, 3.32x @ 128K)</td><td><code>ea4c20c7f56ed07f...</code></td></tr>
    </tbody>
  </table>

  <div class="code-block"># Verify all 12 receipts + 15 unit tests locally (CPU-only):
pytest -q tests/test_phase_attn.py
for r in benchmarks/*receipt*.json; do ./rust/target/release/phaseattn-gpu verify-receipt "$r"; done</div>

  <div class="pfoot"><span>Phase Memory Physics White Paper (Engine v9.0) | MIT / Apache-2.0 | 12 SHA-256 Receipts</span><span>Page 7 of 7</span></div>
</div>

</body>
</html>
"""


def main() -> int:
    html = build_html()
    for bad in (chr(0x2014), chr(0x2013), "&" + "mdash;", "&" + "ndash;"):
        assert bad not in html, f"Forbidden AI dash found in white paper HTML: {bad!r}"

    TMP_HTML.write_text(html, encoding="utf-8")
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
    print(f"[PDF] Rendered {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
