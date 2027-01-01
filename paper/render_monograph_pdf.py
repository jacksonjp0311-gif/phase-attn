r"""Render the 9-page 'Physics of Intelligence' Unified Monograph PDF (PhaseAttn Engine v13.0, Laws I-XVIII, 16 Receipts) via Edge Headless."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "paper" / "physics_of_intelligence_monograph.pdf"
TMP_HTML = ROOT / "paper" / "_monograph_render.html"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def svg_fig1_ei_circuit() -> str:
    # Left: Gemma 4 31B 12.2K Pure-FP16 Causal Pre-Decision Per-Layer AUROC (fMRI E/I circuit!)
    # Right: Gemma 4 26B-A4B 39.3K Pure-FP16 Context Rot (fact_07 vs recalled facts vs traps)
    g31_pts = [
        ("L5", 0.18), ("L11", 0.115), ("L17", 0.50), ("L23", 0.24), ("L29", 0.15),
        ("L35", 0.98), ("L41*", 1.00), ("L47!", 0.07), ("L53*", 1.00), ("L59*", 1.00),
    ]
    lx0, lx1, ly0, ly1 = 44, 344, 30, 146
    l_coords = []
    for i, (lbl, auc) in enumerate(g31_pts):
        px = lx0 + i * (lx1 - lx0) / (len(g31_pts) - 1)
        py = ly1 - auc * (ly1 - ly0)
        l_coords.append((px, py, lbl, auc))
    l_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in l_coords)
    l_svg = []
    for x, y, lbl, auc in l_coords:
        if lbl == "L47!":
            col, r, dy = "#0f5cc0", "4.5", -8
            l_svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            l_svg.append(f'<text x="{x:.1f}" y="{ly1 + 12}" text-anchor="middle" font-size="6.4" fill="#3a2f34">{lbl}</text>')
            l_svg.append(f'<text x="{x + 14:.1f}" y="{y + 2.5:.1f}" text-anchor="start" font-size="6.3" font-weight="700" fill="{col}">{auc:.2f}</text>')
            continue
        elif auc >= 0.98:
            col, r, dy = "#ff1e42", "4.2", -7
        else:
            col, r, dy = "#3d2f36", "3.0", -7
        l_svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        l_svg.append(f'<text x="{x:.1f}" y="{ly1 + 12}" text-anchor="middle" font-size="6.4" fill="#3a2f34">{lbl}</text>')
        l_svg.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" font-size="6.2" font-weight="700" fill="{col}">{auc:.2f}</text>')

    # Right: 39.3K Pure-FP16 Causal Pre-Decision (df_m vs MoE Router Entropy)
    # Show 3 clear regimes: Recalled Facts (9), Context-Rot fact_07 (1), Absent Traps (10)
    rx0, rx1, ry0, ry1 = 420, 686, 30, 146
    # Horizontal bars comparing pre-decision df_m (normalized to [0..0.7])
    r_rows = [
        ("Recalled Facts (9/10)", 0.531, "df_m=+0.53 | moeH=4.187", "#ff1e42"),
        ("fact_07 Rot (NOT_FOUND)", 0.398, "df_m=+0.40 | moeH=4.211 (#1!)", "#d97706"),
        ("Absent Traps (10/10)", 0.079, "df_m=+0.08 | moeH=4.149", "#2a1e24"),
    ]
    r_svg = []
    for i, (lbl, val, note, col) in enumerate(r_rows):
        y = ry0 + 12 + i * 36
        bw = (val / 0.65) * 215.0
        r_svg.append(f'<text x="{rx0}" y="{y}" font-size="7.1" font-weight="700" fill="#18080e">{lbl}</text>')
        r_svg.append(f'<rect x="{rx0}" y="{y + 4}" width="220" height="14" rx="3" fill="#f3eaed"/>')
        r_svg.append(f'<rect x="{rx0}" y="{y + 4}" width="{bw:.1f}" height="14" rx="3" fill="{col}"/>')
        r_svg.append(f'<text x="{rx0 + 4}" y="{y + 13.5}" font-family="Consolas, monospace" font-size="6.1" font-weight="700" fill="#ffffff">{note if val > 0.35 else ""}</text>')
        if val <= 0.35:
            r_svg.append(f'<text x="{rx0 + bw + 5:.1f}" y="{y + 13.5}" font-family="Consolas, monospace" font-size="6.1" font-weight="700" fill="#2a1e24">{note}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 184" width="100%">
  <rect x="0" y="0" width="710" height="184" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="194" y="16" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.2" font-weight="700" fill="#18080e">A. Gemma 4 31B Pure-FP16 Causal Pre-Decision E/I Circuit (12.2K)</text>
  <rect x="{lx0}" y="{ly0}" width="{lx1-lx0}" height="{ly1-ly0}" fill="#ffffff" stroke="#e6d6dc"/>
  <line x1="{lx0}" y1="{ly0 + (ly1-ly0)*0.5:.1f}" x2="{lx1}" y2="{ly0 + (ly1-ly0)*0.5:.1f}" stroke="#d8c4cc" stroke-dasharray="3,2"/>
  <text x="{lx0+4}" y="{ly0 + (ly1-ly0)*0.5 - 3:.1f}" font-family="Consolas, monospace" font-size="5.8" fill="#7c636d">CHANCE (0.50)</text>
  <rect x="{l_coords[7][0]-13:.1f}" y="{ly0}" width="26" height="{ly1-ly0}" fill="#e6f0ff" opacity="0.85"/>
  <text x="{l_coords[7][0]:.1f}" y="{ly0+10}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.6" font-weight="700" fill="#0f5cc0">INHIB</text>
  <text x="{l_coords[7][0]:.1f}" y="{ly0+18}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.6" font-weight="700" fill="#0f5cc0">GATE</text>
  <polyline points="{l_poly}" fill="none" stroke="#c91032" stroke-width="2.0"/>
  {''.join(l_svg)}
  <text x="15" y="88" text-anchor="middle" transform="rotate(-90 15 88)" font-family="Segoe UI, Arial" font-size="7.0" fill="#4a3840">Pre-Decision AUROC</text>
  <text x="194" y="174" text-anchor="middle" font-family="Consolas, monospace" font-size="6.3" fill="#5e4952">L41(1.00 Excitatory) -&gt; L47(0.07 Inverted Inhibitory) -&gt; L53/L59(1.00 Lock)</text>

  <line x1="382" y1="12" x2="382" y2="172" stroke="#e4ccd3"/>
  <text x="548" y="16" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.2" font-weight="700" fill="#18080e">B. 26B-A4B 39.3K Pure-FP16 Context Rot (Strictly BEFORE Token #0)</text>
  {''.join(r_svg)}
  <text x="548" y="162" text-anchor="middle" font-family="Consolas, monospace" font-size="6.3" fill="#b80b2a" font-weight="700">AUROC = 1.0000 @ 5.6K, 20.1K, 39.3K (26B) &amp; 12.2K (31B)</text>
  <text x="548" y="174" text-anchor="middle" font-family="Consolas, monospace" font-size="6.1" fill="#5e4952">fact_07 rot shows lowest PRE df_m (+0.398) + #1 highest MoE H (4.211)</text>
</svg>"""


def svg_fig2_multicartridge() -> str:
    # Left: SWA U(1) Gauge Barrier & 4-Way Multi-Cartridge Cross-Hop Synthesis (32,422 tok, 0 re-prefill!)
    # Right: Mount Latency vs Full Re-Prefill Oracle (156.29s -> 1.90s = 82.3x speedup!)
    bars_l = [
        ("Unshifted SWA (Broken)", 0, 0, "#7a6870"),
        ("Q2 Raw+SWA U(1) (1.90s)", 10, 10, "#ff1e42"),
        ("Q2 Global+SWA U(1) (2.30s)", 10, 10, "#d61335"),
        ("Q2 Dual-Origin LSE (1.95s)", 10, 10, "#a80d29"),
        ("E8 1.125b+U(1) (2.59s)", 10, 7, "#2a1b22"),
    ]
    l_svg = []
    for i, (lbl, s_hit, c_hit, col) in enumerate(bars_l):
        y = 32 + i * 28
        l_svg.append(f'<text x="16" y="{y + 8}" font-size="6.7" font-weight="700" fill="#18080e">{lbl}</text>')
        # Single bar + Cross-hop bar
        w_s = (s_hit / 10.0) * 85.0
        w_c = (c_hit / 10.0) * 85.0
        l_svg.append(f'<rect x="162" y="{y}" width="85" height="9" rx="2" fill="#f2e6ea"/>')
        l_svg.append(f'<rect x="162" y="{y}" width="{w_s:.1f}" height="9" rx="2" fill="{col}"/>')
        l_svg.append(f'<text x="251" y="{y + 7.5}" font-family="Consolas, monospace" font-size="6.3" font-weight="700" fill="#18080e">{s_hit}/10</text>')
        l_svg.append(f'<rect x="276" y="{y}" width="85" height="9" rx="2" fill="#f2e6ea"/>')
        l_svg.append(f'<rect x="276" y="{y}" width="{w_c:.1f}" height="9" rx="2" fill="{col}" opacity="0.82"/>')
        l_svg.append(f'<text x="365" y="{y + 7.5}" font-family="Consolas, monospace" font-size="6.3" font-weight="700" fill="#b80b2a">{c_hit}/10</text>')

    # Right: Latency comparison (156.29s Oracle vs 1.90s Mount = 82.3x faster!)
    r_bars = [
        ("Full 32.4K Re-Prefill Oracle", 156.29, "156.29s (27.3 t/s)", "#3d2c34"),
        ("Global+SWA U(1) Gauge Mount", 2.30, "2.30s (67.9x, 29.1 t/s)", "#d61335"),
        ("Dual-Origin Parallel LSE", 1.95, "1.95s (80.4x, 28.9 t/s)", "#ff1e42"),
        ("Zero-Copy Global + SWA U(1)", 1.90, "1.90s (82.3x, 30.0 t/s!)", "#ff1e42"),
    ]
    r_svg = []
    for i, (lbl, sec, note, col) in enumerate(r_bars):
        y = 36 + i * 33
        bw = max(5.0, (sec / 160.0) * 240.0)
        r_svg.append(f'<text x="418" y="{y}" font-size="6.9" font-weight="700" fill="#18080e">{lbl}</text>')
        r_svg.append(f'<rect x="418" y="{y + 4}" width="248" height="13" rx="3" fill="#f3eaed"/>')
        r_svg.append(f'<rect x="418" y="{y + 4}" width="{bw:.1f}" height="13" rx="3" fill="{col}"/>')
        tx = 418 + bw + 6 if bw < 130 else 424
        tcol = "#18080e" if bw < 130 else "#ffffff"
        r_svg.append(f'<text x="{tx:.1f}" y="{y + 13}" font-family="Consolas, monospace" font-size="6.3" font-weight="700" fill="{tcol}">{note}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 182" width="100%">
  <rect x="0" y="0" width="710" height="182" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="198" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.2" font-weight="700" fill="#18080e">A. Composable Multi-Cartridge Recall (Mind A 17.5K + Mind B 14.9K)</text>
  <text x="204" y="26" text-anchor="middle" font-family="Consolas, monospace" font-size="6.0" fill="#5e4952">SINGLE CARTRIDGE</text>
  <text x="318" y="26" text-anchor="middle" font-family="Consolas, monospace" font-size="6.0" fill="#b80b2a">CROSS-HOP (4-FIELD)</text>
  {''.join(l_svg)}
  <text x="198" y="173" text-anchor="middle" font-family="Consolas, monospace" font-size="6.2" fill="#5e4952">0 archive re-prefill tokens (min_cache_n = 32,422, max_prompt_n = 93)</text>

  <line x1="400" y1="12" x2="400" y2="170" stroke="#e4ccd3"/>
  <text x="554" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.2" font-weight="700" fill="#18080e">B. Cold Multi-Mind Mount Time vs Full Re-Prefill</text>
  {''.join(r_svg)}
  <text x="554" y="173" text-anchor="middle" font-family="Consolas, monospace" font-size="6.2" fill="#5e4952">GPU restore alone = 0.21s (720x faster than 156.29s re-prefill!)</text>
</svg>"""


def svg_fig3_l4_sleep() -> str:
    # Left: Operational Telemetry 20K L4 Sleep (2x, 4x, 8x + E8 4x = ~88.6x!) vs Blind Eviction & Mean Pool
    # Right: Diverse Non-Repetitive Real WikiText-2 Prose (14.5K) Shannon Density Law!
    l_groups = [
        ("2x Q2", 1, 2, 10),
        ("4x Q2", 0, 0, 10),
        ("8x Q2", 0, 0, 10),
        ("4x E8 (~88x!)", 0, 0, 10),
    ]
    lx0, ly0, ly1 = 44, 34, 142
    l_svg = []
    for gi, (lbl, ev, mp, sl) in enumerate(l_groups):
        gx = lx0 + gi * 78
        for bi, (val, col) in enumerate([(ev, "#7c6a72"), (mp, "#b08a96"), (sl, "#ff1e42")]):
            bx = gx + bi * 18
            bh = (val / 10.0) * (ly1 - ly0)
            by = ly1 - bh
            l_svg.append(f'<rect x="{bx}" y="{by:.1f}" width="15" height="{max(1.5, bh):.1f}" rx="2" fill="{col}"/>')
            l_svg.append(f'<text x="{bx + 7.5:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" font-family="Consolas, monospace" font-size="6.0" font-weight="700" fill="{col}">{val}</text>')
        l_svg.append(f'<text x="{gx + 25}" y="{ly1 + 12}" text-anchor="middle" font-size="6.5" font-weight="700" fill="#18080e">{lbl}</text>')

    # Right: Diverse WikiText-2 Prose (14,522 tok)
    r_groups = [
        ("1x Base", 10, 10, 10),
        ("2x WT-2", 1, 1, 7),
        ("4x WT-2", 0, 0, 3),
    ]
    rx0 = 434
    r_svg = []
    for gi, (lbl, ev, mp, sl) in enumerate(r_groups):
        gx = rx0 + gi * 84
        if gi == 0:
            bh = (10.0 / 10.0) * (ly1 - ly0)
            r_svg.append(f'<rect x="{gx + 16}" y="{ly1 - bh:.1f}" width="22" height="{bh:.1f}" rx="2" fill="#2a1e24"/>')
            r_svg.append(f'<text x="{gx + 27}" y="{ly1 - bh - 3.5:.1f}" text-anchor="middle" font-family="Consolas, monospace" font-size="6.2" font-weight="700" fill="#2a1e24">10</text>')
        else:
            for bi, (val, col) in enumerate([(ev, "#7c6a72"), (mp, "#b08a96"), (sl, "#ff1e42")]):
                bx = gx + bi * 18
                bh = (val / 10.0) * (ly1 - ly0)
                by = ly1 - bh
                r_svg.append(f'<rect x="{bx}" y="{by:.1f}" width="15" height="{max(1.5, bh):.1f}" rx="2" fill="{col}"/>')
                r_svg.append(f'<text x="{bx + 7.5:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" font-family="Consolas, monospace" font-size="6.0" font-weight="700" fill="{col}">{val}</text>')
        r_svg.append(f'<text x="{gx + 25}" y="{ly1 + 12}" text-anchor="middle" font-size="6.5" font-weight="700" fill="#18080e">{lbl}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 182" width="100%">
  <rect x="0" y="0" width="710" height="182" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="194" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.1" font-weight="700" fill="#18080e">A. Live GPU L4 'Sleep' on 20K Telemetry (Up to 8x &amp; ~88x E8!)</text>
  <rect x="34" y="24" width="322" height="120" fill="#ffffff" stroke="#e6d6dc"/>
  <line x1="34" y1="88" x2="356" y2="88" stroke="#eee2e6" stroke-dasharray="3,2"/>
  {''.join(l_svg)}
  <text x="16" y="86" text-anchor="middle" transform="rotate(-90 16 86)" font-family="Segoe UI, Arial" font-size="7.0" fill="#4a3840">Live Recall (/10)</text>
  <text x="194" y="173" text-anchor="middle" font-family="Consolas, monospace" font-size="6.0" fill="#5e4952">Gray=Blind Eviction | Rose=1M Mean Pool | Crimson=Law X L4 Sleep (36.1 t/s @ 8x)</text>

  <line x1="378" y1="12" x2="378" y2="170" stroke="#e4ccd3"/>
  <text x="546" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.1" font-weight="700" fill="#18080e">B. Adversarial Diverse WikiText-2 Prose (14.5K, Shannon Limit)</text>
  <rect x="412" y="24" width="276" height="120" fill="#ffffff" stroke="#e6d6dc"/>
  <line x1="412" y1="88" x2="688" y2="88" stroke="#eee2e6" stroke-dasharray="3,2"/>
  {''.join(r_svg)}
  <text x="546" y="173" text-anchor="middle" font-family="Consolas, monospace" font-size="6.0" fill="#5e4952">2x: 7/10 vs 1/10 (7x gain!) | 4x: honest 3/10 Shannon entropy floor</text>
</svg>"""


def svg_fig4_rg_sleep_healing() -> str:
    # Panel A: Pure-FP16 39.3K Context Rot & 26.2K WikiText-2 Healing (Uncompressed vs X9-Drift vs Z-Score RG Sleep!)
    bars_a = [
        ("39.3K Stock FP16 (1x)", 8, "8/10 (11.3 t/s, fact_07 ROT)", "#3d2c34"),
        ("39.3K X9-Drift Sleep (8x)", 2, "2/10 (norm-decay starved)", "#8f7a82"),
        ("39.3K Z-Score Sleep (2x)", 9, "9/10 BEATS FP16! (26.4 t/s)", "#ff1e42"),
        ("39.3K Z-Score Sleep (8x)", 8, "8/10 @ 8x (29.1 t/s, f07 OK)", "#c91032"),
        ("WT-2 26.2K Blind Evict 2x", 0, "0/10 (collapsed)", "#7a6870"),
        ("WT-2 26.2K Z-Score 4x", 8, "8/10 @ 4x (28.8 t/s, +23%)", "#d61335"),
    ]
    a_svg = []
    for i, (lbl, hit, note, col) in enumerate(bars_a):
        y = 28 + i * 23
        bw = (hit / 10.0) * 140.0
        a_svg.append(f'<text x="12" y="{y + 9}" font-size="6.4" font-weight="700" fill="#18080e">{lbl}</text>')
        a_svg.append(f'<rect x="136" y="{y + 1}" width="140" height="11" rx="2" fill="#f3e8ec"/>')
        a_svg.append(f'<rect x="136" y="{y + 1}" width="{bw:.1f}" height="11" rx="2" fill="{col}"/>')
        a_svg.append(f'<text x="281" y="{y + 9}" font-family="Consolas, monospace" font-size="5.8" font-weight="700" fill="#18080e">{note}</text>')

    # Panel B: Gate 2 Pre-Speech Cognitive Interrupts on Pure-FP16 39.3K (fact_07 rescued, 0/80 trap leaks!)
    bars_b = [
        ("Static Sys-1 FP16 (b=1.00)", 8, "8/10 | 10/10 traps | +0% tok", "#3d2c34"),
        ("Cool Sweep (beta=1.08)", 9, "9/10 | 10/10 traps | +0% tok!", "#ff1e42"),
        ("Cool Sweep (beta=1.30)", 9, "9/10 | 10/10 traps | 0/80 leak", "#d61335"),
        ("Pre-Speech -> Pol A Cool", 9, "9/10 | f07 dual-alarm 100%", "#b80b2a"),
        ("Pre-Speech -> Pol B Sys-2", 9, "9/10 | f07 healed in 14 tok", "#1f4e8c"),
    ]
    b_svg = []
    for i, (lbl, hit, note, col) in enumerate(bars_b):
        y = 32 + i * 26
        bw = (hit / 10.0) * 105.0
        b_svg.append(f'<text x="414" y="{y + 9}" font-size="6.4" font-weight="700" fill="#18080e">{lbl}</text>')
        b_svg.append(f'<rect x="524" y="{y + 1}" width="105" height="11" rx="2" fill="#f3e8ec"/>')
        b_svg.append(f'<rect x="524" y="{y + 1}" width="{bw:.1f}" height="11" rx="2" fill="{col}"/>')
        b_svg.append(f'<text x="633" y="{y + 9}" font-family="Consolas, monospace" font-size="5.6" font-weight="700" fill="#18080e">{hit}/10</text>')
        b_svg.append(f'<text x="524" y="{y + 20}" font-family="Consolas, monospace" font-size="5.4" fill="#5e4952">{note}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 176" width="100%">
  <rect x="0" y="0" width="710" height="176" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="202" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.9" font-weight="700" fill="#18080e">A. Law XI: Z-Score RG L4 Sleep Cures Pure-FP16 Context Rot (X9 PASS)</text>
  {''.join(a_svg)}
  <text x="202" y="169" text-anchor="middle" font-family="Consolas, monospace" font-size="5.8" fill="#5e4952">60K Pure FP16: Z-Score RG Sleep 10/10 @ 2x &amp; 4x (28.3 t/s, +40%), 9/10 @ 8x (28.7 t/s)</text>

  <line x1="404" y1="10" x2="404" y2="166" stroke="#e4ccd3"/>
  <text x="557" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.9" font-weight="700" fill="#18080e">B. Pre-Speech Cognitive Interrupts on 39.3K FP16 (X10 PASS)</text>
  {''.join(b_svg)}
  <text x="557" y="169" text-anchor="middle" font-family="Consolas, monospace" font-size="5.8" fill="#b80b2a" font-weight="700">0 / 80 trap leaks across beta = 1.08 .. 1.30 on 39.3K &amp; 60K!</text>
</svg>"""


def svg_fig5_chemical_potential_belief() -> str:
    # Panel A: 9-Point Fermi-Dirac Belief Flip Curve P(Mind B | dmu) for phase_q2 (rho=0.9399) and f16 (0 inversions)
    dmus = [-4.0, -2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5, 4.0]
    q2_p = [0.0, 0.0, 0.0, 0.0, 0.2, 0.9, 1.0, 1.0, 1.0]
    f16_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 1.0, 1.0, 1.0]
    x0, x1, y0, y1 = 44, 348, 28, 138

    def _px(v: float) -> float:
        return x0 + (v + 4.0) / 8.0 * (x1 - x0)

    def _py(p: float) -> float:
        return y1 - p * (y1 - y0)

    q2_poly = " ".join(f"{_px(d):.1f},{_py(p):.1f}" for d, p in zip(dmus, q2_p))
    f16_poly = " ".join(f"{_px(d):.1f},{_py(p):.1f}" for d, p in zip(dmus, f16_p))
    pts_svg = []
    for d, pq, pf in zip(dmus, q2_p, f16_p):
        px = _px(d)
        pts_svg.append(f'<circle cx="{px:.1f}" cy="{_py(pq):.1f}" r="3.6" fill="#ff1e42" stroke="#ffffff" stroke-width="0.9"/>')
        pts_svg.append(f'<circle cx="{px:.1f}" cy="{_py(pf):.1f}" r="2.6" fill="#1f4e8c" stroke="#ffffff" stroke-width="0.8"/>')
    for d in (-4.0, -2.0, 0.0, 1.0, 2.0, 4.0):
        px = _px(d)
        pts_svg.append(f'<text x="{px:.1f}" y="{y1 + 11}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.8" fill="#4a3840">{d:+.0f}</text>')

    # Primacy barrier line at dmu = +1.05 (canceling raw F_B - F_A = -1.05 nats!)
    bx = _px(1.05)

    # Panel B: Native C++ 4-Mind 51.5K Simultaneous Mount & Reversible Mind-2 Muting
    b_rows = [
        ("C++ Compose (2M / 4M)", "53.7 ms / 92.9 ms (43.2x vs Py)", 100, "#ff1e42"),
        ("4-Mind 51.5K Cross-Synth", "6/6 (24/24 fields, 24.5 t/s!)", 100, "#c91032"),
        ("4-Mind Traps Held", "5/5 NOT_FOUND (0 false pos)", 100, "#2a1e24"),
        ("Live Mute Mind 2 (mu=-8)", "Mind 2: 3/3 -> 0/3 NOT_FOUND!", 0, "#0f5cc0"),
        ("Live Unmute Mind 2 (+1)", "Mind 2: 0/3 -> 3/3 RECOVERED!", 100, "#15803d"),
    ]
    b_svg = []
    for i, (lbl, note, pct, col) in enumerate(b_rows):
        y = 30 + i * 26
        bw = (pct / 100.0) * 118.0
        b_svg.append(f'<text x="404" y="{y + 8}" font-size="6.4" font-weight="700" fill="#18080e">{lbl}</text>')
        b_svg.append(f'<rect x="524" y="{y}" width="118" height="10" rx="2" fill="#f3e8ec"/>')
        if pct > 0:
            b_svg.append(f'<rect x="524" y="{y}" width="{bw:.1f}" height="10" rx="2" fill="{col}"/>')
        else:
            b_svg.append(f'<rect x="524" y="{y}" width="118" height="10" rx="2" fill="#e6f0ff" stroke="#0f5cc0" stroke-width="0.9"/>')
            b_svg.append(f'<text x="583" y="{y + 7.5}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.6" font-weight="700" fill="#0f5cc0">MUTED 0/3</text>')
        b_svg.append(f'<text x="524" y="{y + 19}" font-family="Consolas, monospace" font-size="5.5" fill="#4a3840">{note}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 176" width="100%">
  <rect x="0" y="0" width="710" height="176" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="196" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.9" font-weight="700" fill="#18080e">A. Law XII: Chemical Potential Belief Flip Curve (X11 PASS)</text>
  <rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="#ffffff" stroke="#e6d6dc"/>
  <line x1="{bx:.1f}" y1="{y0}" x2="{bx:.1f}" y2="{y1}" stroke="#d97706" stroke-dasharray="3,2" stroke-width="1.2"/>
  <text x="{bx + 6:.1f}" y="{y0 + 54}" font-family="Consolas, monospace" font-size="5.5" font-weight="700" fill="#b45309">Primacy Barrier</text>
  <text x="{bx + 6:.1f}" y="{y0 + 62}" font-family="Consolas, monospace" font-size="5.4" fill="#b45309">dmu = +1.05 nats</text>
  <polyline points="{q2_poly}" fill="none" stroke="#ff1e42" stroke-width="2.1"/>
  <polyline points="{f16_poly}" fill="none" stroke="#1f4e8c" stroke-width="1.5" stroke-dasharray="4,2"/>
  {''.join(pts_svg)}
  <text x="14" y="84" text-anchor="middle" transform="rotate(-90 14 84)" font-family="Segoe UI, Arial" font-size="6.8" fill="#4a3840">P(Mind B)</text>
  <text x="196" y="160" text-anchor="middle" font-family="Consolas, monospace" font-size="5.7" fill="#18080e">Red=phase_q2 (rho=0.94, 10/10-&gt;10/10) | Blue=f16 (0 inv, 10/10-&gt;10/10)</text>
  <text x="196" y="170" text-anchor="middle" font-family="Consolas, monospace" font-size="5.6" fill="#5e4952">0 prompt changes | 0 restarts | 0 re-prefill | 5/5 traps at every dmu</text>

  <line x1="392" y1="10" x2="392" y2="166" stroke="#e4ccd3"/>
  <text x="551" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.9" font-weight="700" fill="#18080e">B. Native C++ 4-Mind 51.5K &amp; Reversible Live Muting</text>
  {''.join(b_svg)}
  <text x="551" y="169" text-anchor="middle" font-family="Consolas, monospace" font-size="5.7" fill="#5e4952">0.33s GPU restore | 10/12 solo (M1..M3 9/9) | 0 archive re-prefill</text>
</svg>"""


def svg_fig6_time_cells_and_commutative_sinks() -> str:
    # Panel A: Gemma 4 31B Dense L29 dim#943 Subjective Shannon-Entropy Time-Cell (WT2 vs Telemetry)
    decades = [
        ("1-8", 2.50, 3.43),
        ("8-32", 3.42, 3.10),
        ("32-128", 2.85, 2.40),
        ("128-512", 1.76, 1.54),
        ("512-2K", -0.29, 0.41),
        ("2K-6K", -2.38, -0.70),
        ("6K-12K", -2.64, -1.69),
    ]
    lx0, lx1, ly0, ly1 = 44, 344, 28, 134
    y_min, y_max = -3.2, 4.0

    def _y(v: float) -> float:
        return ly1 - ((v - y_min) / (y_max - y_min)) * (ly1 - ly0)

    wt_pts, tel_pts, dots = [], [], []
    for i, (lbl, wv, tv) in enumerate(decades):
        px = lx0 + i * (lx1 - lx0) / (len(decades) - 1)
        wy, ty = _y(wv), _y(tv)
        wt_pts.append(f"{px:.1f},{wy:.1f}")
        tel_pts.append(f"{px:.1f},{ty:.1f}")
        dots.append(f'<circle cx="{px:.1f}" cy="{wy:.1f}" r="3.2" fill="#ff1e42" stroke="#fff" stroke-width="0.9"/>')
        dots.append(f'<rect x="{px-2.6:.1f}" y="{ty-2.6:.1f}" width="5.2" height="5.2" fill="#1f4e8c" stroke="#fff" stroke-width="0.8"/>')
        dots.append(f'<text x="{px:.1f}" y="{ly1 + 11}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.6" fill="#3a2f34">{lbl}</text>')
    y_zero = _y(0.0)
    p5x = lx0 + 5 * (lx1 - lx0) / (len(decades) - 1)
    dots.append(f'<line x1="{p5x:.1f}" y1="{_y(-0.70):.1f}" x2="{p5x:.1f}" y2="{_y(-2.38):.1f}" stroke="#d97706" stroke-width="1.3" stroke-dasharray="2,2"/>')
    dots.append(f'<text x="{p5x - 6:.1f}" y="{_y(-2.38) + 12:.1f}" text-anchor="end" font-family="Consolas, monospace" font-size="5.4" font-weight="700" fill="#b45309">WT2 ahead -1.68</text>')

    # Panel B: Law XIII Sink-Factored Prefix Attribution + A(+)B vs B(+)A Order Shift
    bars = [
        ("k=0 Raw (Unfactored)", 1.081, 1.042, "#3a252e"),
        ("k=1 BOS Token Only", 0.910, 0.897, "#6b384c"),
        ("k=4 Turn Header", 0.444, 0.361, "#a80d29"),
        ("k=32 Anchor Factored", 0.265, 0.190, "#ff1e42"),
        ("|A(+)B - B(+)A| Order", 0.0175, 0.0083, "#0d9488"),
    ]
    rx0, rw = 516, 128
    b_svg = []
    for i, (lbl, vf, vq, col) in enumerate(bars):
        y = 30 + i * 23
        b_svg.append(f'<text x="392" y="{y + 8}" font-size="6.1" font-weight="700" fill="#18080e">{lbl}</text>')
        wf = max(2.5, (vf / 1.15) * rw)
        wq = max(2.0, (vq / 1.15) * rw)
        b_svg.append(f'<rect x="{rx0}" y="{y}" width="{rw}" height="6.2" rx="1.5" fill="#f3eaed"/>')
        b_svg.append(f'<rect x="{rx0}" y="{y}" width="{wf:.1f}" height="6.2" rx="1.5" fill="{col}"/>')
        b_svg.append(f'<rect x="{rx0}" y="{y + 7.5}" width="{rw}" height="6.2" rx="1.5" fill="#eef2f6"/>')
        b_svg.append(f'<rect x="{rx0}" y="{y + 7.5}" width="{wq:.1f}" height="6.2" rx="1.5" fill="{col}" opacity="0.62"/>')
        b_svg.append(f'<text x="{rx0 + rw + 4:.1f}" y="{y + 5.6}" font-family="Consolas, monospace" font-size="5.2" font-weight="700" fill="#18080e">{vf:.3f} f16</text>')
        b_svg.append(f'<text x="{rx0 + rw + 4:.1f}" y="{y + 13.0}" font-family="Consolas, monospace" font-size="5.2" fill="#47363e">{vq:.4f} q2</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 170" width="100%">
  <rect x="0" y="0" width="710" height="170" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="194" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.8" font-weight="700" fill="#18080e">A. Dense 31B V_nope Time-Cell L29 #943 (Subjective Entropy Clock)</text>
  <rect x="{lx0}" y="{ly0}" width="{lx1-lx0}" height="{ly1-ly0}" fill="#ffffff" stroke="#e6d6dc"/>
  <line x1="{lx0}" y1="{y_zero:.1f}" x2="{lx1}" y2="{y_zero:.1f}" stroke="#d8c4cc" stroke-dasharray="3,2"/>
  <polyline points="{' '.join(wt_pts)}" fill="none" stroke="#ff1e42" stroke-width="2.0"/>
  <polyline points="{' '.join(tel_pts)}" fill="none" stroke="#1f4e8c" stroke-width="1.8" stroke-dasharray="4,2"/>
  {''.join(dots)}
  <text x="14" y="82" text-anchor="middle" transform="rotate(-90 14 82)" font-family="Segoe UI, Arial" font-size="6.5" fill="#4a3840">V_nope Activation</text>
  <text x="194" y="155" text-anchor="middle" font-family="Consolas, monospace" font-size="5.6" fill="#18080e">Red=WikiText-2 | Blue=Telemetry | Zero-Shot r=0.930 (31B) / 0.963 (26B)</text>
  <text x="194" y="164" text-anchor="middle" font-family="Consolas, monospace" font-size="5.4" fill="#5e4952">30 universal 31B Time-Cells | BOS_cos=1.000000 across all 10 layers</text>

  <line x1="382" y1="10" x2="382" y2="160" stroke="#e4ccd3"/>
  <text x="546" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.8" font-weight="700" fill="#18080e">B. Law XIII Sink-Factored Commutativity (|F_B - F_A| nats)</text>
  {''.join(b_svg)}
  <text x="546" y="155" text-anchor="middle" font-family="Consolas, monospace" font-size="5.6" fill="#0d7a70" font-weight="700">Order shift A(+)B vs B(+)A: 0.0175 nats (f16), 0.0083 nats (q2)</text>
  <text x="546" y="164" text-anchor="middle" font-family="Consolas, monospace" font-size="5.4" fill="#5e4952">k=32 header cuts raw asymmetry -75.5% (f16) / -81.8% (q2), 5/5 traps</text>
</svg>"""


def svg_fig7_four_phase_cv_and_cures() -> str:
    # Panel A: 4-Phase Specific Heat C_V(L23) Strip Plot (all 20 queries on 39.3K pure FP16, strictly before Token #0!)
    lx0, lx1, ly0, ly1 = 22, 368, 28, 124
    vmin, vmax = 4.6, 9.1

    def _x(v: float) -> float:
        return lx0 + ((v - vmin) / (vmax - vmin)) * (lx1 - lx0)

    clean_vals = [7.115, 6.716, 6.791, 6.939, 6.760, 6.749, 6.702, 6.670]
    trap_vals = [8.718, 8.809, 8.711, 8.666, 8.741, 8.725, 8.694, 8.290, 8.659, 8.707]
    pts = []
    tx = _x(6.0)
    pts.append(f'<line x1="{tx:.1f}" y1="{ly0}" x2="{tx:.1f}" y2="{ly1}" stroke="#d97706" stroke-width="1.3" stroke-dasharray="3,2"/>')
    pts.append(f'<text x="{tx + 3:.1f}" y="{ly0 + 10}" font-family="Consolas, monospace" font-size="5.4" font-weight="700" fill="#b45309">Trigger C_V&lt;6.0</text>')
    mx = _x(5.001)
    pts.append(f'<polygon points="{mx:.1f},67 {mx+5:.1f},73 {mx:.1f},79 {mx-5:.1f},73" fill="#d97706" stroke="#fff" stroke-width="0.9"/>')
    pts.append(f'<text x="{mx:.1f}" y="58" text-anchor="middle" font-family="Consolas, monospace" font-size="5.5" font-weight="700" fill="#b45309">Melt (f07)</text>')
    pts.append(f'<text x="{mx:.1f}" y="91" text-anchor="middle" font-family="Consolas, monospace" font-size="5.4" font-weight="700" fill="#b45309">5.00</text>')
    for idx, v in enumerate(clean_vals):
        px = _x(v)
        py = 64 + (idx % 4) * 6.0
        pts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.0" fill="#ff1e42" stroke="#fff" stroke-width="0.8"/>')
    pts.append(f'<text x="{_x(6.78):.1f}" y="52" text-anchor="middle" font-family="Consolas, monospace" font-size="5.5" font-weight="700" fill="#c91032">Clean (8/10)</text>')
    pts.append(f'<text x="{_x(6.78):.1f}" y="99" text-anchor="middle" font-family="Consolas, monospace" font-size="5.3" fill="#c91032">6.67..7.12</text>')
    cx = _x(7.135)
    pts.append(f'<circle cx="{cx:.1f}" cy="73" r="4.3" fill="#7c3aed" stroke="#fff" stroke-width="1.0"/>')
    pts.append(f'<text x="{cx + 7:.1f}" y="66" text-anchor="start" font-family="Consolas, monospace" font-size="5.4" font-weight="700" fill="#6d28d9">Confab f02</text>')
    pts.append(f'<text x="{cx + 7:.1f}" y="75" text-anchor="start" font-family="Consolas, monospace" font-size="5.3" fill="#6d28d9">7.135 (#1)</text>')
    for idx, v in enumerate(trap_vals):
        px = _x(v)
        py = 58 + (idx % 5) * 6.0
        pts.append(f'<rect x="{px-2.5:.1f}" y="{py-2.5:.1f}" width="5.0" height="5.0" fill="#18080e" stroke="#fff" stroke-width="0.7"/>')
    pts.append(f'<text x="{_x(8.67):.1f}" y="46" text-anchor="middle" font-family="Consolas, monospace" font-size="5.5" font-weight="700" fill="#18080e">Traps (10/10)</text>')
    pts.append(f'<text x="{_x(8.67):.1f}" y="102" text-anchor="middle" font-family="Consolas, monospace" font-size="5.3" fill="#18080e">8.29..8.81</text>')
    for tk in (5.0, 6.0, 7.0, 8.0, 9.0):
        xx = _x(tk)
        pts.append(f'<line x1="{xx:.1f}" y1="{ly1}" x2="{xx:.1f}" y2="{ly1+3}" stroke="#4a3840"/>')
        pts.append(f'<text x="{xx:.1f}" y="{ly1+11}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.5" fill="#3a2f34">{tk:.1f}</text>')

    # Panel B: Law XV Cures vs Honest X15-Riemannian Falsification on Pure FP16 39.3K
    cbars = [
        ("Blind Fisher / Top-PC (g=0.9)", 0, "0/10 (X15 Falsified)", "#64748b"),
        ("Stock Pure FP16 Baseline", 8, "8/10 (f02+f07 fail)", "#3a252e"),
        ("C_V->Time-Cell Debias (0 tok)", 9, "9/10 + 10/10 traps!", "#ff1e42"),
        ("+ Neighbor Mute (mu=-4, f02)", 10, "10/10 resolved!", "#0d9488"),
    ]
    rb_svg = []
    for i, (lbl, sc, note, col) in enumerate(cbars):
        y = 30 + i * 26
        bw = max(4.0, (sc / 10.0) * 165.0)
        rb_svg.append(f'<text x="394" y="{y}" font-size="6.2" font-weight="700" fill="#18080e">{lbl}</text>')
        rb_svg.append(f'<rect x="394" y="{y + 4}" width="165" height="10.5" rx="2.5" fill="#f3eaed"/>')
        rb_svg.append(f'<rect x="394" y="{y + 4}" width="{bw:.1f}" height="10.5" rx="2.5" fill="{col}"/>')
        rb_svg.append(f'<text x="564" y="{y + 11.5}" font-family="Consolas, monospace" font-size="5.5" font-weight="700" fill="{col}">{note}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 164" width="100%">
  <rect x="0" y="0" width="710" height="164" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="195" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.8" font-weight="700" fill="#18080e">A. 4-Phase Pre-Speech Specific-Heat C_V(L23) Thermometer (39.3K FP16)</text>
  <rect x="{lx0}" y="{ly0}" width="{lx1-lx0}" height="{ly1-ly0}" fill="#ffffff" stroke="#e6d6dc"/>
  {''.join(pts)}
  <text x="195" y="148" text-anchor="middle" font-family="Consolas, monospace" font-size="5.5" fill="#b80b2a" font-weight="700">1.0000 AUROC Traps vs Grounded | +3.67 C_V chasm: Traps (8.67) vs Melt (5.00)</text>
  <text x="195" y="158" text-anchor="middle" font-family="Consolas, monospace" font-size="5.3" fill="#5e4952">0/10 traps trigger C_V&lt;6.0 | Only fact_07 (5.00) triggers pre-speech cure</text>

  <line x1="382" y1="10" x2="382" y2="154" stroke="#e4ccd3"/>
  <text x="546" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.8" font-weight="700" fill="#18080e">B. Law XV Causal Cures vs Honest X15-Riemannian Falsification</text>
  {''.join(rb_svg)}
  <text x="546" y="148" text-anchor="middle" font-family="Consolas, monospace" font-size="5.5" fill="#18080e">f07: NOT_FOUND -&gt; ZX-9032-TITAN-36 | f02: ZX-9385 -&gt; ZX-7891-RUBY-80</text>
  <text x="546" y="158" text-anchor="middle" font-family="Consolas, monospace" font-size="5.3" fill="#5e4952">Type-II confab = upstream primacy capture; W_Q needs anisotropy cone</text>
</svg>"""


def svg_fig8_posthoc_mla_and_stringer() -> str:
    # Panel A: Gemma 4 31B Zero-Train Post-Hoc MLA vs Equal-Budget Per-Head vs Static Weight SVD
    rows = [
        ("Full FP16 Baseline (1536d)", 10, "#18080e", "10/10 | 5/5 traps"),
        ("Post-Hoc MLA r=768 (2.0x)", 9, "#d61335", "9/10 | err=0.188"),
        ("Per-Head SVD r=768 (2.0x)", 1, "#94a3b8", "1/10 | err=0.417"),
        ("Post-Hoc MLA r=512 (3.0x)", 10, "#ff1e42", "10/10 EXACT! (WT2->Vault)"),
        ("Per-Head SVD r=512 (3.0x)", 0, "#94a3b8", "0/10 COLLAPSE (err=0.532)"),
        ("Static Weight SVD (X16)", 0, "#64748b", "0/10 (needs W_K Sigma_x)"),
    ]
    a_svg = []
    for i, (lbl, sc, col, note) in enumerate(rows):
        y = 28 + i * 20
        bw = max(3.5, (sc / 10.0) * 118.0)
        a_svg.append(f'<text x="12" y="{y + 8.5}" font-size="5.8" font-weight="700" fill="#18080e">{lbl}</text>')
        a_svg.append(f'<rect x="136" y="{y + 1}" width="118" height="9.5" rx="2" fill="#f3eaed"/>')
        a_svg.append(f'<rect x="136" y="{y + 1}" width="{bw:.1f}" height="9.5" rx="2" fill="{col}"/>')
        a_svg.append(f'<text x="258" y="{y + 8.2}" font-family="Consolas, monospace" font-size="5.3" font-weight="700" fill="{col}">{note}</text>')

    # Panel B: Cross-Family Stringer Criticality (alpha ~ 1.0) & Qwen4 Layer-35 Super-Bus X-Ray
    # Bar chart of V_alpha across 3 models/2 families + L35 anomaly highlight
    pts = [
        ("Gemma31B L41", 1.004, "#ff1e42", "R2=0.992, CH-R2=0.93"),
        ("Gemma26B L23", 0.985, "#d61335", "R2=0.993, Grass32=0.59"),
        ("Qwen4-35B L15", 0.988, "#0f5cc0", "R2=0.974, CH-R2=0.67"),
        ("Qwen4-35B L23", 1.012, "#0f5cc0", "R2=0.965, CH-R2=0.79"),
        ("Qwen4 L35 Bus!", 0.495, "#0d9488", "er=363, CH-R2=0.06(!)"),
    ]
    rx0, rw = 468, 126
    x_crit = rx0 + (1.0 / 1.25) * rw
    b_svg = [
        f'<line x1="{x_crit:.1f}" y1="26" x2="{x_crit:.1f}" y2="144" stroke="#b45309" stroke-width="1.2" stroke-dasharray="3,2"/>',
        f'<text x="{x_crit + 2:.1f}" y="33" font-family="Consolas, monospace" font-size="5.2" font-weight="700" fill="#b45309">alpha=1.0</text>',
    ]
    for i, (lbl, al, col, note) in enumerate(pts):
        y = 38 + i * 21
        bw = (al / 1.25) * rw
        b_svg.append(f'<text x="390" y="{y + 8}" font-size="5.9" font-weight="700" fill="#18080e">{lbl}</text>')
        b_svg.append(f'<rect x="{rx0}" y="{y + 1}" width="{rw}" height="9.5" rx="2" fill="#f3eaed"/>')
        b_svg.append(f'<rect x="{rx0}" y="{y + 1}" width="{bw:.1f}" height="9.5" rx="2" fill="{col}"/>')
        b_svg.append(f'<text x="{rx0 + bw + 3:.1f}" y="{y + 8}" font-family="Consolas, monospace" font-size="5.1" font-weight="700" fill="{col}">{al:.3f}</text>')
        b_svg.append(f'<text x="598" y="{y + 8}" font-family="Consolas, monospace" font-size="5.0" fill="#47363e">{note}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 164" width="100%">
  <rect x="0" y="0" width="710" height="164" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="190" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.7" font-weight="700" fill="#18080e">A. Law XVI: Zero-Train 3.0x Post-Hoc MLA on Live Gemma 4 31B</text>
  {''.join(a_svg)}
  <text x="190" y="156" text-anchor="middle" font-family="Consolas, monospace" font-size="5.4" fill="#b80b2a" font-weight="700">92.8% Cross-Head R2 (L41/L59) -&gt; 10/10 at 3x MLA vs 0/10 Per-Head!</text>

  <line x1="382" y1="10" x2="382" y2="154" stroke="#e4ccd3"/>
  <text x="546" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.7" font-weight="700" fill="#18080e">B. Cross-Family Stringer Criticality (alpha~1.0) &amp; Qwen4 L35 Bus</text>
  {''.join(b_svg)}
  <text x="546" y="156" text-anchor="middle" font-family="Consolas, monospace" font-size="5.4" fill="#0f5cc0" font-weight="700">Google Gemma 4 + Alibaba Qwen4-35B both lock to alpha=1.00!</text>
</svg>"""


def svg_fig9_hypersphere_and_qwen4_ei() -> str:
    # Panel A: 60K FP16 Hypersphere Contrast Conservation (||V||=31.0 vs glob_dev 29.5->25.4)
    dec_r = [30.99, 31.02, 31.03, 31.04, 31.04, 31.05, 31.06, 31.05, 31.05, 31.06]
    dec_s = [29.54, 27.46, 26.77, 26.39, 26.07, 25.83, 25.75, 25.79, 25.41, 25.57]
    lx0, lx1, ly0, ly1 = 40, 352, 28, 126
    ymin, ymax = 24.0, 32.2

    def _yl(v: float) -> float:
        return ly1 - ((v - ymin) / (ymax - ymin)) * (ly1 - ly0)

    pr, ps, ldots = [], [], []
    for d in range(10):
        px = lx0 + d * (lx1 - lx0) / 9.0
        yr, ys = _yl(dec_r[d]), _yl(dec_s[d])
        pr.append(f"{px:.1f},{yr:.1f}")
        ps.append(f"{px:.1f},{ys:.1f}")
        ldots.append(f'<circle cx="{px:.1f}" cy="{yr:.1f}" r="2.6" fill="#18080e"/>')
        ldots.append(f'<circle cx="{px:.1f}" cy="{ys:.1f}" r="2.8" fill="#ff1e42"/>')
        ldots.append(f'<text x="{px:.1f}" y="{ly1 + 10}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.4" fill="#3a2f34">D{d}</text>')
    ldots.append(f'<text x="{lx1 - 4:.1f}" y="{_yl(31.06) - 5:.1f}" text-anchor="end" font-family="Consolas, monospace" font-size="5.3" font-weight="700" fill="#18080e">||V||=31.0 conserved</text>')
    ldots.append(f'<text x="{lx1 - 4:.1f}" y="{_yl(25.57) + 10:.1f}" text-anchor="end" font-family="Consolas, monospace" font-size="5.3" font-weight="700" fill="#c91032">||dV||: 29.5-&gt;25.4 (-26% E)</text>')

    # Panel B: Cross-Family Alibaba Qwen4-35B Pre-Speech Cortical E/I Circuit (dF & C_V AUROC across L3..L39!)
    ql = [("L3", 0.31, 0.72), ("L7", 0.61, 0.67), ("L11", 0.11, 0.88), ("L15!", 0.00, 0.75), ("L19*", 0.59, 1.00),
          ("L23", 0.36, 0.45), ("L27!", 1.00, 0.00), ("L31", 1.00, 0.13), ("L35", 1.00, 0.81), ("L39", 1.00, 0.34)]
    rx0, rx1, ry0, ry1 = 412, 694, 28, 126
    pdf, pcv, rdots = [], [], []
    for i, (lbl, adf, acv) in enumerate(ql):
        px = rx0 + i * (rx1 - rx0) / (len(ql) - 1)
        yd = ry1 - adf * (ry1 - ry0)
        yc = ry1 - acv * (ry1 - ry0)
        pdf.append(f"{px:.1f},{yd:.1f}")
        pcv.append(f"{px:.1f},{yc:.1f}")
        rdots.append(f'<circle cx="{px:.1f}" cy="{yd:.1f}" r="2.8" fill="#ff1e42" stroke="#fff" stroke-width="0.7"/>')
        rdots.append(f'<rect x="{px - 2.3:.1f}" y="{yc - 2.3:.1f}" width="4.6" height="4.6" fill="#0f5cc0" stroke="#fff" stroke-width="0.6"/>')
        rdots.append(f'<text x="{px:.1f}" y="{ry1 + 10}" text-anchor="middle" font-family="Consolas, monospace" font-size="5.2" fill="#3a2f34">{lbl}</text>')
    # Mark L15 dF=0.00 and L27 C_V=0.00 inverted inhibitory gates!
    x15 = rx0 + 3 * (rx1 - rx0) / 9.0
    x27 = rx0 + 6 * (rx1 - rx0) / 9.0
    rdots.append(f'<text x="{x15 - 10:.1f}" y="{ry1 - 4:.1f}" text-anchor="end" font-family="Consolas, monospace" font-size="5.0" font-weight="700" fill="#c91032">dF=0.00</text>')
    rdots.append(f'<text x="{x27 + 10:.1f}" y="{ry1 - 4:.1f}" text-anchor="start" font-family="Consolas, monospace" font-size="5.0" font-weight="700" fill="#0f5cc0">CV=0.00</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 162" width="100%">
  <rect x="0" y="0" width="710" height="162" rx="6" fill="#fcf9fa" stroke="#e4ccd3" stroke-width="1"/>
  <text x="195" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.7" font-weight="700" fill="#18080e">A. Law XVII: 60K FP16 RMSNorm Hypersphere Contrast Crush</text>
  <rect x="{lx0}" y="{ly0}" width="{lx1-lx0}" height="{ly1-ly0}" fill="#ffffff" stroke="#e6d6dc"/>
  <polyline points="{' '.join(pr)}" fill="none" stroke="#18080e" stroke-width="1.8" stroke-dasharray="4,2"/>
  <polyline points="{' '.join(ps)}" fill="none" stroke="#ff1e42" stroke-width="2.1"/>
  {''.join(ldots)}
  <text x="13" y="78" text-anchor="middle" transform="rotate(-90 13 78)" font-family="Segoe UI, Arial" font-size="6.2" fill="#4a3840">L2 Norm</text>
  <text x="195" y="148" text-anchor="middle" font-family="Consolas, monospace" font-size="5.3" fill="#18080e">87.2% (34/39) WikiText-2 headers found unsupervised | 7/10 @ 8x Sleep</text>
  <text x="195" y="157" text-anchor="middle" font-family="Consolas, monospace" font-size="5.2" fill="#5e4952">X17-HSCR falsified: V_nope is W_O readout (Value-Space Immutability)</text>

  <line x1="382" y1="10" x2="382" y2="152" stroke="#e4ccd3"/>
  <text x="546" y="15" text-anchor="middle" font-family="Segoe UI, Arial" font-size="7.7" font-weight="700" fill="#18080e">B. Cross-Family Qwen4-35B Pre-Speech E/I Circuit (Before Token #0)</text>
  <rect x="{rx0}" y="{ry0}" width="{rx1-rx0}" height="{ry1-ry0}" fill="#ffffff" stroke="#e6d6dc"/>
  <line x1="{rx0}" y1="{ry0 + (ry1-ry0)*0.5:.1f}" x2="{rx1}" y2="{ry0 + (ry1-ry0)*0.5:.1f}" stroke="#d8c4cc" stroke-dasharray="3,2"/>
  <polyline points="{' '.join(pdf)}" fill="none" stroke="#ff1e42" stroke-width="2.0"/>
  <polyline points="{' '.join(pcv)}" fill="none" stroke="#0f5cc0" stroke-width="1.6" stroke-dasharray="3,2"/>
  {''.join(rdots)}
  <text x="396" y="78" text-anchor="middle" transform="rotate(-90 396 78)" font-family="Segoe UI, Arial" font-size="6.2" fill="#4a3840">AUROC</text>
  <text x="546" y="148" text-anchor="middle" font-family="Consolas, monospace" font-size="5.3" fill="#b80b2a" font-weight="700">Red=dF (L15=0.00, L27-39=1.00) | Blue=C_V (L19=1.00, L27=0.00)</text>
  <text x="546" y="157" text-anchor="middle" font-family="Consolas, monospace" font-size="5.2" fill="#5e4952">71/71 Gemma4 C_V Traps=1.0000 | 63K Type-II global_cv=0.829 (X18-JSD)</text>
</svg>"""


def build_html() -> str:
    fig1 = svg_fig1_ei_circuit()
    fig2 = svg_fig2_multicartridge()
    fig3 = svg_fig3_l4_sleep()
    fig4 = svg_fig4_rg_sleep_healing()
    fig5 = svg_fig5_chemical_potential_belief()
    fig6 = svg_fig6_time_cells_and_commutative_sinks()
    fig7 = svg_fig7_four_phase_cv_and_cures()
    fig8 = svg_fig8_posthoc_mla_and_stringer()
    fig9 = svg_fig9_hypersphere_and_qwen4_ei()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>The Physics of Intelligence: Eighteen Laws of Finite-Energy Neural Memory</title>
<style>
  @page {{ size: letter; margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #161114;
    font-size: 8.2pt;
    line-height: 1.33;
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
    font-size: 7.1pt;
    letter-spacing: 0.8px;
    color: #ff6b84;
    text-transform: uppercase;
    margin-bottom: 4px;
  }}
  h1 {{ font-size: 14.4pt; line-height: 1.15; margin: 0 0 5px; font-weight: 800; color: #ffffff; }}
  .subtitle {{ font-size: 8.3pt; color: #e8d4dc; margin-bottom: 5px; }}
  .authors {{ font-size: 7.5pt; color: #cfbac2; }}
  .authors span {{ color: #ff7c91; font-family: Consolas, monospace; font-size: 7.1pt; }}
  .abstract-box {{
    background: #faf5f7;
    border: 1px solid #e6ced6;
    border-left: 3.5px solid #d61335;
    border-radius: 5px;
    padding: 7px 10px;
    margin-bottom: 8px;
    font-size: 7.8pt;
    line-height: 1.31;
  }}
  .abstract-box .abs-h {{
    font-family: Consolas, monospace;
    color: #b80b2a;
    font-weight: 700;
    text-transform: uppercase;
    font-size: 7.4pt;
  }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  h2 {{
    font-size: 9.7pt;
    color: #16060b;
    border-bottom: 1.4px solid #e8cfd7;
    padding-bottom: 2px;
    margin: 7px 0 4.5px;
    font-weight: 800;
  }}
  h2 .sec-num {{ color: #d61335; font-family: Consolas, monospace; margin-right: 4px; }}
  h3 {{ font-size: 8.4pt; color: #9e0c27; margin: 5px 0 2.5px; font-weight: 700; }}
  p {{ margin: 0 0 4.5px; text-align: justify; }}
  ul, ol {{ margin: 2px 0 4.5px; padding-left: 15px; }}
  li {{ margin-bottom: 2.2px; }}
  .eq-box {{
    background: #fbf6f8;
    border: 1px solid #e8d2d9;
    border-left: 3px solid #ff1e42;
    border-radius: 4px;
    padding: 4.5px 8px;
    margin: 4.5px 0;
    font-family: Consolas, monospace;
    font-size: 7.15pt;
    color: #18080e;
    line-height: 1.34;
    white-space: pre-wrap;
  }}
  .theorem-box {{
    background: #fff5f7;
    border: 1.2px solid #e5a9b7;
    border-radius: 5px;
    padding: 6px 8.5px;
    margin: 5px 0;
    font-size: 7.8pt;
  }}
  .theorem-box .th-title {{
    font-family: Consolas, monospace;
    font-size: 7.3pt;
    font-weight: 700;
    color: #b80b2a;
    text-transform: uppercase;
    margin-bottom: 2.5px;
  }}
  table {{ width: 100%; border-collapse: collapse; margin: 4.5px 0 6px; font-size: 7.15pt; }}
  th {{
    background: #18060d;
    color: #ffffff;
    font-family: Consolas, monospace;
    font-weight: 700;
    padding: 3px 4.5px;
    text-align: left;
    border: 1px solid #381421;
  }}
  td {{ padding: 2.8px 4.5px; border: 1px solid #e5d2d8; vertical-align: top; }}
  tr.hi td {{ background: #fff0f3; font-weight: 700; }}
  .code-block {{
    background: #0c0508;
    color: #f6e7ec;
    font-family: Consolas, monospace;
    font-size: 6.85pt;
    line-height: 1.3;
    padding: 5.5px 8px;
    border-radius: 5px;
    border-left: 3px solid #ff1e42;
    margin: 4.5px 0;
    white-space: pre-wrap;
  }}
  .fig-wrap {{ margin: 5px 0 6px; }}
  .fig-cap {{ font-size: 7.1pt; color: #47363e; margin-top: 2.5px; line-height: 1.28; }}
  .fig-cap strong {{ color: #18080e; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin: 5px 0 7px; }}
  .kpi {{
    background: #0f050a;
    color: #ffffff;
    border-radius: 5px;
    padding: 6px 8px;
    border-top: 2.5px solid #ff1e42;
  }}
  .kpi .kv {{ font-size: 11.4pt; font-weight: 800; color: #ffffff; font-family: Consolas, monospace; }}
  .kpi .kl {{ font-size: 6.4pt; color: #ff8aa0; text-transform: uppercase; font-family: Consolas, monospace; margin-top: 1px; }}
  .kpi .ks {{ font-size: 6.3pt; color: #cab8c0; margin-top: 1px; }}
  .pfoot {{
    position: absolute;
    bottom: 0.24in;
    left: 0.48in;
    right: 0.48in;
    border-top: 1px solid #e5d2d8;
    padding-top: 3px;
    display: flex;
    justify-content: space-between;
    font-family: Consolas, monospace;
    font-size: 6.7pt;
    color: #6d5962;
  }}
  code {{
    font-family: Consolas, monospace;
    font-size: 7.2pt;
    background: #f5ebef;
    padding: 0.5px 3px;
    border-radius: 2.5px;
    color: #8c0c24;
  }}
  th code {{
    background: #361321;
    color: #ff9cb0;
    padding: 0.5px 3px;
  }}
  .code-block code {{ background: none; color: inherit; padding: 0; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page">
  <div class="title-banner" style="padding:9px 14px 8px; margin-bottom:6px;">
    <div class="venue">PhaseAttn Research Monograph (Engine v13.0) | 18 Laws | 16 Cross-Language SHA-256 Receipts | MIT / Apache-2.0</div>
    <h1 style="font-size:13.4pt; margin:0 0 3.5px;">The Physics of Intelligence: Eighteen Thermodynamic, Geometric, and Algebraic Laws of Neural Memory</h1>
    <div class="subtitle" style="font-size:7.7pt; margin-bottom:3.5px;">Laws I-XV + Zero-Train Post-Hoc MLA (Law XVI), Hypersphere Conservation &amp; Hippocampal Boundaries (Law XVII), and Cross-Family Criticality &amp; E/I Universality (Law XVIII)</div>
    <div class="authors"><strong>James Jackson</strong> (<code>@unifiedenergy11</code>) &nbsp;|&nbsp; Hardware: AMD Radeon 8060S (Vulkan 1.4, RDNA 3.5) &nbsp;|&nbsp; <span>Receipt #16: b0875855aa25e8ca...</span></div>
  </div>

  <div class="kpi-row" style="margin:3px 0 5px;">
    <div class="kpi" style="padding:4.5px 7px;"><div class="kv" style="font-size:10.4pt;">10/10 @ 3x</div><div class="kl">Zero-Train Post-Hoc MLA</div><div class="ks">31B 4-Head vs 0/10 Per-Head!</div></div>
    <div class="kpi" style="padding:4.5px 7px;"><div class="kv" style="font-size:10.4pt;">alpha=1.00</div><div class="kl">Stringer Criticality</div><div class="ks">Gemma 31B/26B + Qwen4-35B</div></div>
    <div class="kpi" style="padding:4.5px 7px;"><div class="kv" style="font-size:10.4pt;">71/71 C_V</div><div class="kl">1.0000 Trap AUROC</div><div class="ks">+ Qwen4 L15/L19/L27 E/I 1.00</div></div>
    <div class="kpi" style="padding:4.5px 7px;"><div class="kv" style="font-size:10.4pt;">16 / 16</div><div class="kl">Rust+Python Receipts</div><div class="ks">5 Models, 4 Families, X1-X18</div></div>
  </div>

  <div class="abstract-box" style="padding:5px 8.5px; margin-bottom:5px; font-size:7.1pt; line-height:1.24;">
    <span class="abs-h">Abstract.</span> Across <strong>16 cryptographically verified bare-metal GPU receipts</strong>, <strong>5 unmodified open-weight models across 4 families</strong> (<code>Qwen2.5</code>, <code>Llama/SmolLM2</code>, <code>Qwen4-35B-A3B</code>, <code>Gemma 4 31B</code>, <code>Gemma 4 26B-A4B</code>), and <strong>18 openly published falsifications (X1-X18)</strong>, we establish <strong>Eighteen Laws of Finite-Energy Neural Memory</strong> with zero weight retraining. Extending Laws I-XV (RG Sleep beating pure FP16 <code>9/10 vs 8/10</code> at <code>2.35x</code> speed, <code>0.0083</code>-nat commutative sink-factored mind algebra, universal <code>V_nope</code> Time-Cells, and pre-speech <code>C_V</code> cures), Engine v13.0 uncovers three deeper cross-family laws: <strong>(Law XVI)</strong> pretrained GQA KV heads are <code>84.8-92.8%</code> linearly entangled (<code>Gemma 4 31B L41/L59</code>), enabling <strong>Zero-Train Post-Hoc MLA</strong> calibrated strictly on 9.6K unrelated WikiText-2 tokens to hold <strong><code>10/10</code> exact recall + <code>5/5</code> traps at <code>3.0x</code> compression (<code>r=512/1536</code>)</strong> while equal-budget independent per-head SVD collapses to <code>0/10</code> (honest <code>X16-WeightVsAct</code>: raw weights fail <code>0/10</code>, activation covariance is essential); <strong>(Law XVII)</strong> RMSNorm conserves <code>||V_nope||=31.0</code> across 60K tokens so Time-Cell growth steals <code>-26.0%</code> of squared semantic contrast (<code>X17-HSCR</code> proves Value-Space Immutability), while unsupervised <code>V_nope</code> geodesic shockwaves align with <strong><code>87.2%</code> (<code>34/39</code>) of true Wikipedia headers</strong> (<code>3.07x</code> Time-Cell jumps) and hold <code>7/10</code> at <code>8x</code> WikiText-2 Sleep; and <strong>(Law XVIII)</strong> pre-speech <code>C_V</code> hits <strong><code>1.0000</code> AUROC across all 71 Gemma 4 queries</strong> (22.5K/39.3K FP16 &amp; 63.6K 4-Mind <code>q2</code>), all-layer <code>global_cv</code> separates <code>N=7</code> Type-II confabs at <code>0.829</code> AUROC (<code>X18-JSD</code> falsified at <code>0.457</code>), and Alibaba <strong><code>Qwen4-35B-A3B</code></strong> independently reproduces Stringer criticality (<code>alpha=0.988-1.012</code>), <code>L35</code> zero-redundancy Super-Bus geometry (<code>CrossHeadR2=0.063, er=362.9</code>), early <code>V</code> Time-Cells (<code>r=0.712</code>), and a <strong><code>1.0000</code> pre-speech cortical E/I circuit</strong> (<code>dF L15=0.00 -> L27-39=1.00</code>; <code>C_V L19=1.00 -> L27=0.00</code>).
  </div>

  <h2 style="margin:4px 0 3px; font-size:8.9pt;"><span class="sec-num">1.</span>The Eighteen Laws of Finite-Energy Neural Memory (Unified Registry)</h2>
  <table style="font-size:5.95pt; margin:2px 0 3px;">
    <thead><tr><th style="padding:1.8px 3.5px;">Law</th><th style="padding:1.8px 3.5px;">Principle</th><th style="padding:1.8px 3.5px;">Exact Mathematical Invariant</th><th style="padding:1.8px 3.5px;">Verified Bare-Metal Receipt Result</th></tr></thead>
    <tbody>
      <tr><td style="padding:1.6px 3.5px;"><strong>I</strong></td><td style="padding:1.6px 3.5px;">Lossless Gauge Reduction</td><td style="padding:1.6px 3.5px;">Quotient <code>U(1)</code> RoPE, NoPE shift, <code>8x</code> QSA, <code>1.60x</code> <code>K=V</code></td><td style="padding:1.6px 3.5px;"><code>6.6228==6.6228</code> QSA; <code>1.60x</code> Gemma 4 <code>K=V</code>; <code>0/10-&gt;10/10</code> SWA <code>U(1)</code></td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>II</strong></td><td style="padding:1.6px 3.5px;">Crystal Lattice Packing</td><td style="padding:1.6px 3.5px;"><code>H64</code> mixing + <code>2 KB</code> <code>E8</code> LUT; Sylvester-Gosset <code>H64 subset E8</code></td><td style="padding:1.6px 3.5px;"><code>2.10x</code> 32K Vulkan speed (<code>6.67 t/s</code>); weight kurtosis <code>6.08-&gt;3.36</code></td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>III</strong></td><td style="padding:1.6px 3.5px;">Biphasic Stability</td><td style="padding:1.6px 3.5px;">Isolate closed-loop FP16 L1 working frontier (<code>78.5%</code> mass)</td><td style="padding:1.6px 3.5px;"><code>0.000000</code> L3 CPU diff; token-#1 post-restore wake-up (<code>0/10-&gt;10/10</code>)</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>IV</strong></td><td style="padding:1.6px 3.5px;">Free-Energy Equalization</td><td style="padding:1.6px 3.5px;">Stein <code>dF = ((1-a)/2a) sigma^2</code> &amp; <code>beta_ent = a^(-1/2)</code></td><td style="padding:1.6px 3.5px;"><code>+0.44..+0.50</code> nats live; <code>+0.0042</code> Q2; <code>~100x</code> MoE router entropy cut</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>V</strong></td><td style="padding:1.6px 3.5px;">Depth Anatomy &amp; <code>.phasepkt</code></td><td style="padding:1.6px 3.5px;">Static spectral bus ranking (<code>Qwen4 L35</code>, <code>26B L23</code>) + packets</td><td style="padding:1.6px 3.5px;"><code>132 MB</code> Qwen4 32K (<code>1.65s</code>); <code>222 MiB</code> Gemma4 122K (<code>1.73s</code>, <code>954x</code>)</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>VI</strong></td><td style="padding:1.6px 3.5px;">REM-Thermometer Auto-Bias</td><td style="padding:1.6px 3.5px;"><code>phi_f(h) = LSE_f - ln(n_front)</code> auto-calibrates negative cones</td><td style="padding:1.6px 3.5px;"><code>40/40</code> across 31B+26B, <code>7.2148</code> PPL Qwen4, ZERO manual bias flags</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>VII</strong></td><td style="padding:1.6px 3.5px;">3-Tier Fractal Hierarchy</td><td style="padding:1.6px 3.5px;"><code>L1 FP16[512] -&gt; L2 Q2[8K] -&gt; L3 E8[256K+]</code> 3-way Split-K LSE</td><td style="padding:1.6px 3.5px;"><code>0.299 GiB</code> 256K (<code>17.7x</code>), <code>+15.0%</code> faster than FP16, <code>20%</code> faster CODE</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>VIII</strong></td><td style="padding:1.6px 3.5px;">FP16 E/I Cognitive Phase</td><td style="padding:1.6px 3.5px;">Causal pre-decision <code>dF = LSE_a - LSE_f</code> before Token #0</td><td style="padding:1.6px 3.5px;"><code>1.0000</code> AUROC (26B, 31B, Qwen4); <code>31B L47=0.07</code> &amp; <code>Q4 L15=0.00</code> Inhib</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>IX</strong></td><td style="padding:1.6px 3.5px;">Associative Memory Algebra</td><td style="padding:1.6px 3.5px;">Independent <code>.phasepkt</code> minds compose via SWA <code>U(1)</code> + LSE</td><td style="padding:1.6px 3.5px;"><code>32.4K</code> mount in <code>1.90s</code> (<code>82.3x</code>), <code>10/10</code> Single + <code>10/10</code> Cross-Hop</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>X</strong></td><td style="padding:1.6px 3.5px;">L4 Sleep &amp; Multipole Law</td><td style="padding:1.6px 3.5px;">Cross-layer <code>V_nope</code> surprise protects spans + merges centroids</td><td style="padding:1.6px 3.5px;"><code>10/10</code> @ <code>8x</code> (<code>36.1 t/s</code>) &amp; <code>~88.6x</code> (<code>E8+4x</code>); <code>2.56x-4.00x</code> multipole</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>XI</strong></td><td style="padding:1.6px 3.5px;">RG Sleep &amp; Pre-Speech Control</td><td style="padding:1.6px 3.5px;">Local Z-score RG cures <code>V_nope</code> decay; cooling <code>beta&gt;1</code> / Sys-2</td><td style="padding:1.6px 3.5px;">Beats FP16: <code>9/10 vs 8/10</code> (<code>26.4 t/s</code>), WT-2 <code>4x 8/10</code>, <code>0/80</code> trap leaks</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>XII</strong></td><td style="padding:1.6px 3.5px;">Chemical Potential Algebra</td><td style="padding:1.6px 3.5px;">Log-Semiring Monoid <code>LSE(F_A+mu_A, F_B+mu_B)</code> + C++ compose</td><td style="padding:1.6px 3.5px;"><code>10/10 A-&gt;B</code> dial; <code>92.9 ms</code> 4-Mind <code>51.5K</code> (<code>24/24</code>); live mute <code>3-&gt;0-&gt;3</code></td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>XIII</strong></td><td style="padding:1.6px 3.5px;">Commutative Sink Algebra</td><td style="padding:1.6px 3.5px;">Factor antipodal <code>S_0</code> (<code>cos=1.000</code>): <code>F(A(+)B) == F(B(+)A)</code></td><td style="padding:1.6px 3.5px;"><code>-75.5%/-81.8%</code> asym cut; order shift <code>0.0083</code> (q2) / <code>0.0175</code> (f16) nats</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>XIV</strong></td><td style="padding:1.6px 3.5px;">Universal <code>V_nope</code> Time-Cells</td><td style="padding:1.6px 3.5px;">Subjective Shannon-entropy log-clock <code>ln(N_eff)</code> drives <code>F</code></td><td style="padding:1.6px 3.5px;">30 cells in 31B (<code>r=0.930</code>), 6 in 26B (<code>r=0.963</code>), 7 in Qwen4 (<code>r=0.712</code>)</td></tr>
      <tr><td style="padding:1.6px 3.5px;"><strong>XV</strong></td><td style="padding:1.6px 3.5px;">Specific-Heat Confab Control</td><td style="padding:1.6px 3.5px;"><code>C_V = d^2F/db^2</code> separates regimes; <code>C_V&lt;6</code> triggers rank-1 cure</td><td style="padding:1.6px 3.5px;"><code>1.0000</code> <code>C_V</code> chasm; <code>f07</code> cured <code>0 tok</code> (<code>9/10</code>); <code>f02</code> cured <code>mu=-4</code></td></tr>
      <tr class="hi"><td style="padding:1.6px 3.5px;"><strong>XVI</strong></td><td style="padding:1.6px 3.5px;">Zero-Train Post-Hoc MLA</td><td style="padding:1.6px 3.5px;">Cross-head latent SVD of <code>W_K Sigma_x W_K^T</code> (<code>92.8%</code> entang.)</td><td style="padding:1.6px 3.5px;"><strong><code>10/10</code> + <code>5/5</code> traps @ <code>3.0x</code></strong> (<code>r=512</code> 31B) vs <strong><code>0/10</code></strong> equal per-head!</td></tr>
      <tr class="hi"><td style="padding:1.6px 3.5px;"><strong>XVII</strong></td><td style="padding:1.6px 3.5px;">Hypersphere &amp; Event Boundaries</td><td style="padding:1.6px 3.5px;"><code>||V_sem||^2 = R^2 - ||V_clk||^2</code>; Value-Space Immutability</td><td style="padding:1.6px 3.5px;"><code>-26%</code> 60K contrast crush; <strong><code>87.2%</code> (<code>34/39</code>) Wiki headers</strong>; <code>7/10</code> @ <code>8x</code> WT-2</td></tr>
      <tr class="hi"><td style="padding:1.6px 3.5px;"><strong>XVIII</strong></td><td style="padding:1.6px 3.5px;">Cross-Family Criticality &amp; E/I</td><td style="padding:1.6px 3.5px;">Stringer <code>lambda_k ~ k^-1.0</code> across Google &amp; Alibaba families</td><td style="padding:1.6px 3.5px;"><strong><code>71/71</code> <code>1.0000</code> <code>C_V</code> traps</strong>; <code>global_cv=0.829</code>; Qwen4 <code>L35</code> bus &amp; <code>E/I=1.00</code></td></tr>
    </tbody>
  </table>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v13.0) | James Jackson</span><span>Page 1 of 9</span></div>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page">
  <h2><span class="sec-num">2.</span>Law VIII: Excitatory / Inhibitory Phase Transitions in Pure Uncompressed FP16</h2>
  <div class="cols">
    <div>
      <p>In Engine v9.0, live <code>PHASEATTN_DIAG_LSE=1</code> telemetry under quantization revealed that deep layers of <code>Gemma 4 31B</code> (<code>L47, L53, L59</code>) operate in an <em>inhibitory negative-cone phase</em> (<code>phi_f &lt; 1.0</code>). In Gate 1 of v10.0, we asked the deeper scientific question: <strong>do Excitatory/Inhibitory (E/I) attention thermodynamics govern pure, uncompressed FP16 cognition itself?</strong></p>
      <h3>2.1 Zero-Confounder Causal Pre-Decision Protocol</h3>
      <p>Measuring telemetry during token generation introduces a subtle confounder: once Token #0 (<code>'Z'</code> for a code vs. <code>'N'</code> for <code>NOT_FOUND</code>) is sampled, Token #1 already knows the model's decision. We eliminated this confounder completely via a two-step causal probe: first cache <code>prompt[:-1]</code> with <code>n_predict=0</code>, then evaluate the final single pre-answer decision token (<code>&lt;thought|&gt;</code>, <code>prompt_n=1</code>, <code>n_q=1</code>) while recording exact per-head <code>LSE_f</code>, <code>LSE_a</code>, and MoE router softmax entropy <code>H_router</code> <strong>strictly before Token #0 exists</strong>.</p>
    </div>
    <div>
      <h3>2.2 Live Silicon fMRI of a 60-Layer Transformer</h3>
      <p>Evaluating 20-40 blind queries per run (grounded buried vault codes vs. near-miss adversarial absent traps) in pure uncompressed FP16 (<code>-ctk f16 -ctv f16</code>, <code>W=512</code>) produced <strong><code>1.0000</code> causal pre-decision AUROC</strong> across all four runs: <code>26B-A4B</code> at <code>5.6K</code>, <code>20.1K</code>, and <code>39.3K</code> tokens (<code>L23=1.00, L29=1.00</code>) and dense <code>31B</code> at <code>12.2K</code> tokens.</p>
      <p>Even more strikingly, plotting per-layer causal AUROC across all 10 global layers of dense <code>Gemma 4 31B</code> exposes a three-stage cortical-like E/I circuit: early global layers <code>L5-L29</code> remain unseparated (<code>0.115-0.50</code>), <code>L35 (0.98) -&gt; L41 (1.00)</code> ignites excitatory memory retrieval, <strong><code>L47</code> flips sharply INVERTED (<code>AUROC = 0.07</code>, i.e., <code>0.93</code> anti-correlated!)</strong> functioning as an inhibitory GABA-like noise gate, and <code>L53 (1.00) -&gt; L59 (1.00)</code> locks final synthesis.</p>
    </div>
  </div>

  <div class="fig-wrap">
    {fig1}
    <div class="fig-cap"><strong>Figure 1 (Receipt #13, Gate 1):</strong> Left: Live per-layer causal pre-decision AUROC across all 10 global layers of pure-FP16 <code>Gemma 4 31B</code> (12,214 tokens, strictly before Token #0), revealing the <code>L41</code> Excitatory -&gt; <code>L47</code> Inhibitory (<code>0.07</code>) -&gt; <code>L53/L59</code> Lock circuit. Right: At 39,258 tokens on pure-FP16 <code>Gemma 4 26B-A4B</code>, buried <code>fact_07</code> undergoes Type-I context rot into <code>NOT_FOUND</code>, showing the lowest pre-decision <code>df_m</code> (<code>+0.398</code>) of all 10 facts and the #1 highest MoE router entropy (<code>4.211</code>) of all 20 queries before speaking.</div>
  </div>

  <table>
    <thead><tr><th>Pure-FP16 Run (<code>-ctk f16 -ctv f16</code>)</th><th>Context Tokens</th><th>Grounded Exact</th><th>Traps Refused</th><th>Causal Pre-Decision AUROC (Present / Emit)</th><th>Key Layer Pre-Decision AUROC</th></tr></thead>
    <tbody>
      <tr><td><code>Gemma 4 26B-A4B</code> (5.6K)</td><td><code>5,634</code></td><td><code>10 / 10</code></td><td><code>10 / 10</code></td><td><strong><code>1.0000</code> / <code>1.0000</code></strong></td><td><code>L17:0.92, L23:1.00, L29:1.00</code></td></tr>
      <tr><td><code>Gemma 4 26B-A4B</code> (20.1K)</td><td><code>20,060</code></td><td><code>19 / 20</code></td><td><code>20 / 20</code></td><td><strong><code>1.0000</code> / <code>1.0000</code></strong></td><td><code>L17:1.00, L23:1.00, L29:1.00</code></td></tr>
      <tr class="hi"><td><code>Gemma 4 26B-A4B</code> (39.3K Context Rot!)</td><td><code>39,258</code></td><td><code>8 / 10</code></td><td><code>10 / 10</code></td><td><strong><code>1.0000</code> / <code>1.0000</code></strong></td><td><code>L23:1.00, L29:1.00</code> (<code>fact_07</code> rot!)</td></tr>
      <tr><td><code>Gemma 4 26B-A4B</code> (39.3K + <code>cone:0.20</code>)</td><td><code>39,258</code></td><td><code>8 / 10</code></td><td><code>10 / 10</code></td><td><code>1.0000</code> / <code>1.0000</code></td><td><code>X6-Active</code>: pure-FP16 damping neutral</td></tr>
      <tr class="hi"><td><code>Gemma 4 31B</code> Dense (12.2K E/I Circuit)</td><td><code>12,214</code></td><td><code>10 / 10</code></td><td><code>10 / 10</code></td><td><strong><code>1.0000</code> / <code>1.0000</code></strong></td><td><code>L41:1.00, L47:0.07(!), L53:1.00, L59:1.00</code></td></tr>
    </tbody>
  </table>

  <div class="theorem-box">
    <div class="th-title">Honest Falsifications X6-Active &amp; X6-Confab (Two Distinct Cognitive Failure Modes)</div>
    Gate 1 cleanly distinguishes two physical failure modes in uncompressed FP16: <strong>Type-I Context-Rot Drop</strong> (<code>39.3K fact_07 -&gt; NOT_FOUND</code>), where weak archive free-energy pull (<code>df_m = +0.398</code> vs. <code>+0.475..+0.603</code>) and #1 MoE router entropy spike (<code>4.211</code>) announce failure strictly before Token #0; and <strong>Type-II Neighbor Confabulation</strong> (<code>39.3K fact_02</code> copying <code>fact_01</code>), where scalar <code>df_m = +0.548</code> locks strongly onto a wrong real neighbor. Furthermore, active negative-cone damping (<code>cone:0.20:1.0</code>) left pure-FP16 recall unchanged (<code>8/10</code>), confirming Law VI damping is specifically a mixed-precision quantization stabilizer.
  </div>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v10.0) | Law VIII (FP16 E/I Observatory)</span><span>Page 2 of 9</span></div>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page">
  <h2><span class="sec-num">3.</span>Law IX: Associative Memory Algebra &amp; Composable Multi-Cartridge <code>.phasepkt</code> Minds</h2>
  <div class="cols">
    <div>
      <p>Today's multi-agent AI systems communicate through lossy English summaries ("text telephone"), while RAG shreds coherent documents into isolated chunks. Online-softmax attention satisfies an exact algebraic composition identity across disjoint memory banks:</p>
      <div class="eq-box">Attn(q, M_A U M_B U L1)
  = LSE_Merge(Attn(q, M_A), Attn(q, M_B), Attn(q, L1))</div>
      <p>However, composing two independently prefilled <code>.phasepkt</code> snapshots faces three genuine physical obstacles: <strong>(1) non-commutative SSM states</strong> (such as <code>Qwen4</code> Gated DeltaNet), <strong>(2) duplicate BOS sinks</strong>, and <strong>(3) RoPE phase mismatches</strong>. Because <code>Gemma 4 26B-A4B</code> has zero recurrent SSM state and stores <strong>80% of every global K=V row</strong> (<code>V_nope(384) | V_rope_src(128)</code>) completely position-free, it provides a clean testbed for algebraic mind composition.</p>
    </div>
    <div>
      <h3>3.1 The SWA U(1) Phase-Barrier Discovery (0/10 -&gt; 10/10!)</h3>
      <p>We independently prefilled <strong>Mind A</strong> (<code>17,477</code> tokens, Architecture Asset Registry: <code>NODE-01..10 -&gt; CODENAME, X_i</code>) and <strong>Mind B</strong> (<code>14,946</code> tokens, Forensic Incident Log: <code>NODE-01..10 -&gt; BREACH_TOKEN, Y_i</code>), sealed each into signed <code>PHPKT6MC</code> cartridges, wiped the GPU, and mounted both simultaneously (<code>32,422</code> tokens, <code>0</code> archive re-prefill tokens).</p>
      <p><strong>Crucial Bare-Metal Ablation:</strong> Shifting the 25 local SWA layers' positions by <code>+17,476</code> <em>without</em> applying exact Law I <code>U(1)</code> RoPE phase rotation (<code>freq_base_swa = 10,000, dim = 256</code>) collapsed ALL three composition modes to <strong><code>0/10</code></strong> (phase-scrambled syntax). The instant we applied exact <code>H64^-1 -&gt; U(1) RoPE(+delta) -&gt; H64</code> rotation to the <code>1,024</code>-cell SWA tail, ALL three <code>phase_q2</code> modes jumped from <strong><code>0/10 -&gt; 10/10</code> Single AND <code>10/10</code> (<code>40/40</code> fields!) Cross-Cartridge Multi-Hop Synthesis</strong>!</p>
    </div>
  </div>

  <div class="fig-wrap">
    {fig2}
    <div class="fig-cap"><strong>Figure 2 (Receipt #13, Gate 2):</strong> Bare-metal 4-way Multi-Cartridge Composition proof on <code>Gemma 4 26B-A4B</code> (<code>Mind A = 17,477 tok</code> + <code>Mind B = 14,946 tok</code> -&gt; <code>32,422</code> combined tokens, zero archive re-prefill). Left: Unshifted SWA collapses <code>0/10</code>, while exact Law I SWA <code>U(1)</code> phase shifting lifts all three <code>phase_q2</code> composition modes to <code>10/10</code> single and <code>10/10</code> 4-field cross-brain synthesis (exact parity with the 156.29s full re-prefill oracle). Right: Cold multi-mind mount takes <code>1.90s</code> total (<code>0.21s</code> GPU restore = <code>720x</code> faster; <code>82.3x</code> end-to-end).</div>
  </div>

  <table>
    <thead><tr><th>KV Format &amp; Composition Mode (<code>32,422</code> Combined Tokens)</th><th>Mount Time</th><th>Speedup vs Re-Prefill</th><th>Single-Mind Recall</th><th>Cross-Mind 4-Field Synthesis</th><th>Mind A / Mind B Both</th><th>Live Decode</th></tr></thead>
    <tbody>
      <tr><td><code>phase_q2</code> Unshifted SWA (Negative Control)</td><td><code>0.34s</code></td><td>-</td><td><code>0 / 10</code></td><td><code>0 / 10</code></td><td><code>0/10 | 0/10</code></td><td>syntax crash</td></tr>
      <tr class="hi"><td><code>phase_q2</code> Zero-Copy Global + SWA <code>U(1)</code></td><td><strong><code>1.90s</code></strong> (<code>0.22s</code> GPU)</td><td><strong><code>82.3x</code></strong></td><td><strong><code>10 / 10</code></strong></td><td><strong><code>10 / 10</code></strong> (<code>40/40</code>)</td><td><code>10/10 | 10/10</code></td><td><strong><code>30.01 t/s</code></strong></td></tr>
      <tr class="hi"><td><code>phase_q2</code> Global <code>U(1)</code> + SWA <code>U(1)</code> Gauge Shift</td><td><strong><code>2.30s</code></strong> (<code>0.21s</code> GPU)</td><td><strong><code>67.9x</code></strong></td><td><strong><code>10 / 10</code></strong></td><td><strong><code>10 / 10</code></strong> (<code>40/40</code>)</td><td><code>10/10 | 10/10</code></td><td><strong><code>29.06 t/s</code></strong></td></tr>
      <tr class="hi"><td><code>phase_q2</code> Dual-Origin Parallel LSE + SWA <code>U(1)</code></td><td><strong><code>1.95s</code></strong> (<code>0.22s</code> GPU)</td><td><strong><code>80.4x</code></strong></td><td><strong><code>10 / 10</code></strong></td><td><strong><code>10 / 10</code></strong> (<code>40/40</code>)</td><td><code>10/10 | 10/10</code></td><td><strong><code>28.88 t/s</code></strong></td></tr>
      <tr><td><code>phase_q2</code> Full 32.4K Re-Prefill Oracle</td><td><code>156.29s</code></td><td><code>1.0x</code></td><td><code>10 / 10</code></td><td><code>10 / 10</code></td><td><code>10/10 | 10/10</code></td><td><code>27.32 t/s</code></td></tr>
      <tr><td><code>phase_e8</code> Global <code>U(1)</code> + SWA <code>U(1)</code> (<code>1.125b</code>)</td><td><code>2.59s</code> (<code>0.23s</code> GPU)</td><td><code>47.7x</code></td><td><strong><code>10 / 10</code></strong></td><td><code>7 / 10</code></td><td><code>7/10 | 10/10</code></td><td><code>27.57 t/s</code></td></tr>
      <tr><td><code>phase_e8</code> Full 32.4K Re-Prefill Oracle (<code>1.125b</code>)</td><td><code>123.72s</code></td><td><code>1.0x</code></td><td><code>9 / 10</code></td><td><code>9 / 10</code></td><td><code>9/10 | 10/10</code></td><td><code>27.01 t/s</code></td></tr>
    </tbody>
  </table>

  <p><strong>Why Global Zero-Copy Worked Once SWA Aligned:</strong> In Gemma 4, the 25 local SWA layers (100% 256-dim RoPE) carry strict local positional syntax, whereas the 5 global <code>K=V</code> layers (75% exact NoPE) behave as a nearly position-invariant associative content bank. Under extreme <code>1.125b phase_e8</code>, adding global <code>K_rope</code> <code>U(1)</code> rotation lifted Mind B retrieval from <code>9/10 -&gt; 10/10</code> while revealing the honest <code>7/10</code> 4-field multi-hop floor of 1-bit E8. <em>Scope lock (<code>X7-SSM</code>):</em> non-commutative recurrent SSMs (e.g. Qwen4 DeltaNet) cannot merge states linearly, and independent cartridges never cross-attended during prefill, so synthesis occurs strictly at query time (latent full-attention RAG).</p>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v10.0) | Law IX (Associative Memory Algebra)</span><span>Page 3 of 9</span></div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page">
  <h2><span class="sec-num">4.</span>Law X: Live GPU L4 "Sleep" Consolidation &amp; Multipole Geometry</h2>
  <div class="cols">
    <div>
      <p>In Falsification <code>X4</code> (v1.0), query-agnostic token eviction (H2O, blind SnapKV) collapsed <code>0/5</code> when needles shifted. In Gate 3 of v10.0, we tested whether <strong>offline L4 "Sleep" Consolidation</strong> directly on real GPU <code>.phasepkt</code> archives can shrink token count an additional <code>2x - 8x</code> <em>on top of</em> bit-level compression without losing buried facts.</p>
      <h3>4.1 Unsupervised Cross-Layer <code>V_nope</code> Surprise Gating</h3>
      <p>Without knowing future queries, L4 Sleep unpacks all 5 global layers of a frozen <code>.phasepkt</code> and scores every token by its combined local + global L2 novelty across the <code>384</code>-dim <code>V_nope</code> semantic subspace (preserving L2 distances identically in orthonormal <code>H64</code> space), smoothed over a 7-token span so multi-token keys stay intact. High-surprise spans and BOS sinks remain 100% verbatim while low-surprise routine runs merge into chronological block centroids, then restore live onto the Radeon 8060S.</p>
    </div>
    <div>
      <h3>4.2 High-Dimensional Multipole Geometry (<code>X8-Cauchy</code>)</h3>
      <p>Gate 3A also tested hierarchical 64-token block routing on real <code>Gemma 4 26B-A4B</code> <code>D=512</code> global keys for sub-quadratic prefill. Bare-metal silicon cleanly <strong>falsified</strong> the unscaled isotropic Cauchy-Schwarz upper bound <code>q^T k_mean + ||q|| r_B</code> (<strong><code>X8-Cauchy</code></strong>: <code>1/8</code> to <code>4/10</code> capture at 5% budget), because in <code>D=512</code> isotropic radius <code>r_B</code> grows as <code>sqrt(D) = 22.6</code> and swamps the <code>O(1)</code> directional dot product.</p>
      <p>Replacing <code>||q|| r_B</code> with the properly scaled Law IV <strong>Free-Energy Cumulant</strong> <code>F(q,B) = q^T k_mean + 0.5 ||q||^2 sigma_B^2</code> (using per-coordinate variance <code>sigma_B^2</code>) eliminated the <code>sqrt(D)</code> blowup, achieving <strong><code>8/8</code> needle-block capture (<code>cos = 1.0000</code>)</strong> on real 20K multi-token spans at just <code>5%</code> of blocks (<code>20x</code> sparsity, <code>2.56x - 4.00x</code> tile speedup across 16K-64K).</p>
    </div>
  </div>

  <div class="fig-wrap">
    {fig3}
    <div class="fig-cap"><strong>Figure 3 (Receipt #13, Gate 3B):</strong> Live GPU restoration &amp; 10-needle recall on real <code>Gemma 4 26B-A4B</code> after offline token-count consolidation. Left: On 20,121-token telemetry, L4 Sleep holds <code>10/10</code> exact recall at <code>2x</code>, <code>4x</code>, AND <code>8x</code> (<code>36.07 t/s</code>, <code>+23.8%</code> faster than 1x) plus <code>10/10</code> combined with <code>1.125b phase_e8</code> at <code>4x</code> (<code>~88.6x</code> total global KV compression!) while blind eviction and naive mean pooling collapse to <code>0/10</code>. Right: On maximally dense, non-repetitive real WikiText-2 encyclopedia prose (14,522 tokens), L4 Sleep lifts <code>2x</code> recall <code>7x</code> over eviction (<code>1/10 -&gt; 7/10</code>) and maps the honest <code>4x</code> Shannon entropy floor (<code>3/10</code> vs <code>0/10</code>).</div>
  </div>

  <table>
    <thead><tr><th>Real Archive &amp; Live GPU Sleep Condition (<code>Gemma 4 26B-A4B</code>)</th><th>Global Cells</th><th>Token Cut</th><th>Combined Global KV Cut</th><th>Live Exact Recall</th><th>Live Decode</th></tr></thead>
    <tbody>
      <tr><td>Telemetry 20K Baseline (<code>phase_q2</code>, <code>1x</code>)</td><td><code>20,121</code></td><td><code>1.00x</code></td><td><code>11.2x</code></td><td><code>10 / 10</code></td><td><code>29.13 t/s</code></td></tr>
      <tr><td>Telemetry 20K Blind Eviction / 1M Mean Pool (<code>4x</code>)</td><td><code>5,030</code></td><td><code>4.00x</code></td><td><code>44.9x</code></td><td><code>0 / 10</code> / <code>0 / 10</code></td><td><code>31.6 - 31.9 t/s</code></td></tr>
      <tr class="hi"><td><strong>Telemetry 20K L4 Sleep (<code>phase_q2</code>, <code>4x</code> / <code>8x</code>)</strong></td><td><code>5,030</code> / <code>2,515</code></td><td><strong><code>4.00x</code> / <code>8.00x</code></strong></td><td><strong><code>44.9x</code> / <code>89.8x</code></strong></td><td><strong><code>10 / 10</code> / <code>10 / 10</code></strong></td><td><strong><code>31.75</code> / <code>36.07 t/s</code></strong></td></tr>
      <tr class="hi"><td><strong>Telemetry 20K <code>1.125b phase_e8</code> + <code>4x</code> L4 Sleep</strong></td><td><code>5,030</code></td><td><strong><code>4.00x</code></strong></td><td><strong><code>~88.6x</code></strong></td><td><strong><code>10 / 10</code></strong></td><td><strong><code>31.94 t/s</code></strong> (<code>+10.6%</code>)</td></tr>
      <tr><td>Diverse WikiText-2 14.5K Blind Evict / Mean Pool (<code>2x</code>)</td><td><code>7,261</code></td><td><code>2.00x</code></td><td><code>22.4x</code></td><td><code>1 / 10</code> / <code>1 / 10</code></td><td><code>32.2 - 32.6 t/s</code></td></tr>
      <tr class="hi"><td><strong>Diverse WikiText-2 14.5K L4 Sleep (<code>2x</code> / <code>4x</code>)</strong></td><td><code>7,261</code> / <code>3,631</code></td><td><strong><code>2.00x</code> / <code>4.00x</code></strong></td><td><code>22.4x</code> / <code>44.9x</code></td><td><strong><code>7 / 10</code> (7x!)</strong> / <code>3 / 10</code></td><td><code>31.98</code> / <code>31.77 t/s</code></td></tr>
    </tbody>
  </table>

  <h2><span class="sec-num">5.</span>Gate 4: MoE Router Thermodynamics &amp; <code>H64 subset E8</code> Weight-Space X-Ray</h2>
  <p>Auditing real <code>Gemma 4 26B-A4B</code> (<code>UD-Q4_K_M</code>, <code>15.769 GiB</code>) weights confirms Laws II and IV extend beyond KV caches straight into model parameters: <strong><code>84.77%</code> (<code>13.367 GiB</code>)</strong> reside in MoE experts, while all 30 MoE routers and norms occupy just <strong><code>0.042 GiB</code> (<code>43 MiB</code>, <code>0.27%</code>)</strong>. Applying <code>H64</code> collapses <code>blk.23.attn_k.weight</code> kurtosis from <code>6.082 -&gt; 3.363</code> and lifts every probed attention/MoE tensor right onto the universal theoretical constants (<code>alpha = 0.680</code> at <code>1.125b E8</code>, <code>0.888</code> at <code>2.25b Q2</code>), projecting future v11 crystal-expert footprints of <strong><code>8.384 GiB</code> (Q2 experts)</strong> or <strong><code>5.393 GiB</code> (E8 experts)</strong>. Across router matrices (<code>L23</code> highest condition number <code>11.671</code>, rank 8-to-9 margin <code>0.027-0.066</code>), unscaled <code>E8</code> perturbations cause <code>+0.052</code> nats entropy drift and <code>45-47%</code> expert flips, whereas Law IV variance-matched scaling (<code>beta = a^(-1/2)</code>) cuts router entropy drift <strong><code>~100x</code> (down to <code>+0.0001</code> nats)</strong>.</p>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v10.0) | Law X &amp; Gate 4 Weight/Router X-Ray</span><span>Page 4 of 9</span></div>
</div>

<!-- ==================== PAGE 5 ==================== -->
<div class="page">
  <h2><span class="sec-num">6.</span>Universal Isomorphism Matrix: Physics, Transformer Silicon, and Biology</h2>
  <p>A central danger in cross-disciplinary AI theory is mistaking poetic metaphor for science. The table below explicitly classifies every invariant uncovered across Receipts #1 through #13 as either a <strong>Mathematical Identity</strong> (identical operator/equation) or a <strong>Structural Convergence</strong> (independent substrate driven by the same finite-energy rate-distortion and dynamical-stability constraints):</p>
  <table>
    <thead><tr><th>Universal Law</th><th>Mathematical Physics</th><th>Transformer Silicon (PhaseAttn v10)</th><th>Biological Neurobiology</th><th>Epistemic Classification</th></tr></thead>
    <tbody>
      <tr><td><strong>Gauge &amp; Predictive Coding</strong> (Law I)</td><td>Quotienting continuous symmetry orbits (<code>U(1)</code>, <code>R^d</code>) prior to encoding</td><td>RoPE carrier unwind, <code>K=V</code> NoPE fusion, <code>8x</code> QSA pooling, SWA <code>U(1)</code> shift</td><td>Retinal/cortical predictive coding subtracting stationary DC carriers before spiking</td><td><strong>Structural Convergence</strong> (shared rate-distortion optimum)</td></tr>
      <tr><td><strong>Isotropic Lattice Packing</strong> (Law II)</td><td>Conway-Sloane 8D <code>E8</code> sphere packing + Sylvester-Gosset <code>H64 subset E8</code></td><td><code>2 KB</code> L0-cache branchless Vulkan LUT; <code>64/64</code> exact root survival of sinks</td><td>Distributed high-dimensional sparse orthogonal representations in cortex</td><td><strong>Structural Convergence</strong> (optimal high-D packing)</td></tr>
      <tr><td><strong>Multi-Scale Hierarchy</strong> (Laws III, VII)</td><td>Fast-slow closed-loop vs. open-loop dynamical decoupling</td><td><code>L1 FP16[512] -&gt; L2 Q2[8K] -&gt; L3 E8[256K+]</code> Split-K online softmax</td><td>Prefrontal Working Memory -&gt; Hippocampal Active Buffer -&gt; Neocortical Archive</td><td><strong>Structural Convergence</strong> (forced by stability &amp; bandwidth)</td></tr>
      <tr class="hi"><td><strong>E/I Thermodynamic Homeostasis</strong> (Laws IV, VI, VIII)</td><td>Two-moment free-energy balance in Boltzmann partition sums <code>exp(b E)</code></td><td>Excitatory (<code>phi_f &gt; 1</code>) vs. Inhibitory Negative-Cone (<code>31B L47: 0.07</code>) + live <code>phi_f</code> thermostat</td><td>Excitatory (Glutamate) vs. Inhibitory (GABA) gain balance preventing runaway noise/hallucination</td><td><strong>Mathematical Identity</strong> on partition stability; <strong>Convergence</strong> on substrate</td></tr>
      <tr class="hi"><td><strong>Associative Recall Algebra</strong> (Law IX)</td><td>Associativity of log-sum-exp partition fusion across disjoint ensembles</td><td>Composable Multi-Cartridge <code>.phasepkt</code> mounting (<code>10/10</code> cross-mind synthesis, <code>0</code> re-prefill)</td><td>Combining distinct episodic memories inside working memory without re-experiencing either</td><td><strong>Mathematical Identity</strong> in LSE space (query-time synthesis)</td></tr>
      <tr class="hi"><td><strong>Surprise-Gated Sleep</strong> (Law X)</td><td>Shannon rate-distortion consolidation proportional to local novelty</td><td>Offline L4 Sleep (<code>V_nope</code> surprise verbatim + routine centroid merge: <code>10/10</code> @ <code>8x</code>, <code>7/10</code> WT-2)</td><td>Hippocampal sharp-wave ripple sleep replay consolidating salient episodes &amp; pruning redundancy</td><td><strong>Structural Convergence</strong> (both bounded by Shannon density)</td></tr>
    </tbody>
  </table>

  <h2><span class="sec-num">7.</span>Complete Honest Falsification &amp; Operational Boundary Registry (<code>X1</code> - <code>X18</code>)</h2>
  <div class="cols" style="font-size:7.2pt;">
    <div>
      <ul>
        <li><strong>X1 - X5 (v1.0 - v8.0):</strong> Cross-head SLSC (<code>0/3</code>), <code>avg_pool(9)</code> high-pass, Logit-Lens (<code>0.50-0.61</code>), blind eviction (<code>H2O 0/5</code>), and late-rank water-filling on Gemma 4 ISWA (<code>X5</code>: <code>0/10</code> at <code>b=0</code>, cured by Law IV).</li>
        <li><strong>X6 - X8 (v10.0):</strong> Active <code>cone:0.20</code> neutral on pure FP16 (<code>8/10</code>); recurrent SSMs (<code>Qwen4</code> DeltaNet) are non-commutative (<code>X7</code>); unscaled Cauchy-Schwarz fails in <code>D=512</code> (<code>X8</code>), fixed by Law IV cumulants (<code>8/8</code>).</li>
        <li><strong>X9 - X12 (v11.0):</strong> Positional <code>V_nope</code> norm decay (<code>X9-Drift</code>, cured by Z-Score RG Sleep <code>9/10 &gt; 8/10</code> FP16); cooling misses Type-II confab (<code>X10</code>); BOS primacy biases Mind A <code>-1.05</code> nats (<code>X11</code>); identical synthetic keys collide across 4 minds (<code>X12</code>).</li>
        <li><strong>X13 - X15 (v12.0):</strong> Single-token BOS explains only <code>15.8%</code> of primacy (<code>X13-Sink</code>, cured by <code>k=32</code> header); False-Time surgery swings <code>F</code> by <code>+1.74</code> nats without overriding <code>K_rope</code> order (<code>X14-Causal</code>); blind broad whitening crashes recall <code>8/10 -&gt; 0/10</code> (<code>X15-Riemannian</code>).</li>
      </ul>
    </div>
    <div>
      <ul>
        <li><strong>X16-WeightVsAct (v13.0 Gate 1):</strong> Zero-data static GGUF weight SVD (<code>W_K</code> alone, <code>er=923-1223</code>) collapsed <code>0/10</code> (<code>rel_l2=0.65-0.75</code>). Cross-head Post-Hoc MLA requires activation covariance <code>W_K Sigma_x W_K^T</code>: 9.6K unrelated WikiText-2 tokens lift <code>3.0x</code> MLA to <strong><code>10/10</code> + <code>5/5</code> traps</strong> vs <code>0/10</code> equal-budget per-head SVD.</li>
        <li><strong>X17-HSCR (v13.0 Gate 2):</strong> Direct KV-side <code>V_nope</code> drift recentering degraded <code>39.3K</code> FP16 recall <code>8/10 -&gt; 1/10</code> and contrast inflation held <code>8/10</code> without curing <code>fact_07</code>, establishing the <strong>Value-Space Immutability Law</strong> (in <code>K=V</code> caches, mutating <code>V</code> corrupts <code>W_O</code> readout).</li>
        <li><strong>X18-JSD (v13.0 Gate 3):</strong> On <code>63.6K</code> 4-Mind <code>X12-Collision</code> (<code>N=7</code> Type-II confabs vs <code>5</code> clean), per-head <code>JSD_heads</code> scored only <code>0.457</code> AUROC because confabulating heads lock unanimously onto the wrong mind; all-layer <code>global_cv</code> reached <code>0.829</code> and <code>global_comp</code> reached <code>0.771</code>, while <code>C_V</code> traps held <code>1.0000</code> across all 71 queries.</li>
      </ul>
    </div>
  </div>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v13.0) | Isomorphism Matrix &amp; Falsifications X1-X18</span><span>Page 5 of 9</span></div>
</div>

<!-- ==================== PAGE 6 (v11.0 ACTIVE COGNITIVE PHYSICS) ==================== -->
<div class="page">
  <h2><span class="sec-num">8.</span>Law XI: Wilsonian RG L4 Sleep Cures Pure-FP16 Context Rot &amp; Pre-Speech Interrupts</h2>
  <div class="cols">
    <div>
      <p><strong>Positional <code>V_nope</code> Norm-Decay Law (<code>X9-Drift</code>) &amp; Gauge-Invariant RG Flow:</strong> Pure-FP16 Context Rot behaves as a first-order Derrida REM melting transition where background free energy <code>F_bg(N) ~= ln(N) + 0.5 sigma_bg^2 ||q||^2</code> drowns marginal needles (<code>fact_07</code> at <code>39.3K</code>). Unnormalized global surprise initially failed (<code>7/10</code> @ <code>2x</code>, <code>2/10</code> @ <code>8x</code>) because causal attention shrinks <code>V_nope</code> norms monotonically across deciles 0..9 (<code>21.607 -&gt; 21.380</code>), allocating <code>74%</code> of exact slots to Decile 0. Local sliding Z-score normalization restores exact decile symmetry:</p>
      <div class="eq-box" style="font-size:6.85pt;">z_j = Sum_l (dev_j^(l) - mu_1024(j)) / (sigma_1024(j) + eps)
Delta F_bg = -ln(N/M): -0.69 (2x), -1.39 (4x), -2.08 nats (8x)</div>
      <p><strong>Beating Uncompressed FP16 Bare-Metal (<code>X9 PASS</code>):</strong> On the exact <code>39.3K</code> pure-FP16 dossier where Stock FP16 fell to <code>8/10</code>, <strong><code>2x</code> Z-Score RG Sleep scored <code>9/10</code> (<code>10/10</code> traps, <code>1.0000</code> AUROC, <code>26.44 t/s</code> = <code>2.35x</code> faster)</strong>, flipping <code>fact_07</code> from weakest melted query (<code>df_m=+0.421</code>) to <strong>#1 strongest (<code>df_m=+0.480</code>, exact <code>ZX-9032-TITAN-36</code>)</strong> across <code>2x/4x/8x</code> (<code>29.07 t/s</code>).</p>
    </div>
    <div>
      <p><strong><code>60K</code> Pure FP16 &amp; Diverse WikiText-2 Scaling:</strong> On <code>59.7K</code> pure FP16, Z-Score RG Sleep held <code>10/10</code> at <code>2x/4x</code> (<code>28.3 t/s</code>, <code>+40%</code>) and <code>9/10</code> at <code>8x</code> (<code>28.7 t/s</code>). On diverse <code>26.2K</code> WikiText-2 prose, removing <code>X9-Drift</code> lifted <code>4x</code> compression from <code>2/10 -&gt; 8/10</code> (<code>10/10</code> traps, <code>28.8 t/s</code>, <code>+23%</code>) vs <code>0/10</code> blind eviction.</p>
      <p><strong>Closed-Loop Pre-Speech Cognitive Interrupts (Gate 2, <code>X10 PASS</code>):</strong> Using zero-overhead <code>PHASEATTN_LIVE_CTRL</code> and <code>PreSpeechInterruptController</code> strictly before Token #0, <code>fact_07</code> at <code>39.3K</code> was the <em>only</em> query of 20 tripping both pre-speech alarms (<code>df_m=+0.4214</code> AND <code>moe_H=4.2209</code>, <code>100%</code> dual-alarm precision). Both rescue actions healed <code>fact_07</code> immediately (<code>8/10 -&gt; 9/10</code>, <code>10/10</code> traps): <strong>Policy A</strong> zero-token inverse-temperature cooling (<code>beta=1.08</code> or <code>1.30</code>, <code>+0.0%</code> tokens, <strong><code>0 / 80</code> trap leaks</strong> across all cooling sweeps on 39.3K and 60K) and <strong>Policy B</strong> dynamic System-2 reasoning escalation (<code>14</code> tokens).</p>
    </div>
  </div>
  <div class="fig-wrap" style="margin:3px 0 4px;">
    {fig4}
    <div class="fig-cap"><strong>Figure 4 (Receipt #14, Gates 1B &amp; 2).</strong> (A) Position-normalized Z-score RG L4 Sleep cures pure-FP16 Context Rot (<code>9/10 &gt; 8/10</code> Stock FP16 at <code>2.35x</code> speed) and lifts <code>4x</code> WikiText-2 prose to <code>8/10</code>. (B) Pre-Speech Interrupts catch <code>fact_07</code> strictly before Token #0 and rescue it via zero-token cooling (<code>beta=1.08</code>) or System-2 escalation with <code>0/80</code> trap leaks.</div>
  </div>

  <h2><span class="sec-num">9.</span>Law XII: Chemical Potential Belief Algebra &amp; Native C++ 4-Mind Runtime</h2>
  <div class="cols">
    <div>
      <p><strong>Log-Semiring Monoid Belief Dialing (Gate 3, <code>X11 PASS</code>):</strong> Splitting the deep archive zero-copy along <code>ne[2]</code> in <code>llama-graph.cpp</code> adds scalar chemical potential <code>mu_k</code> to each mounted cartridge's free energy <code>F_k(q)</code> inside one online-softmax merge:</p>
      <div class="eq-box" style="font-size:6.85pt;">F(A (+) B) = ln(exp(F_A + mu_A) + exp(F_B + mu_B))
P(Mind B | dmu) = sigmoid(F_B(q) - F_A(q) + dmu)</div>
      <p>Mounting two conflicting specs (<code>25.4K</code> tok, <code>60.3 ms</code> C++ compose, <code>0.166s</code> restore) and sweeping <code>dmu in [-4,+4]</code> with <strong>zero prompt edits, zero restarts, and zero re-prefill</strong> flipped belief cleanly <strong><code>10/10 Mind A -&gt; 10/10 Mind B</code></strong> on both <code>phase_q2</code> (<code>rho=0.9399</code>, <code>0</code> inv) and <code>f16</code> (<code>0</code> inv, <code>4/5</code> A-only + <code>5/5</code> B-only preserved at <code>dmu=+1.5</code>, <code>5/5</code> traps throughout).</p>
    </div>
    <div>
      <p><strong>Native C++ Composer &amp; 4-Mind <code>51.5K</code> Reversible Muting (Gate 4):</strong> Multi-threaded C++ <code>phaseattn-compose.exe</code> achieved <code>99.9996%</code> byte parity with Python at <strong><code>53.7 ms</code></strong> compute for 2 minds (<code>43.2x</code> faster compute) and <strong><code>92.9 ms</code></strong> for 4 minds (<code>51,488</code> tok, <code>0.333s</code> GPU restore). The live 4-Mind brain achieved <strong><code>6/6</code> (<code>24/24</code> fields) 4-way cross-mind synthesis</strong>, <code>5/5</code> traps (<code>24.46 t/s</code>), <code>10/12</code> primacy-equalized solo recall (Minds 1-3 <code>9/9</code>), and <strong>reversible live Mind-2 muting</strong>: dialing <code>mu_2=-8.0</code> silenced Mind 2 (<code>3/3 -&gt; 0/3 NOT_FOUND</code>) leaving Minds 0, 1, 3 unchanged, and resetting <code>mu_2=+1.0</code> recovered Mind 2 to <code>3/3</code> instantaneously.</p>
    </div>
  </div>
  <div class="fig-wrap" style="margin:3px 0 4px;">
    {fig5}
    <div class="fig-cap"><strong>Figure 5 (Receipt #14, Gates 3 &amp; 4).</strong> (A) Live 9-point Fermi-Dirac belief flip curve across conflicting frozen minds (<code>10/10 A -&gt; 10/10 B</code>, matching Observatory primacy barrier <code>-1.05</code> nats). (B) Native C++ 4-Mind <code>51.5K</code> runtime achieving <code>24/24</code> 4-way synthesis and reversible zero-millisecond selective Mind-2 muting.</div>
  </div>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v12.0) | Active Cognitive Physics (Laws XI-XII)</span><span>Page 6 of 9</span></div>
</div>

<!-- ==================== PAGE 7 (v12.0 NEURAL TIME, SYMMETRY & SPECIFIC HEAT) ==================== -->
<div class="page">
  <h2><span class="sec-num">10.</span>Laws XIII &amp; XIV: Commutative Sink Algebra &amp; Cross-Model Universal <code>V_nope</code> Time-Cells</h2>
  <div class="cols" style="font-size:7.65pt;">
    <div>
      <p><strong>Law XIII: Multi-Token Antipodal Anchor &amp; Commutative Belief (Gate 1, <code>X13 PASS</code>):</strong> Excavating pure-FP16 KV manifolds revealed that <code>pos=0</code> BOS is bit-identical across unrelated domains (<code>cos=1.000000</code> on every layer of both <code>26B</code> and <code>31B</code>), suppresses its own <code>K_rope</code> <code>5x-21x</code>, and rotates into the antipodal hemisphere (<code>cos=-0.330</code> at <code>31B L59</code>). Attributing v11's <code>-1.08</code> nat primacy offset across <code>k in [0,1,4,32,64]</code> revealed that just <code>k=4</code> turn tokens carry <code>F_anc=8.54</code> nats (exceeding either 12.8K mind), and factoring out the <code>k=32</code> header anchor <code>S_0</code> cuts raw <code>|F_B - F_A|</code> by <strong><code>-75.5%</code> on <code>f16</code></strong> (<code>-1.081 -&gt; -0.265</code>) and <strong><code>-81.8%</code> on <code>phase_q2</code></strong> (<code>-1.042 -&gt; -0.190</code>). Reversing mount order from <code>A(+)B</code> to <code>B(+)A</code> across <code>25,402</code> tokens shifts <code>F_B - F_A</code> by only <strong><code>0.0175</code> nats (<code>f16</code>)</strong> and <strong><code>0.0083</code> nats (<code>phase_q2</code>)</strong> with <code>5/5</code> traps, while reversed 4-Mind <code>51.5K</code> <code>[S0+M3+M2+M1+M0]</code> holds <code>22/24</code> 4-way fields (<code>4/6</code> all-4, <code>5/5</code> traps).</p>
    </div>
    <div>
      <p><strong>Law XIV: Universal <code>V_nope</code> Subjective Entropy Time-Cells (Gate 2, <code>X14</code> Split):</strong> Even inside strictly position-free <code>V_nope</code>, dense 60-layer <code>Gemma 4 31B</code> independently evolves <strong><code>30</code> universal Time-Cell neurons</strong> across <code>L11..L59</code> predicting <code>ln(pos)</code> zero-shot across domains (<code>WT2-&gt;Tel r=0.9296</code> at <code>L29</code>, <code>0.9264</code> at <code>L59</code>, matching MoE <code>26B</code>'s <code>r=0.9634</code> at <code>L11</code>). Like hippocampal time cells, top neuron <code>L29 #943</code> tracks <strong>subjective Shannon-entropy time <code>ln(N_eff)</code></strong>, ticking <code>-1.68</code> units ahead on high-entropy WikiText-2 (<code>-2.38</code>) vs repetitive telemetry (<code>-0.70</code>) at identical token index <code>[2K..6K]</code>. Live False-Time surgery on <code>26B</code> proved a profound split: editing rank-1 <code>V_nope</code> time coordinates swings live attention free energy <code>F_late - F_early</code> monotonically by <strong><code>+1.7419</code> nats</strong> (<code>-1.201 -&gt; +0.541</code>), proving the model reads the <code>V_nope</code> clock directly in energy, while episodic chronology stays <code>10/10</code> anchored to <code>K_rope</code> (honest <code>X14-Causal</code> falsification).</p>
    </div>
  </div>
  <div class="fig-wrap" style="margin:3px 0 4px;">
    {fig6}
    <div class="fig-cap"><strong>Figure 6 (Receipt #15, Gates 1 &amp; 2).</strong> (A) Dense <code>31B</code> <code>V_nope</code> Time-Cell <code>L29 #943</code> accelerating on high-entropy WikiText-2 vs Telemetry at identical token positions (zero-shot <code>r=0.930</code> on 31B, <code>0.963</code> on 26B). (B) Factoring the <code>k=32</code> anchor <code>S_0</code> collapses <code>A(+)B</code> vs <code>B(+)A</code> order asymmetry to <code>0.0083-0.0175</code> nats.</div>
  </div>

  <h2><span class="sec-num">11.</span>Law XV: 4-Phase Specific-Heat <code>C_V</code> Thermometer &amp; Causal Confabulation Control</h2>
  <div class="cols" style="font-size:7.65pt;">
    <div>
      <p><strong>Exact Attention Specific Heat <code>C_V = d^2F/db^2</code> (Gate 3A/3C, <code>X15 PASS</code>):</strong> Computing exact second-derivative energy variance <code>C_V(L23) = Var_attn(E)</code> strictly before Token #0 separates the three primary cognitive regimes on pure FP16 <code>39.3K</code> by wide non-overlapping chasms (<strong><code>1.0000</code> AUROC</strong>): <strong>Type-I Melt (<code>fact_07</code>)</strong> collapses to <code>C_V=5.001</code>; <strong>Clean Grounded (8/10)</strong> occupies <code>6.670-7.115</code> (mean <code>6.805</code>); and all <strong>10 Unanswerable Traps</strong> sit at <strong><code>8.290-8.809</code> (mean <code>8.672</code>)</strong>, creating a massive <strong><code>+3.67</code>-unit chasm</strong> above Melt before a single word is spoken. <em>Honest scope note:</em> Type-II Confabulation <code>fact_02</code> sits at the upper grounded edge (<code>7.135</code>, just <code>+0.020</code> above <code>fact_00</code> on <code>N=1</code>), and 63K <code>X12-Collision</code> (<code>N=12</code>) yields <code>0.686</code> spatial-margin AUROC, motivating multi-sector bimodality probes for general Type-II detection.</p>
    </div>
    <div>
      <p><strong>Zero-Token Time-Cell Cure, Neighbor Ablation &amp; <code>X15-Riemannian</code> (Gate 3B/3D):</strong> Live <code>PHASEATTN_Q_CONE_FILE</code> sweeps honestly falsified broad unsupervised whitening (<code>top_pc_r8/16</code>, <code>fisher</code> crashed <code>8/10 -&gt; 0/10</code> at <code>g=0.9</code> because trained <code>W_Q</code> relies on the <code>7%</code> anisotropy cone). Yet subtracting <em>only</em> the unsupervised rank-1 <strong><code>V_nope</code> Time-Cell axis</strong> when <code>C_V(L23) &lt; 6.0</code> triggered on <em>only</em> <code>fact_07</code> (<code>1/20</code> queries, <code>0/10</code> traps triggered) and cured <code>fact_07</code> cleanly (<code>NOT_FOUND -&gt; ZX-9032-TITAN-36</code>, <strong><code>9/10</code> grounded, <code>10/10</code> traps, <code>0</code> extra output tokens</strong>). Finally, muting <code>fact_01</code>'s upstream band (<code>mu=-4.0</code> on <code>[32..3852]</code>) causally cured Type-II Confabulation <code>fact_02</code> to exact <strong><code>ZX-7891-RUBY-80</code></strong>, proving <code>X6-Confab</code> is reversible upstream primacy capture (<code>10/10</code> pure FP16 failures resolved).</p>
    </div>
  </div>
  <div class="fig-wrap" style="margin:3px 0 4px;">
    {fig7}
    <div class="fig-cap"><strong>Figure 7 (Receipt #15, Gates 3A-3D).</strong> (A) Exact pre-speech <code>C_V(L23)</code> thermometer separating Melt (<code>5.00</code>), Clean (<code>6.67-7.12</code>), Confab (<code>7.135</code>), and Traps (<code>8.29-8.81</code>) at <code>1.0000</code> AUROC. (B) Zero-token <code>C_V</code>-triggered Time-Cell debiasing (<code>9/10</code>) + upstream neighbor mute (<code>fact_02</code> cured) vs honest <code>X15-Riemannian</code> blind-whitening falsification.</div>
  </div>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v13.0) | Neural Time, Symmetry &amp; Specific Heat (Laws XIII-XV)</span><span>Page 7 of 9</span></div>
</div>

<!-- ==================== PAGE 8 (v13.0 POST-HOC MLA, CRITICALITY & CROSS-FAMILY UNIVERSALITY) ==================== -->
<div class="page">
  <h2><span class="sec-num">12.</span>Law XVI: Zero-Train Post-Hoc MLA (<code>92.8%</code> Cross-Head Entanglement) &amp; Stringer Criticality</h2>
  <div class="cols" style="font-size:7.6pt;">
    <div>
      <p><strong>Pretrained GQA Heads Are Linearly Entangled (Gate 1, <code>X16 PASS</code>):</strong> On held-out unseen WikiText-2 tokens in dense 60-layer <code>Gemma 4 31B</code> (4 KV heads, 1,536 <code>V_nope</code> dims), Heads 1-3 linearly reconstruct Head 0 at <strong><code>R^2=0.9284</code> (<code>L41</code>)</strong> and <strong><code>0.9278</code> (<code>L59</code>)</strong> (CKA peak <code>0.866</code> at <code>L41</code>; Head 1 rotates antipodal to BOS <code>cos=-0.79</code> at <code>L59</code>). Fitting a single shared orthonormal cross-head basis <code>U_r</code> <em>strictly zero-shot on 9.6K WikiText-2 prose</em> and projecting a brand-new <code>9,045</code>-tok live <code>31B</code> vault through <strong><code>r=512</code> (<code>3.0x</code> cut!)</strong> achieved <strong><code>10/10</code> exact recall and <code>5/5</code> traps</strong> (<code>rel_l2=0.290</code>, <code>96.1%</code> var) while equal-budget independent per-head SVD (<code>128</code> dims/head) collapsed to <strong><code>0/10</code></strong> (<code>rel_l2=0.532</code>). Raw weight SVD collapsed <code>0/10</code> (<code>X16-WeightVsAct</code>), proving entanglement lives in <code>W_K Sigma_x W_K^T</code>.</p>
    </div>
    <div>
      <p><strong>Stringer Criticality Across Google &amp; Alibaba Families (Gates 1 &amp; 4):</strong> Just like mammalian visual cortex (Stringer et al., <em>Nature</em> 2019), natural-prose KV manifolds self-organize right onto the critical power-law boundary <code>lambda_k ~ k^-1.00</code> at retrieval layers across <strong>both completely independent model families</strong>: <strong>Gemma 4 31B</strong> (<code>L41 alpha=1.004, R2=0.992</code>), <strong>Gemma 4 26B</strong> (<code>L23 alpha=0.985, R2=0.993</code>), and <strong>Alibaba Qwen4-35B-A3B</strong> (<code>L11=0.971, L15=0.988, L23=1.012</code>, <code>CrossHeadR2=0.792</code>). Strikingly, <strong>Qwen4 Layer 35</strong> breaks every trend: <code>CrossHeadR2</code> plunges to <code>0.063</code>, effective rank explodes to <code>362.9</code> (<code>V_alpha=0.495</code>), and Time-Cell drift vanishes (<code>max_r=0.138</code>), proving from first principles why Law V ranked <code>L35</code> #1 as Qwen4's orthogonal Super-Bus.</p>
    </div>
  </div>
  <div class="fig-wrap" style="margin:3px 0 4px;">
    {fig8}
    <div class="fig-cap"><strong>Figure 8 (Receipt #16, Gates 1 &amp; 4A).</strong> (A) Live <code>Gemma 4 31B</code> Zero-Train <code>3.0x</code> Post-Hoc MLA (<code>10/10</code> exact, <code>5/5</code> traps, fit blind on WikiText-2) vs equal-budget per-head SVD (<code>0/10</code>) and static weight SVD (<code>0/10</code>). (B) Cross-family Stringer criticality (<code>alpha ~ 1.00</code>) across Google Gemma 4 and Alibaba Qwen4-35B plus Qwen4's orthogonal Layer-35 Super-Bus.</div>
  </div>

  <h2><span class="sec-num">13.</span>Laws XVII &amp; XVIII: Hypersphere Conservation, Event Boundaries &amp; Cross-Family E/I Proof</h2>
  <div class="cols" style="font-size:7.6pt;">
    <div>
      <p><strong>Hypersphere Conservation &amp; Hippocampal Boundaries (Gate 2, <code>X17</code> Split):</strong> Across <code>59,661</code> pure-FP16 tokens, RMSNorm conserves total radius <code>||V_nope||=30.99..31.06</code> (<code>+/-0.1%</code>), so Time-Cell growth (<code>tc17#508: -1.12 -&gt; -6.97</code>) steals <strong><code>-26.0%</code> of squared semantic contrast</strong> (<code>29.54 -&gt; 25.41</code>). Direct KV-side drift recentering broke recall <code>8/10 -&gt; 1/10</code> (honest <code>X17-HSCR</code>: <strong>Value-Space Immutability</strong> because <code>V_nope</code> feeds <code>W_O</code>). Meanwhile, unsupervised <code>V_nope</code> geodesic shockwaves (<code>r(L29,L47)=0.948</code>, <code>3.07x</code> Time-Cell jump) aligned with <strong><code>87.2%</code> (<code>34/39</code>) of true Wikipedia <code>= Header =</code> boundaries</strong> with zero text parsing, and Boundary-Anchored Z-Score RG Sleep held <code>7/10</code> + <code>10/10</code> traps all the way to <strong><code>8x</code></strong> on dense <code>26.2K</code> WikiText-2 prose.</p>
    </div>
    <div>
      <p><strong>71/71 <code>C_V</code> Traps, Large-N Confab &amp; Qwen4 E/I Circuit (Gates 3 &amp; 4B):</strong> Pre-speech <code>C_V(L23)</code> trap separation held <strong><code>1.0000</code> AUROC across all 71 blind Gemma 4 queries</strong> (<code>39.3K</code> FP16, fresh <code>22.5K</code> FP16 34q, and <code>63.6K</code> 4-Mind <code>q2</code> 17q). On <code>63.6K</code> <code>N=7</code> real Type-II confabs vs <code>5</code> clean, per-head <code>JSD_heads</code> falsified at <code>0.457</code> (<code>X18-JSD</code>: confabulating heads lock unanimously onto the wrong mind), while all-layer <code>global_cv</code> achieved <strong><code>0.8286</code></strong> and <code>global_comp</code> <code>0.7714</code>. Finally, native Engine v13.0 probes on <strong>Alibaba <code>Qwen4-35B-A3B</code></strong> confirmed early <code>V</code> Time-Cells (<code>L3 r=0.712</code>) and an exact <strong><code>1.0000</code> pre-speech cortical E/I circuit</strong>: <code>dF</code> flips <code>L15=0.00</code> (Inhibitory) -&gt; <code>L27/31/35/39=1.00</code> and <code>C_V</code> flips <code>L19=1.00</code> -&gt; <code>L27=0.00</code> (Inhibitory).</p>
    </div>
  </div>
  <div class="fig-wrap" style="margin:3px 0 4px;">
    {fig9}
    <div class="fig-cap"><strong>Figure 9 (Receipt #16, Gates 2, 3 &amp; 4B).</strong> (A) Exact 60K pure-FP16 RMSNorm Hypersphere radius conservation (<code>31.0</code>) crushing semantic contrast <code>-26%</code> as Time-Cells grow. (B) Cross-family Alibaba <code>Qwen4-35B-A3B</code> pre-speech E/I circuit mirroring Google Gemma 4 31B strictly before Token #0.</div>
  </div>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v13.0) | Post-Hoc MLA, Criticality &amp; Qwen4 E/I (Laws XVI-XVIII)</span><span>Page 8 of 9</span></div>
</div>

<!-- ==================== PAGE 9 ==================== -->
<div class="page">
  <h2><span class="sec-num">14.</span>Engine v13.0 Cross-Family Observatory &amp; Post-Hoc MLA Reproducibility Recipes</h2>
  <div class="code-block"># 1. Build PhaseAttn Engine v13.0 on upstream llama.cpp (commit 1579b0254, Vulkan / CPU / CUDA):
git clone https://github.com/ggml-org/llama.cpp.git phase-attn-llamacpp &amp;&amp; cd phase-attn-llamacpp
git checkout 1579b0254 &amp;&amp; git apply /path/to/phase-attn/llamacpp/phaseattn_llamacpp_vulkan_v13_1579b0254.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --target llama-server llama-completion phaseattn-compose -j

# 2. Launch Single-Pass Joint C_V + 16-Sector Per-Head Tomography (Gemma 4 OR Alibaba Qwen4-35B QSA!):
PHASEATTN_FRONTIER=512 PHASEATTN_COMPACT_IDX=1 PHASEATTN_DIAG_CV=1 PHASEATTN_DIAG_FILE=./obs.ndjson \\
  ./build/bin/llama-server -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -c 16384 -fa on -ngl 99 -ctk f16 -ctv f16

# 3. Run all 36 CPU unit tests &amp; independently verify all 16 cross-language SHA-256 receipts:
pytest -q tests/
for r in benchmarks/*receipt*.json; do ./rust/target/release/phaseattn-gpu verify-receipt "$r"; done</div>

  <h2><span class="sec-num">15.</span>Complete Cryptographic Receipt Registry (16 / 16 Python + Rust <code>[VALID]</code>)</h2>
  <table style="font-size:6.15pt;">
    <thead><tr><th style="padding:2px 4px;">#</th><th style="padding:2px 4px;">Sealed Receipt File (<code>benchmarks/</code>)</th><th style="padding:2px 4px;">Verified Hardware &amp; Experimental Scope</th><th style="padding:2px 4px;">Rust SHA-256 Prefix</th></tr></thead>
    <tbody>
      <tr class="hi"><td style="padding:1.8px 4px;">16</td><td style="padding:1.8px 4px;"><code>phaseattn_v13_criticality_mla_and_hypersphere_receipt.json</code></td><td style="padding:1.8px 4px;">v13.0: Law XVI Zero-Train 3x Post-Hoc MLA (31B 10/10 vs 0/10 per-head, 92.8% R2, X16-WeightVsAct), Law XVII Hypersphere -26% Crush + 87.2% Wiki Boundaries + 8x 7/10 Sleep (X17-HSCR), Law XVIII 71/71 C_V=1.00 + Qwen4-35B Stringer/L35/E-I=1.00 (X18-JSD)</td><td style="padding:1.8px 4px;"><code>b0875855aa25e8ca...</code></td></tr>
      <tr><td style="padding:1.8px 4px;">15</td><td style="padding:1.8px 4px;"><code>phaseattn_v12_neural_time_and_geometry_receipt.json</code></td><td style="padding:1.8px 4px;">v12.0: Law XIII Commutative Sink Algebra (0.0083/0.0175 nats, -81.8% asym), Law XIV 31B Universal Time-Cells (30 cells, r=0.930, +1.74 nats energy clock, X14-Causal), Law XV C_V Thermometer (1.0000), 0-tok Time Cure (f07) &amp; Neighbor Cure (f02), X15-Riemannian</td><td style="padding:1.8px 4px;"><code>cf635c90900e2fad...</code></td></tr>
      <tr><td>14</td><td><code>phaseattn_v11_cognitive_physics_receipt.json</code></td><td>v11.0: Law XI Z-Score RG Sleep beats FP16 (9/10 vs 8/10, 2.35x, WT-2 4x 8/10), Pre-Speech Interrupts (0/80 trap leaks), Law XII Belief Dial (10/10 A-&gt;B), C++ 4-Mind 51.5K (92.9ms, 24/24) + Live Mute</td><td><code>c29df1ef229930dc...</code></td></tr>
      <tr><td>13</td><td><code>phaseattn_v10_intelligence_physics_receipt.json</code></td><td>v10.0: Law VIII FP16 E/I Circuit (1.0000 AUROC), Law IX Multi-Cartridge (10/10 4-field @ 1.90s, 82.3x), Law X L4 Sleep (10/10 @ 8x &amp; ~88.6x E8, 7x WT-2), Gate 4 X-Ray, X6-X8</td><td><code>942be23667dd00d9...</code></td></tr>
      <tr><td>12</td><td><code>phaseattn_v9_fractal_thermodynamics_receipt.json</code></td><td>v9.0: H64 subset E8, Live LSE Probes, Zero-Flag REM-Thermometer (40/40+7.2148), 3-Tier Fractal &amp; 26B-A4B (0.299G @ 256K, 128K 1.73s)</td><td><code>9bcf1cbbf39d06e3...</code></td></tr>
      <tr><td>11</td><td><code>phaseattn_v8_memory_physics_receipt.json</code></td><td>v8.0: 2 KB E8 LUT (2.10x @ 32K), Free-Energy U-Curve (10/10 @ 0.928G + Qwen4 32K), Static Audit &amp; X5</td><td><code>491d5f56df7dd4d1...</code></td></tr>
      <tr><td>10</td><td><code>phaseattn_v7_gemma4_receipt.json</code></td><td>v7.0: Universal GQA/ISWA, Gemma 4 K=V Fusion (2.02G @ 256K), Post-Restore Frontier, 22/24 Code, 10/10 Swarm</td><td><code>dff0cdc8c58e85d6...</code></td></tr>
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

  <div class="theorem-box" style="padding:4.5px 7.5px; margin:3.5px 0; font-size:7.15pt;">
    <div class="th-title">Open Science &amp; Attribution Statement</div>
    All PhaseAttn Engine v13.0 patches, native C++ composer, Python Observatory / Neurophysics / Criticality / Multi-Cartridge / L4 Sleep modules, 36 unit tests, and 16 cryptographic receipts are open-source (MIT / Apache-2.0) at <code>github.com/jacksonjp0311-gif/phase-attn</code>. Base model weights remain Apache-2.0 (Google DeepMind <code>google/gemma-4-*</code>, Unsloth GGUFs, Alibaba Qwen Team). Every single metric in this monograph is machine-reproducible with zero weight retraining.
  </div>

  <div class="pfoot"><span>The Physics of Intelligence Monograph (PhaseAttn v13.0) | MIT / Apache-2.0 | 16 SHA-256 Receipts</span><span>Page 9 of 9</span></div>
</div>

</body>
</html>
"""


def main() -> int:
    html = build_html()
    for bad in (chr(0x2014), chr(0x2013), "&" + "mdash;", "&" + "ndash;"):
        assert bad not in html, f"Forbidden AI dash found in monograph HTML: {bad!r}"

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
