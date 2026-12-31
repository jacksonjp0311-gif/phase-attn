"""PhaseAttn v10.0 Thermodynamic Intelligence Observatory.

Parses live GPU telemetry emitted by `PHASEATTN_DIAG_FILE` / `PHASEATTN_DIAG_LSE`
(exact per-head FP16 frontier excess energy phi_f, archive free-energy gap dF,
attention partition weights, and MoE router entropy/margins) and computes
Excitatory/Inhibitory (E/I) phase portraits, AUROC diagnostics, and Law IV
router perturbation analytics.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

_STDERR_RE = re.compile(
    r"\[PHASE_DIAG_LSE\]\s+name=(\S+)\s+nh=(\d+)\s+mean=([-\d.eE+]+)\s+min=([-\d.eE+]+)\s+max=([-\d.eE+]+)\s+vals=([-\d.,eE+]+)"
)
_LAYER_RE = re.compile(r"l(\d+)$|-(\d+)$")


def _extract_layer(name: str) -> int:
    m = _LAYER_RE.search(name)
    if not m:
        return -1
    g = m.group(1) if m.group(1) is not None else m.group(2)
    return int(g)


def parse_observatory_log(path: str | Path) -> list[dict[str, Any]]:
    """Parse either NDJSON (`PHASEATTN_DIAG_FILE`) or stderr (`PHASEATTN_DIAG_LSE=1`) logs."""
    records: list[dict[str, Any]] = []
    step_auto = 0
    seen_first_name: str | None = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    rec = json.loads(line)
                    if "layer" not in rec and "name" in rec:
                        rec["layer"] = _extract_layer(str(rec["name"]))
                    records.append(rec)
                    continue
                except json.JSONDecodeError:
                    pass
            m = _STDERR_RE.search(line)
            if m:
                name = m.group(1)
                if seen_first_name is None:
                    seen_first_name = name
                elif name == seen_first_name:
                    step_auto += 1
                vals = [float(x) for x in m.group(6).split(",") if x]
                records.append(
                    {
                        "kind": "lse",
                        "step": step_auto,
                        "pos": -1,
                        "name": name,
                        "layer": _extract_layer(name),
                        "nh": int(m.group(2)),
                        "mean": float(m.group(3)),
                        "min": float(m.group(4)),
                        "max": float(m.group(5)),
                        "vals": vals,
                    }
                )
    return records


def compute_ei_phase_portrait(
    records: list[dict[str, Any]],
    n_front: int = 512,
    cone_threshold: float = 1.0,
) -> dict[str, Any]:
    """Compute per-layer Excitatory (phi_f > 1) vs Inhibitory Negative-Cone (phi_f < 1) telemetry."""
    ln_nf = math.log(max(1, n_front))
    by_step_layer: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    moe_by_layer: dict[int, list[dict[str, float]]] = {}

    for rec in records:
        kind = rec.get("kind", "lse")
        layer = int(rec.get("layer", _extract_layer(str(rec.get("name", "")))))
        if kind == "moe":
            moe_by_layer.setdefault(layer, []).append(
                {
                    "entropy": float(rec.get("entropy", 0.0)),
                    "top1_p": float(rec.get("top1_p", 0.0)),
                    "top8_sum_p": float(rec.get("top8_sum_p", 0.0)),
                    "margin_8_9": float(rec.get("margin_8_9", 0.0)),
                }
            )
            continue

        name = str(rec.get("name", ""))
        step = int(rec.get("step", 0))
        vals = np.asarray(rec.get("vals", []), dtype=np.float64)
        if vals.size == 0 or layer < 0:
            continue
        slot = by_step_layer.setdefault((step, layer), {})
        if name.startswith("phase_lse_f_"):
            slot["f"] = vals
        elif name.startswith("phase_lse_a_raw_"):
            slot["a_raw"] = vals
        elif name.startswith("phase_lse_a_"):
            slot["a"] = vals
        elif name.startswith("phase_lse_m_raw_"):
            slot["m_raw"] = vals
        elif name.startswith("phase_lse_m_"):
            slot["m"] = vals

    layer_stats: dict[int, dict[str, list[np.ndarray]]] = {}
    for (_step, layer), slot in by_step_layer.items():
        if "f" not in slot:
            continue
        lse_f = slot["f"]
        phi_f = lse_f - ln_nf
        ls = layer_stats.setdefault(layer, {"phi_f": [], "df": [], "wf": []})
        ls["phi_f"].append(phi_f)
        lse_a = slot.get("a", slot.get("a_raw"))
        if lse_a is not None and lse_a.shape == lse_f.shape:
            df = lse_a - lse_f
            # sigmoid(lse_f - lse_a) = frontier attention share
            wf = 1.0 / (1.0 + np.exp(np.clip(df, -40.0, 40.0)))
            ls["df"].append(df)
            ls["wf"].append(wf)

    layers_out: dict[str, Any] = {}
    all_phi: list[np.ndarray] = []
    all_df: list[np.ndarray] = []
    all_wf: list[np.ndarray] = []

    for layer in sorted(layer_stats.keys()):
        phi_arr = np.concatenate(layer_stats[layer]["phi_f"])
        all_phi.append(phi_arr)
        inh_frac = float(np.mean(phi_arr < cone_threshold))
        entry: dict[str, Any] = {
            "n_samples": int(phi_arr.size),
            "phi_f_mean": round(float(np.mean(phi_arr)), 5),
            "phi_f_median": round(float(np.median(phi_arr)), 5),
            "phi_f_min": round(float(np.min(phi_arr)), 5),
            "phi_f_p10": round(float(np.percentile(phi_arr, 10)), 5),
            "inhibitory_cone_frac": round(inh_frac, 5),
            "phase": "inhibitory_negative_cone" if float(np.median(phi_arr)) < cone_threshold else "excitatory_aligned",
        }
        if layer_stats[layer]["df"]:
            df_arr = np.concatenate(layer_stats[layer]["df"])
            wf_arr = np.concatenate(layer_stats[layer]["wf"])
            all_df.append(df_arr)
            all_wf.append(wf_arr)
            entry["df_arch_minus_front_mean"] = round(float(np.mean(df_arr)), 5)
            entry["df_arch_minus_front_max"] = round(float(np.max(df_arr)), 5)
            entry["frontier_mass_mean"] = round(float(np.mean(wf_arr)), 5)
        layers_out[str(layer)] = entry

    moe_out: dict[str, Any] = {}
    for layer in sorted(moe_by_layer.keys()):
        rows = moe_by_layer[layer]
        moe_out[str(layer)] = {
            "n_steps": len(rows),
            "entropy_mean": round(float(np.mean([r["entropy"] for r in rows])), 5),
            "top1_p_mean": round(float(np.mean([r["top1_p"] for r in rows])), 5),
            "top8_sum_p_mean": round(float(np.mean([r["top8_sum_p"] for r in rows])), 5),
            "margin_8_9_mean": round(float(np.mean([r["margin_8_9"] for r in rows])), 5),
            "margin_8_9_p10": round(float(np.percentile([r["margin_8_9"] for r in rows], 10)), 5),
        }

    summary: dict[str, Any] = {
        "n_front": n_front,
        "cone_threshold": cone_threshold,
        "n_lse_layers": len(layers_out),
        "n_moe_layers": len(moe_out),
        "layers": layers_out,
        "moe_layers": moe_out,
    }
    if all_phi:
        cat_phi = np.concatenate(all_phi)
        summary["global_phi_f_mean"] = round(float(np.mean(cat_phi)), 5)
        summary["global_phi_f_min"] = round(float(np.min(cat_phi)), 5)
        summary["global_inhibitory_cone_frac"] = round(float(np.mean(cat_phi < cone_threshold)), 5)
    if all_df:
        cat_df = np.concatenate(all_df)
        cat_wf = np.concatenate(all_wf)
        summary["global_df_mean"] = round(float(np.mean(cat_df)), 5)
        summary["global_df_max"] = round(float(np.max(cat_df)), 5)
        summary["global_frontier_mass_mean"] = round(float(np.mean(cat_wf)), 5)
    return summary


def compute_auroc(labels: list[int] | np.ndarray, scores: list[float] | np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties via average rank, zero external deps)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size != s.size or y.size == 0:
        return 0.5
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(y.size, dtype=np.float64)
    i = 0
    while i < y.size:
        j = i + 1
        while j < y.size and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(auc)


def simulate_moe_router_thermodynamics(
    logits: np.ndarray,
    top_k: int = 8,
    alpha_values: tuple[float, ...] = (0.98, 0.95, 0.90, 0.85, 0.6801),
    n_trials: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate Law IV Stein/Pythagorean perturbation (l_hat = alpha * l + eps) on MoE router logits.

    Measures exact top-k expert flip rate and router entropy drift with and without
    variance-matched (beta = alpha^-0.5) vs mean-matched (beta = alpha^-1) temperature equalization.
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_tokens, n_exp = arr.shape
    k = min(top_k, n_exp)

    def _softmax_entropy(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x, axis=-1, keepdims=True)
        ez = np.exp(z)
        p = ez / np.sum(ez, axis=-1, keepdims=True)
        return -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)

    base_order = np.argsort(-arr, axis=-1)
    base_topk = [set(row[:k].tolist()) for row in base_order]
    base_H = float(np.mean(_softmax_entropy(arr)))
    base_margin = float(
        np.mean(arr[np.arange(n_tokens), base_order[:, k - 1]] - arr[np.arange(n_tokens), base_order[:, min(k, n_exp - 1)]])
    )
    sigma_l = np.std(arr, axis=-1, keepdims=True) + 1e-8

    rng = np.random.default_rng(seed)
    sweep: list[dict[str, Any]] = []
    for alpha in alpha_values:
        noise_std = math.sqrt(max(0.0, alpha * (1.0 - alpha))) * sigma_l
        flip_raw = 0.0
        h_raw_list: list[float] = []
        h_var_list: list[float] = []
        h_mean_list: list[float] = []
        beta_var = 1.0 / math.sqrt(alpha)
        beta_mean = 1.0 / alpha
        for _ in range(n_trials):
            eps = rng.normal(0.0, 1.0, size=arr.shape) * noise_std
            l_hat = alpha * arr + eps
            ord_hat = np.argsort(-l_hat, axis=-1)
            for ti in range(n_tokens):
                got = set(ord_hat[ti, :k].tolist())
                flip_raw += (k - len(got & base_topk[ti])) / float(k)
            h_raw_list.append(float(np.mean(_softmax_entropy(l_hat))))
            h_var_list.append(float(np.mean(_softmax_entropy(beta_var * l_hat))))
            h_mean_list.append(float(np.mean(_softmax_entropy(beta_mean * l_hat))))
        sweep.append(
            {
                "alpha": round(alpha, 4),
                "topk_flip_rate_pct": round(100.0 * flip_raw / float(n_trials * n_tokens), 3),
                "entropy_raw": round(float(np.mean(h_raw_list)), 5),
                "entropy_delta_raw": round(float(np.mean(h_raw_list)) - base_H, 5),
                "entropy_var_matched": round(float(np.mean(h_var_list)), 5),
                "entropy_delta_var_matched": round(float(np.mean(h_var_list)) - base_H, 5),
                "entropy_mean_matched": round(float(np.mean(h_mean_list)), 5),
                "entropy_delta_mean_matched": round(float(np.mean(h_mean_list)) - base_H, 5),
            }
        )
    return {
        "n_tokens": n_tokens,
        "n_experts": n_exp,
        "top_k": k,
        "base_entropy": round(base_H, 5),
        "base_margin_k_to_k1": round(base_margin, 5),
        "sweep": sweep,
    }
