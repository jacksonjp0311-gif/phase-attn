"""PhaseAttn v13.0 Criticality, Post-Hoc MLA, Hypersphere Restoration, and Per-Head Tomography (Laws XVI-XVIII).

Zero-retraining mathematical primitives excavated from pure-FP16 Gemma 4 (26B/31B) and Qwen4 (35B) manifolds:
  - Law XVI:  Zero-Train Post-Hoc MLA (Cross-Head Linear Entanglement compression across GQA KV heads)
  - Law XVII: RMSNorm Hypersphere Contrast Restoration (reversing ||V_semantic||^2 = R^2 - ||V_clock||^2 rot)
              & Unsupervised Hippocampal Event-Boundary Episodic Segmentation + Stringer Criticality (alpha ~ 1.0)
  - Law XVIII: Per-Head Spatial Bimodality (Inter-Head Jensen-Shannon Divergence JSD_heads & Head-Split Ratio)
               for Large-N Pre-Speech Type-II Confabulation Detection
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .cartridge import GGML_TYPE_F16, ISWASlotState, KVCacheBlock
from .neurophysics import unpack_keqv_vnope


def fit_stringer_criticality(
    X: np.ndarray,
    k_min: int = 5,
    k_max: int = 160,
    max_rows: int = 4096,
) -> dict[str, float]:
    """Fit Stringer et al. (Nature 2019) power-law eigenspectrum lambda_k ~ C * k^-alpha.

    Returns dict with:
      - alpha: power-law decay exponent (alpha ~ 1.0 = cortical criticality edge; alpha > 1.3 = compressible)
      - r2: log-log linear fit R^2
      - eff_rank: participation effective rank exp(H(p))
      - predicted_sleep_ratio: a priori L4 Sleep compression factor estimated from alpha
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.shape[0] > max_rows:
        step = max(1, arr.shape[0] // max_rows)
        arr = arr[::step]
    arr = arr - np.mean(arr, axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(arr, full_matrices=False)
    lam = (svals.astype(np.float64) ** 2)
    p = lam / (float(np.sum(lam)) + 1e-12)
    er = float(np.exp(-np.sum(p * np.log(p + 1e-12))))

    k_hi = min(k_max, len(lam))
    k_lo = min(k_min, max(1, k_hi - 2))
    ks = np.arange(k_lo, k_hi + 1, dtype=np.float64)
    ys = np.log(np.maximum(lam[k_lo - 1 : k_hi], 1e-12))
    xs = np.log(ks)
    A = np.vstack([xs, np.ones_like(xs)]).T
    slope, intercept = np.linalg.lstsq(A, ys, rcond=None)[0]
    pred = slope * xs + intercept
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2)) + 1e-12
    alpha = float(-slope)
    r2 = float(1.0 - ss_res / ss_tot)
    # Monotonic heuristic mapping criticality alpha -> safe L4 Sleep compression ratio (2x @ 1.0, 4x @ 1.25, 8x @ 1.6+)
    pred_sleep = float(np.clip(2.0 * (2.0 ** max(0.0, (alpha - 1.0) / 0.30)), 2.0, 8.0))
    return {
        "alpha": round(alpha, 4),
        "r2": round(r2, 4),
        "eff_rank": round(er, 2),
        "predicted_sleep_ratio": round(pred_sleep, 2),
    }


def fit_posthoc_mla_basis(
    vnope_layers: list[np.ndarray],
    rank: int,
    mode: str = "joint",
    start_cell: int = 32,
    end_margin: int = 32,
    max_rows: int = 4096,
) -> list[dict[str, Any]]:
    """Fit orthonormal Post-Hoc MLA projection bases U_r for each global K=V layer.

    Args:
      vnope_layers: list of (N, n_head_kv, 384) float32 arrays (from calibration/unseen domain).
      rank: total latent dims across ALL heads (e.g. 512 out of 1536 for 3x cut on 31B).
      mode:
        - "joint": single shared cross-head basis U_r of shape (n_head_kv * 384, rank) (Post-Hoc MLA!)
        - "per_head": equal-budget independent per-head basis of rank (rank // n_head_kv) per head!
    Returns list of per-layer dicts with mean, basis, and variance captured.
    """
    bases: list[dict[str, Any]] = []
    for li, x in enumerate(vnope_layers):
        N, H, D = x.shape
        seg = x[start_cell : max(start_cell + 16, N - end_margin)]
        if seg.shape[0] > max_rows:
            step = max(1, seg.shape[0] // max_rows)
            seg = seg[::step]
        if mode == "joint":
            flat = seg.reshape(seg.shape[0], H * D).astype(np.float32)
            mu = np.mean(flat, axis=0, keepdims=True)
            xc = flat - mu
            _, svals, vt = np.linalg.svd(xc, full_matrices=False)
            r = min(rank, vt.shape[0])
            tot = float(np.sum(svals.astype(np.float64) ** 2)) + 1e-12
            var_cap = float(np.sum(svals[:r].astype(np.float64) ** 2) / tot)
            bases.append({
                "layer_idx": li,
                "mode": "joint",
                "rank": int(r),
                "mean": mu.astype(np.float32),
                "vt": vt[:r].astype(np.float32),  # (r, H*D)
                "var_captured": round(var_cap, 5),
            })
        elif mode == "per_head":
            r_h = max(1, rank // H)
            h_means, h_vts = [], []
            tot_all, cap_all = 0.0, 0.0
            for h in range(H):
                xh = seg[:, h, :].astype(np.float32)
                mu_h = np.mean(xh, axis=0, keepdims=True)
                _, sh, vth = np.linalg.svd(xh - mu_h, full_matrices=False)
                rh = min(r_h, vth.shape[0])
                tot_all += float(np.sum(sh.astype(np.float64) ** 2))
                cap_all += float(np.sum(sh[:rh].astype(np.float64) ** 2))
                h_means.append(mu_h.astype(np.float32))
                h_vts.append(vth[:rh].astype(np.float32))
            bases.append({
                "layer_idx": li,
                "mode": "per_head",
                "rank": int(r_h * H),
                "rank_per_head": int(r_h),
                "h_means": h_means,
                "h_vts": h_vts,
                "var_captured": round(cap_all / (tot_all + 1e-12), 5),
            })
        else:
            raise ValueError(f"Unknown Post-Hoc MLA mode: {mode}")
    return bases


def apply_posthoc_mla_to_f16_slot(
    slot: ISWASlotState,
    bases: list[dict[str, Any]],
    n_head_kv: int,
    preserve_prefix: int = 32,
    preserve_tail: int = 512,
) -> tuple[ISWASlotState, dict[str, float]]:
    """Project archive V_nope cells through the exact rank-r Post-Hoc MLA bottleneck on an F16 K=V slot.

    Leaves BOS/header anchor [0:preserve_prefix], L1 frontier [N-preserve_tail:], K_rope(0..128),
    V_rope_src(512..640), and all 25/50 SWA layers 100% BIT-IDENTICAL.
    Returns (projected_slot, diagnostics).
    """
    kv = slot.kv_base
    N = kv.cell_count
    end_arch = max(preserve_prefix, N - preserve_tail)
    new_k_layers = []
    rel_errs: list[float] = []

    for li in range(kv.n_layer):
        kt, ks, raw = kv.k_layers[li]
        if kt != GGML_TYPE_F16:
            raise ValueError(f"apply_posthoc_mla_to_f16_slot expects GGML_TYPE_F16, got {kt}")
        arr = np.frombuffer(raw, dtype=np.float16).reshape(N, n_head_kv, 640).copy()
        if end_arch > preserve_prefix:
            b = bases[li]
            vn_orig = arr[preserve_prefix:end_arch, :, 128:512].astype(np.float32)
            if b["mode"] == "joint":
                flat = vn_orig.reshape(end_arch - preserve_prefix, n_head_kv * 384)
                mu = b["mean"]
                vt = b["vt"]  # (r, H*384)
                centered = flat - mu
                # Exact rank-r bottleneck: z = centered @ vt.T, recon = z @ vt + mu
                recon = (centered @ vt.T) @ vt + mu
                vn_new = recon.reshape(end_arch - preserve_prefix, n_head_kv, 384)
            else:
                vn_new = np.empty_like(vn_orig)
                for h in range(n_head_kv):
                    xh = vn_orig[:, h, :]
                    mu_h = b["h_means"][h]
                    vth = b["h_vts"][h]
                    vn_new[:, h, :] = ((xh - mu_h) @ vth.T) @ vth + mu_h
            err = float(np.linalg.norm(vn_new - vn_orig) / (np.linalg.norm(vn_orig) + 1e-8))
            rel_errs.append(err)
            arr[preserve_prefix:end_arch, :, 128:512] = vn_new.astype(np.float16)
        new_k_layers.append((kt, ks, arr.tobytes()))

    new_base = KVCacheBlock(
        kv.n_stream, kv.cell_count, kv.pos.copy(), kv.seq_ids.copy(),
        kv.v_trans, kv.n_layer, kv.n_rot_k, kv.n_rot_v, new_k_layers, list(kv.v_layers),
    )
    out_slot = ISWASlotState(slot.magic, slot.version, list(slot.tokens), new_base, slot.kv_swa)
    return out_slot, {
        "mean_vnope_rel_l2_err": round(float(np.mean(rel_errs)), 5) if rel_errs else 0.0,
        "max_vnope_rel_l2_err": round(float(np.max(rel_errs)), 5) if rel_errs else 0.0,
        "n_projected_cells": int(max(0, end_arch - preserve_prefix)),
    }


def restore_hypersphere_contrast_f16_slot(
    slot: ISWASlotState,
    n_head_kv: int,
    alpha_restore: float = 0.5,
    window: int = 1024,
    mode: str = "contrast_inflate",
    preserve_prefix: int = 32,
    preserve_tail: int = 512,
    layers: set[int] | None = None,
) -> tuple[ISWASlotState, dict[str, Any]]:
    """Law XVII: Hypersphere Contrast Restoration (reversing RMSNorm ||V_semantic||^2 = R^2 - ||V_clock||^2 rot).

    For each archive token t in [preserve_prefix .. N - preserve_tail]:
      - Computes the local sliding mean mu_loc(t) over `window` tokens and local semantic spread sigma_loc(t).
      - Computes reference early spread sigma_ref from Decile 0 [preserve_prefix .. preserve_prefix + window].
      - mode="contrast_inflate": amplifies orthogonal semantic residual (v_t - mu_loc(t)) by
            gain(t) = 1 + alpha_restore * max(0, sigma_ref / sigma_loc(t) - 1)
        preserving local mean and re-normalizing back to the original RMSNorm radius ||v_t||!
      - mode="drift_recenter": shifts slow secular mean mu_loc(t) partway back toward early reference mu_ref
        (removing Time-Cell DC drift) AND re-normalizes to original ||v_t||!
      - mode="both": removes alpha_restore of secular drift AND restores semantic contrast to Decile-0 spread!
    Leaves K_rope, V_rope_src, BOS anchor, frontier, and all SWA layers 100% BIT-IDENTICAL.
    """
    kv = slot.kv_base
    N = kv.cell_count
    end_arch = max(preserve_prefix, N - preserve_tail)
    new_k_layers = []
    gain_stats: list[float] = []

    for li in range(kv.n_layer):
        kt, ks, raw = kv.k_layers[li]
        if kt != GGML_TYPE_F16:
            raise ValueError(f"restore_hypersphere_contrast_f16_slot expects F16, got {kt}")
        if (layers is not None and li not in layers) or alpha_restore <= 0.0 or end_arch <= preserve_prefix + 64:
            new_k_layers.append((kt, ks, raw))
            continue

        arr = np.frombuffer(raw, dtype=np.float16).reshape(N, n_head_kv, 640).copy()
        vn = arr[preserve_prefix:end_arch, :, 128:512].astype(np.float32)  # (M, H, 384)
        M = vn.shape[0]
        half_w = max(32, window // 2)

        for h in range(n_head_kv):
            X = vn[:, h, :]  # (M, 384)
            orig_norms = np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8
            # Exact O(M) sliding window mean via prefix sums
            csum = np.vstack([np.zeros((1, 384), dtype=np.float64), np.cumsum(X.astype(np.float64), axis=0)])
            idx = np.arange(M)
            lo = np.maximum(0, idx - half_w)
            hi = np.minimum(M, idx + half_w)
            cnt = (hi - lo)[:, None].astype(np.float64)
            mu_loc = ((csum[hi] - csum[lo]) / cnt).astype(np.float32)
            resid = X - mu_loc
            resid_norm = np.linalg.norm(resid, axis=-1)
            # Smooth local spread sigma_loc(t)
            csum_r = np.concatenate([[0.0], np.cumsum(resid_norm.astype(np.float64))])
            sigma_loc = ((csum_r[hi] - csum_r[lo]) / cnt[:, 0]).astype(np.float32)
            ref_end = min(M, max(256, window))
            sigma_ref = float(np.mean(sigma_loc[:ref_end]))
            mu_ref = np.mean(X[:ref_end], axis=0, keepdims=True)

            ratio = np.clip(sigma_ref / (sigma_loc + 1e-6), 1.0, 1.8)
            gain = (1.0 + alpha_restore * (ratio - 1.0))[:, None]
            gain_stats.append(float(np.mean(gain[-ref_end:])))

            if mode == "contrast_inflate":
                X_new = mu_loc + resid * gain
            elif mode == "drift_recenter":
                X_new = X - alpha_restore * (mu_loc - mu_ref)
            elif mode == "both":
                X_new = (mu_loc - alpha_restore * (mu_loc - mu_ref)) + resid * gain
            else:
                raise ValueError(f"Unknown HSCR mode: {mode}")

            # Conserve original RMSNorm hypersphere radius ||v_t||
            new_norms = np.linalg.norm(X_new, axis=-1, keepdims=True) + 1e-8
            X_new = X_new * (orig_norms / new_norms)
            vn[:, h, :] = X_new

        arr[preserve_prefix:end_arch, :, 128:512] = vn.astype(np.float16)
        new_k_layers.append((kt, ks, arr.tobytes()))

    new_base = KVCacheBlock(
        kv.n_stream, kv.cell_count, kv.pos.copy(), kv.seq_ids.copy(),
        kv.v_trans, kv.n_layer, kv.n_rot_k, kv.n_rot_v, new_k_layers, list(kv.v_layers),
    )
    out_slot = ISWASlotState(slot.magic, slot.version, list(slot.tokens), new_base, slot.kv_swa)
    return out_slot, {
        "mode": mode,
        "alpha_restore": float(alpha_restore),
        "tail_mean_contrast_gain": round(float(np.mean(gain_stats)), 4) if gain_stats else 1.0,
    }


def detect_event_boundaries(
    vnope_layers: list[np.ndarray],
    layer_indices: list[int] | None = None,
    window: int = 64,
    min_spacing: int = 256,
    z_thresh: float = 1.8,
    preserve_prefix: int = 64,
    preserve_tail: int = 512,
) -> dict[str, Any]:
    """Law XVII: Unsupervised Hippocampal Event-Boundary Segmentation from V_nope Geodesic Shockwaves.

    Computes multi-layer sliding-window cosine distance between [t-W .. t] and [t .. t+W] across global V_nope
    layers and extracts clean non-overlapping narrative/topic episode boundaries without any LLM or text regex!
    """
    n_layers = len(vnope_layers)
    sel = layer_indices if layer_indices is not None else [max(0, n_layers // 2), min(n_layers - 1, (3 * n_layers) // 4)]
    N = vnope_layers[0].shape[0]
    if N <= 2 * window + preserve_prefix + preserve_tail:
        return {"boundaries": [], "mean_dist": 0.0, "max_dist": 0.0, "episodes": [(preserve_prefix, max(preserve_prefix, N - preserve_tail))]}

    comb = np.zeros(N - 2 * window, dtype=np.float64)
    for li in sel:
        v = vnope_layers[li].reshape(N, -1).astype(np.float64)
        cs = np.vstack([np.zeros((1, v.shape[1]), dtype=np.float64), np.cumsum(v, axis=0)])
        pm = (cs[window : N - window] - cs[0 : N - 2 * window]) / window
        nm = (cs[2 * window : N] - cs[window : N - window]) / window
        pm /= np.linalg.norm(pm, axis=-1, keepdims=True) + 1e-8
        nm /= np.linalg.norm(nm, axis=-1, keepdims=True) + 1e-8
        comb += 1.0 - np.sum(pm * nm, axis=-1)
    comb /= max(1, len(sel))

    valid_lo = max(0, preserve_prefix - window)
    valid_hi = max(valid_lo + 1, N - preserve_tail - window)
    seg = comb[valid_lo:valid_hi]
    mu, sd = float(np.mean(seg)), float(np.std(seg)) + 1e-8
    thresh = mu + z_thresh * sd

    work = comb.copy()
    work[:valid_lo] = -1.0
    work[valid_hi:] = -1.0
    boundaries: list[dict[str, Any]] = []
    while True:
        idx = int(np.argmax(work))
        if work[idx] < thresh:
            break
        pos = idx + window
        boundaries.append({
            "pos": int(pos),
            "shockwave_dist": round(float(work[idx]), 4),
            "z_score": round(float((work[idx] - mu) / sd), 3),
        })
        work[max(0, idx - min_spacing) : min(len(work), idx + min_spacing)] = -1.0

    boundaries.sort(key=lambda b: b["pos"])
    cuts = [preserve_prefix] + [b["pos"] for b in boundaries] + [max(preserve_prefix, N - preserve_tail)]
    episodes = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    return {
        "boundaries": boundaries,
        "n_episodes": len(episodes),
        "episodes": episodes,
        "mean_dist": round(mu, 4),
        "std_dist": round(sd, 4),
        "max_dist": round(float(np.max(seg)), 4) if len(seg) > 0 else 0.0,
    }


def compute_per_head_spatial_bimodality(
    records: list[dict[str, Any]],
    step_index: int = 0,
    exclude_anchor_cart0: bool = True,
) -> dict[str, Any]:
    """Law XVIII: Exact Per-Head Spatial Attention Bimodality & Inter-Head JSD Strictly Before Token #0.

    Consumes `phase_lse_cart<k>_raw_l<il>` NDJSON records (which include per-head `vals: [v0..v_{Hq-1}]`!)
    and computes for each layer:
      - jsd_heads: Jensen-Shannon Divergence across the Hq query heads' spatial sector probability distributions
                   P_h(s) = softmax_s(F_s(h)). High JSD_heads means different query heads are pulling toward
                   DIFFERENT spatial sectors (signature of Type-II neighbor/cross-key confabulation!).
      - head_split_ratio: fraction of query heads whose argmax sector DISAGREES with the modal winning sector!
      - top2_head_competition: fraction of heads whose #2 sector sits within 0.5 nats of their #1 sector!
      - layer_margin_12: mean-across-heads top1 - top2 sector LSE margin.
      - top1_sector / top2_sector: winning and runner-up archive sector indices (for autonomous counterfactual mute!).
      - cv_mean: exact Specific Heat C_V = (F(1.1) - 2 F(1.0) + F(0.9)) / 0.01 when `phase_lse_cv_lo/hi` present!
    """
    lse_recs = [r for r in records if r.get("kind") == "lse"]
    if not lse_recs:
        return {}
    steps = sorted({int(r.get("step", 0)) for r in lse_recs})
    if not steps:
        return {}
    target_step = steps[min(step_index, len(steps) - 1)]

    # Group per-layer cart raw vectors and cv vectors
    carts_by_layer: dict[int, dict[int, np.ndarray]] = {}
    cv_raw: dict[int, dict[str, np.ndarray]] = {}
    for r in lse_recs:
        if int(r.get("step", -1)) != target_step:
            continue
        name = str(r.get("name", ""))
        vals = np.asarray(r.get("vals", []), dtype=np.float64)
        if vals.size == 0:
            continue
        if name.startswith("phase_lse_cart") and "_raw_l" in name:
            cid = int(name.split("cart")[1].split("_")[0])
            if exclude_anchor_cart0 and cid == 0:
                continue
            lid = int(name.rsplit("_l", 1)[1])
            carts_by_layer.setdefault(lid, {})[cid] = vals
        elif name.startswith("phase_lse_a_raw_l"):
            lid = int(name.rsplit("_l", 1)[1])
            cv_raw.setdefault(lid, {})["mid"] = vals
        elif name.startswith("phase_lse_cv_lo_l"):
            lid = int(name.rsplit("_l", 1)[1])
            cv_raw.setdefault(lid, {})["lo"] = vals
        elif name.startswith("phase_lse_cv_hi_l"):
            lid = int(name.rsplit("_l", 1)[1])
            cv_raw.setdefault(lid, {})["hi"] = vals

    by_layer: dict[str, Any] = {}
    jsds, splits, comps, m12s, cvs = [], [], [], [], []
    for lid in sorted(set(carts_by_layer.keys()) | set(cv_raw.keys())):
        info: dict[str, Any] = {}
        if lid in cv_raw and all(k in cv_raw[lid] for k in ("lo", "mid", "hi")):
            cv_vec = (cv_raw[lid]["hi"] - 2.0 * cv_raw[lid]["mid"] + cv_raw[lid]["lo"]) / (0.10 ** 2)
            info["cv_mean"] = round(float(np.mean(cv_vec)), 5)
            info["cv_max"] = round(float(np.max(cv_vec)), 5)
            cvs.append(float(np.mean(cv_vec)))
        if lid in carts_by_layer and len(carts_by_layer[lid]) >= 2:
            cids = sorted(carts_by_layer[lid].keys())
            # Matrix M of shape (Hq, S)
            M = np.stack([carts_by_layer[lid][c] for c in cids], axis=1)
            Hq, S = M.shape
            # Per-head softmax spatial distribution P_h(s)
            M_shift = M - np.max(M, axis=1, keepdims=True)
            P = np.exp(M_shift)
            P /= np.sum(P, axis=1, keepdims=True) + 1e-12
            # Inter-Head Jensen-Shannon Divergence: H(mean_h P_h) - mean_h H(P_h)
            P_bar = np.mean(P, axis=0)
            H_bar = float(-np.sum(P_bar * np.log(P_bar + 1e-12)))
            H_each = -np.sum(P * np.log(P + 1e-12), axis=1)
            jsd = max(0.0, H_bar - float(np.mean(H_each)))

            # Per-head argmax sector disagreement (head_split_ratio)
            arg_idx = np.argmax(M, axis=1)  # (Hq,)
            counts = np.bincount(arg_idx, minlength=S)
            modal_s = int(np.argmax(counts))
            split_ratio = float(1.0 - counts[modal_s] / float(Hq))

            # Fraction of heads where top2 sector is within 0.5 nats of top1
            M_sorted = np.sort(M, axis=1)[:, ::-1]
            head_margins = M_sorted[:, 0] - M_sorted[:, 1]
            close_comp = float(np.mean(head_margins < 0.50))

            # Mean-head top1 vs top2 sector (for autonomous counterfactual mute)
            mean_sec = np.mean(M, axis=0)
            ord_s = np.argsort(-mean_sec)
            top1_cid = int(cids[int(ord_s[0])])
            top2_cid = int(cids[int(ord_s[1])])
            m12_mean = float(mean_sec[ord_s[0]] - mean_sec[ord_s[1]])
            head_m12_mean = float(np.mean(head_margins))

            info.update({
                "n_sectors": S,
                "jsd_heads": round(jsd, 5),
                "head_split_ratio": round(split_ratio, 4),
                "close_competition_frac": round(close_comp, 4),
                "spatial_H_mean": round(float(np.mean(H_each)), 5),
                "spatial_H_bar": round(H_bar, 5),
                "head_margin_12": round(head_m12_mean, 5),
                "mean_margin_12": round(m12_mean, 5),
                "top1_sector": top1_cid,
                "top2_sector": top2_cid,
                "top1_modal_votes": int(counts[modal_s]),
                "n_heads": int(Hq),
            })
            jsds.append(jsd)
            splits.append(split_ratio)
            comps.append(close_comp)
            m12s.append(head_m12_mean)
        by_layer[str(lid)] = info

    return {
        "step": int(target_step),
        "by_layer": by_layer,
        "global_jsd_heads": round(float(np.mean(jsds)), 5) if jsds else 0.0,
        "global_head_split_ratio": round(float(np.mean(splits)), 4) if splits else 0.0,
        "global_close_comp_frac": round(float(np.mean(comps)), 4) if comps else 0.0,
        "global_head_margin_12": round(float(np.mean(m12s)), 5) if m12s else 0.0,
        "global_cv_mean": round(float(np.mean(cvs)), 5) if cvs else 0.0,
    }
