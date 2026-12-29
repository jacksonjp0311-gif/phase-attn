"""Diagnostics for measuring Co-Rotating Pre-RoPE Gauge physics on any RoPE Transformer."""

from __future__ import annotations

from typing import Any
import torch

from phase_attn.gauge import rope_unwind


def measure_rope_gauge_physics(
    keys_per_layer: list[torch.Tensor],
    inv_freq: torch.Tensor,
    sink_tokens: int = 4,
    rope_style: str = "split_half",
) -> dict[str, Any]:
    """Measure exact Post-RoPE vs Co-Rotating Pre-RoPE variance shrinkage and carrier energy.

    Args:
        keys_per_layer: list of [B, n_kv, T, hd] Post-RoPE key tensors (one per layer).
        inv_freq: [hd // 2] inverse RoPE angular frequencies.
        sink_tokens: number of initial BOS attention-sink tokens excluded from body statistics.
    """
    half = keys_per_layer[0].shape[-1] // 2
    q1 = half // 4
    q3 = (3 * half) // 4
    bands = [
        ("high_freq", 0, q1),
        ("mid_freq", q1, q3),
        ("low_freq", q3, half),
    ]
    n_layers = len(keys_per_layer)
    acc = {b[0]: {"post_var": 0.0, "pre_var": 0.0, "post_rng": 0.0, "pre_rng": 0.0, "carrier": 0.0} for b in bands}

    for k_post in keys_per_layer:
        kf = k_post.float()
        T = kf.shape[2]
        pos = torch.arange(T, device=kf.device)
        k_pre = rope_unwind(kf, inv_freq, pos, style=rope_style)
        kb_post = kf[:, :, sink_tokens:, :]
        kb_pre = k_pre[:, :, sink_tokens:, :]
        v_post = kb_post.var(dim=2).mean(dim=(0, 1))
        v_pre = kb_pre.var(dim=2).mean(dim=(0, 1))
        r_post = (kb_post.amax(dim=2) - kb_post.amin(dim=2)).mean(dim=(0, 1))
        r_pre = (kb_pre.amax(dim=2) - kb_pre.amin(dim=2)).mean(dim=(0, 1))
        e_pre = kb_pre.pow(2).mean(dim=2).mean(dim=(0, 1))
        c_pre = kb_pre.mean(dim=2).pow(2).mean(dim=(0, 1))

        for name, s, e in bands:
            if rope_style == "split_half":
                idx = list(range(s, e)) + list(range(half + s, half + e))
            else:
                idx = [2 * m for m in range(s, e)] + [2 * m + 1 for m in range(s, e)]
            acc[name]["post_var"] += float(v_post[idx].mean().item())
            acc[name]["pre_var"] += float(v_pre[idx].mean().item())
            acc[name]["post_rng"] += float(r_post[idx].mean().item())
            acc[name]["pre_rng"] += float(r_pre[idx].mean().item())
            acc[name]["carrier"] += float((c_pre[idx].sum() / (e_pre[idx].sum() + 1e-8)).item())

    out: dict[str, Any] = {"num_layers": n_layers, "head_dim": half * 2, "bands": {}}
    for name, s, e in bands:
        pv = acc[name]["post_var"] / n_layers
        prv = acc[name]["pre_var"] / n_layers
        pr = acc[name]["post_rng"] / n_layers
        prr = acc[name]["pre_rng"] / n_layers
        cf = acc[name]["carrier"] / n_layers
        out["bands"][name] = {
            "pair_range": [s, e - 1],
            "post_rope_variance": round(pv, 4),
            "pre_rope_gauge_variance": round(prv, 4),
            "variance_reduction_x": round(pv / max(1e-8, prv), 4),
            "range_reduction_x": round(pr / max(1e-8, prr), 4),
            "carrier_energy_pct": round(100.0 * cf, 2),
        }
    return out
