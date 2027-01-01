"""Gate 0: Fit zero-shot WikiText-2 .phasemla (PHMLA100) bases for Gemma 4 31B and 26B-A4B.

Strictly zero-shot: calibrated ONLY on generic pure-FP16 WikiText-2 slots, never on any eval vault!
Produces:
  - benchmarks/v14_runs/bases/gemma31b_wt2_r512_iso.phasemla (U_r @ H_512 isotropic balanced)
  - benchmarks/v14_runs/bases/gemma31b_wt2_r512_raw.phasemla (raw U_r PCA for X19-Iso live ablation)
  - benchmarks/v14_runs/bases/gemma26b_wt2_r512_iso.phasemla (U_r @ H_512 isotropic balanced)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phase_attn.cartridge import parse_iswa_slot
from phase_attn.criticality import (
    extract_natural_vcur_from_keqv_slot,
    fit_isotropic_full_mla_basis,
    load_phasemla_basis,
    save_phasemla_basis,
)

G31_LAYERS = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]
G26_LAYERS = [5, 11, 17, 23, 29]


def main() -> None:
    out_dir = ROOT / "benchmarks" / "v14_runs" / "bases"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    # 1. Gemma 4 31B (strictly unseen WikiText-2 9.6K slot)
    t0 = time.time()
    s31_path = ROOT / "benchmarks" / "v12_runs" / "gate2_time_cells" / "gemma31b_wt2_12k.slot"
    slot31 = parse_iswa_slot(s31_path.read_bytes())
    v31 = extract_natural_vcur_from_keqv_slot(slot31, G31_LAYERS, skip_prefix=32, max_tokens=0)
    print(f"[31B] Loaded {len(v31)} global layers from {s31_path.name}, shape={next(iter(v31.values())).shape}")

    for tag, bal in [("iso", "hadamard"), ("raw", "none")]:
        t1 = time.time()
        basis = fit_isotropic_full_mla_basis(v31, rank=512, balance=bal, rope_dims=128)
        out_p = out_dir / f"gemma31b_wt2_r512_{tag}.phasemla"
        meta = save_phasemla_basis(basis, out_p, dtype="f16")
        _ = load_phasemla_basis(out_p)
        dt = time.time() - t1
        lstats = {
            str(lid): {
                "var_explained": basis["layers"][lid]["var_explained"],
                "blk_rms_raw": basis["layers"][lid]["blk_rms_ratio_raw"],
                "blk_rms_iso": basis["layers"][lid]["blk_rms_ratio_iso"],
            }
            for lid in G31_LAYERS
        }
        mean_var = sum(v["var_explained"] for v in lstats.values()) / len(lstats)
        mean_rms = sum(v["blk_rms_iso"] for v in lstats.values()) / len(lstats)
        print(f"  -> {out_p.name}: {meta['n_bytes']/1e6:.2f} MB, mean_var={mean_var:.4f}, mean_blkRMS={mean_rms:.3f}x, sha256={meta['payload_sha256'][:16]}... ({dt:.2f}s)")
        summary[f"gemma31b_r512_{tag}"] = {
            "meta": meta,
            "mean_var_explained": round(mean_var, 5),
            "mean_blk_rms_ratio": round(mean_rms, 4),
            "calibration_seconds": round(dt, 2),
            "per_layer": lstats,
        }

    # 2. Gemma 4 26B-A4B (strictly unseen WikiText-2 slot)
    s26_path = ROOT / "benchmarks" / "v11_runs" / "gate1_rg_sleep" / "fp16_wikitext_30k_full.slot"
    slot26 = parse_iswa_slot(s26_path.read_bytes())
    v26 = extract_natural_vcur_from_keqv_slot(slot26, G26_LAYERS, skip_prefix=32, max_tokens=12000)
    print(f"[26B] Loaded {len(v26)} global layers from {s26_path.name}, shape={next(iter(v26.values())).shape}")

    t1 = time.time()
    basis26 = fit_isotropic_full_mla_basis(v26, rank=512, balance="hadamard", rope_dims=128)
    out_p26 = out_dir / "gemma26b_wt2_r512_iso.phasemla"
    meta26 = save_phasemla_basis(basis26, out_p26, dtype="f16")
    _ = load_phasemla_basis(out_p26)
    dt26 = time.time() - t1
    lstats26 = {
        str(lid): {
            "var_explained": basis26["layers"][lid]["var_explained"],
            "blk_rms_raw": basis26["layers"][lid]["blk_rms_ratio_raw"],
            "blk_rms_iso": basis26["layers"][lid]["blk_rms_ratio_iso"],
        }
        for lid in G26_LAYERS
    }
    mean_var26 = sum(v["var_explained"] for v in lstats26.values()) / len(lstats26)
    mean_rms26 = sum(v["blk_rms_iso"] for v in lstats26.values()) / len(lstats26)
    print(f"  -> {out_p26.name}: {meta26['n_bytes']/1e6:.2f} MB, mean_var={mean_var26:.4f}, mean_blkRMS={mean_rms26:.3f}x, sha256={meta26['payload_sha256'][:16]}... ({dt26:.2f}s)")
    summary["gemma26b_r512_iso"] = {
        "meta": meta26,
        "mean_var_explained": round(mean_var26, 5),
        "mean_blk_rms_ratio": round(mean_rms26, 4),
        "calibration_seconds": round(dt26, 2),
        "per_layer": lstats26,
    }

    (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
