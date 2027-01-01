"""CPU-only calibration of PHMLA200 Unified [K | V] Post-Hoc True MLA bases for Muse-Glimmer-1.5-30B."""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(REPO_ROOT / "python"))

from phase_attn.criticality import fit_isotropic_unified_kv_mla_basis, save_phasemla_basis

SLOT_DIR = REPO_ROOT / "benchmarks" / "v15_runs" / "gate0_glimmer_xray" / "slots_xray"
BASIS_DIR = REPO_ROOT / "benchmarks" / "v15_runs" / "phasemla_bases"
GLOBAL_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]


def locate_glimmer_global_kv(b: bytes):
    hdr = struct.pack("<iQ", 1, 512)
    hits = []
    pos = 0
    while True:
        idx = b.find(hdr, pos)
        if idx < 0:
            break
        hits.append(idx)
        pos = idx + 1
    hset = set(hits)
    for h0 in hits:
        for h1 in hits:
            if h1 <= h0:
                continue
            st = h1 - h0
            if st >= 12 + 4096 * 512 and (st - 12) % 512 == 0 and all((h0 + k * st) in hset for k in range(26)):
                n_cells = (st - 12) // 512
                k_spans = [(h0 + k * st + 12, n_cells * 512) for k in range(13)]
                v_spans = [(h0 + (13 + k) * st + 12, n_cells * 512) for k in range(13)]
                return n_cells, k_spans, v_spans
    raise RuntimeError("Could not locate 26 contiguous (1,512) Glimmer global KV blocks")


def main() -> None:
    BASIS_DIR.mkdir(parents=True, exist_ok=True)
    bw = (SLOT_DIR / "glimmer_wt2_8k_f16.slot").read_bytes()
    bc = (SLOT_DIR / "glimmer_code_8k_f16.slot").read_bytes()
    n_wt, kw_sp, vw_sp = locate_glimmer_global_kv(bw)
    n_cd, kc_sp, vc_sp = locate_glimmer_global_kv(bc)

    # Skip first 32 anchor/BOS tokens so covariance captures true body manifold
    k_mix, v_mix = {}, {}
    k_wt_only, v_wt_only = {}, {}
    for li, lid in enumerate(GLOBAL_LAYERS):
        Kw = np.frombuffer(bw, dtype=np.float16, count=n_wt * 256, offset=kw_sp[li][0]).reshape(n_wt, 2, 128).astype(np.float32)[32:]
        Vw = np.frombuffer(bw, dtype=np.float16, count=n_wt * 256, offset=vw_sp[li][0]).reshape(n_wt, 2, 128).astype(np.float32)[32:]
        Kc = np.frombuffer(bc, dtype=np.float16, count=n_cd * 256, offset=kc_sp[li][0]).reshape(n_cd, 2, 128).astype(np.float32)[32:]
        Vc = np.frombuffer(bc, dtype=np.float16, count=n_cd * 256, offset=vc_sp[li][0]).reshape(n_cd, 2, 128).astype(np.float32)[32:]
        k_wt_only[lid] = Kw
        v_wt_only[lid] = Vw
        k_mix[lid] = np.concatenate([Kw, Kc], axis=0)
        v_mix[lid] = np.concatenate([Vw, Vc], axis=0)

    specs = [
        ("glimmer_mix_r256_iso.phasemla", k_mix, v_mix, 256, "hadamard", []),
        ("glimmer_mix_r192_iso.phasemla", k_mix, v_mix, 192, "hadamard", []),
        ("glimmer_mix_r192_exempt_L19_L35.phasemla", k_mix, v_mix, 192, "hadamard", [19, 35]),
        ("glimmer_mix_r128_iso.phasemla", k_mix, v_mix, 128, "hadamard", []),
        ("glimmer_mix_r128_exempt_L19_L35.phasemla", k_mix, v_mix, 128, "hadamard", [19, 35]),
        ("glimmer_mix_r128_raw.phasemla", k_mix, v_mix, 128, "none", []),
        ("glimmer_wt2_r192_iso.phasemla", k_wt_only, v_wt_only, 192, "hadamard", []),
    ]

    summary = {}
    for fname, kd, vd, rank, bal, exempt in specs:
        kf = {lid: arr for lid, arr in kd.items() if lid not in exempt}
        vf = {lid: arr for lid, arr in vd.items() if lid not in exempt}
        basis = fit_isotropic_unified_kv_mla_basis(kf, vf, rank=rank, balance=bal, rope_dims=0, superbus_r2_floor=-1.0)
        out_p = BASIS_DIR / fname
        meta = save_phasemla_basis(basis, out_p, dtype="f16")
        ve_vals = [rec["var_explained"] for rec in basis["layers"].values()]
        rr_raw = [rec["blk_rms_ratio_raw"] for rec in basis["layers"].values()]
        rr_iso = [rec["blk_rms_ratio_iso"] for rec in basis["layers"].values()]
        summary[fname] = {
            "rank": rank,
            "balance": bal,
            "n_layers": len(basis["layers"]),
            "exempt": exempt,
            "bytes": out_p.stat().st_size,
            "sha256": str(meta.get("payload_sha256", meta.get("sha256", "")))[:16],
            "mean_var_explained": round(float(np.mean(ve_vals)), 5),
            "min_var_explained": round(float(np.min(ve_vals)), 5),
            "mean_rms_ratio_raw": round(float(np.mean(rr_raw)), 3),
            "mean_rms_ratio_iso": round(float(np.mean(rr_iso)), 3),
        }
        print(
            f"  Saved {fname:42s} | L={len(basis['layers']):2d} | var={summary[fname]['mean_var_explained']:.4f} "
            f"(min {summary[fname]['min_var_explained']:.4f}) | blk_rms raw={summary[fname]['mean_rms_ratio_raw']:.2f}x "
            f"-> iso={summary[fname]['mean_rms_ratio_iso']:.2f}x | {out_p.stat().st_size/1024:.1f} KiB",
            flush=True,
        )

    (BASIS_DIR / "calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("CALIBRATION_DONE", flush=True)


if __name__ == "__main__":
    main()
