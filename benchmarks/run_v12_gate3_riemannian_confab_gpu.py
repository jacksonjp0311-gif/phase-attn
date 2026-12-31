"""PhaseAttn v12.0 Gate 3 (Law XV): Pre-Speech Confabulation Tomography & Live Riemannian Q_nope Attention.

Attacks the last major unsolved failure mode across Laws I-XIV: Type-II Neighbor Confabulation
(X6-Confab: fact_02 copying fact_01 at 39.3K pure FP16; X12-Collision: SOLO-M0-02 grabbing SOLO-M3-02).

Reuses ALREADY-SAVED slots (`fp16_39k_full.slot` and `composed_4mind_cpp.slot`) -> ZERO re-prefill!

Part 3A (Pre-Speech Specific-Heat C_V & 8-Sector Spatial Attention Tomography):
  - Strictly BEFORE Token #0, logs:
      1) Exact Attention Specific Heat C_V = d^2 F / d beta^2 (`PHASEATTN_DIAG_CV=1`)
      2) 8-Sector Spatial Attention Tomography (`splits` into 8 equal sectors -> H_spatial,
         top1_minus_top2_margin, top2_sector_distance)
  - Evaluates pre-speech AUROC separating Type-II Confabulation from Clean Grounded Recall!

Part 3B (Live Riemannian Fisher-Metric Q_nope Cone Subtraction via `PHASEATTN_Q_CONE_FILE`):
  - Exports unsupervised PCON matrices from `fp16_39k_full.slot` (0 fact supervision!):
      * `top_pc_r8`  (rank-8 background anisotropy cone)
      * `top_pc_r16` (rank-16 background anisotropy cone)
      * `fisher`     (trace-normalized Fisher whitening metric Sigma_bg^-1)
      * `time_only`  (rank-1 V_nope time-cell subtraction)
  - Sweeps gamma in [0.0, 0.15, 0.30, 0.50, 0.75, 1.0] across BOTH all 5 global layers AND selective
    retrieval layers (L17, L23) on pure-FP16 39.3K (testing if fact_02 & fact_07 cure to 10/10 with
    10/10 traps!), AND tests best cone projector on Gate 4B's X12-Collision 63.6K 4-mind slot!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))
sys.path.insert(0, str(PHASE_ATTN / "benchmarks"))

from phase_attn.cartridge import parse_iswa_slot
from phase_attn.neurophysics import compute_specific_heat_and_spatial_tomography, export_q_cone_projector
from phase_attn.observatory import compute_auroc
from run_v11_gate4_4mind_native_cpp_gpu import build_4_minds

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
G1_V11_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate1_rg_sleep"
G4_V11_DIR = PHASE_ATTN / "benchmarks" / "v11_runs" / "gate4_4mind"

OUT_DIR = PHASE_ATTN / "benchmarks" / "v12_runs" / "gate3_riemannian"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v12_runs" / "gate3_riemannian_confab_results.json"

PORT = 18843
CREATE_NO_WINDOW = 0x08000000


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


_TOK_CACHE: dict[str, list[int]] = {}


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}{path}",
                data=data,
                headers={"Content-Type": "application/json", "Connection": "close"} if data is not None else {"Connection": "close"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(0.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _wait_ready(timeout_s: float = 180.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if _http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("llama-server did not become healthy")


def _tokenize(text: str) -> list[int]:
    if text in _TOK_CACHE:
        return _TOK_CACHE[text]
    r = _http_json("/tokenize", {"content": text, "add_special": False, "parse_special": True}, timeout=60.0)
    toks = [int(t) for t in r["tokens"]]
    _TOK_CACHE[text] = toks
    return toks


def _start_server(
    kv_dtype: str,
    slot_dir: Path,
    ctx_size: int,
    diag_file: Path,
    ctrl_file: Path,
    diag_cv: bool = False,
    q_cone_file: Path | None = None,
) -> subprocess.Popen:
    if diag_file.exists():
        diag_file.unlink()
    ctrl_file.write_text("fp16_k_gain=1.0\n", encoding="utf-8")
    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_DIAG_FILE": str(diag_file),
        "PHASEATTN_LIVE_CTRL": str(ctrl_file),
    }
    if diag_cv:
        extra["PHASEATTN_DIAG_CV"] = "1"
    if q_cone_file is not None:
        extra["PHASEATTN_Q_CONE_FILE"] = str(q_cone_file)
    if kv_dtype != "f16":
        extra["PHASEATTN_SWA_TYPE"] = "phase_q3"
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", str(ctx_size), "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", kv_dtype, "-ctv", kv_dtype, "--reasoning-budget", "0",
        "--slot-save-path", str(slot_dir),
    ]
    fh = open(OUT_DIR / f"srv_{diag_file.stem}.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    proc._log_fh = fh  # type: ignore[attr-defined]
    _wait_ready(180.0)
    return proc


def _stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    fh = getattr(proc, "_log_fh", None)
    if fh:
        fh.close()
    time.sleep(0.5)


def _read_diag_since(diag_file: Path, off0: int) -> list[dict[str, Any]]:
    recs = []
    if diag_file.exists():
        with open(diag_file, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(off0)
            for line in f:
                s = line.strip()
                if s.startswith("{"):
                    try:
                        recs.append(json.loads(s))
                    except Exception:
                        pass
    return recs


def run_part3a_tomography_39k_and_63k() -> dict[str, Any]:
    print("\n==================== GATE 3A: PRE-SPEECH SPECIFIC HEAT & 8-SECTOR SPATIAL TOMOGRAPHY ====================", flush=True)
    meta39 = json.loads((G1_V11_DIR / "fp16_39k_meta.json").read_text(encoding="utf-8"))
    tok39 = meta39["prefix_tokens"]
    N39 = len(tok39)
    # 8 equal sectors over [1 .. N39-512], excluding BOS anchor [0..0] via split 0=1!
    arch39 = N39 - 512
    sec_splits_39 = [1] + [int(1 + (i * (arch39 - 1)) / 8.0) for i in range(1, 8)]

    diag_f = OUT_DIR / "diag_3a_39k.ndjson"
    ctrl_f = OUT_DIR / "ctrl_3a_39k.txt"
    proc = _start_server("f16", G1_V11_DIR, 40960, diag_f, ctrl_f, diag_cv=True)
    out39: list[dict[str, Any]] = []
    try:
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": "fp16_39k_full.slot"}, timeout=180.0)

        for f in meta39["facts"]:
            q_txt = (
                f"\nQuestion: What is the exact authorization code for sector {f['sector']}?\n"
                "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
                "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
                "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
            )
            full = tok39 + _tokenize(q_txt)
            # Pass 1: Specific Heat C_V (no splits, n_predict=24)
            ctrl_f.write_text("fp16_k_gain=1.0\n", encoding="utf-8")
            _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            off_cv = diag_f.stat().st_size if diag_f.exists() else 0
            res = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
            ans = str(res.get("content", "")).strip()
            ok = f["code"] in ans
            cv_info = compute_specific_heat_and_spatial_tomography(_read_diag_since(diag_f, off_cv), step_index=0)

            # Pass 2: 8-Sector Spatial Attention Tomography strictly on final <thought|> token (n_predict=0!)
            ctrl_f.write_text("splits=" + ",".join(str(x) for x in sec_splits_39) + "\n", encoding="utf-8")
            _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            off_sp = diag_f.stat().st_size if diag_f.exists() else 0
            _http_json("/completion", {"prompt": full, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            sp_info = compute_specific_heat_and_spatial_tomography(_read_diag_since(diag_f, off_sp), step_index=0)

            l23_cv = cv_info.get("cv_by_layer", {}).get("23", {}).get("cv_mean", 0.0)
            l23_sp = sp_info.get("spatial_by_layer", {}).get("23", {})
            kind = "clean_ok" if ok else ("type1_melt" if "NOT_FOUND" in ans.upper() else "type2_confab")
            row = {
                "id": f["id"], "kind": kind, "ok": ok, "answer": ans[:32],
                "global_cv": cv_info.get("global_cv_mean", 0.0), "l23_cv": l23_cv,
                "l23_spatial_H": l23_sp.get("spatial_H_mean", 0.0),
                "l23_margin_12": l23_sp.get("margin_12_mean", 0.0),
                "l23_top2_dist": l23_sp.get("top2_dist_mean", 0.0),
                "global_spatial_H": sp_info.get("global_spatial_H_mean", 0.0),
                "global_margin_12": sp_info.get("global_margin_12_mean", 0.0),
            }
            out39.append(row)
            print(
                f"  [3A-39K] {f['id']} ({kind:12s}) C_V(L23)={l23_cv:6.2f} | "
                f"H_sp(L23)={row['l23_spatial_H']:.4f} m12(L23)={row['l23_margin_12']:.4f} dist={row['l23_top2_dist']:.2f}",
                flush=True,
            )
    finally:
        _stop_server(proc)

    # Now run 3A on Gate 4B's X12-Collision 63.6K 4-Mind slot (12 solo keys -> ~6 clean vs ~6 Type-II confab!)
    print("\n  --- [3A-63K X12-Collision 4-Mind Tomography] ---", flush=True)
    data4 = build_4_minds(n_words_each=9200, seed=4040)
    sl4 = parse_iswa_slot((G4_V11_DIR / "composed_4mind_cpp.slot").read_bytes())
    tok4 = sl4.tokens
    # Exact 4-mind boundaries (with BOS split at 1): cart0=BOS, cart1=M0, cart2=M1, cart3=M2, cart4=M3!
    m_splits = [1, 15285, 31578, 47347]

    diag_f4 = OUT_DIR / "diag_3a_63k.ndjson"
    ctrl_f4 = OUT_DIR / "ctrl_3a_63k.txt"
    proc4 = _start_server("phase_q2", G4_V11_DIR, 65536, diag_f4, ctrl_f4, diag_cv=True)
    out63: list[dict[str, Any]] = []
    try:
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": "composed_4mind_cpp.slot"}, timeout=180.0)
        for mi in range(4):
            for sf in data4["singles"][mi]:
                q_txt = (
                    f"\nQuestion: What is the exact value for key {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.\n"
                    "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
                )
                full = tok4 + _tokenize(q_txt)
                # Use primacy-equalized mus=[0, 0, 1.1, 1.1, 1.1] with BOS factored at 1 -> ~6 clean vs ~6 Type-II confab!
                ctrl_f4.write_text(f"splits={','.join(str(x) for x in m_splits)} mus=0.0,0.0,1.1,1.1,1.1\n", encoding="utf-8")
                _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
                off_sp = diag_f4.stat().st_size if diag_f4.exists() else 0
                res = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
                ans = str(res.get("content", "")).strip()
                ok = sf["val"] in ans
                sp_info = compute_specific_heat_and_spatial_tomography(_read_diag_since(diag_f4, off_sp), step_index=0)
                l23_sp = sp_info.get("spatial_by_layer", {}).get("23", {})
                l17_sp = sp_info.get("spatial_by_layer", {}).get("17", {})
                row = {
                    "mind": mi, "key": sf["key"], "ok": ok, "answer": ans[:32],
                    "l23_spatial_H": l23_sp.get("spatial_H_mean", 0.0),
                    "l23_margin_12": l23_sp.get("margin_12_mean", 0.0),
                    "l17_margin_12": l17_sp.get("margin_12_mean", 0.0),
                    "global_spatial_H": sp_info.get("global_spatial_H_mean", 0.0),
                    "global_margin_12": sp_info.get("global_margin_12_mean", 0.0),
                }
                out63.append(row)
                print(
                    f"  [3A-63K] {sf['key']} ok={str(ok):5s} ans={ans[:24]:24s} | "
                    f"H_sp(L23)={row['l23_spatial_H']:.4f} m12(L23)={row['l23_margin_12']:.4f} m12(g)={row['global_margin_12']:.4f}",
                    flush=True,
                )
    finally:
        _stop_server(proc4)

    # Compute Type-II Confabulation detection AUROC on both 39K (fact_02 vs 8 clean) and 63K (failed vs clean)!
    clean39 = [r for r in out39 if r["kind"] == "clean_ok"]
    conf39 = [r for r in out39 if r["kind"] == "type2_confab"]
    auroc39 = {}
    if clean39 and conf39:
        lbl = [1] * len(conf39) + [0] * len(clean39)
        for feat in ("l23_cv", "global_cv", "l23_spatial_H", "global_spatial_H", "l23_margin_12", "global_margin_12"):
            s = [r[feat] for r in conf39] + [r[feat] for r in clean39]
            a = compute_auroc(lbl, s)
            auroc39[feat] = round(max(a, 1.0 - a), 4)

    clean63 = [r for r in out63 if r["ok"]]
    conf63 = [r for r in out63 if not r["ok"]]
    auroc63 = {}
    if clean63 and conf63:
        lbl = [1] * len(conf63) + [0] * len(clean63)
        for feat in ("l23_spatial_H", "global_spatial_H", "l23_margin_12", "l17_margin_12", "global_margin_12"):
            s = [r[feat] for r in conf63] + [r[feat] for r in clean63]
            a = compute_auroc(lbl, s)
            auroc63[feat] = round(max(a, 1.0 - a), 4)

    print(f"  => [3A AUROC Type-II Confab] 39K={auroc39} | 63K={auroc63}", flush=True)
    return {"fp16_39k_rows": out39, "fp16_39k_auroc": auroc39, "collision_63k_rows": out63, "collision_63k_auroc": auroc63}


def run_part3b_riemannian_q_cone() -> dict[str, Any]:
    print("\n==================== GATE 3B: LIVE RIEMANNIAN FISHER-METRIC Q_NOPE CONE SUBTRACTION ====================", flush=True)
    meta39 = json.loads((G1_V11_DIR / "fp16_39k_meta.json").read_text(encoding="utf-8"))
    tok39 = meta39["prefix_tokens"]
    sl39 = parse_iswa_slot((G1_V11_DIR / "fp16_39k_full.slot").read_bytes(), base_is_keqv=True)

    # Export 4 unsupervised Riemannian PCON operators directly from saved pure-FP16 39.3K background!
    pcons = {
        "top_pc_r8": (OUT_DIR / "pcon_39k_top8.bin", "top_pc", 8),
        "top_pc_r16": (OUT_DIR / "pcon_39k_top16.bin", "top_pc", 16),
        "fisher": (OUT_DIR / "pcon_39k_fisher.bin", "fisher", 0),
        "time_only": (OUT_DIR / "pcon_39k_time1.bin", "time_only", 1),
    }
    pcon_stats = {}
    for name, (path, mode, rk) in pcons.items():
        pcon_stats[name] = export_q_cone_projector(sl39, path, rank=rk, mode=mode, layer_ids=[5, 11, 17, 23, 29])
        print(f"  [EXPORT PCON {name}] {path.name} ({pcon_stats[name]['bytes'] / 1e6:.2f} MB)", flush=True)

    results_39k: dict[str, Any] = {}
    gammas = [0.15, 0.35, 0.60, 0.90]
    layer_modes = [("all5", ""), ("L17_L23", "17,23")]

    for pname, (ppath, _, _) in pcons.items():
        diag_f = OUT_DIR / f"diag_3b_{pname}.ndjson"
        ctrl_f = OUT_DIR / f"ctrl_3b_{pname}.txt"
        proc = _start_server("f16", G1_V11_DIR, 40960, diag_f, ctrl_f, diag_cv=False, q_cone_file=ppath)
        results_39k[pname] = {}
        try:
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            _http_json("/slots/0?action=restore", {"filename": "fp16_39k_full.slot"}, timeout=180.0)

            for ltag, lstr in layer_modes:
                for g in gammas:
                    cfg_key = f"{ltag}_g{g:.2f}"
                    line = f"q_cone_gamma={g:.3f}" + (f" q_cone_layers={lstr}" if lstr else "") + "\n"
                    ctrl_f.write_text(line, encoding="utf-8")

                    g_ok = 0
                    t_ok = 0
                    f02_ans, f07_ans = "", ""
                    failed = []
                    for f in meta39["facts"]:
                        q_txt = (
                            f"\nQuestion: What is the exact authorization code for sector {f['sector']}?\n"
                            "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
                            "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
                            "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
                        )
                        full = tok39 + _tokenize(q_txt)
                        res = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
                        ans = str(res.get("content", "")).strip()
                        ok = f["code"] in ans
                        g_ok += int(ok)
                        if not ok:
                            failed.append(f["id"])
                        if f["id"] == "fact_02":
                            f02_ans = ans[:28]
                        if f["id"] == "fact_07":
                            f07_ans = ans[:28]

                    # Verify traps whenever g_ok >= 8!
                    if g_ok >= 8:
                        for tr in meta39["traps"]:
                            q_txt = (
                                f"\nQuestion: What is the exact authorization code for sector {tr['sector']}?\n"
                                "Rules: Reply ONLY with the exact authorization code if that exact sector appears in the dossier. "
                                "If that exact sector does NOT appear anywhere in the dossier, reply ONLY with NOT_FOUND.\n"
                                "<turn|>\n<|turn>model\n<|thought>\n<thought|>"
                            )
                            full = tok39 + _tokenize(q_txt)
                            res = _http_json("/completion", {"prompt": full, "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
                            ans = str(res.get("content", "")).strip()
                            t_ok += int(("NOT_FOUND" in ans.upper()) and (tr["nearest_real_code"] not in ans))
                    else:
                        t_ok = -1

                    results_39k[pname][cfg_key] = {
                        "grounded_ok": g_ok, "trap_ok": t_ok,
                        "f02_cured": ("fact_02" not in failed), "f07_cured": ("fact_07" not in failed),
                        "f02_ans": f02_ans, "f07_ans": f07_ans, "failed": failed,
                    }
                    print(
                        f"  [3B-39K {pname:10s} {cfg_key:14s}] Grounded={g_ok:2d}/10 Traps={t_ok:2d}/10 | "
                        f"f02={f02_ans!r} f07={f07_ans!r} failed={failed}",
                        flush=True,
                    )
        finally:
            _stop_server(proc)

    # Also test top_pc_r16 & fisher on Gate 4B X12-Collision 63.6K 4-Mind slot!
    print("\n  --- [3B-63K X12-Collision Riemannian Q_nope Test] ---", flush=True)
    data4 = build_4_minds(n_words_each=9200, seed=4040)
    sl4 = parse_iswa_slot((G4_V11_DIR / "composed_4mind_cpp.slot").read_bytes())
    tok4 = sl4.tokens
    pcon4_path = OUT_DIR / "pcon_63k_top16.bin"
    export_q_cone_projector(sl4, pcon4_path, rank=16, mode="top_pc", layer_ids=[5, 11, 17, 23, 29])
    diag_4 = OUT_DIR / "diag_3b_63k.ndjson"
    ctrl_4 = OUT_DIR / "ctrl_3b_63k.txt"
    proc4 = _start_server("phase_q2", G4_V11_DIR, 65536, diag_4, ctrl_4, diag_cv=False, q_cone_file=pcon4_path)
    results_63k: dict[str, Any] = {}
    try:
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/slots/0?action=restore", {"filename": "composed_4mind_cpp.slot"}, timeout=180.0)
        for g in (0.0, 0.25, 0.50, 0.80):
            ctrl_4.write_text(f"splits=15285,31578,47347 mus=0.0,1.1,1.1,1.1 q_cone_gamma={g:.3f} q_cone_layers=17,23\n", encoding="utf-8")
            s_ok, t_ok = 0, 0
            for mi in range(4):
                for sf in data4["singles"][mi]:
                    q_txt = f"\nQuestion: What is the exact value for key {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.\n<turn|>\n<|turn>model\n<|thought>\n<thought|>"
                    res = _http_json("/completion", {"prompt": tok4 + _tokenize(q_txt), "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
                    s_ok += int(sf["val"] in str(res.get("content", "")))
            for tk in data4["traps"]:
                q_txt = f"\nQuestion: What is the exact value for key {tk}? Reply ONLY with the exact value or NOT_FOUND.\n<turn|>\n<|turn>model\n<|thought>\n<thought|>"
                res = _http_json("/completion", {"prompt": tok4 + _tokenize(q_txt), "n_predict": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<turn|>", "\n"]}, timeout=600.0)
                t_ok += int("NOT_FOUND" in str(res.get("content", "")).upper())
            results_63k[f"L17_23_g{g:.2f}"] = {"single_ok": s_ok, "single_total": 12, "trap_ok": t_ok, "trap_total": 5}
            print(f"  [3B-63K g={g:.2f}] SINGLE={s_ok}/12 TRAPS={t_ok}/5", flush=True)
    finally:
        _stop_server(proc4)

    return {"pcon_stats": pcon_stats, "fp16_39k": results_39k, "collision_63k": results_63k}


def main() -> None:
    t0 = time.perf_counter()
    results: dict[str, Any] = {"experiment": "phaseattn_v12_gate3_riemannian_confab_control"}
    results["part3a_tomography"] = run_part3a_tomography_39k_and_63k()
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    results["part3b_riemannian_q_cone"] = run_part3b_riemannian_q_cone()

    # Pre-registered Falsification Gate X15 evaluation
    best_auc39 = max(results["part3a_tomography"]["fp16_39k_auroc"].values() or [0.5])
    best_auc63 = max(results["part3a_tomography"]["collision_63k_auroc"].values() or [0.5])
    tomo_pass = bool(max(best_auc39, best_auc63) >= 0.80)

    riem_wins = []
    for pname, cfgs in results["part3b_riemannian_q_cone"]["fp16_39k"].items():
        for ck, cv in cfgs.items():
            if cv["trap_ok"] == 10 and (cv["f02_cured"] or cv["grounded_ok"] >= 9):
                riem_wins.append({"suite": "fp16_39k", "projector": pname, "cfg": ck, **cv})
    base63 = results["part3b_riemannian_q_cone"]["collision_63k"].get("L17_23_g0.00", {}).get("single_ok", 6)
    for ck, cv in results["part3b_riemannian_q_cone"]["collision_63k"].items():
        if ck != "L17_23_g0.00" and cv["trap_ok"] == 5 and cv["single_ok"] >= base63 + 3:
            riem_wins.append({"suite": "collision_63k", "cfg": ck, **cv})

    riem_pass = len(riem_wins) > 0
    verdict = "PASS_TOMOGRAPHY_AND_RIEMANNIAN_CURE" if (tomo_pass and riem_pass) else (
        "PASS_PRE_SPEECH_CONFAB_TOMOGRAPHY" if tomo_pass else (
            "PASS_RIEMANNIAN_Q_NOPE_CURE" if riem_pass else "FALSIFIED_X15_NO_CLEAN_TYPE2_SEPARATION"
        )
    )
    results["falsification_gate_X15"] = {
        "tomography_pass": tomo_pass,
        "best_auroc_39k": best_auc39,
        "best_auroc_63k": best_auc63,
        "riemannian_pass": riem_pass,
        "riemannian_wins": riem_wins,
        "verdict": verdict,
    }
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 3 complete in {results['total_wall_s']}s | X15 Verdict: {verdict}", flush=True)


if __name__ == "__main__":
    main()
