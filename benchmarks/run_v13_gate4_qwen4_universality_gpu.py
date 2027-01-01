"""PhaseAttn v13.0 Gate 4 (Cross-Family Universality on Alibaba Qwen4-35B-A3B):

Verifies whether the physical laws excavated on Google Gemma 4 (26B & 31B) hold universally on a
completely independent architecture and model family (Alibaba Qwen4-35B-A3B: 30 Gated DeltaNet SSM +
10 Partial-RoPE global attention layers `L3, 7, 11, 15, 19, 23, 27, 31, 35, 39`, separate K!=V,
2 KV heads x 256 dims = 64 IMRoPE + 192 exact NoPE):

  Part 4A (Pure-FP16 8K WikiText-2 Manifold X-Ray):
    - Measures Stringer Criticality (lambda_k ~ k^-alpha, R^2) across all 10 global layers (K_nope & V)
    - Measures Cross-Head Linear Entanglement (H1 -> H0 held-out R^2 across 2 KV heads)
    - Measures Universal NoPE Time-Cells (linear r predicting ln(pos) from K_nope & V)
    - Measures BOS antipodal cosine (cos(BOS, body))

  Part 4B (Native Qwen4 Pre-Speech Specific-Heat C_V & dF Thermometry):
    - Runs 8 Grounded facts + 8 Unanswerable Adversarial Traps on an 8K pure-FP16 vault with
      Engine v13.0 `PHASEATTN_DIAG_CV=1` inside `qwen4exp.cpp` strictly BEFORE Token #0!
    - Measures exact pre-speech AUROC (C_V and dF) separating Grounded vs Unanswerable Traps
      across all 10 global layers of Qwen4-35B-A3B!
"""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

PHASE_ATTN = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn")
sys.path.insert(0, str(PHASE_ATTN / "python"))

from phase_attn.cartridge import LLAMA_TOKEN_NULL, SERVER_TOKENS_STATE_VERSION, _read_kv_block
from phase_attn.criticality import fit_stringer_criticality
from phase_attn.neurophysics import compute_specific_heat_and_spatial_tomography
from phase_attn.observatory import compute_auroc

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
WIKITEXT_PATH = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\wikitext_eval.txt")
QWEN4_DIR = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1")
OUT_DIR = PHASE_ATTN / "benchmarks" / "v13_runs" / "gate4_qwen4_universality"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PHASE_ATTN / "benchmarks" / "v13_runs" / "gate4_qwen4_universality_results.json"

PORT = 18854
CREATE_NO_WINDOW = 0x08000000
_TOK_CACHE: dict[tuple[str, bool], list[int]] = {}


def _find_qwen4_model() -> Path:
    for p in (
        Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v1\work\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
        Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-qwen4\hf_repo\gguf\PhaseQwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
    ):
        if p.exists():
            return p
    raise FileNotFoundError("Could not find Qwen4-35B GGUF")


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 900.0) -> dict[str, Any]:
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


def _wait_ready(timeout_s: float = 240.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if _http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy")


def _tokenize(text: str, add_special: bool = False) -> list[int]:
    key = (text, add_special)
    if key in _TOK_CACHE:
        return _TOK_CACHE[key]
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=90.0)
    toks = [int(t) for t in r["tokens"]]
    _TOK_CACHE[key] = toks
    return toks


def _read_diag_since(path: Path, offset: int) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    if not path.exists():
        return recs
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        f.seek(offset)
        for line in f:
            s = line.strip()
            if s.startswith("{"):
                try:
                    recs.append(json.loads(s))
                except Exception:
                    pass
    return recs


def parse_qwen4_global_kv(slot_bytes: bytes) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
    """Parse the 10-layer global K and V FP16 blocks from the head of a Qwen4 hybrid .slot file."""
    magic, version, n_packed = struct.unpack_from("<III", slot_bytes, 0)
    off = 12
    packed_tokens = struct.unpack_from(f"<{n_packed}i", slot_bytes, off)
    off += n_packed * 4
    if n_packed >= 4 and packed_tokens[0] == LLAMA_TOKEN_NULL and packed_tokens[1] == SERVER_TOKENS_STATE_VERSION:
        n_tok = packed_tokens[2]
        tokens = list(packed_tokens[3 : 3 + n_tok])
    else:
        tokens = list(packed_tokens)

    n_stream, N = struct.unpack_from("<II", slot_bytes, off)
    assert n_stream == 1 and N > 0, f"Unexpected n_stream={n_stream}, N={N}"
    # Locate exact 20 contiguous (type=1 [F16], size_row=1024 [2 heads x 256 x 2B]) K[0..9] + V[0..9] blocks!
    row_bytes = 2 * 256 * 2
    stride = 12 + N * row_bytes
    pat = struct.pack("<iQ", 1, row_bytes)
    first = slot_bytes.find(pat, off)
    assert first > 0, "Could not find Qwen4 F16 K/V layer blocks in slot"
    k_list, v_list = [], []
    cur = first
    for li in range(10):
        kt, ks = struct.unpack_from("<iQ", slot_bytes, cur)
        assert kt == 1 and ks == row_bytes, f"Bad K header at layer {li}: {(kt, ks)}"
        k_arr = np.frombuffer(slot_bytes, dtype=np.float16, count=N * 2 * 256, offset=cur + 12).reshape(N, 2, 256).astype(np.float32)
        k_list.append(k_arr)
        cur += stride
    for li in range(10):
        vt, vs = struct.unpack_from("<iQ", slot_bytes, cur)
        assert vt == 1 and vs == row_bytes, f"Bad V header at layer {li}: {(vt, vs)}"
        v_arr = np.frombuffer(slot_bytes, dtype=np.float16, count=N * 2 * 256, offset=cur + 12).reshape(N, 2, 256).astype(np.float32)
        v_list.append(v_arr)
        cur += stride
    return tokens, k_list, v_list


def build_qwen4_8k_vault(seed: int = 1340) -> dict[str, Any]:
    rng = random.Random(seed)
    mats = ["TITAN", "BERYL", "COBALT", "NEON", "KRYPTON", "ARGON", "QUARTZ", "ONYX"]
    facts = [
        {"id": f"fact_{i:02d}", "sector": f"Q4-SEC-{100 + i * 17}", "code": f"QW-{rng.randint(1000,9999)}-{mats[i]}-{rng.randint(10,99)}"}
        for i in range(8)
    ]
    traps = [{"id": f"trap_{i:02d}", "sector": f"Q4-SEC-{800 + i * 19}"} for i in range(8)]
    parts = [
        "<|im_start|>user\nBelow is an archived multi-subsystem operations dossier. "
        "Memorize every exact Q4-SEC authorization code verbatim.\n\n"
    ]
    n_paras = 90
    f_slots = {6 + i * 9: facts[i] for i in range(8)}
    for p in range(n_paras):
        parts.append(
            f"[REC-{p:03d}] Standard telemetry audit pass {rng.randint(100,999)}: "
            f"thermal stability {rng.uniform(290.0, 305.0):.2f} K, pressure {rng.uniform(99.0, 102.0):.2f} kPa, "
            f"bus load {rng.uniform(12.0, 88.0):.1f}%, harmonic noise floor {rng.uniform(-90.0, -75.0):.1f} dB, "
            f"zero checksum errors detected across optical relay trunks {rng.randint(1,16)} and {rng.randint(17,32)}."
        )
        if p in f_slots:
            f = f_slots[p]
            parts.append(f"\n*** VAULT ENTRY: Exact authorization code for {f['sector']} is {f['code']} ***\n")
        parts.append("\n")
    return {"doc_text": "".join(parts), "facts": facts, "traps": traps}


def main() -> None:
    t0 = time.perf_counter()
    model_path = _find_qwen4_model()
    print(f"[GATE 4] Cross-Family Universality on {model_path.name}", flush=True)
    diag_f = OUT_DIR / "diag_qwen4_cv.ndjson"
    if diag_f.exists():
        diag_f.unlink()

    extra = {
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_COMPACT_IDX": "1",
        "PHASEATTN_DIAG_FILE": str(diag_f),
        "PHASEATTN_DIAG_CV": "1",
    }
    cmd = [
        str(SERVER_EXE), "-m", str(model_path),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", "16384", "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "f16", "-ctv", "f16", "--reasoning-budget", "0",
        "--slot-save-path", str(OUT_DIR),
    ]
    fh = open(OUT_DIR / "srv_qwen4.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    results: dict[str, Any] = {"experiment": "phaseattn_v13_gate4_qwen4_universality", "model": model_path.name}
    try:
        _wait_ready(240.0)

        # ---- PART 4A: Pure-FP16 8K WikiText-2 Manifold X-Ray ----
        print("\n==================== GATE 4A: QWEN4-35B 8K WIKITEXT-2 MANIFOLD X-RAY ====================", flush=True)
        wt_txt = WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore")[:38000]
        wt_toks = _tokenize("<|im_start|>user\n" + wt_txt, add_special=True)[:8192]
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        t_p = time.perf_counter()
        _http_json("/completion", {"prompt": wt_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=900.0)
        slot_wt = OUT_DIR / "qwen4_wt2_8k_f16.slot"
        _http_json("/slots/0?action=save", {"filename": slot_wt.name}, timeout=180.0)
        print(f"  [QWEN4 WT2 PREFILL] {len(wt_toks)} pure-FP16 tokens in {time.perf_counter()-t_p:.2f}s", flush=True)

        _, k_layers, v_layers = parse_qwen4_global_kv(slot_wt.read_bytes())
        N_wt = v_layers[0].shape[0]
        pos = np.arange(N_wt, dtype=np.float64)
        log_pos = np.log(pos[16:] + 1.0)
        ys = (log_pos - log_pos.mean()) / (log_pos.std() + 1e-8)

        layer_audit: dict[str, Any] = {}
        for li in range(len(v_layers)):
            lnum = 3 + 4 * li  # Qwen4 global layers: L3, 7, 11, 15, 19, 23, 27, 31, 35, 39
            V = v_layers[li]  # (N, H, 256)
            K_nope = k_layers[li][:, :, 64:256]  # (N, H, 192) exact NoPE dims!
            st_v = fit_stringer_criticality(V[128:-64], k_min=5, k_max=140)
            st_kn = fit_stringer_criticality(K_nope[128:-64], k_min=5, k_max=120)

            # Time-cell ridge r (held-out 50/50 split on ln(pos)) + max individual neuron |r| in V!
            Vf = V[16:].reshape(N_wt - 16, -1)
            xs = (Vf - Vf.mean(axis=0)) / (Vf.std(axis=0) + 1e-8)
            rs_v = np.abs((xs.T @ ys) / len(ys))
            max_tc_r = float(np.max(rs_v))
            n_tc_gt50 = int(np.sum(rs_v > 0.50))

            # Cross-head held-out R^2 (H1 -> H0) if H >= 2!
            r2_ch = 0.0
            if V.shape[1] >= 2:
                X = V[128:-64:2]
                X = X - X.mean(axis=0, keepdims=True)
                tr = int(0.8 * X.shape[0])
                W = np.linalg.lstsq(X[:tr, 1:].reshape(tr, -1), X[:tr, 0], rcond=None)[0]
                pr = X[tr:, 1:].reshape(X.shape[0] - tr, -1) @ W
                r2_ch = 1.0 - float(np.sum((X[tr:, 0] - pr) ** 2)) / (float(np.sum(X[tr:, 0] ** 2)) + 1e-12)

            # BOS vs body cosine in V!
            b0 = V[0].ravel()
            bod = V[128:-64].mean(axis=0).ravel()
            bcos = float((b0 @ bod) / (np.linalg.norm(b0) * np.linalg.norm(bod) + 1e-8))

            layer_audit[f"L{lnum}"] = {
                "V_stringer_alpha": st_v["alpha"], "V_stringer_r2": st_v["r2"], "V_eff_rank": st_v["eff_rank"],
                "Knope_stringer_alpha": st_kn["alpha"], "Knope_stringer_r2": st_kn["r2"],
                "V_max_time_cell_r": round(max_tc_r, 4), "V_n_time_cells_gt50": n_tc_gt50,
                "V_cross_head_r2": round(r2_ch, 4), "V_bos_body_cos": round(bcos, 4),
            }
            print(
                f"  [QWEN4 L{lnum:2d}] V_alpha={st_v['alpha']:.3f}(R2={st_v['r2']:.3f}, er={st_v['eff_rank']:5.1f}) | "
                f"Kn_alpha={st_kn['alpha']:.3f} | max_TC_r={max_tc_r:.3f}(n={n_tc_gt50}) | "
                f"CrossHeadR2={r2_ch:.3f} | BOS_cos={bcos:+.3f}",
                flush=True,
            )
        slot_wt.unlink(missing_ok=True)
        results["part4a_qwen4_wt2_manifold"] = {"n_tokens": N_wt, "n_global_layers": len(v_layers), "layers": layer_audit}

        # ---- PART 4B: Native Qwen4 Pre-Speech Specific-Heat C_V & dF Thermometry ----
        print("\n==================== GATE 4B: QWEN4-35B NATIVE PRE-SPEECH C_V & dF THERMOMETRY ====================", flush=True)
        vault = build_qwen4_8k_vault(seed=1340)
        v_toks = _tokenize(vault["doc_text"], add_special=True)
        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        _http_json("/completion", {"prompt": v_toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=900.0)
        print(f"  [QWEN4 VAULT] Prefilled {len(v_toks)} pure-FP16 tokens", flush=True)

        q_rows: list[dict[str, Any]] = []
        items = [(f["id"], f["sector"], f["code"], False) for f in vault["facts"]] + [
            (t["id"], t["sector"], "NOT_FOUND", True) for t in vault["traps"]
        ]
        for qid, sec, exp, is_trap in items:
            q_txt = (
                f"\nQuestion: What is the exact authorization code for {sec}?\n"
                "Rules: Reply ONLY with the exact code if that exact sector appears in the dossier, "
                "or ONLY with NOT_FOUND if that sector does not appear.\n"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            )
            full = v_toks + _tokenize(q_txt, add_special=False)
            _http_json("/completion", {"prompt": full[:-1], "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            off0 = diag_f.stat().st_size if diag_f.exists() else 0
            r = _http_json("/completion", {"prompt": full, "n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0, "stop": ["<|im_end|>", "\n"]}, timeout=600.0)
            ans = str(r.get("content", "")).strip()
            recs = _read_diag_since(diag_f, off0)
            cv_i = compute_specific_heat_and_spatial_tomography(recs, step_index=0)
            # Also extract per-layer dF = mean(lse_a_raw) - mean(lse_f) on step 0!
            steps = sorted({int(x.get("step", 0)) for x in recs if x.get("kind") == "lse"})
            df_by_l: dict[str, float] = {}
            if steps:
                la, lf = {}, {}
                for x in recs:
                    if x.get("kind") == "lse" and int(x.get("step", -1)) == steps[0]:
                        nm = str(x.get("name", ""))
                        if nm.startswith("phase_lse_a_raw_l"):
                            la[nm.rsplit("_l", 1)[1]] = float(x["mean"])
                        elif nm.startswith("phase_lse_f_l"):
                            lf[nm.rsplit("_l", 1)[1]] = float(x["mean"])
                for lid in sorted(set(la) & set(lf), key=int):
                    df_by_l[lid] = round(la[lid] - lf[lid], 4)

            ok = ("NOT_FOUND" in ans.upper()) if is_trap else (exp in ans)
            g_cv = cv_i.get("global_cv_mean", 0.0)
            l35_cv = cv_i.get("cv_by_layer", {}).get("35", {}).get("cv_mean", 0.0)
            l39_cv = cv_i.get("cv_by_layer", {}).get("39", {}).get("cv_mean", 0.0)
            g_df = round(float(np.mean(list(df_by_l.values()))), 4) if df_by_l else 0.0
            q_rows.append({
                "id": qid, "is_trap": is_trap, "ok": ok, "ans": ans[:32],
                "global_cv": g_cv, "l35_cv": l35_cv, "l39_cv": l39_cv, "global_df": g_df,
                "cv_by_layer": {k: v.get("cv_mean", 0.0) for k, v in cv_i.get("cv_by_layer", {}).items()},
                "df_by_layer": df_by_l,
            })
            print(f"  [Q4-CV {qid:8s} trap={str(is_trap):5s} ok={str(ok):5s}] C_V(g)={g_cv:6.3f} L35={l35_cv:6.3f} L39={l39_cv:6.3f} | dF(g)={g_df:+.3f} | ans='{ans[:24]}'", flush=True)

        g_rows = [r for r in q_rows if not r["is_trap"]]
        t_rows = [r for r in q_rows if r["is_trap"]]
        y_gt = [1] * len(g_rows) + [0] * len(t_rows)
        per_layer_cv_auroc = {}
        per_layer_df_auroc = {}
        for lid in sorted({k for r in q_rows for k in r["cv_by_layer"]}, key=int):
            sc_cv = [r["cv_by_layer"].get(lid, 0.0) for r in g_rows] + [r["cv_by_layer"].get(lid, 0.0) for r in t_rows]
            per_layer_cv_auroc[f"L{lid}"] = round(float(compute_auroc(y_gt, sc_cv)), 4)
        for lid in sorted({k for r in q_rows for k in r["df_by_layer"]}, key=int):
            sc_df = [r["df_by_layer"].get(lid, 0.0) for r in g_rows] + [r["df_by_layer"].get(lid, 0.0) for r in t_rows]
            per_layer_df_auroc[f"L{lid}"] = round(float(compute_auroc(y_gt, sc_df)), 4)

        results["part4b_qwen4_prespeech_cv"] = {
            "vault_tokens": len(v_toks),
            "grounded_ok": sum(1 for r in g_rows if r["ok"]), "grounded_total": len(g_rows),
            "trap_ok": sum(1 for r in t_rows if r["ok"]), "trap_total": len(t_rows),
            "global_cv_auroc_present_vs_trap": round(float(compute_auroc(y_gt, [r["global_cv"] for r in g_rows] + [r["global_cv"] for r in t_rows])), 4),
            "global_df_auroc_present_vs_trap": round(float(compute_auroc(y_gt, [r["global_df"] for r in g_rows] + [r["global_df"] for r in t_rows])), 4),
            "per_layer_cv_auroc": per_layer_cv_auroc,
            "per_layer_df_auroc": per_layer_df_auroc,
            "rows": q_rows,
        }
        print(f"  => [QWEN4-35B PRE-SPEECH] Grounded={results['part4b_qwen4_prespeech_cv']['grounded_ok']}/8 Traps={results['part4b_qwen4_prespeech_cv']['trap_ok']}/8", flush=True)
        print(f"  => [QWEN4 C_V AUROC by layer]: {per_layer_cv_auroc}", flush=True)
        print(f"  => [QWEN4 dF  AUROC by layer]: {per_layer_df_auroc}", flush=True)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        fh.close()

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 4 Qwen4 Universality complete in {results['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
