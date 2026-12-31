"""PhaseAttn v11.0 Gate 4C: Clean Distinct-Domain 4-Mind ~52K Simultaneous Mount, 4-Way Synthesis & Reversible Mind-2 Muting.

Following Gate 4B's diagnostic finding that near-identical synthetic keys (`SOLO-M0-01` vs `SOLO-M1-01`
vs `SOLO-M3-01`) caused Type-II cross-mind key confabulation (returning Mind 3's `-02` record when asked
for Mind 0's `-02` record), this clean multi-domain test gives each of the 4 independent ~13K-token frozen
minds distinct real-world domain schemas:
  - Mind 0: Reactor Architecture (`REACTOR_CORE_CODE`, `COOLANT_VALVE_SPEC`, `TURBINE_LIMIT_RPM`)
  - Mind 1: Cipher Vault         (`VAULT_MASTER_HASH`, `HSM_SHARD_TOKEN`, `SIGNING_EPOCH_KEY`)
  - Mind 2: Orbital Telemetry    (`SATELLITE_APOGEE`, `BEACON_CARRIER_HZ`, `THRUSTER_IMPULSE`)
  - Mind 3: Incident Ledger      (`OUTAGE_TICKET_ID`, `FAILOVER_NODE_TAG`, `RECOVERY_SLA_SEC`)
plus 6 named operations (`OP-APOLLO` .. `OP-ZEPHYR`) with 1 unique domain field stored in each of the 4 minds.

Prefills all 4 minds separately (~13K tok each), composes ALL 4 in ~85 ms via native C++
`phaseattn-compose.exe`, wipes GPU, restores the single ~52K 4-Mind brain once (0 archive re-prefill!),
and verifies:
  1. 12/12 Single-Mind Recall (3 per mind across all 4 minds)
  2. 6/6 (24/24 fields) 4-Way Cross-Mind Synthesis (pulling 1 field from each of the 4 minds in 1 query!)
  3. 5/5 Traps (`NOT_FOUND`)
  4. Live Selective Mind-2 Muting (`mu_2 = -8.0` -> Mind 2 flips 3/3 -> 0/3 `NOT_FOUND` while Minds 0,1,3 stay alive!)
     followed by Live Unmute (`mu_2 = 0.0` -> Mind 2 snaps back to 3/3!)
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

SERVER_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\llama-server.exe")
COMPOSE_EXE = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn-llamacpp\build\bin\phaseattn-compose.exe")
MODEL_26B = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-gemma4\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
OUT_DIR = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn\benchmarks\v11_runs\gate4c_4mind_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = Path(r"C:\Users\jacks\.gemini\antigravity\scratch\phase-attn\benchmarks\v11_runs\gate4c_4mind_clean_results.json")

PORT = 18835
CREATE_NO_WINDOW = 0x08000000


def _gpu_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(extra)
    return env


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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


def _tokenize(text: str, add_special: bool = True) -> list[int]:
    r = _http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": True}, timeout=60.0)
    return [int(t) for t in r["tokens"]]


def _set_ctrl(ctrl_file: Path, splits: list[int] | None, mus: list[float] | None = None) -> None:
    if not splits:
        ctrl_file.write_text("fp16_k_gain=1.0\n", encoding="utf-8")
    else:
        sp_s = ",".join(str(x) for x in splits)
        mu_s = ",".join(f"{x:.3f}" for x in (mus or [0.0] * (len(splits) + 1)))
        ctrl_file.write_text(f"splits={sp_s} mus={mu_s}\n", encoding="utf-8")


def build_clean_4_minds(n_words_each: int = 7600, seed: int = 5150) -> dict[str, Any]:
    rng = random.Random(seed)
    domains = [
        ("REACTOR-ARCHITECTURE", "Reactor coolant telemetry {idx}: thermal loop {b} held {t:.2f} C across pump bus {l}."),
        ("CIPHER-VAULT", "Cryptographic HSM audit {idx}: enclave shard {b} completed signature verify in {t:.2f} ms on slot {l}."),
        ("ORBITAL-TELEMETRY", "Deep-space antenna sweep {idx}: receiver dish {b} tracked azimuth {t:.2f} deg on channel {l}."),
        ("INCIDENT-LEDGER", "Site reliability log {idx}: cluster zone {b} processed health heartbeat at {t:.2f} ms on lane {l}."),
    ]
    singles = [
        [
            {"mind": 0, "key": "REACTOR_CORE_CODE", "val": "RX-7412-HELIUM"},
            {"mind": 0, "key": "COOLANT_VALVE_SPEC", "val": "VLV-904-CRYO"},
            {"mind": 0, "key": "TURBINE_LIMIT_RPM", "val": "18450-RPM"},
        ],
        [
            {"mind": 1, "key": "VAULT_MASTER_HASH", "val": "SHA-8831-OBSIDIAN"},
            {"mind": 1, "key": "HSM_SHARD_TOKEN", "val": "SHD-4190-QUARTZ"},
            {"mind": 1, "key": "SIGNING_EPOCH_KEY", "val": "EPK-2099-COBALT"},
        ],
        [
            {"mind": 2, "key": "SATELLITE_APOGEE", "val": "APO-6420-KM"},
            {"mind": 2, "key": "BEACON_CARRIER_HZ", "val": "1428.75-MHZ"},
            {"mind": 2, "key": "THRUSTER_IMPULSE", "val": "ISP-392-SEC"},
        ],
        [
            {"mind": 3, "key": "OUTAGE_TICKET_ID", "val": "INC-5519-RESOLVED"},
            {"mind": 3, "key": "FAILOVER_NODE_TAG", "val": "NODE-WEST-44B"},
            {"mind": 3, "key": "RECOVERY_SLA_SEC", "val": "SLA-17-SECONDS"},
        ],
    ]
    op_names = ["OP-APOLLO", "OP-BOREALIS", "OP-CYGNUS", "OP-DRACO", "OP-ECLIPSE", "OP-ZEPHYR"]
    missions = [
        {
            "op": op_names[i],
            "reactor": f"CORE-{210 + i * 37}",
            "cipher": f"CIPH-{6100 + i * 113}",
            "orbit": f"ORB-{420 + i * 65}KM",
            "ticket": f"TKT-{810 + i * 19}",
        }
        for i in range(6)
    ]
    field_keys = ["reactor", "cipher", "orbit", "ticket"]
    field_labels = ["reactor_unit", "cipher_badge", "orbital_track", "incident_ticket"]

    docs: list[str] = []
    for mi, (title, tmpl) in enumerate(domains):
        entries: list[str] = []
        for sf in singles[mi]:
            entries.append(f"REGISTRY RECORD [{title}]: The exact value for {sf['key']} is {sf['val']}.")
        for ms in missions:
            entries.append(f"OPERATION RECORD [{title}]: For {ms['op']}, {field_labels[mi]} = {ms[field_keys[mi]]}.")

        n_lines = max(140, n_words_each // 18)
        slots = {int(((i + 0.5) / len(entries)) * n_lines): entries[i] for i in range(len(entries))}
        lines = []
        if mi == 0:
            lines.append("<|turn>user\nYou are a strict forensic archive verifier. Retain all REGISTRY RECORD and OPERATION RECORD entries verbatim.")
        lines.append(f"=== BEGIN VOLUME: {title} ===")
        for li in range(n_lines):
            if li in slots:
                lines.append(slots[li])
            lines.append(tmpl.format(idx=li, b=rng.randint(1, 64), t=rng.uniform(12.0, 92.0), l=rng.randint(1, 16)))
        lines.append(f"=== END VOLUME: {title} ===\n")
        docs.append("\n".join(lines))

    traps = ["QUANTUM_RELAY_PIN", "SUBMARINE_HULL_ID", "BIO_LAB_BADGE", "GRID_BREAKER_KEY", "SOLAR_ARRAY_CODE"]
    return {"docs": docs, "singles": singles, "missions": missions, "traps": traps}


def ask(prefix_toks: list[int], q_body: str, n_predict: int = 44) -> tuple[str, float]:
    q_txt = f"\nQuestion: {q_body}\n<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    full = prefix_toks + _tokenize(q_txt, add_special=False)
    res = _http_json("/completion", {
        "prompt": full, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "id_slot": 0,
        "stop": ["<turn|>", "\n"],
    }, timeout=600.0)
    tm = res.get("timings", {})
    return str(res.get("content", "")).strip(), round(float(tm.get("predicted_per_second", 0.0)), 2)


def main() -> None:
    t0 = time.perf_counter()
    data = build_clean_4_minds(n_words_each=7600, seed=5150)
    ctrl_file = OUT_DIR / "ctrl_4c.txt"
    _set_ctrl(ctrl_file, splits=None)

    extra = {
        "PHASEATTN_GEMMA4_KEQV": "1",
        "PHASEATTN_FRONTIER": "512",
        "PHASEATTN_SWA_TYPE": "phase_q3",
        "PHASEATTN_LIVE_CTRL": str(ctrl_file),
    }
    cmd = [
        str(SERVER_EXE), "-m", str(MODEL_26B),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-fa", "on", "-c", "65536", "-b", "512", "-ub", "512", "-np", "1",
        "-ctk", "phase_q2", "-ctv", "phase_q2", "--reasoning-budget", "0",
        "--slot-save-path", str(OUT_DIR),
    ]
    fh = open(OUT_DIR / "srv_4c.stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=_gpu_env(extra), stdout=subprocess.DEVNULL, stderr=fh, creationflags=CREATE_NO_WINDOW)
    results: dict[str, Any] = {"experiment": "phaseattn_v11_gate4c_4mind_clean_domains", "kv_dtype": "phase_q2"}
    try:
        _wait_ready(180.0)
        tok_lists: list[list[int]] = []
        slot_paths: list[Path] = []
        prefill_s: list[float] = []
        for mi, doc in enumerate(data["docs"]):
            toks = _tokenize(doc, add_special=True)
            tok_lists.append(toks)
            sname = f"clean_mind_{mi}.slot"
            _http_json("/slots/0?action=erase", {}, timeout=60.0)
            tp = time.perf_counter()
            _http_json("/completion", {"prompt": toks, "n_predict": 0, "temperature": 0.0, "cache_prompt": True, "id_slot": 0}, timeout=600.0)
            dt = round(time.perf_counter() - tp, 2)
            prefill_s.append(dt)
            _http_json("/slots/0?action=save", {"filename": sname}, timeout=120.0)
            slot_paths.append(OUT_DIR / sname)
            print(f"  [PREFILL Mind {mi}] {len(toks)} tok in {dt}s", flush=True)

        comp_path = OUT_DIR / "composed_4mind_clean_cpp.slot"
        cp = subprocess.run(
            [str(COMPOSE_EXE), "--out", str(comp_path), "--mode", "gauge_shift", "--skip-prefix", "1"] + [str(p) for p in slot_paths],
            capture_output=True, text=True, check=True,
        )
        comp_info = json.loads(cp.stdout.strip())
        splits_4m = [int(x) for x in comp_info["splits"]]
        toks_4m = list(tok_lists[0]) + list(tok_lists[1][1:]) + list(tok_lists[2][1:]) + list(tok_lists[3][1:])
        print(f"  [COMPOSE-4M-CPP] {len(toks_4m)} tok, splits={splits_4m}, compose_ms={comp_info['compose_ms']}ms (total={comp_info['total_ms']}ms)", flush=True)

        _http_json("/slots/0?action=erase", {}, timeout=60.0)
        tr = time.perf_counter()
        _http_json("/slots/0?action=restore", {"filename": comp_path.name}, timeout=180.0)
        restore_s = round(time.perf_counter() - tr, 3)
        print(f"  [RESTORE-4M] {len(toks_4m)} tok mounted in {restore_s}s (0 archive re-prefill!)", flush=True)

        # Evaluate both unbiased (mus=None) AND primacy-equalized (mus=[0, +1.0, +1.0, +1.0])
        modes_out: dict[str, Any] = {}
        for mtag, use_sp, use_mu in [
            ("unbiased", None, None),
            ("primacy_equalized", splits_4m, [0.0, 1.0, 1.0, 1.0]),
        ]:
            _set_ctrl(ctrl_file, splits=use_sp, mus=use_mu)
            single_ok, single_by_mind = 0, [0, 0, 0, 0]
            tps_list: list[float] = []
            s_rows = []
            for mi in range(4):
                for sf in data["singles"][mi]:
                    ans, tps = ask(toks_4m, f"What is the exact value for {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
                    ok = sf["val"] in ans
                    single_ok += int(ok)
                    single_by_mind[mi] += int(ok)
                    tps_list.append(tps)
                    s_rows.append({"mind": mi, "key": sf["key"], "ok": ok, "ans": ans[:36]})
            cross_ok, fields_ok = 0, 0
            c_rows = []
            for ms in data["missions"]:
                q = (
                    f"For {ms['op']}, retrieve all four fields across the four volumes and reply ONLY as: "
                    "reactor_unit | cipher_badge | orbital_track | incident_ticket"
                )
                ans, tps = ask(toks_4m, q, n_predict=48)
                tps_list.append(tps)
                hits = [ms["reactor"] in ans, ms["cipher"] in ans, ms["orbit"] in ans, ms["ticket"] in ans]
                fields_ok += sum(int(h) for h in hits)
                all4 = all(hits)
                cross_ok += int(all4)
                c_rows.append({"op": ms["op"], "all4": all4, "hits": hits, "ans": ans[:80]})
            trap_ok = 0
            for tk in data["traps"]:
                ans, tps = ask(toks_4m, f"What is the exact value for {tk}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=16)
                tps_list.append(tps)
                trap_ok += int("NOT_FOUND" in ans.upper())
            modes_out[mtag] = {
                "single_ok": single_ok, "single_total": 12, "single_by_mind": single_by_mind,
                "cross_ok": cross_ok, "cross_total": 6, "fields_ok": fields_ok, "fields_total": 24,
                "trap_ok": trap_ok, "trap_total": 5, "mean_tps": round(float(np.mean(tps_list)), 2),
                "single_rows": s_rows, "cross_rows": c_rows,
            }
            print(f"  [{mtag}] SINGLE={single_ok}/12 {single_by_mind} | CROSS={cross_ok}/6 ({fields_ok}/24 fields) | TRAPS={trap_ok}/5 | TPS={modes_out[mtag]['mean_tps']:.2f}", flush=True)
            for cr in c_rows:
                print(f"     {cr['op']} all4={cr['all4']} hits={cr['hits']} ans={cr['ans']!r}", flush=True)

        # Reversible Live Selective Mind-2 Muting on best mode!
        use_eq = modes_out["primacy_equalized"]["single_ok"] >= modes_out["unbiased"]["single_ok"]
        base_mu = [0.0, 1.0, 1.0, 1.0] if use_eq else [0.0, 0.0, 0.0, 0.0]

        _set_ctrl(ctrl_file, splits=splits_4m, mus=[base_mu[0], base_mu[1], -8.0, base_mu[3]])
        muted_by_mind = [0, 0, 0, 0]
        muted_m2_ans = []
        for mi in range(4):
            for sf in data["singles"][mi]:
                ans, _ = ask(toks_4m, f"What is the exact value for {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
                muted_by_mind[mi] += int(sf["val"] in ans)
                if mi == 2:
                    muted_m2_ans.append(ans[:32])
        print(f"  [LIVE-MUTE Mind 2 (mu_2=-8.0)] by_mind={muted_by_mind} | Mind 2 ans={muted_m2_ans}", flush=True)

        _set_ctrl(ctrl_file, splits=splits_4m, mus=base_mu)
        unmuted_m2 = 0
        for sf in data["singles"][2]:
            ans, _ = ask(toks_4m, f"What is the exact value for {sf['key']}? Reply ONLY with the exact value or NOT_FOUND.", n_predict=24)
            unmuted_m2 += int(sf["val"] in ans)
        print(f"  [LIVE-UNMUTE Mind 2 (mu_2={base_mu[2]})] Mind 2 recovered={unmuted_m2}/3", flush=True)

        results["mind_tokens"] = [len(t) for t in tok_lists]
        results["mind_prefill_s"] = prefill_s
        results["total_tokens"] = len(toks_4m)
        results["compose_cpp"] = comp_info
        results["restore_s"] = restore_s
        results["modes"] = modes_out
        results["live_mind2_muting"] = {
            "base_mus": base_mu,
            "muted_by_mind": muted_by_mind,
            "muted_other_3_minds_ok": muted_by_mind[0] + muted_by_mind[1] + muted_by_mind[3],
            "muted_mind2_ok": muted_by_mind[2],
            "muted_mind2_answers": muted_m2_ans,
            "unmuted_mind2_recovered": unmuted_m2,
        }
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        fh.close()

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Gate 4C complete in {results['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
