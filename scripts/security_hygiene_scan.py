"""Ecosystem-wide security, secret, PII/path-leak, unsafe-code, and provenance audit.

Runs strictly on CPU (0 MB GPU VRAM) across phase-attn and all 5 Hugging Face
Phase-family staging repositories.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

# Enforce Exclusive-GPU Safety Law on Windows ROCm/Vulkan
for _v in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_v] = "-1"

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = ROOT.parent

HF_REPOS = {
    "PhaseGlimmer-30B": SCRATCH / "phase-glimmer" / "hf_repo",
    "PhaseGemma4-26B-A4B": SCRATCH / "phase-gemma4" / "hf_repo_26b",
    "PhaseGemma4-31B": SCRATCH / "phase-gemma4" / "hf_repo",
    "PhaseLFM3-1.7B-Zorai": SCRATCH / "phase-lfm3" / "hf_repo",
    "PhaseQwen4-35B-A3B": SCRATCH / "phase-qwen4" / "hf_repo",
}

TEXT_EXTS = {
    ".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".sh", ".ps1",
    ".bat", ".cmd", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".comp",
    ".patch", ".html", ".css", ".js", ".svg", ".cfg", ".ini", ".gitignore",
}

SKIP_DIRS = {
    ".git", "__pycache__", "target", "node_modules", ".pytest_cache",
    ".mypy_cache", ".venv", "venv", "dist", "build", ".cache",
}

SECRET_PATTERNS = [
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|gho_[A-Za-z0-9]{30,})\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("bearer_literal", re.compile(r"Authorization[\"']?\s*[:=]\s*[\"']Bearer\s+[A-Za-z0-9._\-]{20,}")),
]

HOST_PATH_PATTERNS = [
    ("win_user_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+", re.IGNORECASE)),
    ("win_user_fwd", re.compile(r"[A-Za-z]:/Users/[A-Za-z0-9._-]+", re.IGNORECASE)),
]

UNSAFE_CODE_PATTERNS = [
    ("pickle_load", re.compile(r"\bpickle\.loads?\s*\(")),
    ("yaml_unsafe_load", re.compile(r"\byaml\.load\s*\((?![^)]*Loader\s*=\s*yaml\.SafeLoader)")),
    ("shell_true", re.compile(r"\bshell\s*=\s*True\b")),
    ("eval_call", re.compile(r"(?<![.\w])eval\s*\(")),
    ("bind_all_ifaces", re.compile(r"[\"']0\.0\.0\.0[\"']")),
]

AI_DASH_TOKENS = ("\u2014", "\u2013", "&mdash;", "&ndash;")


def iter_files(base: Path) -> list[Path]:
    out: list[Path] = []
    if not base.exists():
        return out
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() in TEXT_EXTS or fn in {"LICENSE", "Dockerfile", "Makefile"}:
                # Skip huge raw json run logs (> 2 MB) for pattern scans
                try:
                    if p.stat().st_size > 2_000_000 and p.suffix.lower() != ".patch":
                        continue
                except OSError:
                    continue
                out.append(p)
    return out


def scan_repo(name: str, base: Path, check_host_paths_all: bool = False) -> dict[str, Any]:
    findings: dict[str, list[dict[str, Any]]] = {
        "secrets": [],
        "host_paths_public": [],
        "host_paths_internal": [],
        "unsafe_code": [],
        "ai_dashes": [],
        "env_files": [],
    }
    if not base.exists():
        return {"name": name, "exists": False, "findings": findings}

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn == ".env" or fn.startswith(".env."):
                findings["env_files"].append({"file": str(Path(dirpath) / fn)})

    files = iter_files(base)
    for fp in files:
        rel = str(fp.relative_to(base)).replace("\\", "/")
        if rel == "scripts/security_hygiene_scan.py":
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        is_public_doc_or_shipped = (
            check_host_paths_all
            or rel in {"README.md", "llamacpp/README.md", "docs/CLAIMS_AND_SCOPE.md"}
            or rel.startswith("docs/")
            or rel.startswith("llamacpp/")
            or rel.startswith("python/")
            or rel.startswith("rust/")
            or rel.startswith("paper/")
        )

        # Secrets check on EVERY file
        for pat_name, rx in SECRET_PATTERNS:
            for m in rx.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                findings["secrets"].append({
                    "file": rel,
                    "line": line_no,
                    "kind": pat_name,
                    "snippet": m.group(0)[:12] + "...",
                })

        # Host path leak check
        for pat_name, rx in HOST_PATH_PATTERNS:
            matches = list(rx.finditer(text))
            if matches:
                first_line = text.count("\n", 0, matches[0].start()) + 1
                rec = {
                    "file": rel,
                    "line": first_line,
                    "count": len(matches),
                    "kind": pat_name,
                }
                if is_public_doc_or_shipped:
                    findings["host_paths_public"].append(rec)
                else:
                    findings["host_paths_internal"].append(rec)

        # Unsafe code check on Python / shell scripts
        if fp.suffix.lower() in {".py", ".sh", ".ps1"}:
            for pat_name, rx in UNSAFE_CODE_PATTERNS:
                for m in rx.finditer(text):
                    line_no = text.count("\n", 0, m.start()) + 1
                    line_txt = text.splitlines()[line_no - 1].strip() if line_no <= len(text.splitlines()) else ""
                    # Skip commented-out lines
                    if line_txt.startswith("#"):
                        continue
                    findings["unsafe_code"].append({
                        "file": rel,
                        "line": line_no,
                        "kind": pat_name,
                        "text": line_txt[:120],
                    })

        # AI dash check on shipped docs, code, patches, and READMEs
        if is_public_doc_or_shipped or rel.endswith("receipt.json"):
            for tok in AI_DASH_TOKENS:
                if tok in text:
                    cnt = text.count(tok)
                    findings["ai_dashes"].append({"file": rel, "token": repr(tok), "count": cnt})

    return {
        "name": name,
        "exists": True,
        "files_scanned": len(files),
        "findings": findings,
    }


def verify_receipts_python_and_rust() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "python"))
    from phase_attn.receipts import verify_receipt

    receipts = sorted((ROOT / "benchmarks").glob("*receipt.json"))
    rust_bin = ROOT / "rust" / "target" / "release" / "phaseattn-gpu.exe"
    py_ok = 0
    rust_ok = 0
    failures: list[str] = []

    for r in receipts:
        try:
            data = json.loads(r.read_text(encoding="utf-8"))
            if verify_receipt(data):
                py_ok += 1
            else:
                failures.append(f"PY_MISMATCH:{r.name}")
        except Exception as exc:
            failures.append(f"PY_ERR:{r.name}:{exc}")

        if rust_bin.exists():
            proc = subprocess.run(
                [str(rust_bin), "verify-receipt", str(r)],
                capture_output=True,
                text=True,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            if proc.returncode == 0 and "[VALID]" in (proc.stdout + proc.stderr):
                rust_ok += 1
            else:
                failures.append(f"RUST_FAIL:{r.name}:{(proc.stdout + proc.stderr).strip()[:80]}")

    return {
        "total": len(receipts),
        "python_valid": py_ok,
        "rust_valid": rust_ok,
        "rust_bin_present": rust_bin.exists(),
        "failures": failures,
    }


def verify_hf_manifests() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, base in HF_REPOS.items():
        mf = base / "MANIFEST_SHA256.json"
        if not mf.exists():
            out[name] = {"manifest_exists": False}
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            entries = data.get("files", data) if isinstance(data, dict) else {}
            if isinstance(entries, dict):
                missing = []
                for k in entries.keys():
                    if k in {"generated_at", "repo", "version", "notes", "sha256"}:
                        continue
                    p = base / k
                    if not p.exists():
                        missing.append(k)
                out[name] = {
                    "manifest_exists": True,
                    "entry_count": len(entries),
                    "missing_files": missing[:10],
                }
            else:
                out[name] = {"manifest_exists": True, "format": type(entries).__name__}
        except Exception as exc:
            out[name] = {"manifest_exists": True, "error": str(exc)}
    return out


def main() -> int:
    report: dict[str, Any] = {
        "phase_attn": scan_repo("phase-attn", ROOT, check_host_paths_all=False),
        "hf_repos": {
            name: scan_repo(name, path, check_host_paths_all=True)
            for name, path in HF_REPOS.items()
        },
        "receipts": verify_receipts_python_and_rust(),
        "hf_manifests": verify_hf_manifests(),
    }

    # Print crisp human-readable summary
    print("=== PHASE-ATTN SECURITY & HYGIENE AUDIT ===")
    pa = report["phase_attn"]
    print(f"phase-attn ({pa['files_scanned']} files):")
    for k, v in pa["findings"].items():
        print(f"  {k}: {len(v)}")
        for item in v[:8]:
            print(f"    - {item}")

    print("\n=== HF REPOS AUDIT ===")
    for name, rep in report["hf_repos"].items():
        f = rep["findings"]
        counts = ", ".join(f"{k}={len(v)}" for k, v in f.items() if v)
        print(f"  {name} ({rep.get('files_scanned', 0)} files): {counts or 'CLEAN'}")
        for k in ("secrets", "host_paths_public", "unsafe_code", "ai_dashes", "env_files"):
            for item in f[k][:5]:
                print(f"    [{k}] {item}")

    print("\n=== RECEIPTS PROVENANCE ===")
    r = report["receipts"]
    print(f"  Total={r['total']} PythonValid={r['python_valid']} RustValid={r['rust_valid']} Failures={r['failures']}")

    print("\n=== HF MANIFESTS ===")
    for name, m in report["hf_manifests"].items():
        print(f"  {name}: {m}")

    if "--json" in sys.argv:
        out_path = ROOT / "benchmarks" / "v16_runs" / "phase1_security_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report: {out_path}")

    # Hard fail on secrets, env_files, or receipt failures
    hard_fail = bool(
        pa["findings"]["secrets"]
        or pa["findings"]["env_files"]
        or r["python_valid"] != r["total"]
        or (r["rust_bin_present"] and r["rust_valid"] != r["total"])
        or any(
            rep["findings"]["secrets"] or rep["findings"]["env_files"]
            for rep in report["hf_repos"].values()
        )
    )
    return 1 if hard_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
