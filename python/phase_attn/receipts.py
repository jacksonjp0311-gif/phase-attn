"""Cross-language canonical SHA-256 hardware and model-evaluation receipt verification."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def canonical_payload_bytes(receipt: dict[str, Any]) -> bytes:
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def canonical_receipt_hash(receipt: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_payload_bytes(receipt)).hexdigest()


def seal_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    out = dict(receipt)
    out.pop("receipt_sha256", None)
    out["receipt_sha256"] = canonical_receipt_hash(out)
    return out


def verify_receipt(receipt: dict[str, Any]) -> tuple[bool, str, str]:
    claimed = str(receipt.get("receipt_sha256", ""))
    computed = canonical_receipt_hash(receipt)
    return (claimed == computed and len(claimed) == 64), claimed, computed


def cli_verify(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("Usage: phase-attn-verify <receipt.json> [...]")
        return 2
    all_ok = True
    for raw in args:
        p = Path(raw)
        data = json.loads(p.read_text(encoding="utf-8"))
        ok, claimed, computed = verify_receipt(data)
        status = "VALID" if ok else "INVALID"
        print(f"[{status}] {p.name} sha256={computed[:16]}...")
        if not ok:
            print(f"  claimed : {claimed}")
            print(f"  computed: {computed}")
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(cli_verify())
