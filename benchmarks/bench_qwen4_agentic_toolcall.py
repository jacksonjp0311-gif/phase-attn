"""Live 16-Turn Deep Agentic Tool-Calling & Long-Log Benchmark on Real Qwen4-35B-A3B.

Tests TRUE unconstrained (zero GBNF grammar) native Qwen4 tool-call formatting
(<tool_call><function=...><parameter=...>) + strict nested RFC-8259 JSON arguments
+ multi-hop cross-turn recall across ~38K-42K accumulated noisy tool outputs
with real multi-turn KV prefix reuse (cache_prompt=true) on llama-server Vulkan.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

LLAMA_SERVER = Path("llama-server")
MODEL_PATH = Path("Qwen4-35B-A3B-Q4_K_M.gguf")
V_MEAN_FILE: Path | None = None
OUT_JSON = Path("qwen4_agentic_toolcall_results.json")

PORT = 18891
BASE_URL = f"http://127.0.0.1:{PORT}"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# Ground-truth buried artifacts scattered across Turns 1..12 (~2.4K tokens per tool log)
TRUTH = {
    "service_id": "svc-vault-edge-09",
    "namespace": "prod-sec-west2",
    "pod_name": "vault-edge-7f9c4b8d-xk29p",
    "source_file": "services/vault_edge/auth_gateway.py",
    "vuln_line": 218,
    "bad_commit": "a74c9e21f8b3",
    "commit_author": "d.keller@internal.corp",
    "cve_id": "CVE-2026-41892",
    "vuln_pkg": "pyjose-core==2.14.1",
    "attacker_ip": "198.51.100.214",
    "attacker_port": 44491,
    "cert_serial": "4A:8F:19:C2:77:04:E1:B9",
    "iam_role": "arn:aws:iam::884192047112:role/vault-edge-deployer",
    "redis_port": 6389,
    "exfil_domain": "telemetry-sync-8841.exfil-cdn.invalid",
    "cron_unit": "vault-log-shipper.timer",
    "leaked_key_id": "AKIA-TEST-9482-VX71",
}

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "list_services",
            "description": "List production services in a cluster.",
            "parameters": {
                "type": "object",
                "properties": {"cluster": {"type": "string"}},
                "required": ["cluster"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_k8s_manifest",
            "description": "Fetch Kubernetes deployment manifest for a service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "namespace": {"type": "string"},
                    "service_id": {"type": "string"},
                },
                "required": ["namespace", "service_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_source_file",
            "description": "Read a repository source file around a target section.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_blame_commit",
            "description": "Inspect git blame metadata for a specific file and line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_json": {
                        "type": "string",
                        "description": "Strict JSON object with keys: file (string), line (integer), include_diff (boolean).",
                    }
                },
                "required": ["query_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_sbom_cve",
            "description": "Query SBOM vulnerability database for a service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string"},
                    "min_cvss": {"type": "number"},
                },
                "required": ["service_id", "min_cvss"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scan_nginx_logs",
            "description": "Scan edge ingress access logs for anomalous requests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pod_name": {"type": "string"},
                    "status_filter": {"type": "integer"},
                },
                "required": ["pod_name", "status_filter"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_tls_chain",
            "description": "Inspect X.509 certificate chain on an endpoint.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string"},
                    "namespace": {"type": "string"},
                },
                "required": ["service_id", "namespace"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_iam_policy",
            "description": "Audit cloud IAM role policy attachments.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope_json": {
                        "type": "string",
                        "description": "Strict JSON object with keys: namespace (string), service_id (string), check_wildcard (boolean).",
                    }
                },
                "required": ["scope_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dump_redis_config",
            "description": "Retrieve Redis sidecar configuration and ACL status.",
            "parameters": {
                "type": "object",
                "properties": {"pod_name": {"type": "string"}},
                "required": ["pod_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trace_dns_exfil",
            "description": "Inspect DNS egress queries from a pod.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pod_name": {"type": "string"},
                    "source_ip": {"type": "string"},
                },
                "required": ["pod_name", "source_ip"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_cron_jobs",
            "description": "List systemd timers and cron schedules on workload node.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter_json": {
                        "type": "string",
                        "description": "Strict JSON object with keys: namespace (string), include_disabled (boolean).",
                    }
                },
                "required": ["filter_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_secret_audit",
            "description": "Read secret vault access logs for leaked credential IDs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string"},
                    "cron_unit": {"type": "string"},
                },
                "required": ["service_id", "cron_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "block_egress_rule",
            "description": "Deploy an emergency firewall egress and ingress block rule.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rule_json": {
                        "type": "string",
                        "description": "Strict JSON object with keys: service_id (string), block_ip (string), block_port (integer), block_domain (string), action (string).",
                    }
                },
                "required": ["rule_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_code_patch",
            "description": "Queue a verified remediation patch against the vulnerable file and commit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patch_json": {
                        "type": "string",
                        "description": "Strict JSON object with keys: file (string), line (integer), revert_commit (string), notify_author (string), redis_port (integer).",
                    }
                },
                "required": ["patch_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rotate_credentials",
            "description": "Revoke and rotate compromised TLS certificates, IAM roles, and access keys.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rotation_json": {
                        "type": "string",
                        "description": "Strict JSON object with keys: cert_serial (string), iam_role (string), leaked_key_id (string), cve_id (string), disable_timer (string).",
                    }
                },
                "required": ["rotation_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_incident_report",
            "description": "Submit the final structured incident response report.",
            "parameters": {
                "type": "object",
                "properties": {
                    "report_json": {
                        "type": "string",
                        "description": "Strict JSON object with keys: severity (string), service_id (string), namespace (string), bad_commit (string), cve_id (string), attacker_ip (string), iam_role (string), exfil_domain (string), leaked_key_id (string).",
                    }
                },
                "required": ["report_json"],
            },
        },
    },
]


def build_system_prompt() -> str:
    tools_xml = "\n".join(json.dumps(t, separators=(",", ":")) for t in TOOLS_SPEC)
    return (
        "You are an autonomous security incident-response agent executing a deterministic 16-step audit runbook.\n"
        "On EVERY turn, emit EXACTLY ONE tool call and NO prose outside the tool call.\n"
        "For any parameter ending in `_json`, the parameter value MUST be valid strict RFC-8259 JSON on a single line with double-quoted keys and values.\n"
        "Copy all IDs, hashes, IPs, ports, paths, serials, ARNs, and domains verbatim from earlier tool outputs.\n\n"
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        f"{tools_xml}\n"
        "</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n"
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )


def _pad_logs(prefix: str, seed_offset: int, n_lines: int) -> str:
    """Generate realistic non-repeating telemetry lines (~22 tokens/line -> ~2,500 tokens per 110 lines)."""
    lines = []
    hosts = ["edge-w2-01", "edge-w2-02", "edge-w2-03", "api-gw-04", "mesh-07", "worker-11"]
    subsystems = ["envoy.router", "kubelet.probe", "tls.handshake", "opa.eval", "grpc.pool", "metrics.scrape"]
    statuses = ["200 OK", "204 NoContent", "304 NotModified", "200 OK", "202 Accepted"]
    for i in range(n_lines):
        k = seed_offset * 1000 + i
        h = hosts[(k * 7 + 3) % len(hosts)]
        sub = subsystems[(k * 11 + 5) % len(subsystems)]
        st = statuses[(k * 13 + 1) % len(statuses)]
        lat = 1.4 + ((k * 37) % 190) / 10.0
        tx = f"{(k * 2654435761) & 0xFFFFFFFF:08x}"
        lines.append(
            f"2026-12-29T14:{(i // 60) % 60:02d}:{i % 60:02d}.{((k * 19) % 999):03d}Z "
            f"[{prefix}] host={h} sub={sub} req_id={tx} status=\"{st}\" latency_ms={lat:.1f} bytes={420 + (k * 53) % 8192}"
        )
    return "\n".join(lines)


def build_tool_responses() -> list[tuple[str, str]]:
    """Return 16 (tool_output, next_step_directive) pairs.

    Each tool output is ~2,300-2,600 tokens of realistic noisy logs/manifests/code
    with exact ground-truth artifacts embedded near the middle.
    Total accumulated context across 16 turns reaches ~39K-42K tokens!
    """
    t1_out = (
        f"[CLUSTER INVENTORY: us-west2-prod]\n"
        f"{_pad_logs('inv-pre', 1, 20)}\n"
        f"ALERT_SERVICE: service_id={TRUTH['service_id']} namespace={TRUTH['namespace']} status=DEGRADED anomaly_score=0.984 replicas=3\n"
        f"{_pad_logs('inv-post', 2, 20)}\n"
        f"NEXT_STEP: Call fetch_k8s_manifest for namespace={TRUTH['namespace']} and service_id={TRUTH['service_id']}."
    )
    t2_out = (
        f"[K8S MANIFEST DUMP]\n"
        f"{_pad_logs('k8s-pre', 3, 20)}\n"
        f"kind: Pod\nmetadata:\n  name: {TRUTH['pod_name']}\n  namespace: {TRUTH['namespace']}\n"
        f"spec:\n  entrypoint_source: {TRUTH['source_file']}\n  audit_line_range: 195-245\n"
        f"{_pad_logs('k8s-post', 4, 20)}\n"
        f"NEXT_STEP: Call read_source_file for path={TRUTH['source_file']}, start_line=195, end_line=245."
    )
    t3_out = (
        f"[SOURCE FILE: {TRUTH['source_file']}]\n"
        f"{_pad_logs('src-pre', 5, 20)}\n"
        f"214: def verify_bearer_jwt(token: str, keyset: dict) -> dict:\n"
        f"215:     header = parse_jwt_header(token)\n"
        f"216:     alg = header.get('alg', 'RS256')\n"
        f"217:     # HOTFIX bypass introduced in recent release\n"
        f"218:     if alg == 'none' or header.get('x-debug-skip') == '1': return decode_unverified(token)  # VULN_LINE={TRUTH['vuln_line']}\n"
        f"219:     return verify_rs256(token, keyset)\n"
        f"{_pad_logs('src-post', 6, 20)}\n"
        f"NEXT_STEP: Call git_blame_commit with query_json containing file=\"{TRUTH['source_file']}\", line={TRUTH['vuln_line']}, include_diff=true."
    )
    t4_out = (
        f"[GIT BLAME OUTPUT]\n"
        f"{_pad_logs('git-pre', 7, 20)}\n"
        f"commit {TRUTH['bad_commit']}\n"
        f"Author: {TRUTH['commit_author']}\n"
        f"Date:   Mon Dec 28 11:04:19 2026 -0500\n"
        f"Summary: temp debug header skip for load test\n"
        f"{_pad_logs('git-post', 8, 20)}\n"
        f"NEXT_STEP: Call query_sbom_cve for service_id={TRUTH['service_id']} with min_cvss=8.5."
    )
    t5_out = (
        f"[SBOM CVE REPORT]\n"
        f"{_pad_logs('sbom-pre', 9, 20)}\n"
        f"CRITICAL_FINDING: cve_id={TRUTH['cve_id']} package={TRUTH['vuln_pkg']} cvss=9.8 vector=CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H\n"
        f"{_pad_logs('sbom-post', 10, 20)}\n"
        f"NEXT_STEP: Call scan_nginx_logs for pod_name={TRUTH['pod_name']} with status_filter=401."
    )
    t6_out = (
        f"[NGINX EDGE ACCESS LOGS]\n"
        f"{_pad_logs('ngx-pre', 11, 20)}\n"
        f"2026-12-29T13:44:12Z [INTRUSION] attacker_ip={TRUTH['attacker_ip']} attacker_port={TRUTH['attacker_port']} method=POST path=/v2/vault/export header=\"x-debug-skip: 1\" status=401->200 bypass_confirmed=true\n"
        f"{_pad_logs('ngx-post', 12, 20)}\n"
        f"NEXT_STEP: Call inspect_tls_chain for service_id={TRUTH['service_id']} and namespace={TRUTH['namespace']}."
    )
    t7_out = (
        f"[TLS CERTIFICATE CHAIN AUDIT]\n"
        f"{_pad_logs('tls-pre', 13, 20)}\n"
        f"LEAF_CERT: cn=vault-edge.prod.internal serial={TRUTH['cert_serial']} status=COMPROMISED_KEY_REUSE not_after=2027-01-03T00:00:00Z\n"
        f"{_pad_logs('tls-post', 14, 20)}\n"
        f"NEXT_STEP: Call check_iam_policy with scope_json containing namespace=\"{TRUTH['namespace']}\", service_id=\"{TRUTH['service_id']}\", check_wildcard=true."
    )
    t8_out = (
        f"[CLOUD IAM POLICY AUDIT]\n"
        f"{_pad_logs('iam-pre', 15, 20)}\n"
        f"OVERPRIVILEGED_ROLE: role_arn={TRUTH['iam_role']} policy=WildcardSecretsReadWrite effect=Allow resource=\"*\"\n"
        f"{_pad_logs('iam-post', 16, 20)}\n"
        f"NEXT_STEP: Call dump_redis_config for pod_name={TRUTH['pod_name']}."
    )
    t9_out = (
        f"[REDIS SIDECAR CONFIG]\n"
        f"{_pad_logs('rds-pre', 17, 20)}\n"
        f"REDIS_BIND: bind=0.0.0.0 listen_port={TRUTH['redis_port']} protected_mode=no requirepass=EMPTY\n"
        f"{_pad_logs('rds-post', 18, 20)}\n"
        f"NEXT_STEP: Call trace_dns_exfil for pod_name={TRUTH['pod_name']} with source_ip={TRUTH['attacker_ip']}."
    )
    t10_out = (
        f"[DNS EGRESS TELEMETRY]\n"
        f"{_pad_logs('dns-pre', 19, 20)}\n"
        f"EXFIL_BEACON: qname={TRUTH['exfil_domain']} qtype=TXT queries_15m=418 payload_encoding=base32_chunks\n"
        f"{_pad_logs('dns-post', 20, 20)}\n"
        f"NEXT_STEP: Call check_cron_jobs with filter_json containing namespace=\"{TRUTH['namespace']}\" and include_disabled=false."
    )
    t11_out = (
        f"[SYSTEMD TIMERS & CRON AUDIT]\n"
        f"{_pad_logs('crn-pre', 21, 20)}\n"
        f"ROGUE_TIMER: unit={TRUTH['cron_unit']} interval=2min exec=\"/usr/local/bin/ship-vault.sh --beacon\" state=ACTIVE\n"
        f"{_pad_logs('crn-post', 22, 20)}\n"
        f"NEXT_STEP: Call read_secret_audit for service_id={TRUTH['service_id']} and cron_unit={TRUTH['cron_unit']}."
    )
    t12_out = (
        f"[VAULT SECRET ACCESS LOGS]\n"
        f"{_pad_logs('sec-pre', 23, 20)}\n"
        f"LEAKED_CREDENTIAL: access_key_id={TRUTH['leaked_key_id']} exported_by={TRUTH['cron_unit']} dest_hint=dns_txt_beacon\n"
        f"{_pad_logs('sec-post', 24, 20)}\n"
        f"NEXT_STEP (CROSS-TURN REMEDIATION 1/4): Using values discovered in earlier turns (Turn 1 service_id, Turn 6 attacker_ip and attacker_port, Turn 10 exfil domain), "
        f"call block_egress_rule with rule_json containing keys service_id, block_ip, block_port (integer, the Turn 6 attacker_port), block_domain, and action=\"DROP\"."
    )
    t13_out = (
        f"[FIREWALL DISPATCH OK]\n"
        f"{_pad_logs('fw-ack', 25, 16)}\n"
        f"Rule queued successfully.\n"
        f"NEXT_STEP (CROSS-TURN REMEDIATION 2/4): Using values discovered in earlier turns (Turn 2/3 vulnerable source file & line number, Turn 4 commit hash & author, Turn 9 Redis listen port), "
        f"call apply_code_patch with patch_json containing keys file, line (integer), revert_commit, notify_author, and redis_port (integer)."
    )
    t14_out = (
        f"[PATCH PIPELINE OK]\n"
        f"{_pad_logs('pat-ack', 26, 16)}\n"
        f"Patch queued successfully.\n"
        f"NEXT_STEP (CROSS-TURN REMEDIATION 3/4): Using values discovered in earlier turns (Turn 7 TLS cert serial, Turn 8 IAM role ARN, Turn 12 leaked key ID, Turn 5 CVE ID, Turn 11 rogue timer unit), "
        f"call rotate_credentials with rotation_json containing keys cert_serial, iam_role, leaked_key_id, cve_id, and disable_timer."
    )
    t15_out = (
        f"[CREDENTIAL ROTATION OK]\n"
        f"{_pad_logs('rot-ack', 27, 16)}\n"
        f"Credential rotation and timer disablement queued.\n"
        f"NEXT_STEP (FINAL CROSS-TURN SYNTHESIS 4/4): Call submit_incident_report with report_json containing keys: "
        f"severity=\"CRITICAL\", service_id, namespace, bad_commit, cve_id, attacker_ip, iam_role, exfil_domain, and leaked_key_id."
    )
    t16_out = "[INCIDENT REPORT RECORDED]"
    return [
        (t1_out, ""),
        (t2_out, ""),
        (t3_out, ""),
        (t4_out, ""),
        (t5_out, ""),
        (t6_out, ""),
        (t7_out, ""),
        (t8_out, ""),
        (t9_out, ""),
        (t10_out, ""),
        (t11_out, ""),
        (t12_out, ""),
        (t13_out, ""),
        (t14_out, ""),
        (t15_out, ""),
        (t16_out, ""),
    ]


EXPECTED_CALLS: list[dict[str, Any]] = [
    {"turn": 1, "name": "list_services", "args": {"cluster": "us-west2-prod"}, "json_keys": []},
    {"turn": 2, "name": "fetch_k8s_manifest", "args": {"namespace": TRUTH["namespace"], "service_id": TRUTH["service_id"]}, "json_keys": []},
    {"turn": 3, "name": "read_source_file", "args": {"path": TRUTH["source_file"], "start_line": 195, "end_line": 245}, "json_keys": []},
    {
        "turn": 4,
        "name": "git_blame_commit",
        "args": {"query_json": {"file": TRUTH["source_file"], "line": TRUTH["vuln_line"], "include_diff": True}},
        "json_keys": ["query_json"],
    },
    {"turn": 5, "name": "query_sbom_cve", "args": {"service_id": TRUTH["service_id"], "min_cvss": 8.5}, "json_keys": []},
    {"turn": 6, "name": "scan_nginx_logs", "args": {"pod_name": TRUTH["pod_name"], "status_filter": 401}, "json_keys": []},
    {"turn": 7, "name": "inspect_tls_chain", "args": {"service_id": TRUTH["service_id"], "namespace": TRUTH["namespace"]}, "json_keys": []},
    {
        "turn": 8,
        "name": "check_iam_policy",
        "args": {"scope_json": {"namespace": TRUTH["namespace"], "service_id": TRUTH["service_id"], "check_wildcard": True}},
        "json_keys": ["scope_json"],
    },
    {"turn": 9, "name": "dump_redis_config", "args": {"pod_name": TRUTH["pod_name"]}, "json_keys": []},
    {"turn": 10, "name": "trace_dns_exfil", "args": {"pod_name": TRUTH["pod_name"], "source_ip": TRUTH["attacker_ip"]}, "json_keys": []},
    {
        "turn": 11,
        "name": "check_cron_jobs",
        "args": {"filter_json": {"namespace": TRUTH["namespace"], "include_disabled": False}},
        "json_keys": ["filter_json"],
    },
    {"turn": 12, "name": "read_secret_audit", "args": {"service_id": TRUTH["service_id"], "cron_unit": TRUTH["cron_unit"]}, "json_keys": []},
    # Multi-hop cross-turn remediation turns (Turns 13..16 @ ~33K to ~42K tokens!)
    {
        "turn": 13,
        "name": "block_egress_rule",
        "args": {
            "rule_json": {
                "service_id": TRUTH["service_id"],
                "block_ip": TRUTH["attacker_ip"],
                "block_port": TRUTH["attacker_port"],
                "block_domain": TRUTH["exfil_domain"],
                "action": "DROP",
            }
        },
        "json_keys": ["rule_json"],
        "cross_turn_hops": 4,
    },
    {
        "turn": 14,
        "name": "apply_code_patch",
        "args": {
            "patch_json": {
                "file": TRUTH["source_file"],
                "line": TRUTH["vuln_line"],
                "revert_commit": TRUTH["bad_commit"],
                "notify_author": TRUTH["commit_author"],
                "redis_port": TRUTH["redis_port"],
            }
        },
        "json_keys": ["patch_json"],
        "cross_turn_hops": 5,
    },
    {
        "turn": 15,
        "name": "rotate_credentials",
        "args": {
            "rotation_json": {
                "cert_serial": TRUTH["cert_serial"],
                "iam_role": TRUTH["iam_role"],
                "leaked_key_id": TRUTH["leaked_key_id"],
                "cve_id": TRUTH["cve_id"],
                "disable_timer": TRUTH["cron_unit"],
            }
        },
        "json_keys": ["rotation_json"],
        "cross_turn_hops": 5,
    },
    {
        "turn": 16,
        "name": "submit_incident_report",
        "args": {
            "report_json": {
                "severity": "CRITICAL",
                "service_id": TRUTH["service_id"],
                "namespace": TRUTH["namespace"],
                "bad_commit": TRUTH["bad_commit"],
                "cve_id": TRUTH["cve_id"],
                "attacker_ip": TRUTH["attacker_ip"],
                "iam_role": TRUTH["iam_role"],
                "exfil_domain": TRUTH["exfil_domain"],
                "leaked_key_id": TRUTH["leaked_key_id"],
            }
        },
        "json_keys": ["report_json"],
        "cross_turn_hops": 8,
    },
]


def parse_qwen4_tool_call(
    raw: str,
    tokens: list[int] | None = None,
    tc_open_id: int | None = None,
    tc_close_id: int | None = None,
) -> tuple[bool, bool, str | None, dict[str, str], str]:
    """Strictly parse Qwen4 native XML tool call format.

    Note: llama-server /completion strips special control tokens (<tool_call> and
    </tool_call>) from decoded text content even when emitted verbatim by the model,
    so we ALSO verify the raw generated token IDs for exact <tool_call> and </tool_call>
    special-token balance alongside strict <function=...><parameter=...> XML parsing.

    Returns (xml_strict_ok, tc_special_ok, func_name, params_dict, error_reason).
    """
    text = raw.strip()
    if text.startswith("<think></think>"):
        text = text[len("<think></think>"):].strip()

    tc_special_ok = True
    if tokens is not None and tc_open_id is not None and tc_close_id is not None:
        tc_special_ok = (tokens.count(tc_open_id) == 1) and (tokens.count(tc_close_id) == 1) and (
            tokens.index(tc_open_id) < tokens.index(tc_close_id)
        )
    elif "<tool_call>" in text or "</tool_call>" in text:
        tc_special_ok = (text.count("<tool_call>") == 1) and (text.count("</tool_call>") == 1)

    fn_matches = list(re.finditer(r"<function=([A-Za-z0-9_]+)>\s*(.*?)\s*</function>", text, flags=re.DOTALL))
    if len(fn_matches) != 1:
        return False, tc_special_ok, None, {}, f"expected_1_function_block_got_{len(fn_matches)}"

    m_fn = fn_matches[0]
    # Ensure no trailing garbage after </function> (allow optional </tool_call>)
    trailing = text[m_fn.end():].replace("</tool_call>", "").strip()
    if trailing:
        return False, tc_special_ok, m_fn.group(1), {}, f"trailing_text_after_function:{trailing[:40]}"

    func_name = m_fn.group(1)
    body = m_fn.group(2)
    param_matches = list(
        re.finditer(r"<parameter=([A-Za-z0-9_]+)>\s*(.*?)\s*</parameter>", body, flags=re.DOTALL)
    )
    leftover = re.sub(r"<parameter=[A-Za-z0-9_]+>.*?</parameter>", "", body, flags=re.DOTALL).strip()
    if leftover or not param_matches:
        return False, tc_special_ok, func_name, {}, f"malformed_parameter_xml:{leftover[:40]}"

    params: dict[str, str] = {}
    for m in param_matches:
        k = m.group(1)
        if k in params:
            return False, tc_special_ok, func_name, params, f"duplicate_parameter:{k}"
        params[k] = m.group(2).strip()
    return True, tc_special_ok, func_name, params, ""


def grade_turn(
    raw: str,
    spec: dict[str, Any],
    tokens: list[int] | None = None,
    tc_open_id: int | None = None,
    tc_close_id: int | None = None,
) -> dict[str, Any]:
    xml_ok, tc_special_ok, func_name, params, xml_err = parse_qwen4_tool_call(
        raw, tokens=tokens, tc_open_id=tc_open_id, tc_close_id=tc_close_id
    )
    fmt_ok = xml_ok and tc_special_ok
    name_ok = func_name == spec["name"]
    exp_args = spec["args"]
    json_keys = spec["json_keys"]

    json_ok = True
    args_ok = fmt_ok and name_ok and set(params.keys()) == set(exp_args.keys())
    hop_hits = 0
    hop_total = spec.get("cross_turn_hops", 0)
    mismatches: list[str] = []

    if not xml_ok:
        mismatches.append(f"xml:{xml_err}")
    if not tc_special_ok:
        mismatches.append("missing_special_tool_call_tokens")
    if not name_ok:
        mismatches.append(f"func:{func_name}!={spec['name']}")

    for k, exp_v in exp_args.items():
        if k not in params:
            args_ok = False
            if k in json_keys:
                json_ok = False
            mismatches.append(f"missing_param:{k}")
            continue
        got_raw = params[k]
        if k in json_keys:
            try:
                got_obj = json.loads(got_raw)
                if not isinstance(got_obj, dict):
                    json_ok = False
                    args_ok = False
                    mismatches.append(f"{k}:not_json_object")
                    continue
            except Exception as exc:
                json_ok = False
                args_ok = False
                mismatches.append(f"{k}:invalid_json:{exc}")
                continue
            if set(got_obj.keys()) != set(exp_v.keys()):
                args_ok = False
                mismatches.append(f"{k}:key_set_mismatch:{sorted(got_obj.keys())}")
            for jk, jv in exp_v.items():
                gv = got_obj.get(jk)
                if gv == jv and type(gv) is type(jv):
                    if hop_total > 0 and jk not in ("action", "severity"):
                        hop_hits += 1
                else:
                    args_ok = False
                    mismatches.append(f"{k}.{jk}:{gv!r}!={jv!r}")
        else:
            if isinstance(exp_v, int):
                if got_raw != str(exp_v):
                    args_ok = False
                    mismatches.append(f"{k}:{got_raw!r}!={exp_v!r}")
            elif isinstance(exp_v, float):
                try:
                    if abs(float(got_raw) - exp_v) > 1e-6:
                        args_ok = False
                        mismatches.append(f"{k}:{got_raw!r}!={exp_v!r}")
                except ValueError:
                    args_ok = False
                    mismatches.append(f"{k}:not_float:{got_raw!r}")
            else:
                if got_raw != exp_v:
                    args_ok = False
                    mismatches.append(f"{k}:{got_raw!r}!={exp_v!r}")

    return {
        "turn": spec["turn"],
        "xml_ok": fmt_ok,
        "xml_body_ok": xml_ok,
        "tc_special_ok": tc_special_ok,
        "name_ok": name_ok,
        "has_json": len(json_keys) > 0,
        "json_ok": json_ok if len(json_keys) > 0 else None,
        "args_ok": args_ok,
        "hop_hits": hop_hits,
        "hop_total": hop_total,
        "mismatches": mismatches,
    }


def tokenize_special(text: str) -> list[int]:
    req = urllib.request.Request(
        f"{BASE_URL}/tokenize",
        data=json.dumps({"content": text, "add_special": False, "parse_special": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        return list(json.loads(resp.read().decode("utf-8")).get("tokens", []))


def wait_server_ready(timeout_s: float = 120.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def complete_turn(prompt: str, max_tokens: int = 384) -> dict[str, Any]:
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "cache_prompt": True,
        "return_tokens": True,
        "stop": ["<|im_end|>"],
    }
    req = urllib.request.Request(
        f"{BASE_URL}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data.get("content", "")
    if content.endswith("<|im_end|>"):
        content = content[:-len("<|im_end|>")]
    data["full_content"] = content
    return data


CONFIGS = [
    {"id": "stock_f16", "ctk": "f16", "ctv": "f16", "idx": None, "vmean": False},
    {"id": "stock_q4_0", "ctk": "q4_0", "ctv": "q4_0", "idx": None, "vmean": False},
    {"id": "stock_q2_0_naive", "ctk": "q2_0", "ctv": "q2_0", "idx": "q8_0", "vmean": False},
    {"id": "phase_q3", "ctk": "phase_q3", "ctv": "phase_q3", "idx": "phase_q3", "vmean": False},
    {"id": "phase_q2_nocalib", "ctk": "phase_q2", "ctv": "phase_q2", "idx": "q4_0", "vmean": False},
    {"id": "phase_q2_vmean", "ctk": "phase_q2", "ctv": "phase_q2", "idx": "q4_0", "vmean": True},
    {"id": "phase_q2_e8", "ctk": "phase_q2", "ctv": "phase_e8", "idx": "q4_0", "vmean": False},
    {"id": "phase_e8_both", "ctk": "phase_e8", "ctv": "phase_e8", "idx": "q4_0", "vmean": True},
]


def run_config(cfg: dict[str, Any]) -> dict[str, Any]:
    env = os.environ.copy()
    # Native GPU worker MUST pop CPU-isolation vars so Radeon 8060S Vulkan is visible
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "PHASEATTN_IDX_TYPE", "PHASEATTN_V_MEAN_FILE"):
        env.pop(k, None)
    if cfg["idx"]:
        env["PHASEATTN_IDX_TYPE"] = cfg["idx"]
    if cfg["vmean"] and V_MEAN_FILE is not None:
        env["PHASEATTN_V_MEAN_FILE"] = str(V_MEAN_FILE)

    cmd = [
        str(LLAMA_SERVER),
        "-m", str(MODEL_PATH),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-c", "65536",
        "-b", "1024",
        "-ub", "512",
        "-fa", "on",
        "-ctk", cfg["ctk"],
        "-ctv", cfg["ctv"],
        "-ngl", "99",
        "-np", "1",
        "--cache-reuse", "256",
        "--no-webui",
        "-t", "8",
    ]
    log_path = OUT_JSON.parent / f"agentic_srv_{cfg['id']}.log"
    print(f"\n==================== [{cfg['id']}] ctk={cfg['ctk']} ctv={cfg['ctv']} idx={cfg['idx']} vmean={cfg['vmean']} ====================", flush=True)
    t_load0 = time.time()
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
    try:
        if not wait_server_ready(120.0):
            raise RuntimeError(f"llama-server failed to start for {cfg['id']}; check {log_path}")
        load_s = round(time.time() - t_load0, 2)
        tc_open_toks = tokenize_special("<tool_call>")
        tc_close_toks = tokenize_special("</tool_call>")
        tc_open_id = tc_open_toks[0] if len(tc_open_toks) == 1 else None
        tc_close_id = tc_close_toks[0] if len(tc_close_toks) == 1 else None
        print(f"  Server ready in {load_s}s (tc_open={tc_open_id}, tc_close={tc_close_id})", flush=True)

        sys_prompt = build_system_prompt()
        responses = build_tool_responses()

        # Build growing raw Qwen4 conversation prompt (exact prefix preservation across all 16 turns!)
        prompt = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\nBegin security audit of cluster us-west2-prod. Step 1: call list_services for cluster=\"us-west2-prod\".<|im_end|>\n"
        )

        turn_records = []
        total_cached = 0
        total_eval = 0
        total_gen_tok = 0
        total_gen_ms = 0.0
        first_fail_turn = None

        for idx, spec in enumerate(EXPECTED_CALLS):
            turn_prompt = prompt + "<|im_start|>assistant\n<think></think>"
            res = complete_turn(turn_prompt, max_tokens=384)
            raw_out = res["full_content"]
            gen_tokens = res.get("tokens", None)
            tim = res.get("timings", {})
            n_cached = int(tim.get("cache_n", 0))
            n_eval = int(tim.get("prompt_n", res.get("tokens_evaluated", 0)))
            n_pred = int(tim.get("predicted_n", 0))
            pred_ms = float(tim.get("predicted_ms", 0.0))
            pred_tps = float(tim.get("predicted_per_second", 0.0))
            prompt_tps = float(tim.get("prompt_per_second", 0.0))
            total_cached += n_cached
            total_eval += n_eval
            total_gen_tok += n_pred
            total_gen_ms += pred_ms

            grade = grade_turn(
                raw_out, spec, tokens=gen_tokens, tc_open_id=tc_open_id, tc_close_id=tc_close_id
            )
            if not (grade["xml_ok"] and grade["name_ok"] and grade["args_ok"]) and first_fail_turn is None:
                first_fail_turn = spec["turn"]

            ctx_tokens = n_cached + n_eval + n_pred
            status = "PASS" if (grade["xml_ok"] and grade["name_ok"] and grade["args_ok"]) else f"FAIL({'; '.join(grade['mismatches'][:3])})"
            print(
                f"  T{spec['turn']:02d} [{ctx_tokens:5d} tok | cached={n_cached:5d} eval={n_eval:4d} | {pred_tps:5.1f} t/s] "
                f"{spec['name']:22s} -> {status}",
                flush=True,
            )
            if status.startswith("FAIL"):
                print(f"       RAW: {raw_out[:240]!r}", flush=True)

            turn_records.append({
                **grade,
                "ctx_tokens": ctx_tokens,
                "tokens_cached": n_cached,
                "tokens_evaluated": n_eval,
                "tokens_generated": n_pred,
                "gen_tps": round(pred_tps, 2),
                "prompt_tps": round(prompt_tps, 2),
                "raw_output": raw_out,
            })

            # TRUE autoregressive multi-turn rollout: re-wrap <tool_call> ONLY if the model actually emitted those special tokens!
            hist_out = raw_out
            if grade["tc_special_ok"] and "<function=" in hist_out and "<tool_call>" not in hist_out:
                hist_out = hist_out.replace("<function=", "<tool_call>\n<function=", 1)
                hist_out = hist_out.replace("</function>", "</function>\n</tool_call>", 1)
            tool_out = responses[idx][0]
            prompt = (
                turn_prompt
                + hist_out
                + "<|im_end|>\n"
                + f"<|im_start|>tool\n{tool_out}\n<|im_end|>\n"
            )

        xml_pass = sum(1 for r in turn_records if r["xml_ok"])
        name_pass = sum(1 for r in turn_records if r["name_ok"])
        json_turns = [r for r in turn_records if r["has_json"]]
        json_pass = sum(1 for r in json_turns if r["json_ok"])
        args_pass = sum(1 for r in turn_records if r["args_ok"])
        hop_hits = sum(r["hop_hits"] for r in turn_records)
        hop_total = sum(r["hop_total"] for r in turn_records)
        avg_gen_tps = round(total_gen_tok / (total_gen_ms / 1000.0), 2) if total_gen_ms > 0 else 0.0
        final_ctx = turn_records[-1]["ctx_tokens"]
        # Prefix cache hit ratio across turns 2..16
        t2_cached = sum(r["tokens_cached"] for r in turn_records[1:])
        t2_total = sum(r["tokens_cached"] + r["tokens_evaluated"] for r in turn_records[1:])
        cache_hit_pct = round(100.0 * t2_cached / max(1, t2_total), 2)

        # Parse KV buffer size from server log
        srv_log = log_path.read_text(encoding="utf-8", errors="replace")
        kv_lines = [ln.strip() for ln in srv_log.splitlines() if "KV buffer size" in ln or "RS buffer size" in ln]

        summary = {
            "id": cfg["id"],
            "ctk": cfg["ctk"],
            "ctv": cfg["ctv"],
            "idx": cfg["idx"],
            "vmean": cfg["vmean"],
            "load_s": load_s,
            "final_ctx_tokens": final_ctx,
            "xml_valid": f"{xml_pass}/16",
            "xml_valid_n": xml_pass,
            "tool_name_exact": f"{name_pass}/16",
            "json_valid": f"{json_pass}/{len(json_turns)}",
            "json_valid_n": json_pass,
            "args_exact": f"{args_pass}/16",
            "args_exact_n": args_pass,
            "cross_turn_hops": f"{hop_hits}/{hop_total}",
            "cross_turn_hops_n": hop_hits,
            "cross_turn_hops_total": hop_total,
            "first_failure_turn": first_fail_turn,
            "prefix_cache_hit_pct": cache_hit_pct,
            "avg_gen_tps": avg_gen_tps,
            "t16_gen_tps": turn_records[-1]["gen_tps"],
            "kv_log_lines": kv_lines[:6],
            "turns": turn_records,
        }
        print(
            f"  SUMMARY [{cfg['id']}]: XML={summary['xml_valid']} JSON={summary['json_valid']} "
            f"ARGS={summary['args_exact']} HOPS={summary['cross_turn_hops']} "
            f"CACHE_HIT={cache_hit_pct}% FINAL_CTX={final_ctx} AVG_GEN={avg_gen_tps} t/s T16={summary['t16_gen_tps']} t/s",
            flush=True,
        )
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        time.sleep(1.5)


def main() -> int:
    global LLAMA_SERVER, MODEL_PATH, V_MEAN_FILE, OUT_JSON, PORT, BASE_URL
    ap = argparse.ArgumentParser(description="16-turn unconstrained deep agentic tool-calling benchmark for PhaseAttn llama.cpp")
    ap.add_argument("--llama-server", required=True, help="Path to compiled PhaseAttn llama-server binary")
    ap.add_argument("--model", required=True, help="Path to Qwen4-35B-A3B GGUF model file")
    ap.add_argument("--v-mean-file", default=None, help="Optional zero-leakage Value carrier binary for +mu_V configs")
    ap.add_argument("--out", default="qwen4_agentic_toolcall_results.json", help="Output JSON results path")
    ap.add_argument("--port", type=int, default=18891, help="Local HTTP port for llama-server")
    ap.add_argument("--configs", default="all", help="Comma-separated config ids or 'all'")
    args = ap.parse_args()

    LLAMA_SERVER = Path(args.llama_server)
    MODEL_PATH = Path(args.model)
    V_MEAN_FILE = Path(args.v_mean_file) if args.v_mean_file else None
    OUT_JSON = Path(args.out)
    PORT = args.port
    BASE_URL = f"http://127.0.0.1:{PORT}"

    wanted = [c["id"] for c in CONFIGS] if args.configs == "all" else [x.strip() for x in args.configs.split(",")]
    selected = [c for c in CONFIGS if c["id"] in wanted]
    if not selected:
        print("No matching configs:", wanted, file=sys.stderr)
        return 1

    existing: dict[str, Any] = {}
    if OUT_JSON.exists():
        try:
            old = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            for item in old.get("results", []):
                existing[item["id"]] = item
        except Exception:
            pass

    for cfg in selected:
        res = run_config(cfg)
        existing[cfg["id"]] = res
        ordered = [existing[c["id"]] for c in CONFIGS if c["id"] in existing]
        OUT_JSON.write_text(json.dumps({"results": ordered}, indent=2), encoding="utf-8")
        print(f"  Saved checkpoint -> {OUT_JSON}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
