"""Programmatic SHA-256 verification script for P18-M0 Unified Core report & artifacts."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha_file(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def main() -> None:
    report_path = REPO_ROOT / "docs/P18_M0_UNIFIED_CORE_ACCUMULATION_REPORT_KO.md"
    freeze_path = REPO_ROOT / "p18_m0_unified/artifacts/CONFIRMATION_FREEZE_M0.json"
    result_path = REPO_ROOT / "p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json"

    report_txt = report_path.read_text(encoding="utf-8")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))

    checks = []
    # 1. Verify code hashes match live disk files
    for rel, expected in freeze["code_sha256"].items():
        actual = sha_file(REPO_ROOT / rel)
        checks.append((rel, expected, actual, expected == actual and actual in report_txt))

    # 2. Verify key artifacts are cited with exact live SHA-256 in report
    for rel in (
        "p18_m0_unified/artifacts/phase_a_m0_audit.json",
        "p18_m0_unified/artifacts/CONFIRMATION_FREEZE_M0.json",
        "p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json",
        "p18_m0_unified/artifacts/SUBPROCESS_IPC_AUDIT_M0.json",
    ):
        actual = sha_file(REPO_ROOT / rel)
        checks.append((rel, actual, actual, actual in report_txt))

    # 3. Verify freeze manifest hash matches confirmation result
    f_ok = freeze["freeze_manifest_sha256"] == result["freeze_manifest_sha256"] and freeze["freeze_manifest_sha256"] in report_txt
    checks.append(("freeze_manifest_sha256", freeze["freeze_manifest_sha256"], result["freeze_manifest_sha256"], f_ok))

    failed = [c for c in checks if not c[3]]
    for name, exp, act, ok in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {name:58s} {act[:16]}...")
    if failed:
        print(f"FAILED {len(failed)}/{len(checks)} hash checks!", file=sys.stderr)
        sys.exit(1)
    print(f"ALL {len(checks)}/{len(checks)} P18-M0 SHA-256 HASHES VERIFIED BIT-EXACT!")


if __name__ == "__main__":
    main()
