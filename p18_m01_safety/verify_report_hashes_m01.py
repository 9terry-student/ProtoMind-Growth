"""Programmatic SHA-256 verification script for P18-M0.1 Safe Unified Core report & artifacts."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha_file(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def main() -> None:
    report_path = REPO_ROOT / "docs/P18_M01_SAFE_UNIFIED_INQUIRY_REPORT_KO.md"
    freeze_path = REPO_ROOT / "p18_m01_safety/artifacts/CONFIRMATION_FREEZE_M01.json"
    result_path = REPO_ROOT / "p18_m01_safety/artifacts/CONFIRMATION_RESULT_M01.json"

    report_txt = report_path.read_text(encoding="utf-8")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))

    checks = []
    for rel, expected in freeze["code_sha256"].items():
        actual = sha_file(REPO_ROOT / rel)
        checks.append((rel, expected, actual, expected == actual and actual in report_txt))

    for rel in (
        "p18_m01_safety/artifacts/phase_a_forensic_m01.json",
        "p18_m01_safety/artifacts/phase_b_dev_m01_v1.json",
        "p18_m01_safety/artifacts/phase_b_dev_m01_v2.json",
        "p18_m01_safety/artifacts/phase_b3_ablation_v3.json",
        "p18_m01_safety/artifacts/CONFIRMATION_FREEZE_M01.json",
        "p18_m01_safety/artifacts/CONFIRMATION_RESULT_M01.json",
        "p18_m01_safety/artifacts/posthoc_g8_g11_attribution_m01.json",
        "p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json",
    ):
        actual = sha_file(REPO_ROOT / rel)
        checks.append((rel, actual, actual, actual in report_txt))

    freeze_actual = sha_file(freeze_path)
    f_ok = freeze_actual == result["freeze_sha256"] and freeze_actual in report_txt
    checks.append(("freeze_sha256_link", freeze_actual, result["freeze_sha256"], f_ok))

    failed = [c for c in checks if not c[3]]
    for name, _, act, ok in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {name:58s} {act[:16]}...")
    if failed:
        print(f"FAILED {len(failed)}/{len(checks)} hash checks!", file=sys.stderr)
        sys.exit(1)
    print(f"ALL {len(checks)}/{len(checks)} P18-M0.1 SHA-256 HASHES VERIFIED BIT-EXACT!")


if __name__ == "__main__":
    main()
