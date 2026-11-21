"""Programmatic Hash & Isolation Audit Verifier for P18-v6 Final Report.

Ensures zero hash transcription errors between CONFIRMATION_FREEZE_V6.json,
CONFIRMATION_RESULT_V6.json, disk files, and docs/P18_V6_SELF_INQUIRY_REPORT_KO.md,
and confirms zero modification of protected v5 / E0 / ResearchMemory paths.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_PATH = REPO_ROOT / "p18_v6/artifacts/CONFIRMATION_FREEZE_V6.json"
RESULT_PATH = REPO_ROOT / "p18_v6/artifacts/CONFIRMATION_RESULT_V6.json"
REPORT_PATH = REPO_ROOT / "docs/P18_V6_SELF_INQUIRY_REPORT_KO.md"
BASE_COMMIT = "c52de639a3efa8fb47e8be2b75c87e7b118797a0"


def sha_file(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def main() -> int:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    report_txt = REPORT_PATH.read_text(encoding="utf-8")

    errors = []

    # 1. Cross-check freeze == result == disk
    if freeze["freeze_manifest_sha256"] != result["freeze_manifest_sha256"]:
        errors.append("freeze_manifest_sha256 mismatch between freeze and result")
    if freeze["freeze_manifest_sha256"] not in report_txt:
        errors.append("freeze_manifest_sha256 missing from report")

    for rel, fsha in freeze["code_sha256"].items():
        rsha = result["code_sha256"].get(rel)
        dsha = sha_file(REPO_ROOT / rel)
        if not (fsha == rsha == dsha):
            errors.append(f"code hash mismatch for {rel}: freeze={fsha} result={rsha} disk={dsha}")
        if fsha not in report_txt:
            errors.append(f"code hash for {rel} ({fsha}) missing from report")

    # 2. Verify EVERY 64-hex SHA-256 string appearing in the report belongs to a known verified hash!
    known_hashes = set(freeze["code_sha256"].values())
    known_hashes.add(freeze["freeze_manifest_sha256"])
    known_hashes.add(freeze["dev_calibration_sha256"])
    known_hashes.add(sha_file(FREEZE_PATH))
    known_hashes.add(sha_file(RESULT_PATH))
    # Also allow v5 audited hashes & base commit if referenced
    v5_audit_p = REPO_ROOT / "p18_v6/artifacts/phase_a_v5_hash_audit.json"
    if v5_audit_p.exists():
        v5a = json.loads(v5_audit_p.read_text(encoding="utf-8"))
        for info in v5a.get("files", {}).values():
            for v in info.values():
                if isinstance(v, str) and len(v) == 64:
                    known_hashes.add(v)
        for k in ("freeze_manifest_sha256_stored", "freeze_manifest_sha256_recomputed", "result_freeze_manifest_sha256"):
            v = v5a.get(k)
            if isinstance(v, str) and len(v) == 64:
                known_hashes.add(v)
    ipc_p = REPO_ROOT / "p18_v6/artifacts/SUBPROCESS_IPC_AUDIT_V6.json"
    if ipc_p.exists():
        ipc = json.loads(ipc_p.read_text(encoding="utf-8"))
        for row in ipc.get("per_seed", []):
            known_hashes.add(row["inprocess_final_sha256"])
            known_hashes.add(row["subprocess_final_sha256"])

    found_hashes = set(re.findall(r"\b[0-9a-f]{64}\b", report_txt))
    unknown_hashes = sorted(found_hashes - known_hashes)
    if unknown_hashes:
        errors.append(f"Unverified 64-hex SHA strings in report: {unknown_hashes}")

    # 3. Verify zero modifications to protected v5 / E0 paths relative to base commit
    diff_out = subprocess.check_output(
        ["git", "diff", "--name-only", BASE_COMMIT],
        cwd=str(REPO_ROOT),
        text=True,
    ).splitlines()
    protected_prefixes = ("p18_self_inquiry/", "pm_autonomous/", "docs/P18_CORE_SELF_INQUIRY_REPORT_KO.md")
    touched_protected = [f for f in diff_out if any(f.startswith(p) for p in protected_prefixes)]
    if touched_protected:
        errors.append(f"Protected files modified: {touched_protected}")

    if errors:
        print("VERIFICATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"VERIFICATION PASSED: {len(found_hashes)} report SHA-256 hashes verified bit-for-bit; 0 protected files modified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
