"""Programmatic Hash & Protection-Boundary Audit Verifier for P18-v8 Final Report."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_PATH = REPO_ROOT / "p18_v8/artifacts/CONFIRMATION_FREEZE_V8.json"
RESULT_PATH = REPO_ROOT / "p18_v8/artifacts/CONFIRMATION_RESULT_V8.json"
IPC_PATH = REPO_ROOT / "p18_v8/artifacts/SUBPROCESS_IPC_AUDIT_V8.json"
FORENSICS_PATH = REPO_ROOT / "p18_v8/artifacts/phase_a_v7_g8_forensics.json"
ABLATION_PATH = REPO_ROOT / "p18_v8/artifacts/exp_b1_retention_stabilization.json"
REPORT_PATH = REPO_ROOT / "docs/P18_V8_SELF_INQUIRY_REPORT_KO.md"
BASE_COMMIT = "26b6528c584f271f6e6a8220b84d1bfa5e31ffd4"


def sha_file(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def main() -> int:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    ipc = json.loads(IPC_PATH.read_text(encoding="utf-8"))
    report_txt = REPORT_PATH.read_text(encoding="utf-8")

    errors = []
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

    known_hashes = set(freeze["code_sha256"].values())
    known_hashes.add(freeze["freeze_manifest_sha256"])
    known_hashes.add(freeze["dev_calibration_sha256"])
    known_hashes.add(freeze["phase_a_forensics_sha256"])
    known_hashes.add(freeze["phase_b1_ablation_sha256"])
    known_hashes.add(sha_file(FREEZE_PATH))
    known_hashes.add(sha_file(RESULT_PATH))
    known_hashes.add(sha_file(IPC_PATH))
    known_hashes.add(sha_file(FORENSICS_PATH))
    known_hashes.add(sha_file(ABLATION_PATH))
    for row in ipc.get("per_seed", []):
        known_hashes.add(row["inprocess_final_sha256"])
        known_hashes.add(row["subprocess_final_sha256"])

    found_hashes = set(re.findall(r"\b[0-9a-f]{64}\b", report_txt))
    unknown_hashes = sorted(found_hashes - known_hashes)
    if unknown_hashes:
        errors.append(f"Unverified 64-hex SHA strings in report: {unknown_hashes}")

    diff_out = subprocess.check_output(
        ["git", "diff", "--name-only", BASE_COMMIT],
        cwd=str(REPO_ROOT),
        text=True,
    ).splitlines()
    protected_prefixes = (
        "p18_self_inquiry/",
        "p18_v6/",
        "p18_v7/",
        "pm_autonomous/",
        "docs/P18_CORE_SELF_INQUIRY_REPORT_KO.md",
        "docs/P18_V5_HASH_AUDIT_APPENDIX_KO.md",
        "docs/P18_V6_SELF_INQUIRY_REPORT_KO.md",
        "docs/P18_V7_SELF_INQUIRY_REPORT_KO.md",
    )
    touched = [f for f in diff_out if any(f.startswith(p) for p in protected_prefixes)]
    if touched:
        errors.append(f"Protected files modified: {touched}")

    if errors:
        print("VERIFICATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"VERIFICATION PASSED: {len(found_hashes)} report SHA-256 hashes verified bit-for-bit; 0 protected files modified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
