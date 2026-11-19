"""Package scoped source and evidence without exporting official SQLite or custody material."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from evidence.c15_v2_lock_review.package_recovery import verify

HISTORICAL_SHA = "5efde015e3cbe52b30177bee193892ad9011c1eeb2ea5c726e795fa8979a1f24"
PATHS = ("cycle15_residual_a", "cycle15_followup_b", "evidence/c15_residual_a", "evidence/c15_followup_b",
         "evidence/c15_v2_lock_review/package_recovery.py", "evidence/c15_v2_lock_review/verify_official_boundary.py",
         "evidence/c15_v2_lock_review/DRIVE_READBACK.json", "evidence/c15_v2_lock_review/SYNTHETIC_SUMMARY.json",
         "evidence/c15_v2_lock_review/HISTORICAL_TRACK2.json", "pm_autonomous/core.py", "pm_autonomous/__init__.py",
         "pm_autonomous/isolation.py", "pm_autonomous/adapters", "pm_autonomous/c15_lock.py",
         "pm_autonomous/c15_lock_custody.py", "pm_autonomous/c15_lock_worker.py",
         "pm_autonomous/c15_lock_spec.json", "pm_autonomous/c15_spec.json", "pm_autonomous/c15_spec.py",
         "pm_autonomous/c15_v2.py", "pm_autonomous/c15_worker.py", "pm_autonomous/c15_fixture.py",
         "docs/CYCLE15_V2_EXECUTION_KO.md", "docs/CYCLE15_V2_LOCK_CANDIDATE_KO.md")


def create(target, historical):
    history = historical.read_bytes()
    if sha256(history).hexdigest() != HISTORICAL_SHA:
        raise ValueError("historical ZIP does not match its previously published digest")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=zip", commit, "--", *PATHS])
    with ZipFile(BytesIO(archive)) as source:
        members = {f"source/{item.filename}": source.read(item) for item in source.infolist() if not item.is_dir()}
    members["historical/candidate3-prior-readback.zip"] = history
    members["SOURCE_COMMIT"] = (commit + "\n").encode()
    members["RECOVERY.txt"] = (
        "Cycle 15 V2, synthetic-only residual checks and exploratory Track 2 development.\n"
        "LOCK_PENDING / historical VALID_REJECT. No live SQLite or official assignments.\n"
        "From source/ use Python 3.13, pytest and NumPy.\n"
        "python -m cycle15_followup_b.audit development evidence/c15_followup_b/development /tmp/new-audit.json\n"
        "Use a new output file suited to the local operating system. For Track A see CONTRACT_KO.md.\n"
        "Historical Candidate 3 is an immutable nested copy of the prior verified Drive download.\n"
    ).encode()
    index = {name: {"size": len(data), "sha256": sha256(data).hexdigest()} for name, data in sorted(members.items())}
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=9) as destination:
        destination.writestr("SHA256SUMS.json", json.dumps(index, sort_keys=True, indent=2).encode() + b"\n")
        for name, data in sorted(members.items()):
            destination.writestr(name, data)
    return {"source_commit": commit, **verify(target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("--historical", type=Path)
    args = parser.parse_args()
    print(json.dumps(create(args.zip_path, args.historical) if args.historical else verify(args.zip_path), indent=2))


if __name__ == "__main__":
    main()
