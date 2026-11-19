"""Create a new scoped C15 recovery ZIP or verify its downloaded bytes and index."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


INDEX = "SHA256SUMS.json"
EVIDENCE = "evidence/c15_v2_lock_review/"
KEEP = ("docs/CYCLE15_V2_", "pm_autonomous/c15_", "pm_autonomous/core.py", "pm_autonomous/__init__.py",
        "pm_autonomous/adapters/", "pm_autonomous/isolation.py", "pm_autonomous/tests/test_c15_",
        "evidence/c15_v2_candidate/", EVIDENCE,
        "research_snapshots/antigravity/cycles/ag-b08b25c1adb745ff/INPUT.json",
        "research_snapshots/antigravity/cycles/ag-b08b25c1adb745ff/PROPOSAL.json",
        "research_snapshots/antigravity/cycles/ag-b08b25c1adb745ff/SCIENTIFIC_HOLD.json",
        "research_snapshots/antigravity/hypotheses/preregistrations/H-P18-C15-DIAGNOSTIC-V2.json",
        "research_snapshots/antigravity/slots/4642f3806b6a4a1582fe0aa6f85f64ef/INTENT.json",
        ".gitattributes")


def index_item(data):
    return {"size": len(data), "sha256": sha256(data).hexdigest()}


def verify(path):
    with ZipFile(path) as z:
        index_bytes = z.read(INDEX)
        index = json.loads(index_bytes)
        if sorted(z.namelist()) != sorted([INDEX, *index]):
            raise ValueError("recovery ZIP member list mismatch")
        for name, expected in index.items():
            if index_item(z.read(name)) != expected:
                raise ValueError(f"recovery member mismatch: {name}")
    return {"zip_sha256": sha256(path.read_bytes()).hexdigest(), "zip_size": path.stat().st_size,
            "member_index_sha256": sha256(index_bytes).hexdigest(), "content_members": len(index)}


def create(path, fresh, resumed):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "-z", commit]).decode().split("\0")
    members = {f"source/{n}": Path(n).read_bytes() for n in names if n.startswith(KEEP)}
    members["SOURCE_COMMIT"] = (commit + "\n").encode()
    members["RECOVERY.txt"] = (
        "Cycle 15 V2 candidate 3, synthetic-only, LOCK_PENDING. source/ contains the scoped source and reports.\n"
        "synthetic-fresh/ and synthetic-resumed/ contain the paired synthetic receipts and checkpoints.\n"
        "The same historical Git branch and earlier Drive ZIP are separate recovery inputs.\n"
        "From source/, use python -B -m pm_autonomous.c15_lock with a fresh system-temp candidate directory.\n"
    ).encode()
    for label, root in (("fresh", fresh), ("resumed", resumed)):
        for entry in root.rglob("*"):
            if entry.is_file():
                members[f"synthetic-{label}/{entry.relative_to(root).as_posix()}"] = entry.read_bytes()
    # The Git blobs for these two originals carry the registered LF hash.
    for name in [n for n in members if n.endswith(("ag-b08b25c1adb745ff/PROPOSAL.json",
                                                  "H-P18-C15-DIAGNOSTIC-V2.json"))]:
        rel = name.removeprefix("source/")
        members[f"registered-originals/{Path(rel).name}"] = subprocess.check_output(["git", "show", f"{commit}:{rel}"])
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(INDEX, json.dumps({name: index_item(data) for name, data in sorted(members.items())},
                                    sort_keys=True, indent=2).encode() + b"\n")
        for name, data in sorted(members.items()):
            z.writestr(name, data)
    return {"source_commit": commit, **verify(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--resumed", type=Path)
    args = parser.parse_args()
    result = create(args.zip, args.fresh, args.resumed) if args.fresh and args.resumed else verify(args.zip)
    print(json.dumps(result, indent=2))
