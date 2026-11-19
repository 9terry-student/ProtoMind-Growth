"""Read-only comparison of official SQLite, Git snapshots and Drive research state."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from evidence.c15_v2_lock_review.verify_official_boundary import read_events
from pm_autonomous.core import canonical, digest

LIVE = Path("C:/pm-ag-workspace/research")
DRIVE = Path("G:/내 드라이브/ProtoMind-Research/AntigravityContinuous")
GIT_SNAPSHOT = Path("research_snapshots/antigravity")
BRANCH = "refs/heads/research/antigravity-autonomous"
BASE = "873cd1c51dfc747b3c8b43b7327da1383d71e175"


def git(*args):
    return subprocess.check_output(["git", *args])


def hashed(data):
    return sha256(data).hexdigest()


def chain_jsonl(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    previous = "0"*64
    for i, row in enumerate(rows, 1):
        payload = row["payload"] if isinstance(row["payload"], str) else canonical(row["payload"])
        if row["seq"] != i or row["previous"] != previous or digest(
                [i, row["kind"], payload, previous]) != row["hash"]:
            raise ValueError(f"invalid ledger event chain at {path.name}:{i}")
        previous = row["hash"]
    return [row["hash"] for row in rows]


def collect(live, drive):
    live_rows = read_events(live / "registry/events.sqlite")
    git_rows = read_events(GIT_SNAPSHOT / "registry/events.sqlite")
    if (GIT_SNAPSHOT / "registry/events.sqlite").read_bytes() != git(
            "show", f"HEAD:{GIT_SNAPSHOT.as_posix()}/registry/events.sqlite"):
        raise ValueError("Git SQLite checkout differs from its committed object")
    drive_rows = read_events(drive / "events.sqlite")
    chain = [row[4] for row in live_rows]
    lineages = {"live_sqlite": chain, "git_sqlite": [row[4] for row in git_rows],
                "git_jsonl": chain_jsonl(GIT_SNAPSHOT / "registry/events_snapshot.jsonl"),
                "drive_sqlite": [row[4] for row in drive_rows],
                "drive_jsonl": chain_jsonl(drive / "events_snapshot.jsonl")}
    for label, observed in lineages.items():
        if observed != chain[:len(observed)]:
            raise ValueError(f"official event chain diverged at {label}")

    def memory(root, read_bytes):
        latest = hashed(read_bytes(root / "LATEST.json"))
        files = {p.name: read_bytes(p) for p in sorted(root.glob("revision-*.json"))}
        revisions = {name: hashed(raw.replace(b"\r\n", b"\n")) for name, raw in files.items()}
        if not revisions or latest != hashed(files[max(files)]):
            raise ValueError(f"memory latest/revision mismatch at {root}")
        return {"revision": int(max(revisions)[9:-5]), "latest_sha256": latest,
                "revision_count": len(revisions), "revisions": revisions,
                "raw_revision_chain_sha256": digest({name: hashed(data) for name, data in files.items()})}

    memories = {key: memory(root / "memory", reader) for key, root, reader in (
        ("live", live, Path.read_bytes), ("drive", drive, Path.read_bytes),
        ("git", GIT_SNAPSHOT, lambda p: git("show", f"HEAD:{p.as_posix()}")))}
    for observed in memories.values():
        if any(memories["live"]["revisions"].get(k) != v for k, v in observed["revisions"].items()):
            raise ValueError("ResearchMemory lineage diverged")
    completed = {json.loads(row[2])["cycle_id"] for row in live_rows if row[1] in ("CYCLE_COMPLETE", "CYCLE_COMPLETED")}
    completion = {"live": len(completed),
                  "git_snapshot_present": sum((GIT_SNAPSHOT / "cycles" / c).is_dir() for c in completed),
                  "drive_archive_present": sum((drive / "cycles" / f"cycle_{c}.tar.gz").is_file() for c in completed),
                  "cycle_id_set_sha256": digest(sorted(completed))}
    live_intents = {p.relative_to(live).as_posix(): hashed(p.read_bytes()) for p in (live / "slots").glob("*/INTENT.json")}
    tree = git("rev-parse", f"HEAD:{GIT_SNAPSHOT.as_posix()}").decode().strip()
    if tree != git("rev-parse", f"{BASE}:{GIT_SNAPSHOT.as_posix()}").decode().strip():
        raise ValueError("versioned research snapshot tree changed")
    git_protected = ["cycles/ag-b08b25c1adb745ff/" + name for name in ("INPUT.json", "PROPOSAL.json", "SCIENTIFIC_HOLD.json")]
    git_protected += ["hypotheses/preregistrations/H-P18-C15-DIAGNOSTIC-V2.json", *sorted(live_intents)]
    protected = {}
    for name in git_protected:
        mapped = "experiments/" + name.removeprefix("cycles/") if name.startswith("cycles/") else name
        source_path = live / mapped
        object_path = (GIT_SNAPSHOT / name).as_posix()
        available = subprocess.run(["git", "cat-file", "-e", f"{BASE}:{object_path}"],
                                   capture_output=True).returncode == 0
        if available:
            blob = git("show", f"HEAD:{object_path}")
            base = git("show", f"{BASE}:{object_path}")
            if blob != base or source_path.read_bytes().replace(b"\r\n", b"\n") != blob.replace(b"\r\n", b"\n"):
                raise ValueError(f"live / Git protected object changed: {name}")
            protected[name] = hashed(blob)
    return {
        "scope": "READ_ONLY", "observed_utc": datetime.now(timezone.utc).isoformat(),
        "work_head": git("rev-parse", "HEAD").decode().strip(),
        "remote_head": git("ls-remote", "origin", BRANCH).decode().split()[0],
        "official_worktree_head": git("-C", "C:/pm-ag-workspace/ProtoMind-Growth-worktree",
                                      "rev-parse", "HEAD").decode().strip(),
        "lineages": {label: {"events": len(values), "head": values[-1], "sequence_sha256": digest(values)}
                     for label, values in lineages.items()},
        "memory": {label: {k: v for k, v in observed.items() if k != "revisions"}
                   | {"revision_chain_sha256_lf": digest(observed["revisions"])}
                   for label, observed in memories.items()},
        "completion": completion,
        "live_intent_count": len(live_intents), "live_intents_sha256": digest(live_intents),
        "protected_git_match_count": len(protected), "protected_git_objects_sha256": digest(protected),
        "git_research_snapshot_tree": tree,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    snapshot = collect(LIVE, DRIVE)
    if args.before:
        before = json.loads(args.before.read_bytes())
        keys = ("lineages", "memory", "completion", "official_worktree_head", "live_intent_count",
                "live_intents_sha256", "protected_git_match_count", "protected_git_objects_sha256",
                "git_research_snapshot_tree")
        snapshot["unchanged_vs_before"] = {key: snapshot[key] == before[key] for key in keys}
        if not all(snapshot["unchanged_vs_before"].values()):
            raise ValueError("one or more official observations changed")
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(snapshot, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
