"""Capture only hashes and counts; query official SQLite sources in read-only mode."""
import argparse
import hashlib
import json
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from pm_autonomous.core import digest, sha_file


def read_events(path, *, slot=False):
    query = ("SELECT seq, kind, payload, prev_hash, row_hash FROM slot_events ORDER BY seq" if slot
             else "SELECT seq, kind, payload, previous, hash FROM events ORDER BY seq")
    wal = Path(str(path) + "-wal").exists()
    if wal and not Path(str(path) + "-shm").exists():
        raise RuntimeError("read-only WAL access requires an existing shared-memory index")
    flags = "?mode=ro" if wal else "?mode=ro&immutable=1"
    with closing(sqlite3.connect(path.resolve().as_uri() + flags, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        rows = db.execute(query).fetchall()
    head = "0"*64
    for index, (seq, kind, payload, previous, current) in enumerate(rows, 1):
        if seq != index or previous != head or digest([seq, kind, payload, previous]) != current:
            raise ValueError("official event chain mismatch")
        head = current
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    parser.add_argument("drive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    root = Path("research_snapshots/antigravity")
    v1 = args.live / "experiments/ag-b08b25c1adb745ff"
    slot = args.live / "slots/4642f3806b6a4a1582fe0aa6f85f64ef"
    rows = read_events(args.live / "registry/events.sqlite")
    snapshot = [json.loads(r) for r in (args.drive / "events_snapshot.jsonl").read_text(encoding="utf-8").splitlines()]
    hash_chain = [r[4] for r in rows]
    drive_rows = read_events(args.drive / "events.sqlite")
    drive_chain = [r[4] for r in drive_rows]
    if (drive_chain != hash_chain[:len(drive_chain)]
            or [r["hash"] for r in snapshot] != hash_chain[:len(snapshot)]):
        raise ValueError("Drive snapshot diverges from the live SQLite ledger")
    slot_rows = read_events(slot / "slot/dispatch.sqlite", slot=True)
    preserved = [v1 / n for n in ("INPUT.json", "PROPOSAL.json", "SCIENTIFIC_HOLD.json")]
    preserved += [slot / "INTENT.json", args.live / "hypotheses/preregistrations/H-P18-C15-DIAGNOSTIC-V2.json"]
    for path in preserved:
        relative = path.relative_to(args.live).as_posix().replace("experiments/", "cycles/", 1)
        versioned = subprocess.check_output(["git", "show", f"HEAD:{(root / relative).as_posix()}"])
        if sha_file(path) != hashlib.sha256(versioned).hexdigest():
            raise ValueError(f"live and versioned boundary differ: {relative}")
    latest = args.live / "memory/LATEST.json"
    memory = {p.name: sha_file(p) for p in sorted(latest.parent.glob("revision-*.json"))}
    revision = max(memory)
    if sha_file(latest) != memory[revision]:
        raise ValueError("live latest memory differs from highest revision")
    result = {
        "source": "Live SQLite, V1 and live slot; Drive SQLite and JSONL prefix cross-check; read-only",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "events": len(rows), "head": hash_chain[-1], "event_hashes": hash_chain,
        "jsonl_event_count": len(snapshot), "drive_sqlite_events": len(drive_rows),
        "completed": len({json.loads(r[2])["cycle_id"] for r in rows if r[1] in ("CYCLE_COMPLETE", "CYCLE_COMPLETED")}),
        "latest_memory": int(revision.removeprefix("revision-").removesuffix(".json")),
        "latest_memory_sha256": sha_file(latest),
        "memory_revisions": memory,
        "track_boundary_sha256": {p.relative_to(args.live).as_posix(): sha_file(p) for p in preserved},
        "v1_slot_kinds": [r[1] for r in slot_rows], "v1_slot_head": slot_rows[-1][4],
    }
    if args.before:
        before = json.loads(args.before.read_text(encoding="utf-8"))
        result["prior_prefix_preserved"] = before["event_hashes"] == hash_chain[:before["events"]]
        result["prior_boundaries_preserved"] = all(result[k] == before[k] for k in (
            "track_boundary_sha256", "v1_slot_kinds", "v1_slot_head"))
        result["prior_memory_revisions_preserved"] = all(result["memory_revisions"].get(name) == value
                                                         for name, value in before["memory_revisions"].items())
        result["new_events_in_range"] = [
            {"sequence": r[0], "kind": r[1], "event_hash": r[4],
             "cycle15_related": any(key in r[2] for key in (
                 "ag-b08b25c1adb745ff", "H-P18-C15-DIAGNOSTIC-V2", "4642f3806b6a4a1582fe0aa6f85f64ef"))}
            for r in rows[before["events"]:]
        ]
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
