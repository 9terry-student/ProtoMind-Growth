"""Phase 0 audit: H013 integrity, live operations, and 50-root zero-overlap seed check."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import zipfile

PKG = Path(__file__).resolve().parent
OFF = Path("C:/pm-ag-workspace/research")


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def run(out: Path):
    p = load(PKG / "H014_PROTOCOL.json")
    roots = [s for sec in ("tuning", "families") for xs in p[sec].values() for s in xs]
    assert len(set(roots)) == len(roots) and 771105 not in roots
    look = set(map(str, roots))
    matches = {}
    counts = Counter()
    numeric = re.compile(r"(?<![\w.])\d{6}(?!\w)")

    def scan(k: str, raw: bytes, kind: str):
        overlap = sorted(look & set(numeric.findall(raw.decode("utf-8", "ignore"))))
        if overlap:
            matches[k] = overlap
        counts[kind] += 1

    types = {".json", ".jsonl", ".md", ".csv", ".py", ".txt"}
    for f in subprocess.check_output(["git", "ls-files", "-z"], cwd=PKG.parent).decode().split("\0"):
        if not f:
            continue
        if Path(f).suffix.lower() in types and not f.startswith(PKG.name + "/"):
            scan(f, (PKG.parent / f).read_bytes(), "tracked")

    for f in (OFF / "authority").glob("*SEED_REGISTRY.json"):
        scan(str(f), f.read_bytes(), "official_seed_catalogues")

    drive = Path("G:/\uB0B4 \uB4DC\uB77C\uC774\uBE0C/ProtoMind-Archive")
    h013_zip = Path("C:/pm-h013-evidence/DRIVE_CLOUD_REDOWNLOAD.zip")
    h013_sha = sha(h013_zip.read_bytes())
    assert h013_sha == "7c1313631fb99d8d3ff6bb3b37aaf81efd29d4f91af8daf58ce42407d592e8c9"
    with zipfile.ZipFile(h013_zip) as z:
        m = json.loads(z.read("ARCHIVE_SHA256_MANIFEST.json"))
        assert m["entry_count"] == 3215

    zips = [q for q in drive.glob("p18_*/*.zip") if "_h013" not in str(q) and "_h014" not in str(q)] + [h013_zip]
    for f in zips:
        with zipfile.ZipFile(f) as z:
            for k in z.namelist():
                if Path(k).suffix.lower() in types:
                    scan(f.name + "/" + k, z.read(k), "archive_members")

    h11 = load(PKG.parent / "p18_adaptive_core_h011/H011_PROTOCOL.json")
    derived = {s + 307 for xs in h11["phases"]["phase2"]["families"].values() for s in xs}
    h09 = PKG.parent / "p18_wdg02_h009/evidence"
    h13_rej = load(PKG.parent / "p18_discovery_core_h013/evidence/SEED_AUDIT_REJECTED.json")["roots"]
    protected = (
        {771105}
        | derived
        | set(load(h09 / "SEED_AUDIT.json")["seed_values"])
        | set(load(h09 / "SEED_AUDIT_REJECTED.json")["seed_values"])
        | set(h13_rej)
    )
    if protected.intersection(roots):
        matches["explicit_historical_values"] = sorted(protected.intersection(roots))

    status = {}
    for f in (OFF, OFF / "continuous_cpu"):
        t = load(f / "state/STATUS.json")
        m = load(f / "memory/LATEST.json")
        status[f.name] = {
            "status": t["status"],
            "cycle": t.get("cycle_path", t.get("current_cycle")),
            "rev": m.get("revision", m.get("revisions")),
        }

    def ro(path: Path):
        return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)

    with ro(OFF.parent / "broker/ledger/leases.sqlite") as db:
        status["leases"] = dict(db.execute("select state,count(*) from leases group by state"))
        status["remote_intents"] = dict(db.execute("select status,count(*) from remote_intents group by status"))

    slots = Counter()
    for f in (OFF / "slots").glob("*/slot/dispatch.sqlite"):
        with ro(f) as db:
            q = db.execute("select kind from slot_events order by seq desc limit 1").fetchone()
            if q:
                slots.update(q)
    status["slots"] = dict(slots)

    result = {
        "passed": not matches,
        "roots": sorted(roots),
        "root_count": len(roots),
        "matches": matches,
        "scanned": dict(counts),
        "protected_inherited_values": len(protected),
        "h013_zip_sha256": h013_sha,
        "h013_manifest_entries": 3215,
        "operations": status,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "SEED_AUDIT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(matches))


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
