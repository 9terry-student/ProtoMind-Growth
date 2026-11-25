"""Phase 0 audit for P18 H015: H014 integrity, live ops, and 54-root + derived-seed zero-overlap check."""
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


def all_protocol_roots(p: dict) -> list:
    roots = []
    for sec in ("tuning", "temporal_families", "cross_world_t7", "aux_boundary_scope"):
        for xs in p[sec].values():
            roots.extend(xs)
    return sorted(roots)


def run(out: Path):
    p = load(PKG / "H015_PROTOCOL.json")
    roots = all_protocol_roots(p)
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
    h014_zip = Path("C:/pm-h014-evidence/DRIVE_CLOUD_REDOWNLOAD.zip")
    h014_sha = sha(h014_zip.read_bytes())
    assert h014_sha == "aeefa7432ba69360279bb871948625a94bc7753771f7ca6abf86f35ca3867bf5"
    with zipfile.ZipFile(h014_zip) as z:
        m = json.loads(z.read("ARCHIVE_SHA256_MANIFEST.json"))
        assert m["entry_count"] == 2986

    zips = [q for q in drive.glob("p18_*/*.zip") if "_h014" not in str(q) and "_h015" not in str(q)] + [h014_zip]
    for f in zips:
        with zipfile.ZipFile(f) as z:
            for k in z.namelist():
                if Path(k).suffix.lower() in types:
                    scan(f.name + "/" + k, z.read(k), "archive_members")

    # Include H011 derived (+307), H009, H013 rejected, AND H014 derived (+404, +7717)
    h11 = load(PKG.parent / "p18_adaptive_core_h011/H011_PROTOCOL.json")
    h11_der = {s + 307 for xs in h11["phases"]["phase2"]["families"].values() for s in xs}
    h14_roots = load(PKG.parent / "p18_discovery_core_h014/evidence/SEED_AUDIT.json")["roots"]
    h14_der = {s + 404 for s in h14_roots} | {s + 7717 for s in h14_roots}
    h09 = PKG.parent / "p18_wdg02_h009/evidence"
    h13_rej = load(PKG.parent / "p18_discovery_core_h013/evidence/SEED_AUDIT_REJECTED.json")["roots"]
    protected = (
        {771105}
        | h11_der
        | h14_der
        | set(load(h09 / "SEED_AUDIT.json")["seed_values"])
        | set(load(h09 / "SEED_AUDIT_REJECTED.json")["seed_values"])
        | set(h13_rej)
    )
    if protected.intersection(roots):
        matches["explicit_historical_and_derived"] = sorted(protected.intersection(roots))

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
        "roots": roots,
        "root_count": len(roots),
        "matches": matches,
        "scanned": dict(counts),
        "protected_inherited_and_derived_values": len(protected),
        "h014_zip_sha256": h014_sha,
        "h014_manifest_entries": 2986,
        "operations": status,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "SEED_AUDIT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(matches))


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
