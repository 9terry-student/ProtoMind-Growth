"""Read-only intake and world-seed audit."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import zipfile

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
PARENT_ROOT = Path("C:/pm-ag-p18-h009")
OFFICIAL = Path("C:/pm-ag-workspace/research")
H009 = Path("C:/pm-h009-codex-evidence/DRIVE_CLOUD_REDOWNLOAD.zip")
DRIVE = Path("G:/\uB0B4 \uB4DC\uB77C\uC774\uBE0C/ProtoMind-Archive")
PREFIX = re.compile(r"(?<![\w.])-?\d{6}(?!\w)")
TYPES = {".json",".jsonl",".csv",".py",".md",".txt"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ro(path):
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro",uri=True)


def operational():
    state = {}
    for base in (OFFICIAL, OFFICIAL/"continuous_cpu"):
        state[base.name] = read(base/"state/STATUS.json")
        state[base.name]["verified_memory_revision"] = read(base/"memory/LATEST.json").get("revision")
        with ro(base/"registry/events.sqlite") as db:
            state[base.name]["registry_event_kinds"] = dict(db.execute("select kind,count(*) from events group by kind"))
    slots = Counter()
    for path in (OFFICIAL/"slots").glob("*/slot/dispatch.sqlite"):
        with ro(path) as db:
            row = db.execute("select kind from slot_events order by seq desc limit 1").fetchone()
            if row:
                slots.update(row)
    state["slot_latest_kinds"] = dict(slots)
    broker = OFFICIAL.parent/"broker"
    candidates = [p for p in broker.rglob("*.sqlite") if "slot" not in str(p)]
    for p in candidates:
        with ro(p) as db:
            tables = [r[0] for r in db.execute("select name from sqlite_master where type='table'") if not r[0].startswith("sqlite_")]
            state[str(p)] = {t:[r[1] for r in db.execute(f"pragma table_info({t})")] for t in tables}
            for t in tables:
                cols=state[str(p)][t]
                for col in ("state","status"):
                    if col in cols:
                        state[str(p)][t + "_counts"] = dict(db.execute(f"select {col},count(*) from {t} group by {col}"))
    return state


def seed_audit(protocol):
    candidates = [s for family in protocol["families"].values() for s in family]
    matches = {}
    counts = Counter()
    lookup = {str(n) for n in candidates}
    def scan(content, label, category):
        values = set(PREFIX.findall(content.decode("utf-8","ignore")))
        clashes = sorted(lookup & values)
        if clashes:
            matches[label] = clashes
        counts[category] += 1
    tracked = subprocess.check_output(["git","ls-files","-z"],cwd=ROOT).decode().split("\0")
    for name in tracked:
        p = ROOT/name
        if p.suffix.lower() in TYPES and not name.startswith(PKG.name+"/"):
            scan(p.read_bytes(),name,"git_tracked")
    registries = [OFFICIAL/"authority"/p for p in ("SEED_REGISTRY.json","DEV_SEED_REGISTRY.json")]
    for p in registries:
        scan(p.read_bytes(),str(p),"authority")
    archives = sorted(DRIVE.glob("p18_wdg*_20261124/*.zip"))
    archives = [p for p in archives if "h009" not in str(p)] + [H009]
    archive_hashes = {}
    explicit = {771105}
    h009 = ROOT/"p18_wdg02_h009/evidence"
    for name in ("SEED_AUDIT.json","SEED_AUDIT_REJECTED.json"):
        explicit.update(read(h009/name)["seed_values"])
    for p in archives:
        archive_hashes[str(p)] = sha(p.read_bytes())
        with zipfile.ZipFile(p) as z:
            if p == H009:
                manifest=json.loads(z.read("ARCHIVE_SHA256_MANIFEST.json"))["sha256_by_entry"]
                if len(manifest)!=410 or not all(sha(z.read(k))==v for k,v in manifest.items()):
                    raise ValueError("H009 manifest mismatch")
            for entry in z.infolist():
                if Path(entry.filename).suffix.lower() in TYPES:
                    scan(z.read(entry),str(p)+"/"+entry.filename,"archive_members")
    expected_h009 = read(h009/"PUBLICATION_RECEIPT.json")["local"]["sha256"]
    if archive_hashes[str(H009)] != expected_h009:
        raise ValueError("H009 archive checksum mismatch")
    if explicit.intersection(candidates):
        matches["explicit_protected_and_h009"] = sorted(explicit.intersection(candidates))
    unique = sorted(set(candidates))
    return {"status":"PASS" if len(unique)==len(candidates) and not matches else "FAIL",
            "planned":unique,"matches":matches,"files_scanned":dict(counts),
            "historical_h009_and_exposed_values":len(explicit),"archive_sha256":archive_hashes}


if __name__ == "__main__":
    from sys import argv
    out = Path(argv[1])
    out.mkdir(parents=True,exist_ok=True)
    (out/"OPERATIONS_RAW.json").write_text(json.dumps(operational(),indent=2),encoding="utf-8")
    audit = seed_audit(read(PKG/"H010_PROTOCOL.json"))
    (out/"SEED_AUDIT.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(audit["status"],len(audit["planned"]),audit["files_scanned"],audit["matches"])
    raise SystemExit(audit["status"]!="PASS")
