"""Audit older evidence, operational state and every actual H013 world root."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import zipfile

PKG=Path(__file__).resolve().parent
OFF=Path("C:/pm-ag-workspace/research")


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def run(out):
    p=load(PKG/"H013_PROTOCOL.json")
    roots=[s for section in ("tuning","families") for xs in p[section].values() for s in xs]
    assert len(set(roots))==len(roots) and 771105 not in roots
    look=set(map(str,roots))
    matches={}
    counts=Counter()
    numeric=re.compile(r"(?<![\w.])\d{6}(?!\w)")
    def scan(k,raw,kind):
        overlap=sorted(look&set(numeric.findall(raw.decode("utf-8","ignore"))))
        if overlap:
            matches[k]=overlap
        counts[kind]+=1
    types={".json",".jsonl",".md",".csv",".py",".txt"}
    for f in subprocess.check_output(["git","ls-files","-z"],cwd=PKG.parent).decode().split("\0"):
        if Path(f).suffix.lower() in types and not f.startswith(PKG.name+"/"):
            scan(f,(PKG.parent/f).read_bytes(),"tracked")
    for f in (OFF/"authority").glob("*SEED_REGISTRY.json"):
        scan(str(f),f.read_bytes(),"official_seed_catalogues")
    drive=Path("G:/\uB0B4 \uB4DC\uB77C\uC774\uBE0C/ProtoMind-Archive")
    parent=Path("C:/pm-h012-evidence/DRIVE_CLOUD_REDOWNLOAD.zip")
    ha=sha(parent.read_bytes())
    assert ha=="c956158cd9d4f1e391436c8af3b8dbe5715fa4ba7d9caf3b9b6e7d3a1a35a9f5"
    for f in [q for q in drive.glob("p18_*/*.zip") if "_h012" not in str(q) and "_h013" not in str(q)]+[parent]:
        with zipfile.ZipFile(f) as z:
            if f==parent:
                manifest=json.loads(z.read("ARCHIVE_SHA256_MANIFEST.json"))["files"]
                assert len(manifest)==1136 and all(sha(z.read(k))==v for k,v in manifest.items())
            for k in z.namelist():
                if Path(k).suffix.lower() in types:
                    scan(f.name+"/"+k,z.read(k),"archive_members")
    # Concrete roots absent from earlier official audit lists still count as historical exposures.
    h11=load(PKG.parent/"p18_adaptive_core_h011/H011_PROTOCOL.json")
    derived={s+307 for xs in h11["phases"]["phase2"]["families"].values() for s in xs}
    h09=PKG.parent/"p18_wdg02_h009/evidence"
    protected={771105}|derived|set(load(h09/"SEED_AUDIT.json")["seed_values"])|set(load(h09/"SEED_AUDIT_REJECTED.json")["seed_values"])
    if protected.intersection(roots):
        matches["explicit_historical_values"]=sorted(protected.intersection(roots))
    status={}
    for f in (OFF,OFF/"continuous_cpu"):
        t=load(f/"state/STATUS.json"); m=load(f/"memory/LATEST.json")
        status[f.name]={"status":t["status"],"cycle":t.get("cycle_path",t.get("current_cycle")),"rev":m.get("revision",m.get("revisions"))}
    def ro(p):
        return sqlite3.connect(f"file:{p.as_posix()}?mode=ro",uri=True)
    with ro(OFF.parent/"broker/ledger/leases.sqlite") as db:
        status["leases"]=dict(db.execute("select state,count(*) from leases group by state"))
        status["remote_intents"]=dict(db.execute("select status,count(*) from remote_intents group by status"))
    slots=Counter()
    for f in (OFF/"slots").glob("*/slot/dispatch.sqlite"):
        with ro(f) as db:
            q=db.execute("select kind from slot_events order by seq desc limit 1").fetchone()
            if q: slots.update(q)
    status["slots"]=dict(slots)
    result={"passed":not matches,"roots":sorted(roots),"matches":matches,"scanned":dict(counts),
            "protected_inherited_values":len(protected),"h012_sha256":ha,"h012_entries":1136,"operations":status}
    out.mkdir(parents=True,exist_ok=True)
    (out/"AUDIT.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result)
    raise SystemExit(bool(matches))


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
