"""Verify historical read-only evidence and audit every planned H012 root."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import zipfile

PKG=Path(__file__).resolve().parent
ROOT=PKG.parent
OFF=Path("C:/pm-ag-workspace/research")
OLD=Path("C:/pm-h011-evidence")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    proto=read(PKG/"H012_PROTOCOL.json")
    seeds=[n for kind in ("tuning","eval") for s in proto[kind].values() for n in s]
    assert len(set(seeds))==len(seeds) and 771105 not in seeds
    targets=set(map(str,seeds))
    term=re.compile(r"(?<![\w.])\d{6}(?!\w)")
    collisions={}
    counts=Counter()
    def scan(b,name,kind):
        xs=targets & set(term.findall(b.decode("utf-8","ignore")))
        if xs:
            collisions[name]=sorted(xs)
        counts[kind]+=1
    for f in subprocess.check_output(["git","ls-files","-z"],cwd=ROOT).decode().split("\0"):
        if not f.startswith(PKG.name+"/") and Path(f).suffix.lower() in (".md",".json",".jsonl",".csv",".py",".txt"):
            scan((ROOT/f).read_bytes(),f,"tracked")
    for f in (OFF/"authority").glob("*SEED_REGISTRY.json"):
        scan(f.read_bytes(),str(f),"authority")
    drive=Path("G:/\uB0B4 \uB4DC\uB77C\uC774\uBE0C/ProtoMind-Archive")
    archives=sorted(drive.glob("p18_*/*.zip"))
    archives=[p for p in archives if "_h012" not in str(p) and "_h011" not in str(p)]+[OLD/"DRIVE_CLOUD_REDOWNLOAD.zip"]
    hashes={}
    for p in archives:
        with zipfile.ZipFile(p) as z:
            if p.parent==OLD:
                hashes["H011"]=sha(p.read_bytes())
                assert hashes["H011"]=="914118ef6f8e29cd03b6f4988df7bc693e62065b0d979c96df784224f1eb809d"
                manifests=[]
                for entry in z.namelist():
                    if "MANIFEST" in entry.upper() and entry.endswith(".json"):
                        j=json.loads(z.read(entry))
                        items=j.get("entries")
                        table={v["archive_path"]:v["sha256"] for v in items} if isinstance(items,list) else None
                        for candidate in (table,j.get("sha256_by_entry"),j.get("files"),j.get("sha256"),j):
                            if isinstance(candidate,dict) and len(candidate)==476 and all(k in z.namelist() for k in candidate):
                                manifests.append(candidate)
                assert manifests and all(sha(z.read(k))==(v if isinstance(v,str) else v["sha256"]) for k,v in manifests[0].items())
            for name in z.namelist():
                if Path(name).suffix.lower() in (".md",".json",".jsonl",".csv",".py",".txt"):
                    scan(z.read(name),p.name+"/"+name,"archive")
    roots=lambda p:{read(f)["seed"] for f in p.glob("P1_*.json")}
    equal=[]
    revisions=Counter()
    for p in (OLD/"phase3").glob("P3_*.json"):
        arms=read(p)["arms"]
        l,r=arms["LEARNED_DEP_REVISION"],arms["FREEZABLE_SLOTS"]
        equal.append(all(l[k]==r[k] for k in ("adapt_all_mse","functional_output_drift_sq")))
        revisions[l["revision_event"]]+=1
        if "revised_slots" in l:
            revisions["slot_ids_in_summary"]+=1
    hist=read(ROOT/"p18_adaptive_core_h011/H011_PROTOCOL.json")
    foreign=[s+307 for ss in hist["phases"]["phase2"]["families"].values() for s in ss]
    h11aud=read(ROOT/"p18_adaptive_core_h011/evidence/SEED_AUDIT.json")
    assert not targets.intersection(map(str,foreign))
    status={}
    for base in (OFF,OFF/"continuous_cpu"):
        x=read(base/"state/STATUS.json")
        mem=read(base/"memory/LATEST.json")
        status[base.name]={"status":x["status"],"cycle":x.get("cycle_path",x.get("current_cycle")),
                           "revision":mem.get("revision",mem.get("revisions"))}
    def conn(p):
        return sqlite3.connect(f"file:{p.as_posix()}?mode=ro",uri=True)
    with conn(OFF.parent/"broker/ledger/leases.sqlite") as db:
        status["leases"]=dict(db.execute("select state,count(*) from leases group by state"))
        status["remote_intents"]=dict(db.execute("select status,count(*) from remote_intents group by status"))
    slots=Counter()
    for f in (OFF/"slots").glob("*/slot/dispatch.sqlite"):
        with conn(f) as db:
            row=db.execute("select kind from slot_events order by seq desc limit 1").fetchone()
            if row:
                slots.update(row)
    status["slots"]=dict(slots)
    evidence={"passed":not collisions,"tuning":proto["tuning"],"eval":proto["eval"],"scanned":dict(counts),
              "collisions":collisions,"archive_sha256":hashes,"h011_archive_verified_entries":476,
              "h011_phase1_v1_v2_overlap":len(roots(OLD/"phase1") & roots(OLD/"phase1_v1_failed_gate")),
              "h011_phase3_exact_ties":sum(equal),"h011_phase3_worlds":len(equal),"h011_revision_events":dict(revisions),
              "h011_partner_seeds":sorted(foreign),"h011_partners_in_formal_audit":sorted(set(foreign) & set(h11aud["planned"])),
              "operations":status}
    (out/"AUDIT.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print({k:v for k,v in evidence.items() if k not in ("tuning","eval","h011_partner_seeds")})
    raise SystemExit(bool(collisions))


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
