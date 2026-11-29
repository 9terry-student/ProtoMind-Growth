"""Archive raw root records and failure traces with byte-exact readback."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZIP_STORED,ZipFile

HERE=Path(__file__).resolve().parent
BUDGET=15*1024**2


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def batches(files):
    a,n=[],0
    for f in files:
        size=f.stat().st_size
        if a and size+n>BUDGET:
            yield a
            a,n=[],0
        a.append(f)
        n+=size
    if a:
        yield a


def bundle(target,files,base):
    with ZipFile(target,"x",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for f in files:
            z.write(f,f.relative_to(base).as_posix(),compress_type=ZIP_STORED if f.suffix==".gz" else ZIP_DEFLATED)
    with ZipFile(target) as z:
        assert z.testzip() is None
        for f in files:
            assert hashlib.sha256(z.read(f.relative_to(base).as_posix())).hexdigest()==sha(f)


def life_curves(src,out):
    cells={}
    for f in sorted(src.glob("root-*.json")):
        life=json.loads(f.read_bytes())
        for scenario,a in life["arms"].items():
            for arm,run in a.items():
                for row in run["lives"]:
                    key=(scenario,arm,row["life"]+1)
                    values=[row[k] for k in ("risk","observations_cumulative","cpu_cumulative","memory_bytes","parameter_count","stop","goal")]
                    cells.setdefault(key,[]).append(values)
    with out.open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["world","arm","life","risk","observations_cumulative","cpu_cumulative_ns","memory_bytes",
                         "parameter_count","actual_stop_fraction","independent_goal_fraction"])
        for (scenario,arm,life),rows in sorted(cells.items()):
            writer.writerow([scenario,arm,life,*[sum(v)/len(v) for v in zip(*rows)]])


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args()
    root=a.root.resolve()
    proof=json.loads((root/"VERIFICATION.json").read_bytes())
    assert proof["protected_roots_executed"]==0 and proof["exact_reexecution"]==2 and proof["exact_legacy_overlap"]==4
    evidence=HERE/"evidence"
    evidence.mkdir()
    for name,count in proof["stage_counts"].items():
        src=root/"runs"/name
        files=sorted(src.glob("root-*"))
        meta=[p for p in src.iterdir() if p.is_file() and p not in files]
        assert len(files)==count
        for f in files:
            assert sha(f)==proof["raw_sha256"][f.relative_to(root).as_posix()]
        for j,group in enumerate(batches(files),1):
            bundle(evidence/f"RPI_{name}_{j:02d}.zip", sorted(group+meta),root)
    for f in root.iterdir():
        if f.is_file() and f.suffix in (".json",".csv",".png"):
            shutil.copy2(f,evidence/f.name)
    for name in ("rpiLife001","rpiOrder001"):
        src=root/"runs"/name
        if (src/"COMPLETE.json").exists():
            shutil.copy2(src/"COMPLETE.json",evidence/f"{name}-summary.json")
        if name=="rpiLife001" and src.exists():
            life_curves(src,evidence/"RPI_LIFETIME_COST_CURVES.csv")
    assert (evidence/"RPI_COST_CURVES.png").exists()
    manifest={}
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            manifest[p.relative_to(HERE).as_posix()]={"bytes":p.stat().st_size,"sha256":sha(p)}
    report={"study":"H-OMEGA-RPI-001","artifacts":manifest,"raw":proof["raw_sha256"],
            "dev_roots":proof["unique_dev_roots"],"protected_roots_executed":0}
    with (evidence/"SHA256_MANIFEST.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print(len(manifest),"preserved artifacts;",len(report["raw"]),"verified root records")


if __name__=="__main__":
    main()
