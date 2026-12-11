"""Package sealed checkpoints and proof traces after verifying each atomic pair."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from fkc046.run import blob
from fkc047.run import load
from fkc054.run import checksum
from .run import plan_for


def package(source, path, plan, seeds):
    names = {}
    stage = path.with_suffix(".prepared")
    if path.exists(): raise FileExistsError(path)
    with ZipFile(stage,"x",compression=ZIP_STORED) as z:
        for s in seeds:
            if s not in plan["seeds"]: raise ValueError("unregistered archive")
            names_seed=[("uncached",plan["comparison"])] + [("shared",p) for p in plan["blocks"]]
            for engine,p in names_seed:
                c = source/str(s)/f"{engine}-P{p:02d}.checkpoint.json.gz"
                t = source/str(s)/f"{engine}-P{p:02d}.trace.json.gz"
                cp = load(c)
                if cp["identity"]["seed"]!=s or cp["identity"]["cohort"]!=plan["cohort"] or cp["arm"]!=engine or cp["end_period"]!=p or checksum(t)!=cp["trace_sha256"]:
                    raise ValueError("unsealed archive")
                for f in (c,t):
                    name=f.relative_to(source).as_posix()
                    data=f.read_bytes()
                    names[name]=sha256(data).hexdigest()
                    z.writestr(ZipInfo(name,date_time=(2026,12,12,0,0,0)),data)
    with ZipFile(stage) as z:
        if z.testzip() is not None or set(z.namelist())!=set(names) or any(sha256(z.read(p)).hexdigest()!=h for p,h in names.items()):
            raise ValueError("archive readback failed")
    stage.replace(path)
    return {"cohort":plan["cohort"],"seeds":list(seeds),"sha256":checksum(path),"name":path.name,
            "bytes":path.stat().st_size,"members":names}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort");a.add_argument("source",type=Path);a.add_argument("path",type=Path)
    a.add_argument("receipt",type=Path);a.add_argument("seeds",type=int,nargs="*");p=a.parse_args()
    plan=plan_for(p.cohort); receipt=package(p.source,p.path,plan,p.seeds or plan["seeds"])
    with p.receipt.open("xb") as f:f.write(blob(receipt)+b"\n")
    print(receipt["name"],receipt["sha256"],receipt["bytes"],flush=True)
