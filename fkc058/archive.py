"""Store full real matched conditions, with exact pair and member read-back."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_STORED

from fkc054.run import checksum,validate_checkpoint
from fkc047.run import load
from .intervene import ARMS
from .run import plan_for,write


def archive(source,root,p,seed):
    if seed not in p["seeds"]:
        raise ValueError("unregistered seed archive")
    box=source/str(seed)
    verified=json.loads((box/"input_receipt.json").read_bytes())
    if verified["seed"]!=seed:
        raise ValueError("incorrect acquisition input")
    root.mkdir(exist_ok=True,parents=True)
    target=root/f"{p['cohort']}_{seed}.zip"
    receipt=root/f"{seed}.json"
    if target.exists() or receipt.exists():
        if not (target.exists() and receipt.exists()):
            raise ValueError("unfinished ZIP/receipt; reassess and recover")
        row=json.loads(receipt.read_bytes())
        if row["sha256"]!=checksum(target) or row["seed"]!=seed:
            raise ValueError("sealed archive changed")
        return row
    stage=target.with_suffix(".prepared"); members={}
    with ZipFile(stage,"x",compression=ZIP_STORED) as z:
        def add(f):
            n=f.relative_to(source).as_posix()
            data=f.read_bytes()
            members[n]=sha256(data).hexdigest()
            z.writestr(ZipInfo(n,date_time=(2026,12,12,0,0,0)),data)
        add(box/"input_receipt.json")
        for arm in ARMS:
            add(box/arm/"intervention.json")
            start=p["boundary"]
            for end in p["blocks"]:
                stem=box/arm/f"shared-P{end:02d}"
                c=Path(str(stem)+".checkpoint.json.gz");t=Path(str(stem)+".trace.json.gz")
                cp=load(c);identity=cp["identity"]
                validate_checkpoint(cp,identity,"shared",start,end)
                if (identity["seed"]!=seed or identity["condition"]!=arm or identity["cohort"]!=p["cohort"]
                        or checksum(t)!=cp["trace_sha256"]):
                    raise ValueError("unsealed checkpoint/proof pair")
                add(c);add(t);start=end
    with ZipFile(stage) as z:
        if set(z.namelist())!=members.keys() or len(z.namelist())!=len(members) or any(
                sha256(z.read(n)).hexdigest()!=h for n,h in members.items()):
            raise ValueError("archive readback does not match committed traces")
    stage.replace(target)
    r={"name":target.name,"seed":seed,"cohort":p["cohort"],"sha256":checksum(target),
       "bytes":target.stat().st_size,"members":members}
    write(receipt,r)
    return r


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("output",type=Path);a.add_argument("seed",type=int);v=a.parse_args()
    r=archive(v.source,v.output,plan_for(v.cohort),v.seed)
    print(r["name"],r["sha256"],len(r["members"]),flush=True)
