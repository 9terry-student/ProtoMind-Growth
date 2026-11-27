"""Compare two completed engineering runs of the repaired W2 Unified job."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch


def same(a,b):
    if torch.is_tensor(a):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def main():
    cli=ArgumentParser()
    for name in ("uninterrupted","resumed","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    job="jobs/W2_270001_Rev4_LCEBOF"
    dirs=[args.uninterrupted/job,args.resumed/job]
    def load(file):
        return [torch.load(p/file,weights_only=True,map_location="cpu") for p in dirs]
    a,b=load("checkpoint.pt")
    c,d=load("w4_raw.pt")
    raw_keys=("raw","gates","paths","gauge_raw","branch_controls")
    result={k:same(a[k],b[k]) for k in ("identity","step","theta","opt","rng","logs")}
    result.update({k:same(c[k],d[k]) for k in raw_keys})
    result["step_is_4"]=a["step"]==b["step"]==4
    args.out.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    assert all(result.values())
    print("Candidate controlled process restart: all locked fields equal.")


if __name__=="__main__":
    main()
