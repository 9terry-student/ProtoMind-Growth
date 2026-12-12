"""Read the omission certificates only. Which different targets have directly comparable outputs?"""
import gzip,json
from itertools import combinations
from pathlib import Path
import sys
from zipfile import ZipFile
from fkc047.observe import digest
from fkc053.verify import need
from fkc054.run import checksum
from fkc058.run import write
from fkc078.run import plan_for
from fkc078.choice import get
from fkc078.source import ROOT


def rows(folder,s):
    p=plan_for("confirmatory");cfg=get(p,s)
    z=json.loads((ROOT/"results"/f"confirmatory_{s}_contrasts.json").read_bytes())
    f=folder/z["archive"]["name"]
    need(checksum(f)==z["archive"]["sha256"],"changed archive")
    records={};pairs=[];count=0;arms=0
    with ZipFile(f) as archive:
        for label,response in z["runs"].items():
            b=archive.read(f"{s}/{label}.assessment.json.gz")
            u=json.loads(gzip.decompress(b))
            need(u["digest"]==digest(u["assessment"])==response["assessment_digest"],"wrong assay")
            for t,verdict,x in zip(cfg["ordered_targets"],response["targets"],u["assessment"]["targets"],strict=True):
                need(t["key"]==verdict["key"]==x["key"] and x["status"]==verdict["status"],"wrong target")
                if x["status"]!="ABSENT_CERTIFIED":continue
                arms+=1;w=x["witnesses"];count+=len(w["by_comparator"])
                q=records.setdefault(t["ordinal"],{})
                for i,h,v in w["inputs"]:
                    need(h==digest(v) and (i not in q or q[i]==v),"different return on same input")
                    q[i]=v
    for a,b in combinations(sorted(records),2):
        x,y=records[a],records[b];common=sorted(x.keys()&y.keys())
        different=[i for i in common if x[i]!=y[i]]
        pairs.append([a,b,common,different])
    return {"seed":s,"comparisons":count,"losses":arms,"pairs_with_common_inputs_and_distinctions":pairs,
            "status":"READBACK_ONLY_NO_NEW_PROBES"}


if __name__=="__main__":
    result=[rows(Path(sys.argv[1]),s) for s in (54113,54139)]
    write(ROOT/"retrospective"/"pairwise.json",result);print(result)
