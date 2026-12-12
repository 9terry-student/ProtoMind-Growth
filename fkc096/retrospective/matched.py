"""Disaggregate the registered and non-registered matched agenda contrasts."""
from collections import Counter
from time import process_time,perf_counter
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
import json,sys
from fkc046.run import blob
from fkc053.verify import need
from fkc096.source import ROOT
from fkc096.archive import put_atomic

def run(dest):
    wall=perf_counter();cpu=process_time()
    d=json.loads((ROOT/"results"/"confirmatory_verification.json").read_bytes())
    packet=[];aggregate=Counter()
    for r in d["lineages"]:
        v=r["outcome"];parts=v["details"];n=parts["N"]
        shadows={x["period"]:x for x in n["changes"]}
        examples=[]
        for x in n["trials"]:
            if x["period"]<=100 or not x.get("strict_new_test"):continue
            s=shadows[x["period"]];a=s["scheduled"][x["slot"]]
            need(a[0]==x["key"] and x["absent_neutral"]==all(k!=a[0] and p!=a[1] for k,p in s["neutral"]) and
                 x["absent_equal"]==all(k!=a[0] and p!=a[1] for k,p in s["equal"]),"schedule")
            examples.append({"period":x["period"],"slot":x["slot"],"row":x["row"],"actual":a,
                             "neutral":s["neutral"],"matched":s["equal"],"live_count":s["live_count"],
                             "available":s["available"],"full_matched_slate":s["equal"]==s["scheduled"],
                             "missing_without_mask":x["absent_neutral"]})
        z=Counter()
        z.update(trials=len(examples),missing_without_mask=sum(t["missing_without_mask"]for t in examples),
                 full_matched_slate=sum(t["full_matched_slate"]for t in examples),
                 boundary_count=len(shadows),count_ties=sum(s["live_count"]==s["available"] for s in shadows.values()),
                 full_repeated_slate=sum(s["scheduled"]==s["equal"] for s in shadows.values()))
        for m,item in parts.items():
            z[m+"_strict_principal"]=sum(bool(f["principal"] and f["period"]>100 and
                all(next(t for t in item["trials"]if t["row"]==h["row"]).get("strict_new_test")for h in f["observations"]))
                for f in item["formations"])
        packet.append({"seed":r["seed"],"examples":examples,"counts":dict(z)});aggregate+=z
    out={"scope":"Descriptive; full-slate equality is stricter than absence or presence of an individual question. Principal grouping is descriptive only.",
         "counts":dict(aggregate),"histories":packet,"cpu_s":process_time()-cpu,"wall_s":perf_counter()-wall,
         "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    put_atomic(dest/"matched_detail.json",blob(out)+b"\n")
    print(out["counts"])
if __name__=="__main__":run(Path(sys.argv[1]))
