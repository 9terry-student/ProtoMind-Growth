"""Finalize a completely checked cohort; copy sealed bytes and aggregate science."""
import argparse,json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc054.run import checksum
from .run import plan_for,write
from .verify import summary


def collect(p,reports,pack,dest):
    rows=[];receipts=[];checks=[]
    for seed in p["seeds"]:
        x=json.loads((reports/f"{seed}.json").read_bytes())
        r=json.loads((pack/f"{seed}.json").read_bytes())
        if x["status"]!="PASSED" or x["cohort"]!=p["cohort"] or [o["seed"] for o in x["lineages"]]!=[seed]:
            raise ValueError("unverified receiver outcome")
        raw=pack/r["name"]
        if r["seed"]!=seed or r["cohort"]!=p["cohort"] or checksum(raw)!=r["sha256"] or raw.stat().st_size!=r["bytes"]:
            raise ValueError("sealed archives and science diverge")
        with ZipFile(raw) as z:
            if set(z.namelist())!=set(r["members"]) or len(z.namelist())!=22 or any(
                    sha256(z.read(n)).hexdigest()!=h for n,h in r["members"].items()):
                raise ValueError("missing condition or altered atomic member")
        receipts.append(r);checks.append(x["verifier_cpu_s"]);rows+=x["lineages"]
        dst=dest/r["name"]
        if dst.exists() and checksum(dst)!=r["sha256"]:
            raise ValueError("final archive mutation")
        if not dst.exists():
            stage=dst.with_suffix(".prepared")
            stage.write_bytes(raw.read_bytes());stage.replace(dst)
    z=summary(p,rows)
    if not z["complete"]:
        raise ValueError("whole-cohort gate was not passed")
    z["sum_verifier_cpu_s"]=sum(checks)
    science={a:Counter() for a in ("donor","self")};resources=Counter();per=[]
    for r in rows:
        t={"seed":r["seed"],"donor":r["donor"],"input_pairs":r["inputs"]["matches"],
           "exact_size_matches":sum(m["size_distance"]==[0,0] for m in r["pairs"]),"per_arm":{}}
        for a,branch in r["outcomes"].items():
            for note in branch["notes"].values():
                resources["acquisition_cpu_s_sum"]+=note["acquisition"]["cpu_s"]
                resources["acquisition_worker_wall_s_sum"]+=note["acquisition"]["wall_s"]
                resources["maximum_worker_RSS_KiB"]=max(resources["maximum_worker_RSS_KiB"],note["maxrss_process_kib"])
                resources["verified_native_review_blocks"]+=1
            if a in science:
                v=branch["science"]
                science[a].update(v["counts"])
                science[a].update({k:v[k] for k in ("active_intermediates_after_withdrawal","intermediates_reused",
                                               "endogenous_reacquired_original_form_count")})
            flat={k:v for k,v in branch.get("science",{}).items() if k not in ("chains","counts")}
            t["per_arm"][a]={"end_digest":branch["end_digest"],"positive_chain_count":len(branch.get("science",{}).get("chains",[])),**flat}
        per.append(t)
    write(dest/f"{p['cohort']}_verification.json",z)
    write(dest/f"{p['cohort']}_archive_receipts.json",receipts)
    write(dest/f"{p['cohort']}_resource_and_scope.json",{"resources":resources,"descendant_counts":science,"per_seed":per})
    return {k:v for k,v in z.items() if k!="lineages"},science


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("reports",type=Path)
    a.add_argument("pack",type=Path);a.add_argument("destination",type=Path);p=a.parse_args()
    print(collect(plan_for(p.cohort),p.reports,p.pack,p.destination),flush=True)
