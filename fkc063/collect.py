"""Read verified cohorts and authenticate each actual native archive."""
import argparse,json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc054.run import checksum
from fkc058.run import write
from .run import plan_for
from .verify import summary


def collect(p,reports,pack,dest):
    rows=[];accounts=[];cpu=0.
    for s in p["seeds"]:
        x=json.loads((reports/f"{s}.json").read_bytes())
        r=json.loads((pack/f"{s}.json").read_bytes())
        if x["status"]!="PASSED" or x["cohort"]!=p["cohort"] or [o["seed"] for o in x["lineages"]]!=[s] or r["seeds"]!=[s]:
            raise ValueError("unverified or unsealed seed")
        f=pack/r["name"]
        if checksum(f)!=r["sha256"] or f.stat().st_size!=r["bytes"]:
            raise ValueError("changed archive")
        with ZipFile(f) as z:
            if len(z.namelist())!=2*len(p["blocks"]) or set(z.namelist())!=set(r["members"]) or any(sha256(z.read(k)).hexdigest()!=h for k,h in r["members"].items()):
                raise ValueError("changed atomic archive")
        destf=dest/f.name
        if not destf.exists():
            tmp=destf.with_suffix(".prepared");tmp.write_bytes(f.read_bytes());tmp.replace(destf)
        if checksum(destf)!=r["sha256"]:
            raise ValueError("incorrect final archive")
        accounts.append(r);rows.extend(x["lineages"]);cpu+=x["completed_replay_cpu_s_total"]
    z=summary(p,rows)
    scope=Counter()
    for y in rows:
        scope.update({k:v for k,v in y["detached"]["scope"].items()
                      if k not in ("longest_observed_chain","verified_deep_depths")})
    scope["longest_chain_among_seeds"]=z["verified"]["longest_chain_among_seeds"]
    out={"scope":scope,"native_workers_cpu_s":sum(x["acquisition"]["cpu_s"] for x in rows),
         "successful_native_replay_workers_cpu_s":cpu,"process_peak_RSS_KiB":max(x["maxrss_process_kib"] for x in rows),
         "raw_archive_bytes":sum(x["bytes"] for x in accounts),"native_verified_boundaries":[
            {"seed":x["seed"],"period":x["verified_end"],"state_digest":x["end_state_digest"]} for x in rows]}
    write(dest/f"{p['cohort']}_verification.json",z);write(dest/f"{p['cohort']}_archive_receipts.json",accounts)
    write(dest/f"{p['cohort']}_resource_and_scope.json",out)
    return {k:v for k,v in z.items() if k!="lineages"},out


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort");a.add_argument("reports",type=Path);a.add_argument("pack",type=Path);a.add_argument("dest",type=Path)
    p=a.parse_args();print(collect(plan_for(p.cohort),p.reports,p.pack,p.dest),flush=True)
