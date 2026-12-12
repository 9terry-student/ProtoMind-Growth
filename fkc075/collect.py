"""Verify raw archives against receipts, retain lineage reports, and apply the fixed verdict."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc054.run import checksum
from fkc058.run import write
from .run import plan_for
from .verify import summary


def collect(p,reports,pack,dest):
    rows=[];receipts=[];probes=[];replay=0.
    for s in p["seeds"]:
        x=json.loads((reports/f"{s}.json").read_bytes())
        r=json.loads((pack/f"{s}.json").read_bytes())
        if x["status"]!="PASSED" or x["cohort"]!=p["cohort"] or [a["seed"] for a in x["lineages"]]!=[s] or r["seeds"]!=[s]:
            raise ValueError("unexpected or incomplete original verifier")
        f=pack/r["name"]
        if f.stat().st_size!=r["bytes"] or checksum(f)!=r["sha256"]:
            raise ValueError("changed archive")
        with ZipFile(f) as z:
            if len(z.namelist())!=2*len(p["blocks"]) or set(z.namelist())!=set(r["members"]) or any(sha256(z.read(n)).hexdigest()!=h for n,h in r["members"].items()):
                raise ValueError("invalid paired member archive")
        out=dest/f.name
        if not out.exists():
            temp=out.with_suffix(".prepared");temp.write_bytes(f.read_bytes());temp.replace(out)
        if checksum(out)!=r["sha256"]:
            raise ValueError("invalid copied native archive")
        probe=x["lineages"][0]["detached"];a=probe["archive"]
        fn=pack.with_name(p["cohort"]+"-shadows")/a["name"]
        if (fn.stat().st_size!=a["bytes"] or checksum(fn)!=a["sha256"]
             or a["members"]!={f"{s}/{s}.json":probe["screen_sha256"],
                             **{f"{s}/{k}.json.gz":r["detached_file_sha256"] for k,r in probe["conditions"].items()}}):
            raise ValueError("missing detached sidecar or condition")
        with ZipFile(fn) as z:
            if (len(z.namelist())!=len(a["members"]) or set(z.namelist())!=set(a["members"])
               or any(sha256(z.read(n)).hexdigest()!=h for n,h in a["members"].items())
               or json.loads(z.read(f"{s}/{s}.json"))["selection"]!=probe["screen"]):
                raise ValueError("detached condition/member mismatch")
        copied=dest/fn.name
        if not copied.exists():
            k=copied.with_suffix(".prepared");k.write_bytes(fn.read_bytes());k.replace(copied)
        if checksum(copied)!=a["sha256"]:raise ValueError("invalid copied detached archive")
        probes.append(a)
        rows.extend(x["lineages"]);receipts.append(r);replay+=x["completed_native_replay_cpu_s"]
    z=summary(p,rows)
    cpu={"native_workers_cpu_s":sum(x["acquisition"]["cpu_s"] for x in rows),
         "native_replay_workers_cpu_s":replay,"scope_check_workers_cpu_s":sum(x["verifier_assay_cpu_s"] for x in rows),
         "of_which_detached_operator_and_proof_cpu_s":sum(x["detached"]["detached_cpu_s"] for x in rows),
         "detached_archive_bytes":sum(a["bytes"] for a in probes),
         "raw_archives_bytes":sum(r["bytes"] for r in receipts),"peak_acquisition_RSS_KiB":max(x["maxrss_process_kib"] for x in rows),
         "native_verified_boundaries":[{"seed":x["seed"],"period":x["verified_end"],"state_digest":x["end_state_digest"]} for x in rows]}
    for suffix,arg in (("verification",z),("archive_receipts",receipts),("detached_receipts",probes),("resource_and_scope",cpu)):
        write(dest/f"{p['cohort']}_{suffix}.json",arg)
    return {k:v for k,v in z.items() if k!="lineages"},cpu


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("reports",type=Path);a.add_argument("pack",type=Path);a.add_argument("dest",type=Path);x=a.parse_args()
    print(collect(plan_for(x.cohort),x.reports,x.pack,x.dest),flush=True)
