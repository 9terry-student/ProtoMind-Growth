"""Nonvoting accounting: distinguish equal slots, identical observations and actual verifier work."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json,gzip
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from fkc047.observe import digest
from fkc053.verify import need
from ..source import ROOT,PARENT
from ..archive import logical
from ..retention import results
from io import BytesIO

def charge(cp):
    ledger=cp["online_theory"]["ledger"]
    fields=("expansion_gate_checks","expansion_verifier_calls","expansion_verifier_db_ops","expansion_verifier_db_steps",
            "revision_verifier_calls","revision_verifier_db_ops","revision_verifier_db_steps","gate_passed_to_verification",
            "theory_invalid","theory_proved","theory_refuted","theory_tested","theory_unresolved")
    out={k:ledger[k]for k in fields}
    for k in ("endo_verifier_calls","endo_verifier_db_ops","endo_verifier_db_steps","exec_allocs","theory_allocs","total_steps"):
        out[k]=cp[k]
    return out

def read(path,seal,seed,m):
    member=f"{seed}/{m}.json.gz"
    zpath=path/seal["name"]
    input_bytes=BytesIO(logical(zpath,seal,"raw",seal["cohort"],seed))if path==ROOT/"results"else zpath
    with ZipFile(input_bytes)as z:body=z.read(member)
    need(sha256(body).hexdigest()==seal["members"][member],"actor record")
    return json.loads(gzip.decompress(body))

def baseline(cohort,seed):
    path=PARENT/"results"
    slots=json.loads((path/(cohort+"_archive_receipts.json")).read_bytes())
    seal=next(x for x in slots if x["seeds"]==[seed])
    cp=read(path,seal,seed,"J")["state"]
    return charge(cp),cp["completed_periods"],len(cp["id_key"]),len(cp["app_cache"])

def measure(row,arm,initial):
    seed=row["seed"];m=read(ROOT/"results",row["binding"],seed,arm);cp=m["state"]
    need(m["latest"]==row["terminal"][arm]["state_digest"],"wrong arm")
    init,b,old,cut=initial;actual=charge(cp)
    deltas={k:actual[k]-v for k,v in init.items()}
    pages=[p for p in cp["inquiry"]["pages"]if p["period"]>b]
    trial=[[q["period"],q["plans"],q["trials"]]for q in pages]
    keys=digest(cp["id_key"][old:]);inputs=digest(cp["app_cache"][cut:])
    inventory={t["period"]:[len(k)for k in t["held"]]for t in cp["joint_review"]["pages"]if t["period"]>b}
    seals=dict(cache=inputs,bank=keys,trial=digest(trial),feedback=digest(m["feedback"]),
               periods=digest(m["periods"]),rng=digest(cp["rng_state"]))
    c=row["cost"][arm]
    need(deltas["exec_allocs"]==c["extra_allocations"] and deltas["total_steps"]==c["extra_steps"]and
         len(cp["id_key"])-old==c["extra_bank"]and len(cp["app_cache"])-cut==c["extra_rows"],
         "wrong resource interval")
    return dict(sha256=seals,cost=deltas,held_sizes=inventory)

def one(cohort,r):
    origin=baseline(cohort,r["seed"]);arms={m:measure(r,m,origin)for m in ("W","M","J")}
    pairs={u+v:{k:x==arms[v]["sha256"][k]for k,x in arms[u]["sha256"].items()}for u,v in ("WJ","MJ","WM")}
    return dict(seed=r["seed"],equal=pairs,arms=arms)
if __name__=="__main__":
    start=process_time();w=perf_counter()
    data=json.loads((results("confirmatory")/"confirmatory_verification.json").read_bytes())
    need(data["complete"]and data["status"]=="PASSED","no established verdict")
    rows=[one("confirmatory",r)for r in data["lineages"]]
    print(json.dumps(dict(label="Exploratory accounting, no vote or actual counterfactual rerun",
          records=rows,cpu_s=process_time()-start,wall_s=perf_counter()-w,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss),
          separators=(",",":"),sort_keys=True))
