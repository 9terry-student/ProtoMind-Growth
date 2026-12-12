"""Two explicitly separated verdicts on mechanism ownership and observed function."""
from collections import Counter
from pathlib import Path
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
import argparse,json
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need
from .source import ARMS,plan_for
from .roles import compare,replay,historical
from .behavior import behavior
from .archive import read,package,put_atomic,proof_zip


def resource_report(x):
    data={k:v["resource"] for k,v in x.items()}
    memory={}
    for m in ("R","Q","observed"):
        r=x[m];counts=Counter();b=[]
        for t,z in sorted(r["trace"]["relations"].items(),key=lambda u:int(u[0])):
            visits=z["visits"]
            counts.update(w["action"] for w in visits)
            b.append([int(t),len(visits),len(z["last_debt"]),len(z["uncertain_keys"]),len(z["cached_full"])])
        fin=r["cp"]["final_checkpoint"]
        memory[m]={"decisions":dict(counts),"ticks_visits_debt_uncertain_cached":b,
            "step_allocations":[fin["exec_allocs"],fin["theory_allocs"]],"steps":fin["total_steps"],
            "reference_bytes":len(blob(fin)),"projected_bytes":len(blob(r["cp"]["side_checkpoint"]))}
    memory["C"]=x["C"]["ticks"]
    memory["N"]={"reference_bytes":x["N"]["checkpoint_bytes"]}
    return {"workers":data,"memory":memory}


def audit(p,home,s):
    start=process_time();wall=perf_counter()
    docs,seal=read(p,home,s)
    h=compare(p,s,docs)
    pcount={k:len(x["visits"]) for k,x in docs["R"]["trace"]["relations"].items()}
    support={};checks={}
    for a in ("R","observed","Q"):
        v=replay(p,s,a,docs[a],pcount if a=="Q" else {})
        if a=="R":support=historical(docs[a]["trace"],h,v)
        checks[a]={"replayed":len(v),"digest":digest(v),"state":docs[a]["cp"]["state_digest"]}
    print("AUDITED",s,checks["R"]["replayed"],flush=True)
    rates=behavior(p,docs)
    counts=Counter(support["counts"])
    a={"conformance":True,"preserved_earlier_joint":bool(counts["earlier_joint_absent_at_end"]),
       "prior_referral":bool(counts["fresh_prior_links"]),"prior_nondestructive":bool(counts["fresh_accepted_or_unresolved"]),
       "prior_joint_referral":bool(counts["fresh_joint_trigger_links"]),
       "prior_joint_nondestructive":bool(counts["fresh_nondestructive"])}
    resources=resource_report(docs)
    resources["verifier"]={"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,
                           "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    out={"seed":s,"cohort":p["cohort"],"status":"PASSED","binding":seal,"checks":checks,
         "timeline":support,"A":a,"B":rates,"resource":resources,"end_state":docs["C"]["last"],
         "period":p["periods"],"formation_head":docs["C"]["state"]["joint_review"]["tip"]}
    target=home/(p["cohort"]+"-reports")/f"{s}.json"
    put_atomic(target,blob(out)+b"\n")
    print("VERIFIED",s,a,rates["local_C_only"],rates["reciprocal_loss"],resources["verifier"],flush=True)
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path);a.add_argument("seed",type=int)
    a.add_argument("--pack-only",action="store_true");x=a.parse_args()
    p=plan_for(x.cohort)
    need(x.seed in p["seeds"],"unregistered history")
    q=package(p,x.home,x.seed)
    if not x.pack_only:
        target=x.home/(p["cohort"]+"-reports")/f"{x.seed}.json"
        if not target.exists():audit(p,x.home,x.seed)
        proof_zip(x.home,x.cohort,x.seed)
