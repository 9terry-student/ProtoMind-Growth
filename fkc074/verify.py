"""Reprove actual native construction and test prior abstraction as a later premise."""
import argparse
from collections import Counter
from pathlib import Path
from time import process_time,perf_counter

from fkc053.verify import need
from fkc055.source import extend
from fkc055.verify import source_roles
from fkc058.run import write
from fkc063.replay import attest
from .assay import assess
from .run import identity,plan_for
from fkc073.ancestry_input import bind_archive_history
from .source import operational,histories
from .bank import checked_frame


def report_seed(dest,p,s):
    source,h=operational(p,s); snapshots={p["boundary"]:source["final_checkpoint"]}
    frame=checked_frame(p,s)
    need(source["state_digest"]==frame["entry_state"] and frame["entry_checkpoint_sha256"]==h,"actual frame/seam disagreement")
    cp=extend(source,p);tape=source_roles(source);traces=[];replays=[]
    ident=identity(p,s,h)
    for end in p["blocks"]:
        cp,trace,tape,stats,inv,c,sha=attest(dest/str(s),ident,p,end,cp,tape,dest.with_name(dest.name+"-replay")/str(s))
        traces.append(trace);snapshots[end]=cp["final_checkpoint"]
        replays.append({"period":end,"verified_replay_file_sha256":sha,"actual_state":cp["state_digest"],"cpu_s":c})
    q=process_time()
    past=bind_archive_history(histories)(p,s)
    need(all(set(x)=={"relations","calls","audit"} for x in past),"unprojected prior input")
    z=assess(p,frame,past,traces,snapshots)
    return {"seed":s,"verified_end":p["periods"],"end_state_digest":cp["state_digest"],"initial_checkpoint_sha256":h,
            "detached":z,"acquisition":{"cpu_s":sum(t["acquisition"]["cpu_s"] for t in traces),
                                        "wall_s":sum(t["acquisition"]["wall_s"] for t in traces)},
            "verifier_assay_cpu_s":process_time()-q,"verified_replays":replays,
            "maxrss_process_kib":max(t["maxrss_process_kib"] for t in traces)}


def summary(p,rows):
    ok=sorted(x["seed"] for x in rows)==sorted(p["seeds"])
    positive=[x["seed"] for x in rows if x["detached"]["scope"]["H1_distinct_anchors"]]
    c=Counter()
    for x in rows:c.update(x["detached"]["scope"])
    if ok:
        need(c["anchors"]==p["required_previous_abstractions"] and c["terminal_active_anchors"]==p["terminal_active_frame"]
             and c["reviews"]==len(rows)*len(p["blocks"]),"incomplete frozen frame or review coverage")
    return {"status":"PASSED","cohort":p["cohort"],"complete":ok,"positive_lineages":positive,
            "H1_status":"PILOT_ONLY" if p["cohort"]=="pilot" else "PARTIAL" if not ok else
                        "SUPPORTED" if c["H1_distinct_anchors"]>=p["positive_frame_min"] else "NOT_SUPPORTED",
            "scope":dict(c),"lineages":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("output",type=Path);a.add_argument("seeds",type=int,nargs="*");x=a.parse_args()
    p=plan_for(x.cohort);a0,w0=process_time(),perf_counter();rs=[]
    need(set(x.seeds)<=set(p["seeds"]) and len(x.seeds)==len(set(x.seeds)),"unregistered or repeated scope")
    for s in x.seeds or p["seeds"]:
        rs.append(report_seed(x.source,p,s));print("verified native proof stream and cross-review premise evidence",s,flush=True)
    z=summary(p,rs)
    z.update(verifier_cpu_s=process_time()-a0,verifier_wall_s=perf_counter()-w0,
             completed_native_replay_cpu_s=sum(r["cpu_s"] for q in rs for r in q["verified_replays"]))
    if x.output.exists():raise ValueError("cannot overwrite original science")
    write(x.output,z);print({k:v for k,v in z.items() if k!="lineages"},flush=True)
