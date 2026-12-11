"""Independent native replay and exact mathematical scope audit of FKC-064."""
import argparse
from collections import Counter
from pathlib import Path
from time import process_time,perf_counter

from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc055.source import extend
from fkc055.verify import source_roles
from fkc057.transfer import tools
from fkc058.run import write
from fkc063.replay import attest
from .assay import assess
from .run import plan_for
from .source import histories,operational


def report_seed(dest,p,s):
    source,h=operational(p,s);origin=source["final_checkpoint"]
    cp=extend(source,p);tape=source_roles(source);traces=[];replays=[]
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc063_checkpoint_sha256":h}
    for end in p["blocks"]:
        cp,trace,tape,stats,inv,elapsed,sha=attest(dest/str(s),ident,p,end,cp,tape,dest.with_name(dest.name+"-replay")/str(s))
        traces.append(trace)
        replays.append({"period":end,"verified_replay_file_sha256":sha,"actual_state":cp["state_digest"],"cpu_s":elapsed})
    terminal=cp["final_checkpoint"];ids=terminal["online_theory"]["teids"];oldids=origin["online_theory"]["teids"]
    need(ids[:len(oldids)]==oldids and tools(terminal,oldids)==tools(origin,oldids),"the same lineage changed its older tool meaning")
    t0=process_time()
    v=assess(histories(p,s),traces,origin,tools(terminal,ids),L.tool_terms(terminal,ids),p)
    return {"seed":s,"verified_end":p["periods"],"end_state_digest":cp["state_digest"],"initial_checkpoint_sha256":h,
            "detached":v,"acquisition":{"cpu_s":sum(t["acquisition"]["cpu_s"] for t in traces),
                                        "wall_s":sum(t["acquisition"]["wall_s"] for t in traces)},
            "verifier_assay_cpu_s":process_time()-t0,"verified_replays":replays,
            "maxrss_process_kib":max(t["maxrss_process_kib"] for t in traces)}


def summary(p,rows):
    ok={x["seed"] for x in rows}==set(p["seeds"])
    ps=[x["seed"] for x in rows if x["detached"]["scope"]["certified_fresh_consequences"]]
    c=Counter()
    for x in rows:
        c.update(x["detached"]["scope"])
    return {"status":"PASSED","cohort":p["cohort"],"complete":ok,"positive_lineages":ps,
            "H1_status":"PILOT_ONLY" if p["cohort"]=="pilot" else "PARTIAL" if not ok else
                        "SUPPORTED" if len(ps)>=p["positive_seed_min"] else "NOT_SUPPORTED",
            "scope":dict(c),"lineages":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("output",type=Path);a.add_argument("seeds",type=int,nargs="*");x=a.parse_args()
    p=plan_for(x.cohort);t0,w0=process_time(),perf_counter();rows=[]
    need(set(x.seeds)<=set(p["seeds"]) and len(x.seeds)==len(set(x.seeds)),"unregistered or repeated scope")
    for s in x.seeds or p["seeds"]:
        rows.append(report_seed(x.source,p,s));print("verified native abstraction scope",s,flush=True)
    z=summary(p,rows)
    z.update(verifier_cpu_s=process_time()-t0,verifier_wall_s=perf_counter()-w0,
             completed_native_replay_cpu_s=sum(r["cpu_s"] for q in rows for r in q["verified_replays"]))
    if x.output.exists():
        raise ValueError("do not overwrite exact verified output")
    write(x.output,z)
    print({k:v for k,v in z.items() if k!="lineages"},flush=True)
