"""Independent actual continuation check plus detached experimental readout."""
import argparse
from pathlib import Path
from time import process_time,perf_counter

from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need
from fkc055.verify import check,source_roles
from .run import plan_for
from .source import operational,previous_science,extend
from .transfer import experiment,history,tools,meaning


def assess(data,cohort,seed):
    p=plan_for(cohort)
    donor_seed=p["donor"][str(seed)]
    rc,h=operational(p,seed);dc,donor_sha=operational(p,donor_seed)
    prior=extend(rc,p);tape=source_roles(rc)
    ident={"cohort":cohort,"seed":seed,"plan_digest":digest(p),"fkc056_checkpoint_sha256":h}
    old=previous_science(p,seed)
    outcomes,metrics={},{}
    for t in p["blocks"]:
        prior,trace,tape,rs,_=check(data/str(seed),ident,p,"shared",t,prior,tape)
        core=prior["final_checkpoint"]
        ks=tools(core,core["online_theory"]["teids"])
        seen=history(old,ks)
        for q,v in sorted(trace["relations"].items(),key=lambda x:int(x[0])):
            point=int(q)
            if point in p["observed_epochs"]:
                obs=trace["constructor_inputs_exact"][q]
                known_before_constructor=seen|{meaning(e["child"],ks) for e in v["events"] if e["lane"]=="extract"}
                outcomes[q]=experiment(rc,dc,core,trace["calls"][q],obs,known_before_constructor,p["maximum_matched_laws"],f"{seed}/{point}/transfer")
            for e in v["events"]:
                seen.add(meaning(e["child"],ks))
        old.append(trace)
        metrics.update(rs)
    need(set(map(int,outcomes))==set(p["observed_epochs"]),"missed prospective readout")
    return {"seed":seed,"donor_seed":donor_seed,"receiver_sha256":h,"donor_sha256":donor_sha,
            "verified_end":prior["final_checkpoint"]["completed_periods"],"end_state_digest":prior["state_digest"],
            "outcomes":outcomes,"actual_learning":metrics}


def summarize(p,xs):
    views=[z for r in xs for z in r["outcomes"].values()]
    roles=("donor_only_supported","self_only_supported")
    return {"status":"PASSED","complete":set(p["seeds"])=={o["seed"] for o in xs},
            "cohort":p["cohort"],"readouts":len(views),"matched_readouts":sum(v["status"]=="COMPARED" for v in views),
            "matched_law_pairs":sum(v["inputs"]["matches"] for v in views),
            **{k:sum(len(v[k]) for v in views) for k in roles},
            **{k+"_positive_lineages":[r["seed"] for r in xs if any(v[k] for v in r["outcomes"].values())] for k in roles},
            "lineages":xs}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("output",type=Path);a.add_argument("seeds",nargs="*",type=int);v=a.parse_args()
    p=plan_for(v.cohort);seeds=v.seeds or p["seeds"]
    need(set(seeds)<=set(p["seeds"]) and len(set(seeds))==len(seeds),"invalid readout cohort")
    c,w=process_time(),perf_counter();xs=[]
    for s in seeds:
        xs.append(assess(v.source,v.cohort,s));print("verified",s,flush=True)
    z=summarize(p,xs);z["verifier_cpu_s"]=process_time()-c;z["verifier_wall_s"]=perf_counter()-w
    with v.output.open("xb") as out:out.write(blob(z)+b"\n")
    print({k:q for k,q in z.items() if k!="lineages"},flush=True)
