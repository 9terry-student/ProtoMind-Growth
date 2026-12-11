"""Exact continued-world math replay and sealed finite withdrawal experiments."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter,process_time

from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need
from fkc055.verify import check,source_roles
from .run import plan_for
from .source import operational,extend,previous_science
from .counterfactual import choose_case,one,show


def initial_ages(log):
    seen={}
    for arc in log:
        for p,t in sorted(arc["relations"].items(),key=lambda x:int(x[0])):
            for v in t["events"]:
                seen.setdefault(v["child"],int(p))
    return seen


def assess(root,cohort,seed):
    plan=plan_for(cohort)
    cp,h=operational(plan,seed)
    previous=extend(cp,plan)
    ident={"cohort":cohort,"seed":seed,"plan_digest":digest(plan),"fkc055_checkpoint_sha256":h}
    tape=source_roles(cp)
    seen=initial_ages(previous_science(plan,seed))
    actual,cases,metrics={},[],{}
    for end in plan["blocks"]:
        previous,tr,tape,ds,_=check(root/str(seed),ident,plan,"shared",end,previous,tape)
        native=previous["final_checkpoint"]
        for ps,t in sorted(tr["relations"].items(),key=lambda x:int(x[0])):
            p=int(ps)
            obs=tr["constructor_inputs_exact"][ps]
            call=tr["calls"][ps]
            show(obs,call)
            candidate=choose_case(call,obs,seen,p,plan["boundary"])
            if candidate:
                cases.append(one(native,obs,call,candidate,seen,p,plan["boundary"],seed))
            actual[p]={"eligible":candidate is not None, "current_raw":len(call["raw"]),
                      "first_verified_at_refresh":sum(z["child"] not in seen for z in t["events"])}
            for z in t["events"]:
                seen.setdefault(z["child"],p)
        metrics.update(ds)
    return {"seed":seed,"source_checkpoint_sha256":h,"terminal_state_digest":previous["state_digest"],
            "reviews":actual,"cases":cases,"operational_metrics":metrics}


def summarize(plan,data):
    a={role:Counter() for role in ("old","young","old_control","young_control")}
    joint=Counter()
    for d in data:
        for case in d["cases"]:
            runs=case["runs"]
            for role,row in runs.items():
                a[role][row["output"]["status"] if "output" in row else row["status"]]+=1
            joint[":".join(runs[n]["output"]["status"] for n in ("old","young"))]+=1
    return {"status":"PASSED","complete":set(plan["seeds"])=={x["seed"] for x in data},
            "cohort":plan["cohort"],"cases":sum(len(d["cases"]) for d in data),
            "reviews":sum(len(d["reviews"]) for d in data),"withdrawal":a,
            "actual_joint_pattern":joint,"lineages":data}


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("root",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seeds",nargs="*",type=int);p=a.parse_args()
    plan=plan_for(p.cohort); choose=p.seeds or plan["seeds"]
    need(set(choose)<=set(plan["seeds"]) and len(choose)==len(set(choose)), "wrong seeds")
    c,w=process_time(),perf_counter()
    data=[]
    for s in choose:
        z=assess(p.root,p.cohort,s);data.append(z);print("verified",s,"with",len(z["cases"]),"cases",flush=True)
    result=summarize(plan,data);result["assessor"]={"cpu_s":process_time()-c,"wall_s":perf_counter()-w}
    with p.out.open("xb") as f:f.write(blob(result)+b"\n")
    print(result["status"],result["cases"],result["withdrawal"],flush=True)


if __name__=="__main__":
    main()
