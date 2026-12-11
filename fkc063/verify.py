"""Independently audit actual new-generation evidence of the stable native Core."""
import argparse,json
from collections import Counter
from pathlib import Path
from time import process_time,perf_counter

from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need
from fkc055.source import extend
from fkc055.verify import source_roles
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning,tools
from .ancestry import trace_growth
from .replay import attest
from .run import plan_for
from .source import histories,operational


def verify_ancestry(report,prior,logs,seedpoint,terminal,ids,p):
    keys=tools(terminal,ids)
    env=L.tool_terms(terminal,ids)
    stamp=lambda k:meaning(k,keys)
    first={};root={};active={};portfolio={}
    for old in prior:
        for tick,rel in sorted(old["relations"].items(),key=lambda x:int(x[0])):
            t=int(tick)
            for e in rel["events"]:
                s=stamp(e["child"])
                first.setdefault(s,(t,None))
                root.setdefault(s,{"key":e["child"],"period":t,"lane":e["lane"],"source":e["source"],
                                    "actual_historic_construction":True})
            for q in old.get("calls",{}).get(tick,{}).get("raw",[]):
                first.setdefault(stamp(q),(t,None))
            cycle=old.get("audit",{}).get(tick,{}).get("cycle",{})
            for group in ("carried_in_keys","active_out_keys","dormant_out_keys","expansion_input_keys"):
                for k in cycle.get(group,[]):
                    first.setdefault(stamp(k),(t,None))
    for b in ("active_red","active_bal","dormant_red","dormant_bal"):
        for e in seedpoint["online_theory"][b]:first.setdefault(stamp(row_key(e)),(p["boundary"],None))
    births=0
    for block in logs:
        for k in sorted(block["relations"],key=int):
            t=int(k);cy=block["audit"][k]["cycle"];call=block["calls"][k];rel=block["relations"][k]
            input_rows=[kpair(z) for group in ("red","bal") for z in call["context"][group]]
            active[t]={stamp(z) for z in cy["active_out_keys"]}
            for e in rel["events"]:
                if e["lane"]=="extract":
                    first.setdefault(stamp(e["child"]),(t,None))
            for j in input_rows:first.setdefault(stamp(j),(t,None))
            observed={}
            for e in call["events"]:
                m=stamp(e["key"])
                if m not in first:births+=1
                first.setdefault(m,(t,e["ordinal"]))
                if e["ordinal"] in observed:raise ValueError("duplicate proof ordinal")
                observed[e["ordinal"]]=e
            portfolio[t]=(cy["carried_in_keys"],input_rows,observed)
            for j in call["raw"]:
                first.setdefault(stamp(j),(t,None))
            for e in rel["events"]:
                if e["lane"]!="expand":first.setdefault(stamp(e["child"]),(t,None))
            for j in cy["active_out_keys"]+cy["dormant_out_keys"]:first.setdefault(stamp(j),(t,None))
    need(births==sum(c.get("first_native_expansions",0) for c in report["review_census"].values()),"independent first births differ")
    verified=0;ends=set();depths=Counter()
    for case in report["deep_chains"]:
        pr=case["proof"];a=pr["root"];z=stamp(a["key"]);at=a["period"]
        need(at<=p["boundary"] and root.get(z)==a and L.opens(equation(a["key"]),env)
             and len(pr["links"])>=p["required_future_links"],"unverified earlier ordered root")
        for s in pr["links"]:
            tn,ord,i=s["period"],s["ordinal"],s["parent_role_index"]
            carry,inside,record=portfolio[tn]
            e=record[ord];qs=[kpair(x) for x in e["evidence"].get("parent_laws",[])]
            m=stamp(s["key"])
            need(tn>max(at,p["boundary"]) and stamp(s["parent"])==z and s["parent"] in set(carry)&set(inside)
                 and first[m]==(tn,ord) and e["key"]==s["key"] and e["source"]==s["source"]
                 and qs==s["ordered_parents"] and 0<=i<len(qs) and qs[i]==s["parent"]
                 and L.opens(equation(s["key"]),env), "non-first, simulated or noncarried premise in developmental witness")
            at=tn;z=m
        need(z not in ends,"duplicate exact terminal developmental case")
        ends.add(z)
        dates=sorted(k for k in active if k>=at)
        vis=[[t,z in active[t]] for t in dates]
        need(vis==case["active_trajectory"] and case["qualifying"]==(len(vis)>=2 and all(b for t,b in vis)),
             "uncertified active persistence")
        verified+=case["qualifying"]
        depths[len(pr["links"])]+=1
    need(verified==report["persistent_deep_chains"],"incorrect persistent chain tally")
    return {"verified_deep_chains":len(ends),"verified_persistent_deep_chains":verified,
            "longest_observed_chain":max(map(int,report["first_new_depth_counts"]),default=0),
            "first_native_expansions":births,"verified_deep_depths":{str(d):n for d,n in depths.items()}}


def assess(dest,p,s):
    source,h=operational(p,s);seedpoint=source["final_checkpoint"]
    cp=extend(source,p);tape=source_roles(source);traces=[]
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc062_checkpoint_sha256":h}
    metrics={};replays=[]
    for t in p["blocks"]:
        cp,tr,tape,rs,inv,c,sha=attest(dest/str(s),ident,p,t,cp,tape,
                                      dest.with_name(dest.name+"-replay")/str(s))
        traces.append(tr);metrics.update(rs)
        replays.append({"period":t,"verified_replay_file_sha256":sha,"actual_state":cp["state_digest"],"cpu_s":c})
    core=cp["final_checkpoint"];ids=core["online_theory"]["teids"];oldids=seedpoint["online_theory"]["teids"]
    need(ids[:len(oldids)]==oldids and tools(core,oldids)==tools(seedpoint,oldids),"mature tool vocabulary changed")
    old=histories(p,s);data=trace_growth(traces,seedpoint,tools(core,ids),old,p)
    audit=verify_ancestry(data,old,traces,seedpoint,core,ids,p)
    return {"seed":s,"verified_end":p["periods"],"end_state_digest":cp["state_digest"],"initial_checkpoint_sha256":h,
            "detached":{"scope":audit,"native_generational_evidence":data},"checked":audit,"acquisition":{
               "cpu_s":sum(t["acquisition"]["cpu_s"] for t in traces),
               "wall_s":sum(t["acquisition"]["wall_s"] for t in traces)},
            "maxrss_process_kib":max(t["maxrss_process_kib"] for t in traces),"verified_replays":replays,
            "terminal_native_review":metrics[str(p["periods"])]["counts"]}


def summary(p,rows):
    full={x["seed"] for x in rows}==set(p["seeds"])
    pos=[x["seed"] for x in rows if x["checked"]["verified_persistent_deep_chains"]]
    c=Counter()
    for x in rows:
        c.update({k:v for k,v in x["checked"].items() if k not in ("longest_observed_chain","verified_deep_depths")})
    c["longest_chain_among_seeds"]=max((x["checked"]["longest_observed_chain"] for x in rows),default=0)
    return {"status":"PASSED","cohort":p["cohort"],"complete":full,"positive_lineages":pos,"verified":c,"lineages":rows,
            "H1_status":"PILOT_ONLY" if p["cohort"]=="pilot" else "PARTIAL" if not full else
                         "SUPPORTED" if len(pos)>=p["positive_seed_min"] else "NOT_SUPPORTED"}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("cohort");ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path);ap.add_argument("seeds",type=int,nargs="*");n=ap.parse_args()
    p=plan_for(n.cohort);c,w=process_time(),perf_counter();xs=[]
    need(set(n.seeds)<=set(p["seeds"]) and len(set(n.seeds))==len(n.seeds),"invalid requested cohort scope")
    for s in n.seeds or p["seeds"]:
        xs.append(assess(n.source,p,s));print("independently verified",s,flush=True)
    z=summary(p,xs)
    replay=sum(r["cpu_s"] for q in xs for r in q["verified_replays"])
    z.update(verifier_cpu_s=process_time()-c,verifier_wall_s=perf_counter()-w,completed_replay_cpu_s_total=replay,
             cache_scope_note="per-block sums can include earlier successful replay CPU that preceded a resumed assessor")
    with n.output.open("xb") as f:f.write(blob(z)+b"\n")
    print({k:v for k,v in z.items() if k!="lineages"},flush=True)
