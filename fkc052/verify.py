"""Independent relationship-to-Core entry, construction and revision replay."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter,process_time

from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob
from fkc047.observe import digest
from fkc047.provenance import replay
from fkc047.run import load
from fkc047.verify import AC,finite_key,merge_proof_stats
from fkc048.assess import verify_equation
from fkc049.verify import (audit_groups,differences,exposure_ok,groups,histories,linked_chain,
                           state_ok,validate_revision)
from fkc051.verify import (audit_acquired,can_instance,canon,direct_pairs,need,pair_work,parse,prior_map,
                           replay_unary,tape_map)
from protomind_core.core import _strip_wall_clock
from .run import ARMS,plan_for

POOL=("active_red","active_bal","dormant_red","dormant_bal")
REJECT={"MEMBER","DORMANT_MEMBER","J","EQ","S"}


def raw(law):
    return H.raw_key(law["lhs"],law["rhs"])


def proposed_keys(item,cycle,db,arm,plan,reproved):
    t=item["pre_theory"]
    proposal=item["proposal"]
    tools=cycle["tool_eids"]
    need(proposal["period"]==cycle["period"] and proposal["tools"]==tools,"wrong interface tools or period")
    expected,_=prior_map({"online_theory":t,"online_endo_state":{"proved":item["proved"]}}, {})
    bank=proposal["bank"]
    need(item["integrated"]==(arm=="integrated") and proposal["origins"]==expected
         and set(bank)==set(expected),"interface included out-of-scope proof or arm")
    for k,eq in bank.items():
        need(canon(eq)==k and eq==[V.J(q) for q in V.parse_key(k)],"interface bank changed equation identity")
        if k not in reproved:
            verify_equation(eq,db)
            reproved.add(k)
    rel=tape_map(proposal["relations"])
    need(set(rel)==direct_pairs(bank),"incomplete bounded relation acquisition")
    for (a,b),w in rel.items():
        need(w["period"]==cycle["period"] and 1<=len(w["trace"])<=2,"stale or invalid relationship")
        replay_unary(bank[a],bank[b],w["trace"])
    audit_acquired(proposal["acquired"],bank,rel,cycle["period"],db)
    expected_cands={}
    for k,row in proposal["acquired"].items():
        oriented=V.orient(*parse(row["pair"]))
        if oriented is None or any(V.has_prim_ks(q,tools) for q in oriented[:2]):
            continue
        l,r,n=oriented
        assert V.size(l)>=V.size(r)
        expected_cands[k]=V.key(l,r)
    need(set(proposal["candidates"])==set(expected_cands),"eligible interface candidates went unaccounted")
    for k,l in proposal["candidates"].items():
        src=bank[proposal["acquired"][k]["source"]]
        need(raw(l)==expected_cands[k] and l["nvars"]==len(V.tvars(V.T(l["lhs"]))) and
             l["lhs_size"]==V.size(V.T(l["lhs"])) and l["rhs_size"]==V.size(V.T(l["rhs"])) and
             l["source"]=="relation_lift" and l["status"]=="PROVED" and l["parent_laws"]==[src],
             "proposal transport or metadata changed")
    need(item["submitted"]==(sorted(expected_cands) if arm=="integrated" else []),
         "proposal leaked or was selectively withheld")
    possible=pair_work(rel)
    l=proposal["work"]
    need(l["possible"]==possible and l["attempts"]==min(possible,plan["pair_budget"])
         and l["deferred"]==possible-l["attempts"],"unregistered relationship budget")
    return {k:expected_cands[k] for k in item["submitted"]}


def verify_gate(item,cy,call,admitted_proposals):
    t=item["pre_theory"]
    active={raw(l) for f in POOL[:2] for l in t[f]}
    dorm={raw(l) for f in POOL[2:] for l in t[f]}
    ordinary={H.raw_key(*e) for group in item["ordinary"] for e in group}
    proved={H.raw_key(l,r) for l,r,*_ in item["proved"]}
    extra=set(admitted_proposals.values())
    need(ordinary<=proved and not ordinary&extra and set(cy["base_keys"])==ordinary|extra,
         "ordinary base or submitted mathematical content differs")
    rows={H.raw_key(x["lhs"],x["rhs"]):x for x in cy["base_gate"]}
    need(len(rows)==len(cy["base_gate"]) and set(rows)==(ordinary|extra)-active,
         "base gate did not consider the declared candidates")
    exp=[parse(g) for g in cy["experience"]]
    pool=V.Pool([parse((l["lhs"],l["rhs"])) for l in t["active_red"]],
                [parse((l["lhs"],l["rhs"])) for l in t["active_bal"]],
                set(cy["base_keys"]),AC["rw_steps"])
    for k in extra:
        row=rows.get(k)
        need(row is not None,"relationship candidate bypassed native gate")
        said,why=V.replay_gate_witness(V.T(row["lhs"]),V.T(row["rhs"]),row["class"],row["witness"],
                                      pool,dorm,AC,{"list":exp,"set":set(exp)})
        need(said,f"relationship base gate proof failed: {why}")
    expected=active|{k for k,r in rows.items() if r["class"] not in REJECT}
    ordered=[list(group) for group in item["ordinary"]]
    for k in item["submitted"]:
        proposal=item["proposal"]["candidates"][k]
        ordered[int(proposal["lhs_size"]==proposal["rhs_size"])].append([proposal["lhs"],proposal["rhs"]])
    ordered=[[pair for pair in group if H.raw_key(*pair) in expected] for group in ordered]
    seen={H.raw_key(*pair) for group in ordered for pair in group}
    for i,f in enumerate(POOL[:2]):
        for law in t[f]:
            if raw(law) not in seen:
                seen.add(raw(law))
                ordered[i].append([law["lhs"],law["rhs"]])
    need(ordered==[call["context"]["red"],call["context"]["bal"]],
         "ordered native base admission or carry differs")
    need(expected==set(cy["expansion_input_keys"]) and expected==
         {H.raw_key(*r) for r in call["context"]["red"]+call["context"]["bal"]},
         "admitted relation or ordinary base lost before constructor")
    return {k:{"submitted_as":v,"gate":rows[v]["class"],"expansion":v in expected,
               "revision":v in cy["revision_input_keys"],"active":v in cy["active_out_keys"],
               "dormant":v in cy["dormant_out_keys"]} for k,v in admitted_proposals.items()}


def audit_arm(r,plan,seed,arm,prefix=None):
    end=plan["periods"] if prefix else plan["boundary"]
    state_ok(r,plan,seed,arm,plan["boundary"]+4 if prefix else 4,end)
    if prefix:
        need(r["begin"]==prefix["state_digest"] and r["setup"]["pre"]==digest(prefix["final_checkpoint"])
             and not r["setup"]["delta"],"unmatched starting checkpoint")
    counts=exposure_ok(r,prefix,None)
    cp=r["final_checkpoint"]
    state=prefix["final_checkpoint"]["online_theory"] if prefix else None
    prior=groups([state[f] for f in POOL]) if state else [[],[],[],[]]
    delta=set(state["processed_keys"]) if state else set()
    examined=set(state["examined_keys"]) if state else set()
    totals,decisions,extra_decisions=Counter(),Counter(),Counter()
    proved,candidate_births=set(),{}
    periods,route,pass_readout={}, {},{}
    cert=None
    integrated=arm in ("shadow","integrated")
    need(set(r.get("interface",{}))==(set(r["calls"]) if integrated else set()) and
         set(r["linked"])==(set(r["calls"]) if integrated else set()),"unregistered operational interface schedule")
    for p,call in sorted(r["calls"].items(),key=lambda v:int(v[0])):
        cy,rev=[r["audit"][p][k] for k in ("cycle","revision")]
        tools=cy["tool_eids"]
        db=H.ledger_for(H.make_dag(cp,tools),tools)
        kw=call["context"]["kwargs"]
        gate=kw["admission_gate_cfg"]
        current=sorted(H.raw_key(*e) for e in call["context"]["red"]+call["context"]["bal"])
        ground=[g for g in cy["experience"] if isinstance(g[0],list) and all(type(v) is int for v in [*g[0],g[1]])]
        need(call["context"]["tools"]==tools and kw["ground_eqs"]==ground and gate["experience"]==cy["experience"]
             and sorted("==".join(x) for x in gate["base_keys"])==cy["base_keys"]
             and sorted(gate["dormant_keys"])==cy["dormant_in_keys"] and
             {"==".join(x) for x in kw["delta_processed_keys"]}==delta and current==cy["expansion_input_keys"]
             and prior[2:]==audit_groups(rev,True)[2:] and set(rev["examined_keys_in"])==examined,
             "native scope differs from archive")
        if integrated:
            item=r["interface"][p]
            real=item["pre_theory"]
            entry=item["pre_checkpoint"]
            need(entry["completed_periods"]==int(p)-1 and entry["config"]==cp["config"]
                 and digest(_strip_wall_clock(entry))==item["pre_digest"]
                 and {k:v for k,v in entry["online_theory"].items() if k!="ledger"}==real
                 and entry["online_endo_state"]["proved"]==item["proved"]
                 and [e for e in entry["actions"] if e>=2]==tools
                 and cp["id_key"][:len(entry["id_key"])]==entry["id_key"]
                 and digest(entry["app_cache"])==r["scopes"][p]["cache_order_sha256"],
                 "pre-gate native evidence is unbound or stale")
            need(groups([real[k] for k in POOL])==prior and set(real["processed_keys"])==delta and
                 set(real["examined_keys"])==examined,"mismatched relationship input boundary")
            submitted=proposed_keys(item,cy,db,arm,plan,proved)
            route[p]=verify_gate(item,cy,call,submitted)
            for k,info in route[p].items():
                if info["expansion"]:
                    candidate_births.setdefault(k,int(p))
            if p==str(end):
                need(item["proved"]==cp["online_endo_state"]["proved"],"terminal proof source differs from current refresh")
        merge_proof_stats(totals,replay(call,f"{seed}/{arm}/{p}/return",db))
        need(sorted(audit_groups(rev,True)[0]+audit_groups(rev,True)[1])==cy["revision_input_keys"]
             and sorted(raw(a) for a in cy["expansion"]["new_min"])==sorted(call["minimal"]),"native revision lost lawful inputs")
        decisions.update(validate_revision(rev,cy,r["scopes"][p],db,AC["max_cands"]))
        out=audit_groups(rev,False)
        if integrated:
            out,cert=linked_chain(r["linked"][p],rev,cy,r["scopes"][p],db,plan["closure_slots"],cert,extra_decisions)
            pass_readout[p]={"used":r["linked"][p]["spent"],"stop":r["linked"][p]["stop"],
                             "passes":len(r["linked"][p]["passes"])}
        need(sorted(out[0]+out[1])==cy["active_out_keys"] and sorted(out[2]+out[3])==cy["dormant_out_keys"],
             "Core state did not adopt replayed revision")
        examined=set(cy["examined_keys_out"])
        delta=set(cy["processed_keys_out"])
        prior=out
        ids=[cp["id_key"][t] for t in tools]
        inv=lambda values:{finite_key([V.J(s) for s in V.parse_key(k)],ids) for k in values}
        native_raw={finite_key([a["lhs"],a["rhs"]],ids):a for a in call["raw"].values()}
        periods[p]={"active":inv(cy["active_out_keys"]),"dormant":inv(cy["dormant_out_keys"]),
                    "premises":inv(cy["expansion_input_keys"]),"base":inv(cy["base_keys"]),"raw":native_raw}
        if integrated:
            used=[]
            for key,child in native_raw.items():
                ps={canon(pair) for pair in child["parent_laws"]} & candidate_births.keys()
                if ps:
                    used.append({"key":key,"raw":child,"parents":{s:candidate_births[s] for s in sorted(ps)},
                                 "active":key in periods[p]["active"]})
            pass_readout[p]["parent_uses"]=used
            pass_readout[p]["later_specimens"]=[k for k,e in item["proposal"]["acquired"].items()
                                                if any(j in candidate_births and candidate_births[j]<int(p)
                                                       for j in [e["source"],*[a for a,b in e["parents"]]])]
    th=cp["online_theory"]
    need(prior==groups([th[k] for k in POOL]) and set(th["examined_keys"])==examined
         and set(th["processed_keys"])==delta,"terminal operational theory differs")
    return {"periods":periods,"observations":counts,"proof":dict(totals),"bank_reproofs":len(proved),
            "routes":route,"collective":pass_readout,"revision":dict(decisions),"extra_revision":dict(extra_decisions)}


def assess_seed(raw,plan,seed):
    d=raw/str(seed)
    pre=load(d/"prefix.json.gz")
    prior=audit_arm(pre,plan,seed,"prefix")
    data={a:load(d/(a+".json.gz")) for a in ARMS}
    reports={a:audit_arm(d,plan,seed,a,pre) for a,d in data.items()}
    p=str(plan["boundary"]+4)
    a,b=(data[k]["interface"][p] for k in ("shadow","integrated"))
    q=lambda v:{k:s for k,s in v.items() if k not in ("timing",)}
    need(a["pre_digest"]==b["pre_digest"] and a["ordinary"]==b["ordinary"]
         and a["proved"]==b["proved"] and a["pre_theory"]==b["pre_theory"]
         and q(a["proposal"])==q(b["proposal"]),"first matched proposal opportunity differs")
    need(len({v["scopes"][p]["cache_order_sha256"] for v in data.values()})==1,
         "first experimental arms did not share exploration context")
    contrasts={f"{u}:{v}":differences(reports[u],reports[v],histories(prior["periods"]))
               for u,v in (("native","shadow"),("shadow","integrated"))}
    parity={}
    for pp,row in reports["integrated"]["collective"].items():
        new=contrasts["shadow:integrated"][pp]["right"]
        row["exclusive_parent_uses"]=[x for x in row["parent_uses"] if x["key"] in new]
        shadow_call=data["shadow"]["calls"][pp]
        shadow_keys=[data["shadow"]["final_checkpoint"]["id_key"][t] for t in shadow_call["context"]["tools"]]
        live_keys=[data["integrated"]["final_checkpoint"]["id_key"][t]
                   for t in data["integrated"]["calls"][pp]["context"]["tools"]]
        basis={finite_key(e,shadow_keys) for e in shadow_call["context"]["red"]+shadow_call["context"]["bal"]}
        offered=data["integrated"]["interface"][pp]["proposal"]
        for k,v in reports["integrated"]["routes"][pp].items():
            origin=offered["acquired"][k]["source"]
            source,target=offered["bank"][origin],offered["acquired"][k]["pair"]
            v["source_in_shadow_expansion"]=finite_key(source,live_keys) in basis
            v["strict_source_instance"]=can_instance(source,target) and not can_instance(target,source)
        x,y=(reports[arm]["periods"][pp] for arm in ("shadow","integrated"))
        parity[pp]={k:set(x[k])==set(y[k]) for k in ("raw","active","dormant")}
    native_parity={k:data["shadow"]["final_checkpoint"][k]==data["integrated"]["final_checkpoint"][k]
                   for k in ("id_key","id_pair","app_cache","rng_state","policy_state")}
    return {"seed":seed,"contrasts":contrasts,"reports":{a:{k:v for k,v in q.items() if k!="periods"}
            for a,q in reports.items()},"terminal_digests":{a:v["state_digest"] for a,v in data.items()},
            "prefix_proofs":prior["proof"],"output_parity":parity,
            "native_mathematical_state_parity":native_parity,"administration":{a:{"sizes":v["sizes"],"setup":v["setup"],
            "step_times":v["step_times"],"interface":{p:{"build":e["build"],"snapshot_cost":e["snapshot_cost"],"proposal":e["proposal"]["timing"],
            "matching":e["proposal"]["match_work"],"work":e["proposal"]["work"],"generated":len(e["proposal"]["acquired"])}
            for p,e in v["interface"].items()}} for a,v in data.items()}}


def verdicts(rows,plan):
    admitted={r["seed"]:[w for x in r["reports"]["integrated"]["routes"].values() for w in x.values()
                         if w["expansion"]] for r in rows}
    h1=[seed for seed,items in admitted.items() if items]
    enough=len(h1)>=plan["minimum_lineages"]
    sterile=all(item["source_in_shadow_expansion"] and item["strict_source_instance"] and not item["revision"]
                for row in admitted.values() for item in row)
    parity=all(all(p.values()) for row in rows for p in row["output_parity"].values())
    return {
        "H1_native_admission":{"seeds":h1,"verdict":"SUPPORTED" if enough else "NOT_SUPPORTED"},
        "H2_transient_representations":{"admitted":sum(map(len,admitted.values())),
                 "verdict":"INSUFFICIENT_OPPORTUNITY" if not enough else
                           "SUPPORTED" if sterile and parity else "NOT_SUPPORTED"},
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=("pilot","confirmatory"))
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plan=plan_for(a.cohort)
    rows=[]
    c,w=process_time(),perf_counter()
    for s in plan["seeds"]:
        r=assess_seed(a.raw,plan,s)
        rows.append(r)
        print(s,[(p,len(z["parent_uses"]),len(z["exclusive_parent_uses"])) for p,z in
                 r["reports"]["integrated"]["collective"].items()],flush=True)
    with a.out.open("xb") as f:
        f.write(blob({"cohort":a.cohort,"integrity":"PASSED","lineages":rows,"registered":
                     verdicts(rows,plan) if a.cohort=="confirmatory" else {},
                     "timing":{"cpu_s":process_time()-c,"wall_s":perf_counter()-w}})+b"\n")


if __name__=="__main__":
    main()
