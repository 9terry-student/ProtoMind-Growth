"""An offline shadow readout of one exact native constructor boundary."""
import json
from time import process_time,perf_counter
from types import SimpleNamespace

from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob,thin
from fkc047.observe import inputs,digest,ordered_capture
from fkc047.provenance import replay
from fkc053.verify import kpair,need
from protomind_core.core import ProtoMindCore

PROCESSED = ("delta_processed_keys","delta_processed_ground_keys","delta_processed_ref_keys")


def decode(observed):
    kw={**observed["kw"]}
    for k in PROCESSED:
        if kw[k] is not None:
            kw[k]={tuple(row) for row in kw[k]}
    gate={**kw["admission_gate_cfg"]}
    gate["base_keys"]={tuple(row) for row in gate["base_keys"]}
    gate["dormant_keys"]=set(gate["dormant_keys"])
    kw["admission_gate_cfg"]=gate
    return kw


def show(observed,returned):
    k=decode(observed)
    need(inputs(observed["red"],observed["bal"],k,observed["tools"])==returned["context"],
         "full constructor inputs do not reproduce the verified recorded exposure")
    return k


def row_key(row):
    return kpair([row["lhs"],row["rhs"]])


def age(p,boundary):
    return "old" if p<=boundary else "young"


def choose_case(trace, observed, seen, phase, cut):
    held={row_key(x) for x in observed["red"]+observed["bal"]}
    for v in trace["events"]:
        child=v["key"]
        if child in seen:
            continue
        roles=[kpair(x) for x in v["evidence"].get("parent_laws",[])]
        participants=list(dict.fromkeys(roles))
        old=[k for k in participants if k in held and k in seen and seen[k]<=cut]
        young=[k for k in participants if k in held and k in seen and cut<seen[k]<phase]
        if old and young:
            return {"child":child,"period":phase,"witness_ordinal":v["ordinal"],"source":v["source"],
                    "old":[old[0],seen[old[0]]],"young":[young[0],seen[young[0]]],
                    "participants":participants,"original_parent_roles":roles}
    return None


def match(observed,seen,case,role,cut):
    target,birth=case[role]
    groups=[[row_key(x) for x in observed[k]] for k in ("red","bal")]
    domain=next(g for g in groups if target in g)
    processed={"==".join(p) for p in observed["kw"]["delta_processed_keys"]}
    def features(k):
        l,r=V.parse_key(k)
        return V.size(l),V.size(r),len(V.tvars(l)|V.tvars(r))
    a=features(target)
    candidates=[]
    for k in domain:
        b=seen.get(k,case["period"])
        if k in case["participants"] or b>=case["period"] or age(b,cut)!=role or (k in processed)!=(target in processed):
            continue
        v=tuple(abs(x-y) for x,y in zip(a,features(k)))
        candidates.append((sum(v),v,abs(b-birth),k,b))
    if not candidates:
        return None
    _,delta,bd,k,b=min(candidates)
    return {"key":k,"birth_period":b,"shape_distance":list(delta),"birth_distance":bd}


def without(observed,law):
    groups={k:[row for row in observed[k] if row_key(row)!=law] for k in ("red","bal")}
    need(sum(len(observed[k])-len(groups[k]) for k in groups)==int(law is not None),
         "withdrawal did not remove exactly one explicit held law")
    return groups


def shadow(cp,observed,law,label):
    times=process_time(),perf_counter()
    kw=decode(observed)
    groups=without(observed,law)
    tools=observed["tools"]
    need(cp["online_endo_state"]["tool_eids"][:len(tools)]==tools and not kw["accumulate_ledger"], "shadow execution exposure changed")
    dag=H.make_dag(cp,tools)
    engine=SimpleNamespace(promoted_tool_eids=tools,exec_allocs=0,theory_allocs=0,unique_eval_calls=0,
        export_minimal_dag=lambda ids:dag if ids==tools else (_ for _ in ()).throw(ValueError("shadow requested a future tool")),
        cfg=SimpleNamespace(charge_theory_to_budget=cp["config"]["charge_theory_to_budget"]))
    ctx=inputs(groups["red"],groups["bal"],kw,tools)
    id=label+"/"+digest(ctx)
    with ordered_capture(id) as (events,_):
        result=ProtoMindCore.expand_equational_knowledge(engine,groups["red"],groups["bal"],**kw)
    need(engine.exec_allocs==engine.theory_allocs==engine.unique_eval_calls==0,"shadow mutated learner counters")
    out=json.loads(blob({**thin(result),"events":events,"context":ctx,"call":id}))
    cond=H.ledger_for(dag,tools)
    verification=replay(out,label,cond)
    return out,verification,{"cpu_s":process_time()-times[0],"wall_s":perf_counter()-times[1]}


def check_full(original,shadowed):
    def project(z):
        return {**{n:z[n] for n in ("raw","minimal","status","context")},
                "events":[{k:v for k,v in e.items() if k!="call"} for e in z["events"]]}
    need(project(original)==project(shadowed), "the baseline reconstruction is not the exact native constructor response")


def outcome(probe,law,target,original_roles):
    r=next((e for e in probe["events"] if e["key"]==target),None)
    if r is None:
        return {"status":"ABSENT_IN_BOUND","reconstructed_removed":law in probe["raw"],"child_witness":None}
    parents=list(map(kpair,r["evidence"].get("parent_laws",[])))
    seen_law=law in probe["raw"]
    if law in parents:
        need(seen_law and any(e["key"]==law and e["ordinal"]<r["ordinal"] for e in probe["events"]),
             "missing chronological reconstruction of withdrawn premise")
        st="RETURNED_WITH_RECONSTRUCTED_PARENT"
    else:
        st="RETURNED_WITH_SAME_DIRECT_PARENTS" if parents==original_roles else "RETURNED_WITH_DIFFERENT_DIRECT_PARENTS"
    return {"status":st,"reconstructed_removed":seen_law,"same_direct_parents":parents==original_roles,"child_witness":r}


def one(cp, observed, original, case, seen, phase, cut, seed):
    show(observed,original)
    reproduced, bmeta, bt=shadow(cp,observed,None,f"{seed}/{phase}/baseline")
    check_full(original,reproduced)
    runs={}
    for role in ("old","young"):
        cmp=match(observed,seen,case,role,cut)
        for label,law,m in ((role,case[role][0],None),(role+"_control",cmp["key"] if cmp else None,cmp)):
            if law is None:
                runs[label]={"status":"UNAVAILABLE_MATCH"}
                continue
            r,meta,t=shadow(cp,observed,law,f"{seed}/{phase}/{label}")
            runs[label]={"law":law,"match":m,"verified_context":r["call"],"verification":meta,
                         "status_counts":r["status"],"cpu":t,"output":outcome(r,law,case["child"],case["original_parent_roles"])}
    return {**case,"baseline_verified":bmeta,"clock_baseline":bt,"runs":runs}
