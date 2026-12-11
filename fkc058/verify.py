"""Independently verify live phase seams and assess recorded two-generation chains."""
import argparse,json
from collections import Counter
from pathlib import Path
from time import process_time,perf_counter

from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need
from fkc055.source import extend
from fkc055.verify import check,source_roles
from fkc056.counterfactual import row_key,show
from fkc057.transfer import history,mapped_pair,meaning,structural_map,tools,traits
from .intervene import ARMS,POOLS,dictionary,install,withdraw
from .run import plan_for,prepare
from .source import operational,receipts


def fixed(a,b,skip):
    return a.keys()==b.keys() and all(a[x]==b[x] for x in a if x not in skip)


def mapping_audit(origin,donor,prior,m):
    r,d=(cp["final_checkpoint"] for cp in (origin,donor))
    rids,dids=(a["online_theory"]["teids"] for a in (r,d))
    ks=tools(r,rids)
    full,dl,rl=structural_map(d,dids,r,rids)
    extra={kpair((a,b)) for a,b,*_ in r["online_endo_state"]["proved"]}
    offered={row_key(x) for q in POOLS[:2] for x in d["online_theory"][q]}
    pre=history(prior,ks)
    already={meaning(row_key(x),ks) for q in POOLS for x in r["online_theory"][q]}
    match=m["pairs"];from_d=set();from_r=set()
    for j in match:
        a,b=j["donor"],j["self"]
        needs={x:y for x,y in a["tool_bindings"]}
        va,vb=equation(a["donor_key"])
        recovered,used=mapped_pair(va,vb,needs)
        need(needs=={x:full[x] for x in used} and recovered==a["row"] and row_key(recovered)==a["key"],
             "recorded donor correspondence changed or has spurious bindings")
        need(a["donor_key"] in offered and L.opens((va,vb),dl) and L.opens(equation(a["key"]),rl),
             "offered donor equation is not actual true retained donor knowledge")
        ka,kb=meaning(a["key"],ks),meaning(b["key"],ks)
        p,q=traits(a["row"]),traits(b["row"])
        need(p[:2]==q[:2] and j["size_distance"]==[abs(p[2]-q[2]),abs(p[3]-q[3])],
             "false size or lane match")
        need(row_key(b["row"])==b["key"] and b["own_key"] in extra and L.opens(equation(b["key"]),rl)
             and kb in pre and kb not in already|from_r and ka not in already|pre|from_d,
             "excluded or duplicate supplied equation")
        from_d.add(ka);from_r.add(kb)
    need(not from_d&from_r,"input arms overlap in exact representation")
    return pre | already


def audit_install(source,out,supply):
    a,b=(k["final_checkpoint"] for k in (source,out))
    u,v=a["online_theory"],b["online_theory"]
    need(fixed(source,out,{"final_checkpoint","state_digest"}) and fixed(a,b,{"online_theory"})
         and fixed(u,v,{"active_red","active_bal"}), "pulse changed shared or unrelated state")
    for field,reduce in (("active_red",True),("active_bal",False)):
        new=[x for x in supply.values() if (x["lhs_size"]>x["rhs_size"])==reduce]
        need(u[field]+new==v[field], "unexpected order or added carried premise")


def audit_withdraw(first,start,supply,removed):
    a,b=(d["final_checkpoint"] for d in (first,start))
    u,v=a["online_theory"],b["online_theory"]
    side_a,side_b=(d["side_checkpoint"] for d in (first,start))
    ts=tools(a,u["teids"])
    unwanted={meaning(k,ts) for k in supply}
    keep=lambda key: meaning(key,ts) not in unwanted
    whole={row_key(y) for q in POOLS for y in u[q]}
    lost=sorted(k for k in whole if not keep(k))
    need(fixed(first,start,{"final_checkpoint","state_digest","side_checkpoint","side_digest"})
         and fixed(a,b,{"online_theory","online_law_snapshot","online_law_hit_counts"})
         and fixed(u,v,set(POOLS)|{"processed_keys","examined_keys"}), "withdrawal changed external state")
    need(lost==removed["removed_held"] and all(v[q]==[y for y in u[q] if keep(row_key(y))] for q in POOLS),
         "held equations were not withdrawn exactly")
    a_snap,b_snap=a["online_law_snapshot"],b["online_law_snapshot"]
    edits={"laws","carried_laws_out_count","carried_laws_out_red_count","carried_laws_out_bal_count","dormant_laws_out_count"}
    need(fixed(a_snap,b_snap,edits) and b_snap["laws"]==[x for x in a_snap["laws"] if keep(row_key(x))]
         and removed["removed_executable"]==sorted(row_key(y) for y in a_snap["laws"] if not keep(row_key(y))),
         "old executable direct pulse leaked or unrelated action rules changed")
    need(a["online_law_snapshot"]["tool_eids"]== b["online_law_snapshot"]["tool_eids"]
         and b_snap["carried_laws_out_count"]==len(v["active_red"])+len(v["active_bal"])
         and b_snap["carried_laws_out_red_count"]==len(v["active_red"])
         and b_snap["carried_laws_out_bal_count"]==len(v["active_bal"])
         and b_snap["dormant_laws_out_count"]==len(v["dormant_red"])+len(v["dormant_bal"]),
         "withdrawn executable inventory counts disagree")
    need(all(v[k]==[t for t in u[k] if keep(t)] for k in ["processed_keys","examined_keys"])
         and b["online_law_hit_counts"]=={k:i for k,i in a["online_law_hit_counts"].items() if keep(k)},
         "discarded law kept native metadata or removed unrelated state")
    x=set()
    for child,parents in side_a["edges"]:
        ps=tuple(i for i in parents if keep(i))
        if keep(child) and ps:
            x.add((child,ps))
    need(side_a["refs"]==side_b["refs"] and side_b["edges"]==[[c,list(p)] for c,p in sorted(x)]
         and side_b["debt"]==[k for k in side_a["debt"] if keep(k)]
         and side_b["uncertain"]=={k:t for k,t in side_a["uncertain"].items() if keep(k)},
         "withdrawal retained direct side state or removed unconnected evidence")


def phase(ck,trace,point,known):
    t=str(point);core=ck["final_checkpoint"];th=core["online_theory"]
    cyc=trace["audit"][t]["cycle"];obs=trace["constructor_inputs_exact"][t]
    call=trace["calls"][t];show(obs,call)
    ids=call["context"]["tools"]
    need(ids==th["teids"]==cyc["tool_eids"],"wrong final premise vocabulary")
    keyspace=tools(core,ids)
    values=L.tool_terms(core,ids)
    norm=lambda k: meaning(k,keyspace)
    pre={norm(e["child"]) for e in trace["relations"][t]["events"] if e["lane"]=="extract"}
    in_keys={kpair(a) for lane in ("red","bal") for a in call["context"][lane]}
    active=set(cyc["active_out_keys"])
    dormant=set(cyc["dormant_out_keys"])
    native_events=trace["relations"][t]["events"]
    raw={norm(x) for x in call["raw"]}
    view={"active":{norm(k) for k in active},"actual_input":{norm(k) for k in in_keys},
          "raw":raw,"new":{},"all_forms":raw|pre|{norm(e["child"]) for e in native_events}
                |{norm(x) for x in in_keys|active|dormant},"scope":trace["scopes"][t]}
    prior=known|pre|view["actual_input"]
    for event in call["events"]:
        k=event["key"];f=norm(k)
        if f in prior or f in view["new"]:
            continue
        ordered=[kpair(x) for x in event["evidence"].get("parent_laws",[])]
        if not L.opens(equation(k),values):
            raise ValueError("first-new construction failed open proof")
        view["new"][f]={"child":k,"source":event["source"],"ordinal":event["ordinal"],"ordered_parents":ordered,
                        "all_parent_forms":[norm(x) for x in ordered],"held_at_birth":f in view["active"]}
    return view


def cold_score(views,ks,initial_active,p,supply,controls):
    norm=lambda k: meaning(k,ks)
    borrowed={norm(k) for k in supply}
    pulse,*later=views
    rival_pulse=set().union(*(x[0]["all_forms"] for x in controls))
    rival_all=set().union(*(v["all_forms"] for x in controls for v in x))
    c=Counter()
    mids={}
    for f,e in pulse["new"].items():
        parents=[k for k,z in zip(e["ordered_parents"],e["all_parent_forms"],strict=True) if z in borrowed]
        if not parents:continue
        c["receipt_uses_direct_supply"]+=1
        if f in rival_pulse or f in borrowed:
            continue
        c["exclusive_recipient_new_intermediates"]+=1
        if f not in initial_active or not e["held_at_birth"]:
            c["intermediates_not_active_after_withdrawal"]+=1
            continue
        mids[f]={"receipt":e,"supplied_parents":parents}
    active=initial_active.copy();reused=set();chains=[];seen_return=set()
    terminal=views[-1]["active"]
    for point,v in zip(p["blocks"][1:],later,strict=True):
        seen_return |= borrowed & v["all_forms"]
        if seen_return:c["washout_reviews_with_reacquired_original_form"]+=1
        for f,e in v["new"].items():
            potential=[x for x in e["all_parent_forms"] if x in mids and x in active and x in v["actual_input"]]
            if not potential:continue
            c["uses_previous_retained_intermediate"]+=1
            reused.update(potential)
            if seen_return or f in borrowed or f in rival_all:
                continue
            c["strict_novel_descendant_before_terminal_retention"]+=1
            if not e["held_at_birth"] or f not in terminal:
                c["fails_terminal_active_retention"]+=1
                continue
            chains.append({"intermediate_receipts":[mids[x] for x in potential],"second_generation_receipt":e,
                           "intermediate_period":p["blocks"][0],"descendant_period":point,
                           "terminal":p["periods"],"active_at_birth_and_terminal":True})
        active &= v["active"]  # The pulse intermediary must stay actively retained, not merely reappear.
    return {"counts":dict(c),"active_intermediates_after_withdrawal":len(mids),"intermediates_reused":len(reused),
            "endogenous_reacquired_original_form_count":len(seen_return),"chains":chains}


def assess(base,p,seed):
    folder=base/str(seed)
    origin,m=prepare(p,seed)
    need(json.loads((folder/"input_receipt.json").read_bytes())==m,"acquirer selected a different pulse")
    dc,_=operational(p,m["donor"]);old=receipts(p,seed)
    pre=mapping_audit(origin,dc,old,m)
    root=extend(origin,p);q=p["blocks"]
    outcomes={}; all_views={}; on={}; verify_pulse={}; kspace={}
    for arm in ARMS:
        supplied=dictionary(m["pairs"],arm);start=install(root,supplied);audit_install(root,start,supplied)
        ident={"cohort":p["cohort"],"seed":seed,"plan_digest":digest(p),"fkc057_anchor_sha256":m["anchor_sha256"],
               "input_digest":digest(m),"condition":arm}
        tape=source_roles(origin);known=set(pre);views=[];notes={}
        for point in q:
            cc,trace,tape,rs,_=check(folder/arm,ident,p,"shared",point,start,tape)
            v=phase(cc,trace,point,known)
            known |= v["all_forms"]
            vr={"native_raw_forms":len(v["raw"]),"first_new_forms":len(v["new"]),"active":len(v["active"]),
                "acquisition":trace["acquisition"],"maxrss_process_kib":trace["maxrss_process_kib"],
                "end_digest":cc["state_digest"],"verified_scope_counts":rs[str(point)]["counts"]}
            if point==q[0]:
                start,removed=withdraw(cc,supplied);audit_withdraw(cc,start,supplied,removed)
                need(json.loads((folder/arm/"intervention.json").read_bytes())=={"before_native_digest":root["state_digest"],
                     "pulse_open_digest":install(root,supplied)["state_digest"],"pulse_close_digest":cc["state_digest"],
                     "after_withdrawal_digest":start["state_digest"],"after_withdrawal_side_digest":start["side_digest"],
                     **removed},"invalid visible pulse/washout seam")
                core=start["final_checkpoint"];th=core["online_theory"]
                ks=tools(core,th["teids"]);kspace[arm]=ks
                on[arm]={meaning(row_key(x),ks) for k in POOLS[:2] for x in th[k]}
                s=v["scope"]
                verify_pulse[arm]=[s["application_count"],s["cache_order_sha256"],s["state_edges"],s["state_edges_sha256"],
                                   core["rng_state"],core["id_key"]]
                vr["withdrawal"]=removed
            else:
                start=cc
            views.append(v);notes[str(point)]=vr
        all_views[arm]=views;outcomes[arm]={"notes":notes,"end_digest":start["state_digest"]}
    need(verify_pulse["native"]==verify_pulse["donor"]==verify_pulse["self"],
         "allocation, vocabulary or native input exposure diverged before the first review")
    for arm in ("donor","self"):
        outcomes[arm]["science"]=cold_score(all_views[arm],kspace[arm],on[arm],p,dictionary(m["pairs"],arm),
                                           [all_views[i] for i in ARMS if i!=arm])
    return {"seed":seed,"donor":m["donor"],"inputs":m["inputs"],"pairs":m["pairs"],"verified":True,"outcomes":outcomes}


def summary(p,rows):
    if len({r["seed"] for r in rows})!=len(rows) or not all(r["verified"] for r in rows):
        raise ValueError("invalid verified result set")
    active=Counter()
    for arm in ("donor","self"):
        active[arm]=sum(len(r["outcomes"][arm]["science"]["chains"]) for r in rows)
    pos={a:[r["seed"] for r in rows if r["outcomes"][a]["science"]["chains"]] for a in active}
    complete=set(p["seeds"])=={r["seed"] for r in rows}
    return {"status":"PASSED","complete":complete,"cohort":p["cohort"],
            "paired_seeds":sum(r["inputs"]["matches"]>0 for r in rows),
            "matched_law_pairs":sum(r["inputs"]["matches"] for r in rows),
            "chains":active,"positive_lineages":pos,"lineages":rows,
            "H1_status":("PILOT_ONLY" if p["cohort"]=="pilot" else "PARTIAL" if not complete else
                         "SUPPORTED" if len(pos["donor"])>=p["H1_min_independent_recipients"] else "NOT_SUPPORTED")}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=("pilot","confirmatory"))
    a.add_argument("input",type=Path);a.add_argument("output",type=Path);a.add_argument("seeds",type=int,nargs="*")
    ns=a.parse_args();p=plan_for(ns.cohort);c,w=process_time(),perf_counter()
    rows=[]
    for seed in ns.seeds or p["seeds"]:
        r=assess(ns.input,p,seed);rows.append(r);print("independently verified",seed,flush=True)
    totals=summary(p,rows);totals.update(verifier_cpu_s=process_time()-c,verifier_wall_s=perf_counter()-w)
    with ns.output.open("xb") as f:f.write(blob(totals)+b"\n")
    print({k:v for k,v in totals.items() if k!="lineages"},flush=True)
