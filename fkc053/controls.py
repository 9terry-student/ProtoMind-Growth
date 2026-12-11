"""Pre-lock negative evidence controls, mathematical fixtures, and checkpoint parity."""
import argparse
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
from fkc046.run import config,blob
from fkc047.run import load
from fkc047.observe import digest
from fkc049.run import Recorder
from protomind_core import core as C
from protomind_core.verifier import DB_S,DB_K,db_normalize,db_to_level_key
from .live import Live,key,component
from .policy import Scheduled,classify
from .run import plan_for
from .verify import arm_record,need

def fixtures():
    # Pure S/K identity represented by two actual derivations SKK and SKS in a synthetic DAG.
    vals={0:DB_K,1:DB_S};dag={}
    for i,(a,b) in enumerate([(1,0),(2,0),(2,1)],2):
        _,v=db_normalize(("a",vals[a],vals[b]));vals[i]=v
        dag[str(i)]={"left":a,"right":b,"key":db_to_level_key(v)}
    d=[vals[3],vals[4]];v=["V",0]
    kw=dict(tool_eids=[3,4],base_keys=set(),hit_counts={},experience=[],observed_terms=[],
            max_rw_steps=6,phase2_max_nodes=18,phase2_max_term_size=14,short_entail_steps=2,
            verify_max_steps=6000,verify_max_depth=512,verify_max_ops=500000)
    def law(l,r):return dict(lhs=l,rhs=r,lhs_size=C._psize(l),rhs_size=C._psize(r),nvars=1,status="PROVED")
    base=law([0,v],v); to_modify=law([1,[0,v]],v); redundant=law([0,[0,v]],v)
    for i in (0,2):
        for r,want in ((to_modify,"MODIFY"),(redundant,"DELETE_JOIN")):
            gs=[[base],[],[],[]];gs[i].append(r)
            a,new,w=classify(key(r),gs,kw,d)
            need(a==want,"active/dormant target lost an action")
    # Actual decision loop with independent, explicitly synthetic provenance and a one-visit allowance.
    # A real verified replacement creates a new receipt and schedules neighboring laws; unvisited targets survive.
    gs=[[base,to_modify,redundant],[],[],[]]
    fake=SimpleNamespace(completed_periods=3,online_theory=SimpleNamespace(active_red=gs[0].copy(),active_bal=[]),
                         _online_endo_state=SimpleNamespace(cand_eq={},verified_cache={}),export_minimal_dag=lambda tools:dag)
    def first(sr,bal,**opts):
        return dict(zip(("active_reducing","active_balanced","dormant_reducing","dormant_balanced"),[g.copy() for g in gs]),examined_keys=[]),b"{}",{}
    side=Live(fake);side.birth("fixture","synthetic_witness",[to_modify["lhs"],v],[[[1,[1,v]],v],[base["lhs"],v]],{})
    side.birth("fixture","synthetic_witness",[redundant["lhs"],v],[[to_modify["lhs"],v]],{})
    side.changes=[["DELETE_JOINABLE",C.eq_key_str([1,[1,v]],v),None]];record={}
    policy=Scheduled(fake,first,side,True,{"review_stride":4,"visits":1},record.__setitem__)
    s,_,_=policy(gs[0],[],**kw,dormant_sr=[],dormant_bal=[])
    t=record[4];need(t["waves"] and t["budget_deferred"] and set(t["budget_deferred"])<=set(side.pending),"recursive deferral missing")
    cp=side.checkpoint();restored=Live(fake,cp)
    need(restored.checkpoint()==cp,"queue checkpoint lost")
    fake.completed_periods=4
    try:policy(gs[0],[],**kw,dormant_sr=[],dormant_bal=[])
    except RuntimeError as e: need("off-schedule" in str(e),"wrong boundary control")
    else:raise AssertionError("accepted unscheduled review")
    chain={str(i):{"child":str(i+1),"live_parents":[str(i)]} for i in range(100)}
    need(len(component(chain,["0"],{str(i) for i in range(101)}))==101,"fixed relation depth")
    return {"active_dormant_delete_modify":"PASS","synthetic_recursive_with_budget":"PASS","queue_restore":"PASS","off_schedule":"REJECTED","100_link_traversal":"PASS"}

def controls(folder):
    p=plan_for("pilot");s=p["seeds"][0];root=folder/str(s)
    pr,n,r=[load(root/(name+".json.gz")) for name in ("prefix","native","relational")]
    results=fixtures()
    # Bare native from genesis (without this phase's learner or observer) must agree through P24.
    bare=Recorder(C.ProtoMindCore(config(p,s,"ERE")),p,"native",s)
    r0=bare.series(p["periods"],{"seed":s,"cohort":"pilot","plan_digest":digest(p)})
    need(r0["state_digest"]==n["state_digest"],"untouched native parity failed");results["bare_uninterrupted_vs_restored"]="MATCHED"
    # Real active and temporarily dormant versions must both admit the witnessed maintain option.
    rec=next(t for t in r["relations"].values() if any(u["action"]=="MAINTAIN_EXPERIENCE" for u in t["visits"]))
    u=next(u for u in rec["visits"] if u["action"]=="MAINTAIN_EXPERIENCE");target=u["target"]
    q=rec["evidence"].copy();q["base_keys"]={tuple(a) for a in q["base_keys"]}
    from fkc046.verify import ledger_for,make_dag
    db=ledger_for(make_dag(r["final_checkpoint"],q["tool_eids"]),q["tool_eids"])
    g=rec["first_output"];law=next(l for group in g for l in group if key(l)==target)
    for ix in (0,2):
        groups=[[l for l in group if key(l)!=target] for group in g];groups[ix].append(law)
        need(classify(target,groups,q,db)[0]=="MAINTAIN_EXPERIENCE","active/dormant policy excludes maintenance")
    results["active_dormant_maintain"]="PASS"
    p0=str(p["boundary"]+4)
    def reject(name,alter,reason):
        d=deepcopy(r);alter(d)
        try:arm_record(d,pr,p,s,"relational")
        except (AssertionError,KeyError,ValueError) as e:
            if reason and reason not in str(e):raise
            results[name]="REJECTED";return
        raise AssertionError("Malformed input passed: "+name)
    def change_joint(d):
        x=next(z for z in d["relations"][p0]["events"] if len(z["parents"])>=2);x["parents"]=x["parents"][:1]
    def foreign(d):
        x=next(z for z in d["relations"][p0]["events"] if z["lane"]=="expand");x["parents"]=["v999==v123"]
    def false_keep(d):next(u for u in d["relations"][p0]["visits"] if u["action"]=="UNRESOLVED")["action"]="MAINTAIN_SHORTCUT"
    def invented(d):d["relations"][p0]["entry_rows"]["invented"]={"source":"similarity","parents":[],"child":"arbitrary"}
    def fake_wave(d):d["relations"][p0]["waves"].append({"after":0,"changed":["arbitrary"],"eligible":[]})
    def ground(d):
        x=next(z for z in d["relations"][p0]["events"] if "threshold_roles" in z["typed"]);x["typed"]["threshold_roles"][0][1].append("v999==v123")
    reject("joint_split",change_joint,"joint event stream");reject("foreign_parent",foreign,"joint event stream")
    reject("searched_unwitnessed_edge",invented,"new or missing");reject("fabricated_ground_participant",ground,"ground registration")
    reject("unresolved_called_maintenance",false_keep,None);reject("wave_without_change",fake_wave,"fabricated extra")
    reject("stale_or_dangling_endpoint",lambda d:d["relations"][p0]["terminal"]["rows"].clear(),"dangling")
    reject("off_schedule_archive",lambda d:d["relations"].update({"13":{}}),"off-schedule")
    reject("fork_scope_mismatch",lambda d:d["setup"].update(side_pre="other"),"unmatched sidecar")
    return results
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("out",type=Path);a=p.parse_args();results=controls(a.folder)
    with a.out.open("xb") as f:f.write(blob(results)+b"\n")
    print(results,flush=True)

