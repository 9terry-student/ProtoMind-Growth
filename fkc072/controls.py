"""Same-state pilot observer comparison and independent provenance rejection controls."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

from fkc046.run import blob
from fkc047.observe import digest
from fkc047.run import load
from fkc053.verify import kpair,need
from fkc055.source import extend
from fkc056.run import ArchiveInput
from fkc058.run import write
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from .assay import is_ground_consequence,replay_rewrite,verify_feedback
from .run import engine,identity,plan_for
from .source import operational


def reject(fn,*args):
    try:fn(*args)
    except ValueError:return True
    return False


def synthetic():
    G=[[0,["V",0]],["V",1]],["V",0]
    rule={"lhs":G[0],"rhs":G[1],"status":"PROVED","source":"synthetic_K"}
    snap={"period":0,"tool_eids":[0,1],"laws":[rule],"source":"endogenous_unified"}
    z={"snapshot_idx":0,"period":1,"fi":2,"ai":0,"resolved_eid":1,"orig":[[0,1],0],"rewritten":1,
       "rule_sources":["synthetic_K"],"resolution_kind":"cached_shortcut",
       "trace":[{"law_idx":0,"path":[],"direction":"fwd","subst":{"0":1,"1":0}}]}
    cert={"app_cache":[[0,1,2]],"id_pair":[None,None,[0,1]],"id_key":["K","S",["K","S"]],
          "online_theory":{"teids":[0,1]},"online_law_snapshot":snap,"online_law_snapshot_count":1,
          "completed_periods":0,"online_law_evals_saved":0,"online_uncached_rewrite_execs":0,"online_law_hits":0}
    nxt=deepcopy(cert)
    nxt["completed_periods"]=1;nxt["app_cache"].append([2,0,1]);nxt["online_law_snapshot"]={**snap,"period":1}
    nxt["online_law_snapshot_count"]=2;nxt["online_law_evals_saved"]=nxt["online_law_hits"]=1
    nxt["period_logs"]=[{"period":1,"bank_size_cum":3,"online_law_evals_saved_delta":1,"online_law_hits_delta":1}]
    ld=Ledger({0:cert,1:nxt},[0,1]);close=closed_values(ld.core)
    e={"schema":"FKC072_NATIVE_LAW_RW_1","periods":{"1":{"app":[1,2],"bank":[3,3],"counter_delta":[1,0,1]}},
       "feedback":{"1":[z]},"snapshots":{"0":snap,"1":nxt["online_law_snapshot"]},
       "start_feedback_counters":[0,0,0],"end_feedback_counters":[1,0,1]}
    prior={kpair(G):{"period":0,"lane":"synthetic","source":"true_K"}}
    got=verify_feedback(ld,{"law_provenance":e},cert,nxt,prior,close,Counter())
    need(list(got)==[1] and got[1]["exact_raw_application"]==[1,2,0,1]
         and got[1]["active_native_rules"][0]["actual_earlier_open_proof"]==next(iter(prior.values())),
         "synthetic exact closed rule-mediated application was not verified")
    cases={}
    for name,pump in (("wrong_active_rule_index",lambda q:q["trace"][0].__setitem__("law_idx",1)),
                      ("wrong_context_path",lambda q:q["trace"][0].__setitem__("path",[True])),
                      ("invalid_substitution",lambda q:q["trace"][0]["subst"].__setitem__("1",1)),
                      ("wrong_rhs",lambda q:q.__setitem__("rewritten",0))):
        wrong=deepcopy(z);pump(wrong);cases[name]=reject(replay_rewrite,wrong,snap)
    for name,pump in (("already_witnessed_raw_row",lambda q:q["feedback"]["1"][0].update(fi=0,ai=1,resolved_eid=2)),
                      ("wrong_snapshot_id",lambda q:q["feedback"]["1"][0].update(snapshot_idx=1)),
                      ("missing_actual_trace",lambda q:q["feedback"].clear()),
                      ("wrong_live_row_return",lambda q:q["feedback"]["1"][0].update(resolved_eid=0))):
        wrong=deepcopy(e);pump(wrong)
        cases[name]=reject(verify_feedback,ld,{"law_provenance":wrong},cert,nxt,prior,close,Counter())
    event={"source":"ground_law_overlap_reduce","key":"(4,v0)==(3,v0)",
           "evidence":{"parent_ground":[[1,2],3],"parent_laws":[[[[1,2],["V",0]],[4,["V",0]]]],
                       "unoriented_pair":[[3,["V",0]],[4,["V",0]]],"derivation_direction":"reduce_gl_to_gr"}}
    cases["native_exact_ground_overlap"]=is_ground_consequence(event)
    wrong=deepcopy(event);wrong["evidence"]["parent_ground"][0][1]=1
    cases["wrong_direct_premise"]=(is_ground_consequence(wrong) is False)
    need(all(cases.values()),"synthetic proof controls did not all pass")
    return cases


def compare(pilot,control,cp0,cp1,t):
    a,b=pilot,control
    need(cp0["state_digest"]==cp1["state_digest"] and cp0["side_digest"]==cp1["side_digest"]
         and cp0["side_checkpoint"]==cp1["side_checkpoint"]
         and cp0["final_checkpoint"]["online_law_snapshot"]==cp1["final_checkpoint"]["online_law_snapshot"]
         and "law_provenance" in a and "law_provenance" not in b
         and a["calls"][t]["events"]==b["calls"][t]["events"] and a["calls"][t]["raw"]==b["calls"][t]["raw"]
         and a["relations"][t]["events"]==b["relations"][t]["events"]
         and a["scopes"]==b["scopes"] and a["constructor_inputs_exact"]==b["constructor_inputs_exact"]
         and a["audit"][t]["revision"]["decision_log"]==b["audit"][t]["revision"]["decision_log"],
         "observer changed exact operational, proof, revision, or capture-invariant timeline")
    for k in ("active_out_keys","dormant_out_keys","expansion_input_keys"):
        need(a["audit"][t]["cycle"][k]==b["audit"][t]["cycle"][k],"observer changed actual knowledge inventory")
    return {"end_period":int(t),"matched_state_digest":cp0["state_digest"],"matched_side_digest":cp0["side_digest"],
            "matched_native_constructor_events":len(a["calls"][t]["events"]),
            "matched_extractor_and_constructor_inputs_sha256":digest(a["constructor_inputs_exact"]),
            "native_successful_feedback_events":sum(map(len,a["law_provenance"]["feedback"].values()))}


def comparing(official,blind,seeds=None):
    p=plan_for("pilot"); out=[]
    for s in seeds or p["seeds"]:
        cp,h=operational(p,s);tick=p["blocks"][0];key=str(tick); ident=identity(p,s,h)
        d=blind/str(s);d.mkdir(parents=True,exist_ok=True)
        c=engine(ArchiveInput)(d,ident,p,"shared",extend(cp,p),tick)
        m=official/str(s)/f"shared-P{tick:02d}"
        so=load(Path(str(m)+".checkpoint.json.gz"))
        a=load(Path(str(m)+".trace.json.gz")); b=load(d/f"shared-P{tick:02d}.trace.json.gz")
        out.append({"seed":s,**compare(a,b,so,c,key)})
    return {"status":"PASSED","observer_on_off_exact_pairs":out,"synthetic":synthetic()}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("official",type=Path);a.add_argument("control",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seeds",nargs="*",type=int);x=a.parse_args()
    need(not x.out.exists(),"cannot overwrite original observer control")
    r=comparing(x.official,x.control,x.seeds);write(x.out,r);print(r,flush=True)
