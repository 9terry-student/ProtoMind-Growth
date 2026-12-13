"""New-interval proof replay. Historic snapshots supply the exact starting seam only."""
import argparse,gzip,json
from collections import Counter
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import process_time,perf_counter
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc054.live import native_taps,Side
from fkc054 import verify as V
from fkc055.source import extend
from fkc055.coverage import rebind
from fkc055.verify import source_roles
from fkc057.review import Repaired
from .scope_audit import Recorder as Provenance
from .shadow_expansion import alternate, original
from protomind_core import ProtoMindCore
from protomind_core.core import _strip_wall_clock
from .source import ARMS,plan_for,source
from .archive import read,put_atomic
from .choice_audit import Independent

def anchor(old,p):
    cp={**{k:v for k,v in old.items()if k not in ("joint_review","inquiry")},"core_version":"1.9.0"}
    return extend({"final_checkpoint":cp,"side_checkpoint":old["joint_review"]["routing"],
                   "state_digest":digest(_strip_wall_clock(cp)),"end_period":p["boundary"]},p)

def same_base(doc):
    return {**{k:v for k,v in doc["state"].items() if k not in ("joint_review","inquiry")},"core_version":"1.9.0"}

def ledger(page,row,native):
    changed=[{k:d[k] for k in ("action","orig_lhs","orig_rhs","new_lhs","new_rhs","revision_parents") if k in d}
             for d in native["decision_log"]]
    visits=[{k:d[k] for k in ("target","pool","epoch","action","witness")} for d in row["visits"]]
    need(page["receipts"]==row["events"] and page["native"]==changed and page["changes"]==row["native_changes"]
         and page["assessment"]==visits and page["held"]==row["held_out"] and page["reached"]==row["reached"]
         and page["waves"]==row["waves"],"pairing error")

def evidence(ext,previous,triples):
    by={}
    born=ext.ever_conjectured_gks-previous
    for edge,k in ext.edge_to_gk.items():
        if edge in triples:
            need(k in ext.gk_refcount,"not a live observation")
            by[triples[edge]]={"key":"==".join(k),"count":ext.gk_refcount[k],"first":k in born}
    return {str(k):v for k,v in sorted(by.items())}

def replay(p,s,arm,old,doc):
    start=process_time();wall=perf_counter();orig=anchor(old,p);b=p["boundary"];end=p["periods"]
    identity={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"engine":arm}
    c=ProtoMindCore.from_checkpoint(orig["final_checkpoint"])
    # Local trial slots are NOT requests for FKC-047 withdraw/match/repeat expansions.
    # Keep immutable p for the learner, scorer, checker identity and the independent audit.
    need(p["probe_periods"]==[b+1,b+5,b+9] and p["fork_period"]==b,"schedule seam")
    legacy_observer_plan={**p,"probe_periods":[]}
    row={};side=Side(c,orig["side_checkpoint"]);rec=Provenance(c,legacy_observer_plan,"relational",s)
    rec.setup={"pre_core":digest(c.checkpoint()),"pre_side":digest(side.checkpoint()),
               "start_period":b,"previous_state":c.state_digest()}
    need(orig["state_digest"]==doc["begin"]==rec.setup["previous_state"] and c.completed_periods==b and
         doc["end"]==end and doc["arm"]==arm and doc["seed"]==s,"incorrect continuation boundary")
    c.revise_knowledge_state=Repaired(c,side,"relational",p,row.__setitem__)
    chk=Independent(arm,old,doc,row);c._execution_replay=chk
    target=doc["state"];h=target["joint_review"];startbook=old["joint_review"]
    need(startbook["pages"]==h["pages"][:b//4] and startbook["origin"]==h["origin"]
         and len(h["pages"])==end//4 and doc["restores"]==list(range(b+2,end+1,2)),
         "earlier knowledge changed or missed restore")
    z=target["inquiry"];prior=old["inquiry"]
    if arm=="A":
        need(z["header"]==prior["header"] and z["pages"][:len(prior["pages"])]==prior["pages"] and
             z["pages"][len(prior["pages"])]["previous"]==prior["tip"],"changed earlier inquiry")
        newer=z["pages"][len(prior["pages"]):];tip=prior["tip"]
    else:
        need(z["header"]=={"mode":arm,"anchor":doc["original"],"start":b,"scheme":"demand-name.1",
                           "prior_seal":prior["seal"]} and z["prior"]==prior,"changed earlier exposures")
        newer=z["pages"];tip=digest(z["header"])
    need([a["period"]for a in newer]==list(range(b+1,end+1)) and z["state"]==h["seal"]
         and z["seal"]==digest({k:v for k,v in z.items()if k!="seal"}),"journal binding")
    for pg in newer:
        need(pg["previous"]==tip,"journal gap")
        tip=digest(pg)
    need(tip==z["tip"],"journal tip")
    refutations={};previous_tip=startbook["tip"];compare={};observations={};triples={}
    def period():
        nonlocal previous_tip
        t=c.completed_periods+1
        if t%4==0:before=set(c._online_endo_state.ever_conjectured_gks)
        r=chk.step(c)
        if t%4==0:
            ref=c.checkpoint();state=digest(_strip_wall_clock(ref))
            q=doc["ticks"][str(t)];page=h["pages"][t//4-1]
            need(page["period"]==t and page["previous"]==previous_tip and
                 digest(page)==q["joint"]==doc["pairing"][str(t)] and state==q["stable"]
                 and digest(side.checkpoint())==q["routing"],"divergent review")
            previous_tip=q["joint"];compare[t]=state
            for e in chk.records:
                if e["application"][2] is not None:triples[tuple(e["application"])]=e["row"]
            for j,(_,a,r,y,_)in chk.named.outside.items():
                if y is not None:triples[(a,r,y)]=j
            observations[str(t)]=evidence(c._online_endo_state,before,triples)
            challenged={r["plan"]["proposal"] for r in chk.records if r["status"]=="COUNTEREXAMPLE"}
            refutations[str(t)]={k:list(c._online_endo_state.refuted_meta[tuple(k.split("=="))])for k in sorted(challenged)
                           if tuple(k.split("==")) in c._online_endo_state.refuted_meta}
        return r
    c.step_period=period
    with native_taps(side):tape=rec.series(end,identity)
    need(not rec.probes and not rec.shadow_meter and not rec.administration and
         sorted(rec.calls)==p["blocks"] and all("/return/" in x["call"] for x in rec.calls.values()),
         "legacy observer injected a counterfactual expansion")
    full=tape.pop("final_checkpoint")
    need(_strip_wall_clock(same_base(doc))==_strip_wall_clock(full)
         and side.checkpoint()==h["routing"] and previous_tip==h["tip"]
         and h["seal"]==digest({k:v for k,v in h.items() if k!="seal"}) and
         h["state"]==digest(_strip_wall_clock({k:v for k,v in target.items() if k not in ("inquiry","joint_review")}))
         and doc["latest"]==doc["ticks"][str(end)]["full"]==digest(_strip_wall_clock(target)),
         "checkpoint mismatch")
    report=chk.report(doc)
    del c._execution_replay
    cp={"identity":identity,"arm":"shared","start_period":b,"end_period":end,"final_checkpoint":full,
        "side_checkpoint":h["routing"],"side_digest":digest(h["routing"]),
        "state_digest":digest(_strip_wall_clock(full))}
    tape.update(relations=row,engine="shared")
    tape=json.loads(blob(tape));cp=json.loads(blob(cp));opt=tape["law_provenance"]
    need(doc["feedback"]==opt["feedback"] and doc["periods"]=={k:v["app"]+v["bank"] for k,v in opt["periods"].items()},
         "different feedback or cuts")
    for k,r in tape["relations"].items():
        ledger(h["pages"][int(k)//4-1],r,tape["audit"][k]["revision"])
        info=r["coverage_index"]
        work=[q for q in r["visits"] if "coverage" in q["operations"]]
        need(info["queries"]==len(work)==info["builds"]+info["shared"]==info["active"]+info["dormant"]
             and info["active"]==sum(x["pool"]==0 for x in work),"coverage costs")
    recreated={};also={};periods=iter(p["blocks"])
    class ProbeOrigins(V.FullExtractor):
        def step(self,n,tools,events):
            tick=next(periods);prior=set(self.ext.ever_conjectured_gks)
            super().step(n,tools,events)
            recreated[str(tick)]=evidence(self.ext,prior,triples)
            disputed={r["plan"]["proposal"]for r in chk.records if r["period"]<=tick and r["status"]=="COUNTEREXAMPLE"}
            also[str(tick)]={"==".join(k):list(v)for k,v in self.ext.refuted_meta.items() if "==".join(k)in disputed}
    check=rebind(V.check,FullExtractor=ProbeOrigins)
    checks,_,_=check(cp,tape,p,identity,"relational",orig,source_roles(orig))
    need(also==refutations and recreated==observations and len(checks)==len(p["blocks"]),"incorrect role recovery")
    summary={"seed":s,"arm":arm,"source":doc["original"],"final":doc["latest"],"checks":compare,
             "audit_sha":digest(tape),"audit_bytes":len(blob(tape)),
             "selection":report,"query_ground":observations,"native_formal_refutations":refutations,"snapshots":opt["snapshots"],
             "periods":opt["periods"],"CPU_s":process_time()-start,"wall_s":perf_counter()-wall,
             "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    return summary,tape

def run(p,home,s,arm):
    old,h,digest0=source(p,s);docs,seal=read(p,home,s,focus=arm)
    need(arm in ARMS and docs[arm]["original"]==digest0,"changed input")
    result=home/(p["cohort"]+"-replay")/str(s)/(arm+".json")
    raw=result.with_suffix(".trace.json.gz")
    if result.exists():
        info=json.loads(result.read_bytes())
        need(info["binding"]==seal and info["audit_sha"]==digest(json.loads(gzip.decompress(raw.read_bytes()))),
             "altered verified replay")
        print("loaded verified",s,arm,flush=True);return
    need(ProtoMindCore.expand_equational_knowledge is original,"unexpected replay implementation")
    ProtoMindCore.expand_equational_knowledge=alternate
    try:summary,tape=replay(p,s,arm,old,docs[arm])
    finally:ProtoMindCore.expand_equational_knowledge=original
    put_atomic(raw,gzip.compress(blob(tape),compresslevel=4,mtime=0))
    put_atomic(result,blob(dict(summary,binding=seal,anchor_sha=h))+b"\n")
    print("RECONSTRUCTED",s,arm,len(summary["selection"]["effects"]),len(summary["selection"]["execution"]),
          summary["CPU_s"],summary["peak_kib"],flush=True)

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("cohort");arg.add_argument("home",type=Path)
    arg.add_argument("seed",type=int);arg.add_argument("arm",choices=ARMS)
    x=arg.parse_args();run(plan_for(x.cohort),x.home,x.seed,x.arm)
