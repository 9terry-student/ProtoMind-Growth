"""Non-voting close of a locked, partially verified study, after the owner's stop.

Read original bytes and already-issued reports; do not re-execute, reconstruct,
refit, or call the locked assessor or collector. Original-only /= formal pass.
"""
import resource
resource.setrlimit(resource.RLIMIT_AS,(1000<<20,1000<<20))
resource.setrlimit(resource.RLIMIT_CPU,(180,180))
import time
cpu=time.process_time();wall=time.monotonic()
import gc,json,gzip,sys,os
from pathlib import Path
from hashlib import sha256
from fkc046.run import blob
from fkc105.source import plan_for,ROOT,ARMS,git
from fkc105.archive import put_atomic
from fkc105.retention import HOME
from fkc105.capacity import check

def hashed(data):return sha256(data).hexdigest()
def keep(file,receipt):
    data=file.read_bytes()
    assert receipt["name"]==file.name and hashed(data)==receipt["sha256"]and len(data)==receipt["bytes"]
    target=ROOT/"results"/file.name;check(HOME,len(data))
    if not target.exists():target.hardlink_to(file)
    assert target.read_bytes()==data

def inspect(seed,arm,seal,p):
    filename=f"{seed}/{arm}.json.gz"
    raw=(HOME/"confirmatory"/filename).read_bytes()
    assert hashed(raw)==seal["members"][filename]
    doc=json.loads(gzip.decompress(raw))
    cp=doc["state"];a=p["boundary"];b=p["naming_clock"];end=p["periods"]
    assert doc["seed"]==cp["config"]["seed"]==seed and doc["arm"]==arm
    assert doc["end"]==cp["completed_periods"]==end
    assert doc["restores"]==list(range(a+2,end+1,2))
    assert doc["ticks"][str(end)]["full"]==doc["latest"]
    assert doc["ticks"][str(end)]["joint"]==cp["joint_review"]["tip"]
    assert sorted(map(int,doc["ticks"]))==p["blocks"]
    old=cp["actions"][:38];leaf=set(old)
    start=doc["periods"][str(a+1)][0];cache=cp["app_cache"]
    fixed={(u,v):x for u,v,x in cache[:start]if u in leaf and v in leaf}
    low=leaf|{x for x in fixed.values()if x is not None}
    pages={r["period"]:r for r in cp["inquiry"]["pages"]if r["period"]>a}
    log=pages[b]["search"].get("naming",{})
    assert bool(log)==(arm!="A")
    roots={tuple(r[3:5])for r in log.get("reasons",[])}
    row=start;all_high=[];hit=[];plans=[]
    for t in range(a+1,end+1):
        lo,hi,first,last=doc["periods"][str(t)]
        assert lo==row==pages[t]["rows_before"] and lo<=hi<=len(cache)
        for n in range(lo,hi):
            l,r,v=cache[n];pair=(l,r)
            if l not in low and r not in low:all_high.append([t,n,l,r,v])
            if pair in roots:hit.append([t,n,l,r,v])
        for j,q in enumerate(pages[t]["plans"]):
            if tuple(q["pair"])in roots:plans.append([t,j,q["pair"]])
        row=hi
    assert row==len(cache)
    tick=dict(state_digest=doc["latest"],formation_head=cp["joint_review"]["tip"],
              notebook_head=cp["inquiry"]["tip"],seed=seed,period=end)
    obs=dict(seed=seed,arm=arm,origin=doc["original"],ref=doc["begin"],
       raw_member_sha256=hashed(raw),ticks=doc["ticks"],restores=doc["restores"],resource=doc["resource"],
       exposure=dict(new_rows=len(cache)-start,new_ids=doc["periods"][str(end)][3]-doc["periods"][str(a+1)][2],
         prior_leaves=len(leaf),prior_direct_rows=len(fixed),prior_low_size=len(low),nominated=log.get("selected"),
         legal_names_in_menu=len(log.get("menu",[])),activated=cp["actions"][38:],
         presses=cp["action_push_counts"][38:],requested=len(roots),raw_rows_with_both_outside=all_high,
         requested_row_matches=hit,requested_plan_matches=plans))
    return tick,obs

def main():
    check(HOME)
    p=plan_for("confirmatory");formal=[92113,92123,92143];held=[92131,92153]
    assert p["seeds"]==sorted(formal+held)
    assert git("rev-parse","HEAD").decode().strip()=="d88459af1a2e445487f98b253e7420e9e7ced47e"
    reports=[];receipts=[];bound=[];proofs=[];partial=[];obs=[]
    for seed in p["seeds"]:
        pack=HOME/"confirmatory-pack";r=json.loads((pack/f"{seed}.json").read_bytes())
        assert r["seeds"]==[seed]and r["cohort"]=="confirmatory"
        keep(pack/r["name"],r)
        card={**r};term={};views={}
        for arm in ARMS:
            term[arm],views[arm]=inspect(seed,arm,r,p)
            gc.collect()
        assert len({t["origin"]for t in views.values()})==1
        bound.append(term);obs.append(views)
        receipt=HOME/f"FKC-105_confirmatory_{seed}_reproof.json"
        report=HOME/f"confirmatory-reports/{seed}.json"
        if seed in formal:
            z=json.loads(report.read_bytes());proof=json.loads(receipt.read_bytes())
            assert z["binding"]==r and z["status"]=="PASSED" and z["terminal"]==term
            assert blob(z)+b"\n"==report.read_bytes()
            assert hashed(report.read_bytes())==proof["members"][f"confirmatory-reports/{seed}.json"]
            keep(HOME/proof["name"],proof)
            reports.append(z);proofs.append(term)
            card.update(evidence_status="PASSED",proof_receipt=proof,proof=proof["name"],
                        proof_size=proof["bytes"],proof_sha256=proof["sha256"])
        else:
            assert not receipt.exists() and not report.exists()and not (HOME/"confirmatory-replay"/str(seed)).exists()
            assert not any((HOME/"logs").glob(f"replay-confirmatory-{seed}*.log"))
            assert not any((HOME/"logs").glob(f"verify-confirmatory-{seed}*.log"))
            partial.append(term);card.update(evidence_status="ORIGINAL_ONLY_UNVERIFIED")
        receipts.append(card)
    outcome=dict(cohort="confirmatory",status="INCOMPLETE",complete=False,promotion=False,lineages=reports,
        original_only_seeds=held,verified_seeds=formal,expected=p["seeds"],
        decisions={k:"INCOMPLETE"for k in p["claims"]},thresholds={k:p["minimum"]for k in p["claims"]},
        reason="Owner stopped unstarted independent reproductions during final original acquisition pair. Three existing reports only. The unchanged registered gate requires five full passes. Do not aggregate or impute any verdict.")
    costs=dict(cohort="confirmatory",all_original_boundaries=bound,all_verified_boundaries=proofs,
        unverified_original_boundaries=partial,native_verified_boundaries=[x["Q"]for x in proofs],
        research_witness="Q",original_only_seeds=held,verified_seeds=formal,
        raw_bytes=sum(d["bytes"]for d in receipts),reproof_bytes=sum(d.get("proof_size",0)for d in receipts),
        scope="Individual verification is limited to 92113, 92123, 92143. No reproduction or assessment of the other two. The instrumented in-run restore counts are not independent replications. See confirmatory_observed_cost.json for all metered work.")
    logs=dict(cohort="confirmatory",scope="Descriptive direct reading of original logs and their emitted immutable boundaries, not a reproduction or vote. Includes internal rewrite rows and no-result entries; no direct stack attribution from these data.",observations=obs,
        export=dict(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-wall,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    for n,data in (("archive_receipts",receipts),("resource_and_scope",costs),("verification",outcome),("original_log_summary",logs)):
        b=blob(data)+b"\n";check(HOME,len(b))
        put_atomic(ROOT/"results"/("confirmatory_"+n+".json"),b)
        print(n,len(b),hashed(b),flush=True)
    print(outcome["decisions"],logs["export"],check(HOME))

if __name__=="__main__":main()
