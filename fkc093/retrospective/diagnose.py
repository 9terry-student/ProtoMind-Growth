"""Exploratory lenses on sealed evidence only. None alter registered outcomes or supply answers."""
from collections import Counter,defaultdict
from functools import lru_cache
import argparse,gzip,json
from pathlib import Path
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from zipfile import ZipFile
from hashlib import sha256
from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,raw,kpair,equation
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc083.reach import Closure,decide,full_check
from protomind_core.core import PersistentEndoState
from ..archive import put_atomic
from ..source import ROOT

def status(k,tools):
    pair=equation(k)
    try:
        a,b=[L.lower(t,tools)for t in pair]
        values=[L.norm(t) for t in (a,b)]
        check=[Referee(200000).full(t) for t in (a,b)]
    except (Censored,RecursionError,AssertionError):return "UNCHECKED"
    need(values==check,"post hoc normalizer disagreement")
    return "TRUE" if values[0]==values[1] else "FALSE"

def diagnose(z):
    s=z["seed"];home=ROOT/"results";c=z["cohort"]
    out=z["outcome"];score=Counter()
    archive=home/z["binding"]["name"]
    need(sha256(archive.read_bytes()).hexdigest()==z["binding"]["sha256"],"capsule binding")
    with ZipFile(archive) as f:doc=json.loads(gzip.decompress(f.read(f"{s}/I.json.gz")))
    replays={}
    with ZipFile(home/f"FKC-093_{c}_{s}_reproof.zip") as f:
        for m in ("I","N","B"):
            body=f.read(f"{c}-replay/{s}/{m}.json")
            need(sha256(body).hexdigest()==z["replay_binding"][m]["summary"],"chronology binding")
            replays[m]=json.loads(body)
    cp=doc["state"];end=cp["completed_periods"]
    names=cp["online_theory"]["teids"];tools=L.tool_terms(cp,names)
    ext=PersistentEndoState.from_dict(cp["online_endo_state"])
    store={};groups=defaultdict(list);sources=replays["I"]["query_ground"]
    for x in out["approach"]["execution"]:groups[x["plan"]["proposal"]].append(x)
    cases=[]
    for k,records in sorted(groups.items()):
        truth=status(k,tools)
        actual=Counter(r["status"]for r in records)
        need(not (truth=="TRUE" and actual["COUNTEREXAMPLE"]),"contradiction with independent open proof")
        score["unique_"+truth]+=1
        if truth=="FALSE" and not actual["COUNTEREXAMPLE"]:score["false_unexposed"]+=1
        kk=tuple(k.split("=="))
        observed=[(page["period"],i,e["source"])for page in cp["joint_review"]["pages"]
                  for i,e in enumerate(page["receipts"])if e["child"]==k]
        if observed:score["eventual_birth_"+truth]+=1
        if truth=="TRUE" and not observed:
            score["true_without_birth"]+=1
            if kk in ext.cand_eq and kk not in ext.verified_cache:score["true_pending_at_end"]+=1
        if actual["AGREEMENT"] and not actual["COUNTEREXAMPLE"] and truth=="FALSE":score["misleading_agreement"]+=1
        if actual["AGREEMENT"] and actual["COUNTEREXAMPLE"]:score["agreement_then_disagreement"]+=1
        exposure=[]
        for r in records:
            t=r["period"];row=r["row"];p=((t+3)//4)*4
            src=sources[str(p)].get(str(row))
            if r["status"]=="AGREEMENT":
                if src is None:category="no_active_ground"
                elif not src["first"]:category="previously_conjectured"
                elif src["count"]!=1:category="nonsingular_ground"
                elif src["key"] not in (kpair(r["plan"]["ground"]),kpair(r["plan"]["ground"][::-1])):
                    category="new_singular_alternate_expression"
                else:category="new_singular_literal_expression"
                score["agreement_"+category]+=1
            else:category=None
            exposure.append({"t":t,"row":row,"outcome":r["status"],"representation":category,"source":src})
        if len(records)>1:score["repeat_tests_beyond_first"]+=len(records)-1
        cases.append({"law":k,"truth":truth,"origin":records[0]["plan"]["source"],
                      "initial_support":records[0]["plan"]["support"],"final_unverified":kk in ext.cand_eq and kk not in ext.verified_cache,
                      "final_support":ext.cand_sup.get(kk,0) if kk in ext.cand_eq else None,
                      "known_status":ext.verified_cache.get(kk),"registrations":observed,
                      "tests":exposure})
    @lru_cache(None)
    def actor(m,t):
        snap=replays[m]["snapshots"][str(t//4-1)]
        need(snap["tool_eids"]==names,"different names")
        return Closure([raw(z)for z in snap["laws"]],4096,80)
    # Every actual operational reuse counted for H3, not a new set of analyst-selected tasks.
    arrows=[]
    for fact in out["formations"]:
        if not fact["single_marginal"]:continue
        for use in fact["online_use"]:
            sec={}
            snapshot=(use["period"]-1)//4*4
            for a in ("N","B"):
                machine=actor(a,snapshot);record=decide(machine,use["key"])
                full_check(record,use["key"],machine.other)
                sec[a]=record;score["use_path_"+a+"_"+record["status"]]+=1
            arrows.append({"law":fact["law"],"use":use,"alternatives":sec})
    return {"seed":s,"counts":dict(score),"proposals":cases,"actual_transfers":arrows}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=("pilot","confirmatory"));c=p.parse_args().cohort
    start=process_time();wall=perf_counter()
    r=json.loads((ROOT/"results"/(c+"_verification.json")).read_bytes())
    need((r["complete"] and r["status"]=="PASSED") or
         (c=="confirmatory" and r["status"]=="ONE_LOCKED_SCORE_CENSORED" and r["withheld"]==[92143]
          and r["all_new_period_replays_passed"] and r["all_trajectories_sealed"]),"not sealed")
    rows=[diagnose(x) for x in r["lineages"]]
    result={"cohort":c,"scope":"Unregistered diagnosis. Open normal forms and possible alternative routes are analyst checks, not model discoveries. Counts of latent truth never entered selection.",
            "lineages":rows,"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,
            "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    path=ROOT/"retrospective"/(c+"_diagnosis.json")
    if not path.exists():put_atomic(path,blob(result)+b"\n")
    else:need(json.loads(path.read_bytes())["lineages"]==rows,"diagnosis drift")
    tally=Counter()
    for row in rows:tally.update(row["counts"])
    print(c,dict(tally),result["cpu_s"])
