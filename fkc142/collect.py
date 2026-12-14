"""Aggregate the prospectively registered original-run questions.
No display or investigator trace becomes an input to any learner.
"""
import json,argparse
from collections import Counter
from pathlib import Path
from .source import ARMS,plan_for
from .capacity import check
from .retention import HOME,results
from .storage_check import link_verified,write_verified
from .pack import card,canon
from .outcomes import TESTS

def ballots(data):
    return {k:data.get(k,0)>0 for k in TESTS}

def tally(rows):
    t=Counter()
    for row in rows:t.update(row["counts"])
    return dict(histories=[r["seed"]for r in rows],
                measures=dict(t),
                votes={k:[r["seed"]for r in rows if ballots(r["counts"])[k]]for k in ballots({})})

def collect(p,home):
    check(home)
    assert home.resolve()==HOME
    c=p["cohort"];dest=results(c);rows=[];receipts=[]
    for seed in p["seeds"]:
        directory=home/(c+"-pack")
        report=json.loads((home/(c+"-reports")/(str(seed)+".json")).read_bytes())
        assert report["status"]=="ORIGINAL_LOG_CHECKED" and report["reproduced"]is False
        assert report["seed"]==seed and report["cohort"]==c
        assert report["source"]["period"]==0 and report["source"]["cache"]==0 and report["source"]["bank"]==2
        assert report["counts"]==report["histories"]["D"]["transfer"]["counts"]
        assert set(report["counts"])==set(TESTS)
        assert report["terminal"]["D"]["period"]==32 and report["terminal"]["D"]["seed"]==seed
        for i,m in enumerate(ARMS,1):
            raw=json.loads((directory/f"{seed}_{m}.json").read_bytes())
            assert report["binding"][m]==raw
            assert raw["seeds"]==[seed]and raw["cohort"]==c
            assert list(raw["members"])==[f"{seed}/{m}.json.gz"]and raw["name"]==f"{c}_{seed}_{m}.zip"
            file=directory/raw["name"];data=file.read_bytes()
            assert card(data)=={k:raw[k]for k in ("bytes","sha256")}
            check(home,len(data))
            target=dest/file.name
            link_verified(file,target,data)
            assert target.read_bytes()==data
            receipts.append({**raw,"arm":m,"ordinal":i,"evidence_status":"ORIGINAL_LOG_CHECKED","reproduced":False})
        rows.append(report)
    assert [r["seed"]for r in rows]==p["seeds"]
    t=tally(rows);pilot=c=="pilot"
    if not pilot:assert sorted(p["claims"])==sorted(t["votes"])
    need={k:(p["minimum_primary_histories"] if k==p["primary_claim"] else p["minimum"]) for k in t["votes"]}
    scores={k:"CALIBRATION_ONLY"if pilot else(
        "SUPPORTED_IN_ORIGINALS"if len(v)>=need[k]else"NOT_SUPPORTED_IN_ORIGINALS")for k,v in t["votes"].items()}
    evidence=dict(interpretation="Independent fresh K/S histories. One original D per seed. P17–20 stock origins and P21–32 three recurrent R/N lotteries over four-period windows in the evolving stock process. No prior training state, external tasks, alternate-world execution, proof replay or whole-history causal estimate.",cohort=c,status="ORIGINAL_LOG_CHECKED",complete=True,reproduced=False,
        evidence_scope="ORIGINAL_RUN_ONLY",retained_prior_incomplete=p["retained_prior_incomplete"],
        decisions=scores,thresholds=need,arm_order=list(ARMS),totals_by_arm={"D":t["measures"]},
        lineages=rows,promotion=False,denominator=len(rows),**t)
    appendix=dict(cohort=c,all_original_boundaries=[r["terminal"]for r in rows],
        research_witness="D",original_continuations=[r["terminal"]["D"]for r in rows],
        starts=[r["source"]for r in rows],reproduced=False,evidence_scope="ORIGINAL_RUN_ONLY",
        raw_bytes=sum(s["bytes"]for s in receipts),log_cpu_s=sum(y["log_cost"]["cpu_s"]for y in rows),
        arm_totals={m:{k:sum(r["resource"][m][k]for r in rows) for k in rows[0]["resource"][m]
                         if k!="peak_kib"} for m in ARMS},
        peaks={m:max(r["resource"][m]["peak_kib"]for r in rows) for m in ARMS},
        scope="Eight ordinary reviews per history. Unsteered origin P17-20; recurring choices P21-32. Cold starts only; not continuations, reproductions or later reassessments of previous experiments.")
    for name,obj in (("archive_receipts",receipts),("resource_and_scope",appendix),("verification",evidence)):
        data=canon(obj);check(home,len(data));write_verified(dest/(c+"_"+name+".json"),data)
        print(name,card(data),flush=True)
    print("DECISIONS",scores,flush=True)
    print("ORIGINALS",t["votes"],flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    q=a.parse_args();collect(plan_for(q.cohort),q.home)
