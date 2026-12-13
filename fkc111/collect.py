"""Aggregate the prospectively registered original-run questions.
No display or investigator trace becomes an input to any learner.
"""
import json,argparse
from collections import Counter
from pathlib import Path
from .source import ARMS,plan_for
from .capacity import check
from .retention import HOME,results
from .archive import put_atomic
from .pack import card,canon

def ballots(data):
    return {k:data.get(k,0)>0 for k in ["forecast","assembly","recent","advantage","scope","revision","reuse","extension"]}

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
        raw=json.loads((directory/(str(seed)+".json")).read_bytes())
        report=json.loads((home/(c+"-reports")/(str(seed)+".json")).read_bytes())
        assert report["status"]=="ORIGINAL_LOG_CHECKED" and report["reproduced"]is False
        assert report["binding"]==raw and report["seed"]==seed and report["cohort"]==c
        assert report["history105"]==p["history105"][str(seed)]
        assert raw["seeds"]==[seed]and raw["cohort"]==c
        assert sorted(raw["members"])==sorted(f"{seed}/{m}.json.gz"for m in ARMS)
        file=directory/raw["name"];data=file.read_bytes()
        assert card(data)=={k:raw[k]for k in ("bytes","sha256")}
        check(home,len(data))
        target=dest/file.name
        if not target.exists():target.hardlink_to(file)
        assert target.read_bytes()==data
        receipts.append({**raw,"evidence_status":"ORIGINAL_LOG_CHECKED","reproduced":False})
        rows.append(report)
    assert [r["seed"]for r in rows]==p["seeds"]
    t=tally(rows);pilot=c=="pilot"
    if not pilot:assert sorted(p["claims"])==sorted(t["votes"])
    groups={k:tally([r for r in rows if r["history105"]==k])for k in sorted(set(p["history105"].values()))}
    scores={k:"CALIBRATION_ONLY"if pilot else(
        "SUPPORTED_IN_ORIGINALS"if len(v)>=p["minimum"]else"NOT_SUPPORTED_IN_ORIGINALS")for k,v in t["votes"].items()}
    evidence=dict(interpretation="Same original events for each prediction; no match does not show a conditional disadvantage absent measured opportunities. No attribution of action choice to forecasts.",cohort=c,status="ORIGINAL_LOG_CHECKED",complete=True,reproduced=False,
        history110=p["history110"],source_transport=p["source_transport"],evidence_scope="ORIGINAL_RUN_ONLY",decisions=scores,strata_by_105=groups,
        thresholds={k:p["minimum"]for k in scores},lineages=rows,promotion=False,**t)
    appendix=dict(cohort=c,all_original_boundaries=[r["terminal"]for r in rows],
        research_witness="T",original_continuations=[r["terminal"]["T"]for r in rows],
        history105=p["history105"],history110=p["history110"],source_transport=p["source_transport"],reproduced=False,evidence_scope="ORIGINAL_RUN_ONLY",
        raw_bytes=sum(s["bytes"]for s in receipts),log_cpu_s=sum(y["log_cost"]["cpu_s"]for y in rows),
        arm_totals={m:{k:sum(r["resource"][m][k]for r in rows)
            for k in ("cpu_s","period_cpu_s","wall_s","fit_cpu_s","predict_cpu_s","model_fits","model_inferences","reviews","restores","physical_rows","bank_growth","decisions","episodes","steps","exec_allocs","theory_allocs")}for m in ARMS},
        scope="One T original trajectory per lineage, simultaneous alternative readouts and three ordinary reviews. No special tasks or rerun. No retroactive FKC-105/110 decision.")
    for name,obj in (("archive_receipts",receipts),("resource_and_scope",appendix),("verification",evidence)):
        data=canon(obj);check(home,len(data));put_atomic(dest/(c+"_"+name+".json"),data)
        print(name,card(data),flush=True)
    print("DECISIONS",scores,flush=True)
    print("STRATA",{k:v["votes"]for k,v in groups.items()},flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    q=a.parse_args();collect(plan_for(q.cohort),q.home)
