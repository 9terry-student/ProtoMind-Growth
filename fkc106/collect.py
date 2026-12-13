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
    a=Counter(data)
    return dict(
        contact=a["checked"]>0,
        revised=a["changed"]>0,
        gain=a["correct_L"]>a["correct_C"],
        robust=a["correct_L"]>max(a["correct_C"],a["correct_base"],a["correct_all_negative"])
               and a["specific_gain"]>a["specific_loss"],
        selective=a["correct_L"]>max(a["correct_C"],a["correct_rival_B"],a["correct_base"],
                                      a["correct_all_negative"],a["correct_all_positive"],a["correct_repeat_answer"]),
        steered=a["fork"]>0,
        joined=a["gain_and_fork"]>a["loss_and_fork"],
        motivation=a["motivated_switch"]>0)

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
    evidence=dict(cohort=c,status="ORIGINAL_LOG_CHECKED",complete=True,reproduced=False,
        evidence_scope="ORIGINAL_RUN_ONLY",decisions=scores,strata_by_105=groups,
        thresholds={k:p["minimum"]for k in scores},lineages=rows,promotion=False,**t)
    appendix=dict(cohort=c,all_original_boundaries=[r["terminal"]for r in rows],
        research_witness="L",original_continuations=[r["terminal"]["L"]for r in rows],
        history105=p["history105"],reproduced=False,evidence_scope="ORIGINAL_RUN_ONLY",
        raw_bytes=sum(s["bytes"]for s in receipts),log_cpu_s=sum(y["log_cost"]["cpu_s"]for y in rows),
        arm_totals={m:{k:sum(r["originals"][m]["resource"][k]for r in rows)
            for k in ("cpu_s","period_cpu_s","wall_s","reviews","restores","physical_rows","bank_growth","proposed")}
              for m in ARMS},
        scope="S executed once; L and C start from its identical terminal. Q is the unmodified old package. In-operation restores never repeat elapsed experience. No independent reconstruction, proof packet, experimental replay or retroactive FKC-105 decision.")
    for name,obj in (("archive_receipts",receipts),("resource_and_scope",appendix),("verification",evidence)):
        data=canon(obj);check(home,len(data));put_atomic(dest/(c+"_"+name+".json"),data)
        print(name,card(data),flush=True)
    print("DECISIONS",scores,flush=True)
    print("STRATA",groups,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    q=a.parse_args();collect(plan_for(q.cohort),q.home)
