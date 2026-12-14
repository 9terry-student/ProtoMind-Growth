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
from .twice_readout import TESTS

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
        assert report["history105"]==p["history105"][str(seed)]
        assert report["input_report111"]==p["reports111"][str(seed)]and report["source_110"]==p["source_110"][str(seed)]
        for i,m in enumerate(ARMS,1):
            raw=json.loads((directory/f"{seed}_{m}.json").read_bytes())
            assert report["binding"][m]==raw
            assert raw["seeds"]==[seed]and raw["cohort"]==c
            assert list(raw["members"])==[f"{seed}/{m}.json.gz"]and raw["name"]==f"{c}_{seed}_{m}.zip"
            file=directory/raw["name"];data=file.read_bytes()
            assert card(data)=={k:raw[k]for k in ("bytes","sha256")}
            check(home,len(data))
            target=dest/file.name
            if not target.exists():target.hardlink_to(file)
            assert target.read_bytes()==data
            receipts.append({**raw,"arm":m,"ordinal":i,"evidence_status":"ORIGINAL_LOG_CHECKED","reproduced":False})
        assert report["history130"]==p["history130"]=="ORIGINAL_LOG_CHECKED"
        assert report["history129"]==p["history129"]=="ORIGINAL_LOG_CHECKED"
        assert report["history128"]==p["history128"]=="ORIGINAL_LOG_CHECKED"
        assert report["history127"]==p["history127"]=="ORIGINAL_LOG_CHECKED"
        assert report["history126"]==p["history126"]=="ORIGINAL_LOG_CHECKED"
        assert report["history125"]==p["history125"]=="ORIGINAL_LOG_CHECKED"
        assert report["history124"]==p["history124"]=="ORIGINAL_LOG_CHECKED"
        assert report["history123"]==p["history123"]=="INCOMPLETE" and report["input_report123"]==p["reports123"][str(seed)]
        assert report["history122"]==p["history122"] and report["history121"]==p["history121"] and report["history120"]==p["history120"] and report["history119"]==p["history119"] and report["history118"]==p["history118"] and report["history117"]==p["history117"] and report["history116"]==p["history116"] and report["history115"]==p["history115"] and report["history114"]==p["history114"] and report["history113"]==p["history113"] and not report["reproduced"]
        rows.append(report)
    assert [r["seed"]for r in rows]==p["seeds"]
    t=tally(rows);pilot=c=="pilot"
    if not pilot:assert sorted(p["claims"])==sorted(t["votes"])
    groups={k:tally([r for r in rows if r["history105"]==k])for k in sorted(set(p["history105"].values()))}
    need={k:p["minimum"]for k in t["votes"]}
    scores={k:"CALIBRATION_ONLY"if pilot else(
        "SUPPORTED_IN_ORIGINALS"if len(v)>=need[k]else"NOT_SUPPORTED_IN_ORIGINALS")for k,v in t["votes"].items()}
    evidence=dict(interpretation="One D original per history. A, C, N, U are within-trajectory assignments. At most one endorsement per episode, matched scope, novelty or ordinary hash assignment. The earlier choice remains active; double computations are passive and never supply actions or facts. All views are signed before an actual outcome. No alternative execution, causal necessity claim or scientific reproduction.",cohort=c,status="ORIGINAL_LOG_CHECKED",complete=True,reproduced=False,
        history110=p["history110"],source_transport=p["source_transport"],evidence_scope="ORIGINAL_RUN_ONLY",decisions=scores,strata_by_105=groups,
        strata_by_123={k:tally([r for r in rows if r["input_report123"]==k])for k in sorted(set(p["reports123"].values()))},
        history112=p["history112"],history113=p["history113"],history114=p["history114"],history115=p["history115"],history116=p["history116"],history117=p["history117"],history118=p["history118"],history119=p["history119"],history120=p["history120"],history121=p["history121"],history122=p["history122"],history130=p["history130"],history129=p["history129"],history128=p["history128"],history127=p["history127"],history126=p["history126"],history125=p["history125"],history124=p["history124"],history123=p["history123"],reports123=p["reports123"],history111=p["history111"],reports111=p["reports111"],source_110=p["source_110"],
        thresholds=need,arm_order=list(ARMS),totals_by_arm={m:dict(sum((Counter(r["histories"][m]["counts"])for r in rows),Counter()))for m in ARMS},lineages=rows,promotion=False,**t)
    appendix=dict(cohort=c,all_original_boundaries=[r["terminal"]for r in rows],
        research_witness="D",original_continuations=[r["terminal"]["D"]for r in rows],
        history112=p["history112"],history113=p["history113"],history114=p["history114"],history115=p["history115"],history116=p["history116"],history117=p["history117"],history118=p["history118"],history119=p["history119"],history120=p["history120"],history121=p["history121"],history122=p["history122"],history130=p["history130"],history129=p["history129"],history128=p["history128"],history127=p["history127"],history126=p["history126"],history125=p["history125"],history124=p["history124"],history123=p["history123"],reports123=p["reports123"],history111=p["history111"],reports111=p["reports111"],source_110=p["source_110"],
        history105=p["history105"],history110=p["history110"],source_transport=p["source_transport"],reproduced=False,evidence_scope="ORIGINAL_RUN_ONLY",
        raw_bytes=sum(s["bytes"]for s in receipts),log_cpu_s=sum(y["log_cost"]["cpu_s"]for y in rows),
        arm_totals={m:{k:sum(r["resource"][m][k]for r in rows)
            for k in ("cpu_s","period_cpu_s","wall_s","fit_cpu_s","predict_cpu_s","address_build_cpu_s","policy_cpu_s","shadow_cpu_s","family_fit_cpu_s","family_emit_cpu_s","begin_index_cpu_s","edit_fit_cpu_s","edit_emit_cpu_s","bridge_cpu_s","question_cpu_s","intent_cpu_s","carry_cpu_s","bridge_models","bridge_cache_checks","edit_calculations","edit_aligned","edit_alignment_edits","edit_training_edits","edit_tests","family_fits","family_evaluations","eval_calls","cache_hits","model_fits","domain_fits","qualification_calls","qualification_weight","qualification_attempts","domain_calls","domain_weight","twice_calls","twice_weight","twice_bytes","endorse_calls","endorse_weight","endorse_mixtures","endorse_offers","endorse_cost_bytes","model_inferences","reviews","restores","physical_rows","bank_growth","decisions","episodes","steps","exec_allocs","theory_allocs")}for m in ARMS},
        scope="One D original trajectory per lineage. Two reviews; two planning intervals and a one-use paid address. No special tasks or rerun. No retroactive FKC-105/110/111/115/116/117/118/119/120/121/122/123/124/125/126/127/128/129/130 decision.")
    for name,obj in (("archive_receipts",receipts),("resource_and_scope",appendix),("verification",evidence)):
        data=canon(obj);check(home,len(data));put_atomic(dest/(c+"_"+name+".json"),data)
        print(name,card(data),flush=True)
    print("DECISIONS",scores,flush=True)
    print("STRATA",{k:v["votes"]for k,v in groups.items()},flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    q=a.parse_args();collect(plan_for(q.cohort),q.home)
