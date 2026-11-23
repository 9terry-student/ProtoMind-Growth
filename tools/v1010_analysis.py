"""Aggregate development evidence at the environment level."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from tools.v1010_common import ROOT,atomic_record,read


def compare(x,y):
    pairs=[(float(a),float(b)) for a,b in zip(x,y,strict=True) if a is not None and b is not None]
    d=[a-b for a,b in pairs]
    return dict(n=len(d),mean_a=mean(a for a,_ in pairs) if d else None,
                mean_b=mean(b for _,b in pairs) if d else None,
                mean_a_minus_b=mean(d) if d else None,
                median_a_minus_b=median(d) if d else None,
                wins=sum(x>1e-10 for x in d),ties=sum(abs(x)<=1e-10 for x in d),losses=sum(x< -1e-10 for x in d),
                differences=d)


def first_false(trace):
    for timeline in trace["timeline"]:
        for event in timeline["candidate_events"]:
            if event["approved"] and event["physically_false_slot"]:
                return dict(observations=timeline["observations"],identity=timeline["identity"],
                            online_base_mse=timeline["online_base_mse"],
                            slot=event["slot"],fit_before=event["before"],fit_after=event["after"],
                            hold_before=event.get("hold_before"),hold_after=event.get("hold_after"),
                            fit_rows=event["fit_rows"],hold_rows=event["hold_rows"],
                            fit_ids=event["fit_ids"],hold_ids=event["hold_ids"],spec=event["spec"],
                            in_memory_by_ep_end=event["slot"] in timeline["false_in_memory"])
    return None


def assess_screen(directory):
    files=sorted(directory.glob("s[0-9]*.json"))
    rows=[read(p) for p in files]
    output={}
    witnesses=[]
    for regime in rows[0]["worlds"]:
        output[regime]={}
        for grp in ("real","null"):
            domains=[r["worlds"][regime]["groups"][grp]["models"] for r in rows]
            def it(model,section,key):
                return [x[model][section][key] for x in domains]
            def pairs(section,key):
                return compare(it("B2",section,key),it("B1",section,key))
            equal_removed=0
            for r,d in zip(rows,domains,strict=True):
                assert d["B2_no_cross"]["trace"]==d["B1"]["trace"]
                for x in ("base_mse","abc_mse"):
                    assert d["B1"]["scores"][x]==d["B2_no_cross"]["scores"][x]
                equal_removed+=1
                seed=r["lock"]["seed"]
                for name,result in d.items():
                    event=first_false(result["trace"])
                    if event:
                        witnesses.append(dict(seed=seed,regime=regime,group=grp,model=name,event=event,
                            ever_false_count=len(result["trace"]["ever_approved_false_slots"]),
                            false_retained_count=len(result["trace"]["false_at_end"])))
            output[regime][grp]=dict(
                b2_vs_b1_base_mse=pairs("scores","base_mse"),
                b2_vs_b1_abc_mse=pairs("scores","abc_mse"),
                b2_vs_b1_ever_false_environment=pairs("trace","any_false_approval"),
                b2_vs_b1_ever_slot_rate=pairs("trace","ever_slot_fpr"),
                b2_vs_b1_final_slot_rate=pairs("trace","end_slot_fpr"),
                b2_vs_b3_base_mse=compare(it("B2","scores","base_mse"),it("B3","scores","base_mse")),
                b2_vs_b3_false_edge_count=compare(it("B2","scores","detected_false_edges"),it("B3","scores","detected_false_edges")),
                b2_vs_b3_true_edge_count=compare(it("B2","scores","detected_true_edges"),it("B3","scores","detected_true_edges")),
                b1_and_identical_train_removal_environments=equal_removed,
                total_retained_false_slots={m:sum(len(d[m]["trace"]["false_at_end"]) for d in domains)
                                            for m in domains[0]},
                real_and_null_share_models=list(domains[0]))
    result=dict(stage="development",independent_worlds=len(rows),regimes=output,
                wall_seconds=dict(total=sum(r["wall_seconds"] for r in rows),median=median(r["wall_seconds"] for r in rows)),
                cpu_seconds=dict(total=sum(r["cpu_seconds"] for r in rows)),
                first_false_approval_examples=witnesses)
    return result


def compare_plans(full,intervention):
    original={(r["tag"],r["instance"]):r for r in full["records"]}
    altered={(r["tag"],r["instance"]):r for r in intervention["records"]}
    assert original.keys()==altered.keys()
    return [
        dict(tag=p[0],instance=p[1],original=original[p]["success"],intervention=altered[p]["success"],
             original_false_slots=original[p]["false_used_slots"],before_error=original[p]["error"],
             after_error=altered[p]["error"],same_action_path=original[p]["actions"]==altered[p]["actions"])
        for p in original
    ]


def assess_full(directory):
    rows=[read(f) for f in sorted((directory/"runs").glob("s[0-9]*.json"))]
    results={}
    causal=[]
    adaptation=[]
    resource=[]
    for row in rows:
        seed=row["lock"]["seed"]
        resource.append(dict(seed=seed,wall_seconds=row["wall_seconds"],cpu_seconds=row["cpu_seconds"],
                             process_peak_working_set_bytes=row["process_peak_working_set_bytes"],
                             physical_transitions=row["physical_transitions"]))
        for reg,block in row["regimes"].items():
            stat=results.setdefault(reg,[])
            details={}
            for m,model in block["models"].items():
                milestones={}
                for episode,item in model["stages"].items():
                    milestones[episode]=dict(
                      base_mse=item["predictive"]["base_mse"],abc_mse=item["predictive"]["abc_mse"],
                      discovery=item["discovery"],plan_success=item["plan"]["success"],
                      plan_false_used_goal_rate=item["plan"]["false_used_goal_rate"],
                      eligible_goals=item["plan"]["n"])
                    for key in ("false_only_removal","relation_removal","relation_shuffle","cross_inference_removal"):
                        if key not in item:
                            continue
                        contrast=item[key]["plan"] if key=="cross_inference_removal" else item[key]
                        causal.append(dict(seed=seed,regime=reg,model=m,episode=int(episode),intervention=key,
                                           targets=compare_plans(item["plan"],contrast)))
                old,ghost,p0=model["final"]["old"],model["final"]["ghost"],model["final"]["ghost_p0"]
                details[m]=dict(milestones=milestones,old=old["success"],ghost=ghost["success"],
                                ghost_p0=None if p0 is None else p0["success"],
                                ghost_dormant_slots_used_goals=ghost["dormant_used_goals"],
                                memory=model["final"].get("retention_since_post_abc"),
                                cpu_seconds=model["timings"]["cpu_seconds"],resources=model["final"]["budget"])
            null={}
            for m,node in block["null"].items():
                trace=node["trace"]
                pair=None if node["relations_removed"] is None else compare_plans(node["plan"],node["relations_removed"])
                null[m]=dict(any_approval=trace["any_false_approval"],ever_slot_fpr=trace["ever_slot_fpr"],
                             end_slot_fpr=trace["end_slot_fpr"],first_event=first_false(trace),pair=pair,
                             false_use=node["plan"]["false_used_goals"])
            stat.append(dict(seed=seed,n_eligible_abc_targets=sum(block["eligibility"]["abc"]),
                             models=details,null=null))
        for m,block in row["adaptation"].items():
            before=block["zero_adapt"]["E2"]["predictive"]
            after=block["sixteen_episode_adapt"]["predictive"]
            adaptation.append(dict(seed=seed,model=m,e2_zero_adapt_base_mse=before["base_mse"],
                e2_zero_adapt_abc_mse=before["abc_mse"],e2_adapt_base_mse=after["base_mse"],
                e2_adapt_abc_mse=after["abc_mse"],e2_zero_adapt_plan=block["zero_adapt"]["E2"]["abc"]["success"],
                e2_adapt_plan=block["sixteen_episode_adapt"]["abc"]["success"],
                e0_before_adapt_plan=block["pre_adapt_e0_plan"]["success"],
                e0_return_plan=block["return_e0"]["abc"]["success"],
                e0_return_old=block["return_e0"]["old"]["success"],memory=block["memory"],
                cpu_seconds=block["timings"]["cpu_seconds"]))
    ends={}
    for rg, worlds in results.items():
        ends[rg] = {}
        for ep in ("112","128"):
            compared={}
            for metric in ("base_mse","abc_mse","plan_success","plan_false_used_goal_rate"):
                compared[metric]={m:compare([w["models"]["B2"]["milestones"][ep][metric] for w in worlds],
                                            [w["models"][m]["milestones"][ep][metric] for w in worlds])
                                     for m in ("B0","B1","B3","B4","B5")}
            ends[rg][ep]=compared
    null_false_harm=[]
    for reg,worlds in results.items():
        for w in worlds:
            for name,node in w["null"].items():
                for case in node["pair"] or []:
                    if case["original_false_slots"]:
                        null_false_harm.append(dict(regime=reg,seed=w["seed"],model=name,**case))
    return dict(stage="development",independent_worlds=len(rows),regimes=results,paired_metrics=ends,
                causal_goal_rollouts=causal,null_false_use_plan_cases=null_false_harm,
                adaptation=adaptation,resources=resource)


def main():
    tool=argparse.ArgumentParser()
    tool.add_argument("--out",type=Path,default=ROOT/"results/v1010_development")
    args=tool.parse_args()
    screen=assess_screen(args.out/"screen_v1")
    atomic_record(args.out/"mechanism_screen.json",screen)
    full=assess_full(args.out/"full_budget_v1")
    atomic_record(args.out/"development_analysis.json",full)
    print(f"Analyzed {screen['independent_worlds']} screen and {full['independent_worlds']} full-budget development worlds")


if __name__=="__main__":
    main()
