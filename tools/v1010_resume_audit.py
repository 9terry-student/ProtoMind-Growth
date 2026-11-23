"""Recheck all resumed development evidence and compute bounded design sensitivities."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean,median,stdev
from time import perf_counter

import numpy as np
import torch

from tools.v1010_common import ROOT,atomic_record,plain,read,sha
from tools.v1010_design import mcnemar_size
from tools.v1010_experiment import configure_process
from tools.v1010_informative_null import DEV_SAFE,MODELS,REGIMES,OUT,physics_tasks
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_verify import ast_boundary,check_split,physical_plan
from tools.v109_experiment import code_digest,v109_code_digest
from track_b_origin.persistence import load_checkpoint

BASE=ROOT/"results/v1010_development"
V2=BASE/"feedback_safe_v2"


def confirm_model_receipt(prefix,record,expected):
    path=prefix/record["file"]
    info=read(path.with_suffix(".sha256.json"))
    assert sha(path)==info["sha256"]==record["sha256"] and info["bytes"]==path.stat().st_size
    assert load_checkpoint(path,"cpu")["lock"]==expected


def development_integrity():
    recovered=read(BASE/"recovery_checkpoint_manifest.json")
    ancient={p:x for p,x in recovered["files"].items() if p.startswith("results/v1010_development/")}
    assert all(sha(ROOT/rel)==receipt["sha256"] for rel,receipt in ancient.items())
    assert v109_code_digest()=="d32cb29a34c2b0d6ef2037716b95c694f09bdc7f46de39e744965509001dd650"
    assert code_digest()=="8c17be082df2242d426b4cfe961e90a70abfd29fe628c802d86d4080c320fd14"
    summary=read(BASE/"integrity.json")
    assert summary["status"]=="PASS_DEVELOPMENT_ONLY"
    inputs=read(OUT/"physical_tasks.json")
    task_hash=sha(OUT/"physical_tasks.json")
    totals=Counter()
    for seed in DEV_SAFE:
        work=OUT/f"s{seed}"
        row=read(work/"evaluation.json")
        assert row["lock"]["tasks_sha256"]==task_hash
        assert row["lock"]["source_sha256"]==sha(V2/f"s{seed}.json")
        assert row["lock"]["seed"]==seed
        assert all(sha(ROOT/"tools"/name)==h for name,h in row["lock"]["code"].items())
        for reg in REGIMES:
            spec=StableCrossAxisSpec(seed,reg)
            control=inputs["tasks"][str(seed)][reg]
            assert json.loads(json.dumps(physics_tasks(seed,spec),default=plain))==control
            group=row["regimes"][reg]
            assert group["tasks"]==control and group["eligible_tasks"]==sum(t["eligible"] for t in control)
            lookup={(x["tag"],x["instance"]):x for x in control}
            totals["physical_proposals_regenerated"]+=len(control)
            for m in MODELS:
                result=group["models"][m]
                assert result==read(work/f"{reg}_{m}.json")
                assert result["budget"]["aux_sgd_updates"]==0
                check_split(result["trace"],set())
                confirm_model_receipt(work,result["checkpoint"],result["lock"])
                totals["checkpoints_sha256_and_embedded_lock"]+=1
                if result["provenance_reconstructed_trace"]:
                    prior=read(V2/f"s{seed}.json")["regimes"][reg]["models"][m]["trace"]
                    assert prior==result["trace"]
                    totals["exact_original_null_traces_recovered"]+=1
                panel=result["interventions"]
                if m=="B4":
                    n,a=physical_plan(spec,panel["observation_matched_neural"],lookup)
                    totals["plan_replays"]+=n
                    totals["plan_actions_replayed"]+=a
                    totals["performed_plan_transitions"]+=a
                    continue
                assert all(source!=dest for source,dest in panel["i2_false_slot_permutation"])
                for po in ("P4","P0"):
                    arm=panel[po]
                    assert arm["i3_no_relation_memory_reuses_i1"]
                    for label in ("i0_intact","i1_remove_false","i2_shuffle_false"):
                        n,a=physical_plan(spec,arm[label],lookup)
                        totals["plan_replays"]+=n
                        totals["plan_actions_replayed"]+=a
                totals["performed_plan_transitions"]+=panel["actual_goal_transitions"]
    ext_dir=V2/"ood_extension"
    ext=read(ext_dir/"analysis.json")
    for m,row in ext["models"].items():
        assert row==read(ext_dir/f"{m}.json")
        confirm_model_receipt(ext_dir,row["checkpoint"],row["lock"])
        assert set(row["stage"])=={"32","48"}
    all_checkpoints=list(BASE.rglob("*.pt"))
    for p in all_checkpoints:
        side=read(p.with_suffix(".sha256.json"))
        assert side["sha256"]==sha(p) and side["bytes"]==p.stat().st_size
    return dict(status="PASS_DEVELOPMENT_ONLY",existing_development_result_payloads_retained_exact=len(ancient),
                new_informative_results=dict(totals),positive_policy_outcome_selection_used=False,
                prior_development_audit_sha256=sha(BASE/"integrity.json"),all_development_checkpoint_files=len(all_checkpoints),
                new_ood_checkpoints=3,learner_planner_ast=ast_boundary(),held_outcome_access_before_evaluation=False)


def score_dynamics():
    rows=[read(V2/f"s{s}.json") for s in DEV_SAFE]
    out={}
    for reg in REGIMES:
        m={}
        for name in ("B0","B1","B2","B3"):
            arms=[x["regimes"][reg]["models"][name] for x in rows]
            m[name]=dict(held_base_mse=[r["assessment"]["base_mse"] for r in arms],
                paired_cpu_seconds=[r["cpu_seconds"] for r in arms],
                ever_false_environment=[r["trace"]["any_false_approval"] for r in arms],
                ever_fpr=[r["trace"]["ever_slot_fpr"] for r in arms],
                cross_model_assessment=[{k:r["assessment"][k] for k in ("offdiag_rmse","true_edges","detected_true_edges","detected_false_edges")}
                                        for r in arms if "offdiag_rmse" in r["assessment"]])
        x,y=m["B1"]["held_base_mse"],m["B2"]["held_base_mse"]
        d=np.log(np.asarray(x)/y)
        out[reg]=dict(models=m,paired_log_mse_B1_over_B2=dict(n=len(d),mean=mean(d),sd=stdev(d),observations=d),
                       sparse_vs_dense_log_mse_sds=stdev(np.log(np.asarray(y)/m["B3"]["held_base_mse"])))
    return out


def design_and_resources(custody):
    analysis=read(OUT/"analysis.json")
    v2_power=read(V2/"power_scenarios.json")
    counts={}
    plans=read(V2/"plan_development/plan_summary.json")
    e2_runs=[sum(r["cpu_seconds"] for r in x["model_resources"].values()) for x in plans["rows"] if x["regime"]=="E2"]
    informative_cpu_total=sum(v["model_work_cpu_seconds"] for x in analysis["regimes"].values() for v in x["models"].values())
    ood=read(V2/"ood_extension"/"analysis.json")
    for reg,grp in analysis["regimes"].items():
        counts[reg]=dict(n_eligible=grp["eligible_worlds"],raw_goals=grp["eligible_goals"],
           environmental_event_counts={m:{po:{k:x[po][k] for k in ("environment_any_use","environment_any_harm","harm_probability_upper95")}
                   for po in ("P4","P0")} for m,x in grp["models"].items() if m!="B4"})
    rare=[]
    for q,b in ((.05,.8),(.08,.875),(.15,.8),(.25,.8)):
        n=mcnemar_size(q,b,alpha=.0125)
        if n is not None:
            rare.append(dict(paired_discordance=q,conditional_favors_intervention=b,risk_difference=q*(2*b-1),
               n_null_worlds_80pct_deterministic_scenario=n,
               indicative_observed_cpu_hours_for_six_models_two_strengths=n*informative_cpu_total/len(DEV_SAFE)/3600))
    e0=read(BASE/"development_analysis.json")["regimes"]["E0"][0]["models"]
    e0_match_cpu=sum(e0[m]["cpu_seconds"] for m in ("B0","B1","B2"))
    n_ni=v2_power["planning_samples"]["H6_E0_post_ABC_NI"]["n_at_80pct"]
    report=dict(stage="development_only",readiness="HOLD_INDEPENDENT_CONFIRMATION",
       event_counts=counts,rare_false_harm_scenarios=rare,
       prerequisite_status=dict(v2_finite_physics=True,same_seed_pairing=True,policy_independent_null_target_grid=True,causal_ablation=True,
        e0_bit_regression=True,low_budget_ood_trace=True,independent_generalization_precision_ready=False,
        exact_primary_sample_and_alpha_contract_ready=False,compute_matched_neural_calibration=False),
       h6_preservation_capacity=dict(
           scenario_margin=.05,scenario_sd=.25,scenario_eligible_n=n_ni,
           assumed_e0_three_model_cpu_seconds_per_eligible_seed=e0_match_cpu,
           eligible_only_core_cpu_hours=n_ni*e0_match_cpu/3600,
           projected_full_draw_based_on_24seed_development=v2_power["planning_samples"]["H6_E0_post_ABC_NI"]),
       resources=dict(new_informative_cpu_work_seconds=informative_cpu_total,
           new_informative_invocation_cpu_seconds=analysis["invocation_cpu_seconds"],
           new_informative_invocation_wall_seconds=analysis["invocation_wall_seconds"],
           new_informative_measured_plan_transitions=custody["new_informative_results"]["performed_plan_transitions"],
           actual_48_ood_wall_seconds=ood["wall_seconds"],actual_48_ood_cpu_seconds=ood["cpu_seconds"],
           stable_E2_full_budget_measured_model_cpu_seconds=e2_runs,
           measured_model_cpu_scope="Includes fitting, interventions and checkpoints; worker RSS measured per model window; not a sum of peak RSS.",
           max_sampled_process_rss_bytes=max(z["max_sampled_process_rss"] for r in analysis["regimes"].values() for z in r["models"].values())),
       calibration_notes=[
           "These are prospective sensitivities at explicit paired discordance and power, not a freeze or achieved power.",
           "E2/E3 use the same seeds across strengths. Goal-level counts are clustered within seeds.",
           "Informative resources used the complete model suite and cached physical starts. A separately pre-registered B1/B2 mechanism-only lane could cost less.",
           "Zero observed events cannot certify a 1% environment-level upper bound in a pilot of eight."
       ],matched_dynamics=score_dynamics())
    return report


def main():
    configure_process()
    t=perf_counter()
    current=development_integrity()
    current["read_only_verification_wall_seconds"]=perf_counter()-t
    atomic_record(BASE/"integrity_resume.json",current)
    atomic_record(BASE/"v1010_development_decision.json",design_and_resources(current))
    print(json.dumps(current,indent=2))


if __name__=="__main__":
    main()
