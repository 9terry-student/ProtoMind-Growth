"""Root-paired SFK analysis of representation, acquisition, execution, and costs."""
from __future__ import annotations

import itertools
import json
import math
import statistics

import numpy as np

from run_sfk import CONFIG, STUDY, atomic_write_json

IDS = ("sfkCal001","sfkExplore001","sfkRep001","sfkLife001","sfkChain002","sfkLatency002",
       "sfkNatural003","sfkK1X003")


def load(name):
    d = STUDY / "runs" / name
    done = json.loads((d/"completion.json").read_text(encoding="utf-8"))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*__*.json"))]
    if done["failed"] or done["jobs"] != len(rows) or any(x.get("error") for x in rows):
        raise RuntimeError(f"Failed or incomplete cohort {name}")
    return rows


mean = statistics.fmean


def contrast(deltas):
    if not deltas:
        return {"n":0,"roots":{}}
    values = np.array(list(deltas.values()))
    n = len(values)
    obs = float(values.mean())
    gen = np.random.default_rng(30017)
    bs = gen.choice(values,size=(10000,n),replace=True).mean(1)
    signs = np.asarray(list(itertools.product((-1,1),repeat=n)))
    exact = (signs @ values) / n
    return {"n":n,"mean":obs,"positive":int((values>1e-10).sum()),"negative":int((values< -1e-10).sum()),
            "ties":int((abs(values)<=1e-10).sum()),"interval_95":np.quantile(bs,[.025,.975]).tolist(),
            "sign_flip_p":float((abs(exact) >= abs(obs)-1e-12).mean()),"roots":deltas}


def holm(entries):
    sorted_entries=sorted((x for x in entries if x["n"]),key=lambda x:x["sign_flip_p"])
    adjusted=0
    for i,row in enumerate(sorted_entries):
        adjusted=max(adjusted,min(1.,(len(sorted_entries)-i)*row["sign_flip_p"]))
        row["holm_p"]=adjusted


def early(rec, mode="native"):
    return mean(row[mode]["nll"] for row in rec["curve"][:8])


def paired_effect(rows, left, right, get):
    return contrast({row["root"]:get(row["arms"][left])-get(row["arms"][right]) for row in rows})


def group_transfer(rows):
    result={}
    for family in sorted({r["family"] for r in rows}):
        chosen=[r for r in rows if r["family"]==family]
        table={}
        for arm in chosen[0]["arms"]:
            view=[j["arms"][arm] for j in chosen]
            record={
                "native_B0":mean(x["curve"][0]["native"]["nll"] for x in view),
                "native_early_auc":mean(early(x) for x in view),
                "native_final":mean(x["curve"][-1]["native"]["nll"] for x in view),
                "test_nmse_final":mean(x["curve"][-1]["native"]["nmse"] for x in view),
                "prequential_training_stream":mean(mean(v["prequential"]["nll"] for v in x["curve"][:-1]) for x in view),
                "intervention_mse":mean(x["intervention_mse"] for x in view),
                "training_cpu_seconds":mean(x["train_cpu_seconds"] for x in view),
                "parent_call_cpu_seconds":mean(x["training_parent_call_cpu_seconds"] for x in view),
                "child_parameters":mean(x["child_parameters"] for x in view),
                "child_live_state_bytes_per_episode":mean(x["child_live_state_bytes_per_episode"] for x in view),
                "parent_feature_cache_bytes":mean(x["parent_feature_cache_bytes"] for x in view),
                "thresholds":{
                    k:{"restricted_blocks":mean(x["cost"][k]["time"] for x in view),
                       "reached":sum(not x["cost"][k]["censored"] for x in view),
                       "first_update":sum(not x["cost"][k]["censored"] and x["cost"][k]["time"]==1 for x in view),
                       "restricted_cpu_seconds":mean(x["cost"][k]["process_cpu_seconds"] for x in view),
                       "restricted_transitions":mean(x["cost"][k]["transitions"] for x in view)}
                    for k in view[0]["cost"]},
            }
            if "common_real" in view[0]["curve"][0]:
                record["common_real_early"] = mean(early(x,"common_real") for x in view)
                record["common_blocked_early"] = mean(early(x,"common_blocked") for x in view)
            table[arm]=record
        parents = {key:{name:mean(j["parents"][key][name] for j in chosen) for name in
                        ("fit_cpu_seconds","source_transitions","parameters")} for key in chosen[0]["parents"]}
        contrasts={}
        if "PredictiveState" in table:
            contrasts["H30A_trace_to_wide"] = paired_effect(chosen,"TraceParent","WideTraceParent",early)
            contrasts["H30B_trace_to_history"] = paired_effect(chosen,"TraceOnly","HistoryGRU",early)
            contrasts["H30B_trace_to_window"] = paired_effect(chosen,"TraceOnly","Window32",early)
            contrasts["H30D_onestep_to_predictive"] = paired_effect(chosen,"OneStepState","PredictiveState",early)
            contrasts["H30D_intervention"] = paired_effect(chosen,"OneStepState","PredictiveState",lambda x:x["intervention_mse"])
            for control in ("Blocked","RandomState","UnrelatedState","ShamState"):
                for mode in ("common_real","common_blocked","native"):
                    contrasts[f"H30C_{control}_{mode}"] = paired_effect(chosen,control,"PredictiveState",lambda x:early(x,mode))
            for quantity in ("time","process_cpu_seconds"):
                contrasts[f"H30C_restricted_{quantity}_saved"] = paired_effect(
                    chosen,"Blocked","PredictiveState",lambda x:x["cost"]["midpoint"][quantity])
            contrasts["execution_parent_removal"] = contrast({
                j["root"]:early(j["arms"]["PredictiveState"],"common_blocked")-early(j["arms"]["PredictiveState"],"common_real")
                for j in chosen})
            contrasts["restoration_after_switch"] = paired_effect(chosen,"Blocked","Restored",
                lambda rec:mean(row["common_real"]["nll"] for row in rec["curve"][5:9]))
            for control in ("HistoryGRU","Window32","WarmGRU","MonoWide","OutputOnly"):
                contrasts[f"native_vs_{control}"]=paired_effect(chosen,control,"PredictiveState",early)
        budgets={}
        for j in chosen:
            budget=min(x["curve"][-1]["process_cpu_seconds"] for x in j["arms"].values())
            last={arm:[z for z in x["curve"] if z["process_cpu_seconds"]<=budget+1e-9][-1]
                  for arm,x in j["arms"].items()}
            budgets[j["root"]]={"cpu_budget":budget,
               "arms":{arm:{"block":z["block"],"nll":z["native"]["nll"]} for arm,z in last.items()}}
        economic={}
        if "predictive" in parents:
            for resource, source in (("restricted_transitions","source_transitions"),("restricted_cpu_seconds","fit_cpu_seconds")):
                saving=table["Blocked"]["thresholds"]["midpoint"][resource]-table["PredictiveState"]["thresholds"]["midpoint"][resource]
                economic[resource]={"saved_per_target":saving,"source_cost":parents["predictive"][source],
                                    "optimistic_break_even_tasks":math.ceil(parents["predictive"][source]/saving) if saving>0 else None}
        result[family]={"n":len(chosen),"arms":table,"contrasts":contrasts,"parent_costs":parents,
                        "equal_target_cpu":budgets,"illustrative_amortization_vs_blocked":economic}
    return result


def life_summary(rows):
    results={}
    for family in sorted({r["family"] for r in rows}):
        chosen=[r for r in rows if r["family"]==family]
        arms={}
        for arm in chosen[0]["arms"]:
            rec=[j["arms"][arm] for j in chosen]
            repairs=[x["repair"] for x in rec if x["repair"]]
            repairs_late=[r for r in repairs if r["process_evidence_block"]>=24]
            arms[arm]={
                "roots_certified":sum(not r["cert_censored"] for r in rec),
                "certificates":sum(r["certificates"] for r in rec),
                "time_censored_mean":mean(r["first_cert_time"] for r in rec),
                "trial_attempts":sum(r["attempts"] for r in rec),
                "admitted":sum(e.get("accepted") is True for r in rec for e in r["events"]),
                "cert_threshold_validations":sum((b.get("candidate_validation") or {}).get("gain",0)>=0.012
                                                 for r in rec for b in r["curve"]),
                "candidate_updates":sum(r["candidate_updates"] for r in rec),
                "training_cpu_seconds":mean(r["train_cpu_seconds"] for r in rec),
                "new_test_final":mean(r["independent_changed"]["nll"] for r in rec),
                "prior_test_final":mean(r["independent_earlier"]["nll"] for r in rec),
                "witnesses_exact":all(r["witnesses_exact"] for r in rec),
                "repairs":len(repairs),"repairs_after_block24":len(repairs_late),
                "late_context_repair_positive":sum(x["heldout"][1]["squared_gain_in_scope"]>0 for x in repairs_late),
                "old_context_worse":sum(x["heldout"][0]["squared_gain_in_scope"]<0 for x in repairs_late),
                "exact_unchanged_outside_scope":all(y["unchanged_outside"] for x in repairs for y in x["heldout"]),
            }
        results[family]={"n":len(chosen),"arms":arms,
                        "continue_minus_reset_incidence":paired_effect(chosen,"Continue","Reset",lambda x:int(not x["cert_censored"]))}
    return results


def chain_summary(rows):
    output={}
    for family in sorted({x["family"] for x in rows}):
        j=[x for x in rows if x["family"]==family]
        table={arm:{"early":mean(early(r["arms"][arm]) for r in j),
                    "final":mean(r["arms"][arm]["curve"][-1]["native"]["nll"] for r in j),
                    "intervention_mse":mean(r["arms"][arm]["intervention_mse"] for r in j),
                    "parent_call_cpu":mean(r["arms"][arm]["training_parent_call_cpu_seconds"] for r in j)}
               for arm in j[0]["arms"]}
        output[family]={"n":len(j),"arms":table,"composed_gain":paired_effect(j,"DirectSource","Composed",early),
                       "exact_edge_training_gain":paired_effect(j,"ComposedEdgeBlocked","Composed",early),
                       "post_training_grandparent_removal":contrast({
                           r["root"]:r["arms"]["Composed"]["after_training_exact_grandparent_removed"]["test"]["nll"] -
                                     r["arms"]["Composed"]["curve"][-1]["native"]["nll"] for r in j})}
    return output


def latency_summary(rows):
    output={}
    for family in sorted({x["family"] for x in rows}):
        j=[x for x in rows if x["family"]==family]
        eligible=[x for x in j if x["birth"]]
        table={}
        for name in ("Short","Long","ShortComputeMatched"):
            branches=[x["arms"][name] for x in eligible]
            table[name]={"certifications":sum(x["certified"] for x in branches),
                         "average_independent_gain":mean(x["test_gain"] for x in branches) if branches else None,
                         "raw_costs":{x["root"]:x["arms"][name]["candidate_updates"] for x in eligible}}
        output[family]={"n":len(j),"eligible":len(eligible),"arms":table,
                        "all_eligible_root_certification":{x["root"]:{a:r["certified"] for a,r in x["arms"].items()} for x in eligible}}
    return output


def natural_summary(rows):
    output={}
    for family in sorted({r["family"] for r in rows}):
        chosen=[r for r in rows if r["family"]==family]
        eligible=[r for r in chosen if r["eligible"]]
        effects={}
        for arm in ("Blocked","UntrainedSameInit","Window32"):
            effect=lambda j: early(j["arms"][arm])-early(j["arms"]["Natural"])
            effects[arm]={"conditional":contrast({j["root"]:effect(j) for j in eligible}),
                          "itt":contrast({j["root"]:effect(j) if j["eligible"] else 0. for j in chosen})}
        output[family]={"n":len(chosen),"eligible":len(eligible),"comparisons":effects,
                        "scope_detections":sum(r["witness"]["root_scope_detected"] for r in eligible),
                        "native_early":{a:mean(early(j["arms"][a]) for j in eligible) for a in eligible[0]["arms"]} if eligible else {}}
    return output


def regression_summary(rows):
    legacy=life_summary(rows)
    output={"life":legacy,"post_opening_weighted_prequential_mse":{}}
    for family in sorted(legacy):
        group=[j for j in rows if j["family"]==family]
        output["post_opening_weighted_prequential_mse"][family]={
            arm:mean(mean(z["weighted_prequential_mse"] for z in j["arms"][arm]["curve"][24:])
                     for j in group) for arm in group[0]["arms"]}
    checks={}
    for root in sorted({j["root"] for j in rows}):
        group=[j for j in rows if j["root"]==root]
        checks[root]={"prefix_identical":len({j["shared_prefix_hash"] for j in group})==1,
                      "post_opening_distinct":len({j["post_opening_hash"] for j in group})==len(group)}
        if not all(checks[root].values()):
            raise RuntimeError("Incorrect K1X opening")
    output["checks"]=checks
    return output


if __name__=="__main__":
    base={id_:load(id_) for id_ in IDS}
    exploration=group_transfer(base["sfkExplore001"])
    replication=group_transfer(base["sfkRep001"])
    for data in replication.values():
        holm([data["contrasts"][k] for k in ("H30A_trace_to_wide","H30B_trace_to_history","H30D_onestep_to_predictive",
                 "H30C_Blocked_common_real","H30C_RandomState_common_real","H30C_UnrelatedState_common_real")])
    result={"exploration":exploration,"replication":replication,"life":life_summary(base["sfkLife001"]),
            "chain":chain_summary(base["sfkChain002"]),"latency":latency_summary(base["sfkLatency002"]),
            "natural":natural_summary(base["sfkNatural003"]),"k1x_corrected":regression_summary(base["sfkK1X003"]),
            "original_k1x_post_opening_valid":False,
            "jobs":{k:len(v) for k,v in base.items()}}
    atomic_write_json(STUDY/"reports/summary_sfk.json",result)
