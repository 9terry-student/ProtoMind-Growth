"""Root-paired endpoints, finite-schedule cost curves and certification counts."""
import json

from statistics import mean, median

from world_rsl import DELAY, HYBRID, INTEGRATOR, LIFE, PHASE, SPEC, STUDY
from analyze_sfk import contrast, holm
from run_rsl import threshold_cost
from run_sfk import atomic_write_json

RUNS = ("rslCal001","rslExplore001","rslRep001","rslNull001","rslBottleneck002","rslSelection003","rslRank004","rslDeep005","rslRankCost006")
STRONG = {DELAY:"WarmGRU",INTEGRATOR:"Window32",HYBRID:"MonoReplay"}
RELATED = (1,2,5)
PRACTICAL = 0.025


def read(directory):
    return [json.loads(f.read_bytes()) for f in sorted(directory.glob("*__*.json"))]


def compare(rows, difference):
    return contrast({r["root"]:difference(r) for r in rows})


def usable_rate(records):
    n = len(records)
    achieved = sum(records)
    return {"count":achieved,"n":n,"incidence":achieved/n,
            "exact_upper_95_if_zero":1-0.05**(1/n) if achieved==0 else None}


def life_info(rows,arm):
    records = [r["arms"][arm] for r in rows]
    revisions = [r["revisions"] for r in records]
    state = [next((k for k in revs if k["kind"]=="state"),None) for revs in revisions]
    first = [next((k for k in revs if k["depth"]>=1),None) for revs in revisions]
    deep = [next((k for k in revs if k["depth"]>=2),None) for revs in revisions]
    root_events = {}
    for r,record,revs in zip(rows,records,revisions):
        root_events[r["root"]] = {"maximum_depth":max(k["depth"] for k in revs) if revs else None,
                                 "certificates":len(revs),
                                 "selected_parent_births":sum(e["accepted"] and e["trials"][e["winner"]]["parent"] is not None
                                                               for e in record["events"] if e["event"]=="proposal"),
                                 "eligible_parent_proposals":sum(any(t["parent"] is not None for t in e["trials"])
                                                               for e in record["events"] if e["event"]=="proposal")}
    return {"any":usable_rate([bool(r) for r in revisions]),"natural_state":usable_rate([r is not None for r in state]),
            "composed":usable_rate([r is not None for r in first]),"recursive":usable_rate([r is not None for r in deep]),
            "state_independent_gain":mean([r["independent_anchor_gain"] for r in state if r]) if any(state) else None,
            "composed_independent_gain":mean([r["independent_anchor_gain"] for r in first if r]) if any(first) else None,
            "recursive_independent_gain":mean([r["independent_anchor_gain"] for r in deep if r]) if any(deep) else None,
            "total":sum(len(k) for k in revisions), "per_root":root_events,
            "selected_parent_births":sum(x["selected_parent_births"] for x in root_events.values()),
            "eligible_parent_proposals":sum(x["eligible_parent_proposals"] for x in root_events.values()),
            "first_state_time_restricted":mean(r["certified"] if r else LIFE for r in state),
            "crossed_context_reversals":sum(all(x["old"]>0.005 and x["changed"]< -0.005 for x in k["crossed_context_gain"])
                                            for revs in revisions for k in revs),
            "crossed_context_distinct_old_vs_changed_reversals":sum(
                   k["birth"]//PHASE!=4 and all(x["old"]>0.005 and x["changed"]< -0.005 for x in k["crossed_context_gain"])
                   for revs in revisions for k in revs)}


def edge_info(rows,bucket):
    eligible = [r for r in rows if bucket in r["edges"]]
    info = {"eligible":len(eligible),"n":len(rows),"contrasts":{}}
    if not eligible:
        return info
    arms = list(eligible[0]["edges"][bucket]["curve"][0]["arms"])
    def change(r,left,right,mode):
        curve = r["edges"][bucket]["curve"][1:]
        if not curve:
            return 0.
        return mean(x["arms"][left][mode]["nll"]-x["arms"][right][mode]["nll"] for x in curve)
    for arm in arms:
        if arm=="Real":
            continue
        z = {}
        for view in ("common_real","common_blocked","native"):
            vals = {r["root"]:change(r,arm,"Real",view) for r in eligible}
            z[view] = {"conditional":contrast(vals),"itt":contrast({r["root"]:vals.get(r["root"],0.) for r in rows}),
                       "min_leave_one_out":min(mean(v for k,v in vals.items() if k!=left) for left in vals) if len(vals)>1 else None}
        info["contrasts"][arm]=z
    info["execution_removal"] = compare(eligible,lambda r:mean(
       z["arms"]["Real"]["common_blocked"]["nll"]-z["arms"]["Real"]["common_real"]["nll"]
       for z in r["edges"][bucket]["curve"]))
    info["matched_updates"] = sum(r["edges"][bucket]["normal_online_overlap_steps"] for r in eligible)
    info["complete_8"] = sum(r["edges"][bucket]["censored_age"]==8 for r in eligible)
    info["shadow_cpu"] = sum(r["edges"][bucket]["shadow_cpu"] for r in eligible)
    info["first_streak"] = {a:sum(r["edges"][bucket]["first_streak"][a] is not None for r in eligible) for a in arms}
    return info


def total_exposure(resources):
    return sum(resources[k] for k in ("train_transitions","selection_transitions","validation_transitions"))


def phase_curves(rows,arm):
    info = []
    arms = [r["arms"][arm] for r in rows]
    for i in range(LIFE):
        x = [a["curve"][i] for a in arms]
        info.append({"block":i,"heldout_nll":mean(t["heldout"]["nll"] for t in x),
                     "cumulative_cpu":mean(t["resources"]["cpu"] for t in x),
                     "cumulative_exposure":mean(total_exposure(t["resources"]) for t in x),
                     "cumulative_train":x[0]["resources"]["train_transitions"]})
    return info


def curve_mean(arm,start,end):
    return mean(x["heldout"]["nll"] for x in arm["curve"][start:end])


def threshold_metric(rows,arm,idx):
    pool = [r["arms"][arm]["threshold_cost"][idx] for r in rows]
    eligible = [r for r in pool if r["available"]]
    if not eligible:
        return None
    return {"blocks":mean(r["restricted_blocks"] for r in eligible),"hit":sum(not r["censored"] for r in eligible),
            "used_transitions":mean(total_exposure(r["cost"]) for r in eligible),
            "cpu":mean(r["cost"]["cpu"] for r in eligible)}


def fixed_budget_snapshot(rows,strong,phase,resource):
    chosen = ["RSL",strong]
    results = {arm:[] for arm in chosen}
    def cost(x):
        return total_exposure(x["resources"]) if resource=="exposure" else x["resources"]["cpu"]
    for row in rows:
        last = (phase+1)*PHASE-1
        start = phase*PHASE
        sub = {arm:row["arms"][arm]["curve"][start:last+1] for arm in chosen}
        budget = min(cost(s[-1]) for s in sub.values())
        selected = {arm:next((x for x in reversed(s) if cost(x)<=budget),None) for arm,s in sub.items()}
        if None in selected.values():
            continue
        for arm,x in selected.items():
            results[arm].append({"root":row["root"],"position":x["block"]-start,"nll":x["heldout"]["nll"]})
    return {"coverage":len(results["RSL"]),"mean":{arm:{key:mean(x[key] for x in data) for key in ("position","nll")}
                       for arm,data in results.items() if data}}


def cumulative(rows,strong):
    arms = list(rows[0]["arms"])
    out = {"baseline":strong,"arms":{}}
    for arm in arms:
        proc = [r["arms"][arm] for r in rows]
        out["arms"][arm] = {"lifetime_exposure":mean(total_exposure(a["resources"]) for a in proc),
            "cpu":mean(a["resources"]["cpu"] for a in proc),
            "unique_training":mean(a["resources"]["train_transitions"] for a in proc),
            "selection":mean(a["resources"]["selection_transitions"] for a in proc),
            "validation":mean(a["resources"]["validation_transitions"] for a in proc),
            "state_call_cpu":mean(a["resources"]["state_call_cpu"] for a in proc),
            "peak_cache_bytes":mean(a["resources"]["peak_cache_bytes"] for a in proc),
            "model_bank_bytes":mean(a["model_bank_bytes"] for a in proc),
            "witness_bytes":mean(a["witness_bytes"] for a in proc),
            "replay_bytes":mean(a["replay_bytes"] for a in proc),
            "updates":{k:mean(a["resources"][k] for a in proc) for k in
                       ("backbone_updates","candidate_updates","replay_updates","trial_updates")},
            "phase_targets":[threshold_metric(rows,arm,i) for i in range(LIFE//PHASE)],
            "phase_nll":[mean(curve_mean(a,i,i+PHASE) for a in proc) for i in range(0,LIFE,PHASE)],
            "action_effect_mse":[mean(a["intervention"][i]["effect_mse"] for a in proc) for i in range(LIFE//PHASE)],
            "trajectory":phase_curves(rows,arm)}
    for a in [strong,"NoComposition"]:
        out[a+"_minus_RSL_lifetime_nll"] = compare(rows,lambda r:curve_mean(r["arms"][a],0,LIFE)-
                                                               curve_mean(r["arms"]["RSL"],0,LIFE))
        out[a+"_minus_RSL_related_nll"] = compare(rows,lambda r:mean(
                curve_mean(r["arms"][a],i*PHASE,(i+1)*PHASE)-curve_mean(r["arms"]["RSL"],i*PHASE,(i+1)*PHASE)
                for i in RELATED))
    out["strong_minus_RSL_action_effect"] = compare(rows,lambda r:mean(
           r["arms"][strong]["intervention"][i]["effect_mse"]-r["arms"]["RSL"]["intervention"][i]["effect_mse"] for i in RELATED))
    out["fixed_budget"] = {key:[fixed_budget_snapshot(rows,strong,i,key) for i in range(LIFE//PHASE)]
                           for key in ("exposure","cpu")}
    out["actual_joint_payback_phases"]= []
    for i in range(LIFE//PHASE):
        b=(i+1)*PHASE-1
        base,rsl=[out["arms"][a]["trajectory"][b] for a in (strong,"RSL")]
        diff = mean(curve_mean(r["arms"][strong],0,b+1)-curve_mean(r["arms"]["RSL"],0,b+1) for r in rows)
        if rsl["cumulative_cpu"]<=base["cumulative_cpu"] and rsl["cumulative_exposure"]<=base["cumulative_exposure"] and diff>=PRACTICAL:
            out["actual_joint_payback_phases"].append(i)
    return out


def mechanistic_followups(bottleneck, selection):
    output = {"bottleneck": {}, "selection": {}}
    for f in SPEC["worlds"]:
        rows = [r for r in bottleneck if r["family"]==f]
        eligible = [r for r in rows if r["birth"] is not None]
        data = {"n":len(rows),"eligible":len(eligible),"arms":{},"contrasts":{}}
        if eligible:
            data["cross_context"] = sum(r["crossed_context"] for r in eligible)
            for a in eligible[0]["arms"]:
                v = [r["arms"][a] for r in eligible]
                data["arms"][a] = {"count":sum(z["first"] is not None for z in v),
                    "count_native":sum(z["first_native"] is not None for z in v),
                    "fixed_test":mean(z["final_anchor_gain"] for z in v),
                    "current_test":mean(z["final_current_gain"] for z in v),
                    "updates":mean(z["updates"] for z in v),"cpu":mean(z["training_cpu"] for z in v)}
            for a in ("Fixed3","Moving9","Recent9"):
                data["contrasts"]["Fixed9_minus_"+a] = compare(eligible,lambda r:
                   r["arms"]["Fixed9"]["final_anchor_gain"]-r["arms"][a]["final_anchor_gain"])
            holm(list(data["contrasts"].values()))
        output["bottleneck"][f] = data
        rows = [r for r in selection if r["family"]==f]
        eligible = [r for r in rows if r["eligible"]]
        shadow = [{} | r | {"edges":{"first":r["edge"]} if r["eligible"] else {}} for r in rows]
        s = edge_info(shadow,"first")
        if eligible:
            s["best_bids_won"] = sum(r["natural_ranking"]["trials"][r["natural_ranking"]["winner"]]["parent"] is not None for r in eligible)
            s["short_trial_margin"] = compare(eligible,lambda r:
                next(x["gain"] for x in r["natural_ranking"]["trials"] if x["parent"] is not None)-
                r["natural_ranking"]["trials"][0]["gain"])
        output["selection"][f] = s
    return output

def rank_analysis(ranks,deep,costs,targets):
    output={}
    for family in (DELAY,INTEGRATOR):
        rows=[r for r in ranks if r["family"]==family]
        replays=[r for r in deep if r["family"]==family]
        cost={r["root"]:r["arms"] for r in costs if r["family"]==family}
        if not rows:
            continue
        out={"lineage":{a:life_info(rows,a) for a in ("EarlyRankMatched","LateRank")},
             "deep_edges":{a:edge_info(replays,a) for a in ("depth1_parent","depth2plus_parent")},
             "paired_action_shadows":{a:compare([r for r in replays if a in r["branch_action_mse"]],
                              lambda r:r["branch_action_mse"][a]["Blocked"]-r["branch_action_mse"][a]["Real"])
                                  for a in ("depth1_parent","depth2plus_parent")}}
        for arm in ("EarlyRankMatched","LateRank"):
            s=[{}|r|{"edges":{"first":r["edges"][arm]} if arm in r["edges"] else {}} for r in rows]
            out[arm+"_edge"]=edge_info(s,"first")
            out[arm+"_useful_lineages"]= {}
            for r in rows:
                rev={x["key"]:x for x in r["arms"][arm]["revisions"]}
                dis=[]
                for x in rev.values():
                    if x["depth"]<2:
                        continue
                    stack=[x]
                    while stack[-1]["parent"] is not None:
                        stack.append(rev[stack[-1]["parent"]])
                    dis.append({"lineage":[k["key"] for k in reversed(stack)],
                      "depth":x["depth"],"all_nodes_above_0_012":all(k["independent_anchor_gain"]>=0.012 for k in stack),
                      "independent_gains":[k["independent_anchor_gain"] for k in reversed(stack)]})
                out[arm+"_useful_lineages"][r["root"]]=dis
        out["later_phase_use"]={r["root"]:r["first_later_phase_use"] for r in replays}
        out["parented_root_incidence"] = compare(rows,lambda r:int("LateRank" in r["edges"])-int("EarlyRankMatched" in r["edges"]))
        if len(cost)==len(rows):
            out["cost"]={}
            joined=[{a:v for a,v in r["arms"].items()}|cost[r["root"]] for r in rows]
            strong=STRONG[family]
            for a in joined[0]:
                group=[r[a] for r in joined]
                out["cost"][a]={"training_transitions":mean(x["resources"]["train_transitions"] for x in group),
                   "lifetime_exposure":mean(total_exposure(x["resources"]) for x in group),
                   "lifetime_cpu":mean(x["resources"]["cpu"] for x in group),
                   "lifetime_nll":mean(curve_mean(x,0,LIFE) for x in group),
                   "phase_thresholds":[threshold_metric([{"arms":{a:{"threshold_cost":threshold_cost(x["curve"],targets[family])}}}
                      for x in group],a,i) for i in range(LIFE//PHASE)],
                   "trajectory":phase_curves([{"arms":r} for r in joined],a)}
            out["joint_payback_phases"]=[]
            for i in range(LIFE//PHASE):
                early=[out["cost"][a]["trajectory"][(i+1)*PHASE-1] for a in ("LateRank",strong)]
                delta=mean(curve_mean(r[strong],0,(i+1)*PHASE)-curve_mean(r["LateRank"],0,(i+1)*PHASE) for r in joined)
                if early[0]["cumulative_cpu"]<=early[1]["cumulative_cpu"] and early[0]["cumulative_exposure"]<=early[1]["cumulative_exposure"] and delta>=PRACTICAL:
                    out["joint_payback_phases"].append(i)
            out["baseline"] = strong
            out["strong_minus_late_rank_nll"] = compare(rows,lambda r:
                curve_mean(cost[r["root"]][strong],0,LIFE)-curve_mean(r["arms"]["LateRank"],0,LIFE))
        output[family]=out
    return output

def package_results():
    run_dir = STUDY/"runs"
    by_run = {n:read(run_dir/n) for n in RUNS}
    output = {"counts":{a:len(r) for a,r in by_run.items()},"replication":{},"secondary":{}}
    for world in SPEC["worlds"]:
        rows = [r for r in by_run["rslRep001"] if r["family"]==world]
        output["replication"][world] = {"lineage":{a:life_info(rows,a) for a in ("RSL","NoComposition")},
               "edge":{k:edge_info(rows,k) for k in ("first","deep")},
               "cumulative":cumulative(rows,STRONG[world])}
        part = output["replication"][world]
        tests = [part["cumulative"][k] for k in (STRONG[world]+"_minus_RSL_lifetime_nll","NoComposition_minus_RSL_lifetime_nll",
                                                "strong_minus_RSL_action_effect")]
        for k in ("first","deep"):
            for a in ("Blocked","RandomState","Ancestor"):
                v = part["edge"][k]["contrasts"].get(a)
                if v:
                    tests.append(v["common_real"]["conditional"])
        holm(tests)
    null = by_run["rslNull001"]
    output["negative"] = {world:{a:life_info([r for r in null if r["family"]==world],a)
                                 for a in ("RSL","NoComposition")} for world in SPEC["negative_worlds"]}
    for world in SPEC["worlds"]:
        rows=[r for r in by_run["rslExplore001"] if r["family"]==world]
        data={"RSL":life_info(rows,"RSL"),"NoComposition":life_info(rows,"NoComposition")}
        if all("legacy_SFK_42" in r for r in rows):
            data["legacy_SFK_42"]={"roots_with_certificate":sum(bool(r["legacy_SFK_42"]["certificates"]) for r in rows),
                                  "RSL_roots_with_certificate_by_41":sum(any(k["certified"]<=41 for k in r["arms"]["RSL"]["revisions"]) for r in rows)}
        output["secondary"][world]=data
    output["followups"] = mechanistic_followups(by_run["rslBottleneck002"],by_run["rslSelection003"])
    targets = json.loads((STUDY/"TARGETS_FROZEN.json").read_bytes())["thresholds"]
    output["ranking"] = rank_analysis(by_run["rslRank004"],by_run["rslDeep005"],by_run["rslRankCost006"],targets)
    atomic_write_json(STUDY/"reports/summary_rsl.json",output)
    return output


if __name__ == "__main__":
    package_results()
