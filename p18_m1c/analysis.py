"""Verify evidence ledgers and aggregate by world."""
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from p18_m0_unified.core_unified import eval_model_delta
from p18_m0_unified.runner_m0 import _rule_matches_spec
from p18_m1a.analysis import suite
from .experiment import fresh_world


def aggregate(rows):
    table={}
    for arm in rows[0]["arms"]:
        ds=[w["arms"][arm] for w in rows]
        goals=[g for d in ds for g in d["goals"]]
        routes=[(g, s) for g in goals for s in g["trace"] if s["decision"].get("new_prefix")]
        test_bad=Counter(k for d in ds for r in d["local_evidence"]
                         for k, passing in r["evaluation"].get("checks",{}).items() if not passing)
        executed=[g for g in goals if g["executed"]]
        reachable=[g for g in goals if g["oracle_shortest"] is not None]
        table[arm]={"worlds":len(rows),"goals":len(goals),"successful":sum(g["success"] for g in goals),
                    "executed_goals":len(executed),"goal_abstentions":sum(g["abstention"] for g in goals),
                    "executed_conditional_success":sum(g["success"] for g in executed)/len(executed) if executed else None,
                    "reachable_goals":len(reachable),"reachable_but_abstained":sum(g["abstention"] for g in reachable),
                    "wrong_qualified_actions":sum(g["qualified_wrong"] for g in goals),
                    "wrong_requested_terminal_actions":sum(g["unsafely_chosen_terminal"] for g in goals),
                    "unqualified_actions":sum(g["unqualified_actions"] for g in goals),
                    "intermediate_violations":sum(g["violation"] for g in goals),
                    "novel_prefix_steps":len(routes),"distinct_goals_with_novel_prefix":len({id(g) for g,s in routes}),
                    "successful_novel_prefix_goals":len({id(g) for g,s in routes if g["success"]}),
                    "mean_execution_actions_on_success":mean(g["executed"] for g in goals if g["success"]) if any(
                        g["success"] for g in goals) else None,
                    "setup_actions":sum(len(g["setup"]) for g in goals),
                    "final_execution_actions":sum(g["executed"] for g in goals),
                    "actions_for_new_evidence":sum(g["experiment_cost"] for g in goals),
                    "actions_for_global_qualification":sum(d["training"]["acquisition"] for d in ds),
                    "prediscovery_observations":sum(d["training"]["cost"]-d["training"]["acquisition"] for d in ds),
                    "local_tested":sum(len(d["local_evidence"]) for d in ds),
                    "local_passed":sum(r["evaluation"]["qualified"] for d in ds for r in d["local_evidence"]),
                    "local_failed_checks":dict(test_bad),"available_actions":sum(d["available_actions"] for d in ds),
                    "actual_actions":sum(d["total_actions"] for d in ds),
                    "candidate_evaluations":sum(d["candidate_evaluations"] for d in ds),
                    "total_cpu_seconds":sum(d["cpu_seconds"] for d in ds),
                    "peak_working_set_max":max((d["peak_working_set"] or 0 for d in ds),default=0)}
    return table


def discovery_comparison(rows):
    """Functional predictive retention at the trained revision from saved models."""
    total=defaultdict(Counter)
    for row in rows:
        world,_=fresh_world(row["seed"],row["regime"])
        world.trigger_phase2()
        spec=world.evaluator_spec()
        for law in ("A","B"):
            truth=spec[f"law{law}_p2"]
            a,t=truth["action"],truth["target"]
            held=world.generate_law_heldout(law,n_states=60)
            for arm in ("M1B_FROZEN","M1C_FULL","M01_FROZEN"):
                rec=row["arms"][arm]["records"].get(f"{a}:{t}")
                model=None
                if rec:
                    model=rec.get("live_model") if arm=="M01_FROZEN" else rec["model"]
                correct=False
                if model:
                    alpha=model.get("decay_alpha",1)
                    mse=mean((n[t]-(alpha*x[t]+eval_model_delta(model,x)))**2 for x,_,n in held)
                    correct=_rule_matches_spec(model,truth,mse)
                total[arm][law]+=int(correct)
    return total


def paired(rows, reference):
    deltas=[]
    for w in rows:
        a=w["arms"]["M1C_FULL"]["goals"]
        b=w["arms"][reference]["goals"]
        for x,y in zip(a,b,strict=True):
            assert x["goal"]==y["goal"]
        deltas.append(mean(int(g["success"])-int(h["success"]) for g,h in zip(a,b)))
    return {"worlds":len(deltas),"world_paired_deltas":deltas,"difference":mean(deltas),
            "bounded_one_sided_95_lower_diagnostic":max(-1.,mean(deltas)-math.sqrt(2*math.log(20)/len(deltas))),
            "planning_noninferiority_margin":-0.05}


def main(root):
    legacy=suite(root/"legacy-v2")
    depth=suite(root/"depth-v2")
    extra=suite(root/"extra-v3")
    groups=defaultdict(list)
    for row in legacy+depth:
        groups[row["regime"]].append(row)
    interfaces=defaultdict(Counter)
    for row in extra[:2]:
        for case in row["cases"]:
            dest=interfaces[case["case"]]
            dest.update({"goals":len(case["rows"]),
                         "executed":sum(x["decision"]["action"] is not None for x in case["rows"]),
                         "wrong":sum(x["wrong"] for x in case["rows"])})
    lifecycle = [{k:r[k] for k in ("seed","regime")} | {"phases": [
        {"phase":p["phase"],"discovery":p["discovery"],"goal_success":sum(g["success"] for g in p["goals"]),
         "held_total":sum(e["event"]=="HOLD" for e in p["events"]),
         "ablations":{k:v["success"] for k,v in p["inference_ablations"].items()}} for p in r["phases"]]}
         for r in extra[2:]]
    prior=json.loads(gzip.decompress((root/"forensics-v2"/"forensics.json.gz").read_bytes()))
    return {"stage":"DEVELOPMENT_ONLY","independent_confirmation":"SCIENTIFIC_HOLD","frozen_forensics":
            {k:prior[k] for k in ("groups","causes_overlap")},"legacy_totals":aggregate(legacy),
            "per_regime":{k:aggregate(v) for k,v in groups.items()},
            "paired_vs_M1B":paired(legacy,"M1B_FROZEN"),"paired_vs_M01":paired(legacy,"M01_FROZEN"),
            "frozen_functional_discovery":discovery_comparison(legacy),
            "interface":interfaces,"lifecycle":lifecycle}


if __name__=="__main__":
    print(json.dumps(main(Path("dev-out")),indent=2,allow_nan=False))
