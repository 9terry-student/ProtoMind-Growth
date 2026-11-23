"""Physics-only development census and statistical sizing without confirmatory draws."""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean,stdev

import numpy as np
from scipy.stats import beta,binom,norm

from tools.v1010_common import ROOT,atomic_record,read
from tools.v1010_world import STRENGTHS,CrossAxisDynamicsSpec,abc_tasks

CENSUS_SEEDS = tuple(2026112310110000+17*i for i in range(24))


def census(out):
    base=read(ROOT/"results/v1010_development/v109_baseline_audit.json")
    assert not set(CENSUS_SEEDS)&set(base["prior_excluded_seeds"])
    rows=[]
    for seed in CENSUS_SEEDS:
        regimes={}
        for reg in STRENGTHS:
            spec=CrossAxisDynamicsSpec(seed,reg)
            tasks=abc_tasks(seed,spec)
            regimes[reg]=dict(
                strength=spec.strength,topology=spec.topology,radius=spec.stability(),
                eligibility=[dict(tag=row["tag"],reset_seed=row["reset_seed"],eligible=row["eligible"])
                             for row in tasks])
        rows.append(dict(seed=seed,regimes=regimes))
    per_regime={}
    paired={}
    for reg in STRENGTHS:
        counts=[sum(x["eligible"] for x in r["regimes"][reg]["eligibility"]) for r in rows]
        n=sum(k>0 for k in counts)
        per_regime[reg]=dict(eligible_envs=n,eligible_goals=sum(counts),
                            rate=n/len(rows),
                            one_sided_lower_95=float(beta.ppf(.05,n,len(rows)-n+1)) if n else 0.0)
        if reg!="E0":
            matches=[]
            for row in rows:
                first=row["regimes"]["E0"]["eligibility"]
                second=row["regimes"][reg]["eligibility"]
                matches.append(sum(x["eligible"] and y["eligible"] and x["reset_seed"]==y["reset_seed"]
                                   for x,y in zip(first,second,strict=True)))
            paired[reg]=dict(had_exact_matching_eligible_target_envs=sum(n>0 for n in matches),
                             exact_matching_eligible_goals=sum(matches))
    result=dict(stage="development_physics_only",independent_envs=len(rows),seeds=list(CENSUS_SEEDS),
                per_regime=per_regime,paired_with_E0=paired,rows=rows)
    atomic_record(out,result)
    return result


def normal_paired_n(delta,sigma,alpha=.025,power=.8):
    return int(np.ceil(((norm.isf(alpha)+norm.ppf(power))*sigma/delta)**2))


def mcnemar_power(n, discordant, probability_beneficial, alpha=.025):
    d=np.arange(1,n+1)
    cut=binom.isf(alpha,d,.5)+1
    conditional=binom.sf(cut-1,d,probability_beneficial)
    return float(np.dot(binom.pmf(d,n,discordant),conditional))


def mcnemar_size(discordant,probability_beneficial,alpha=.025):
    for n in range(2,2001):
        if mcnemar_power(n,discordant,probability_beneficial,alpha)>=.8:
            return n
    return None


def sizing(physical,screen,full=None):
    candidates={name:dict(independent_unit=unit,scenario_effect=effect,scenario_sd=sd,
           n_at_80pct=normal_paired_n(effect,sd,alpha)) for name,unit,effect,sd,alpha in (
        ("H1_B0_B1_structural_base_log_MSE","world",np.log(1.5),.70,.0125),
        ("H1_recall_change","world",.10,.20,.0125),
        ("H2_Cross_B1_log_MSE","world",np.log(1.5),.70,.0125),
        ("H3_Null_slot_FPR","null_world",.05,.12,.0125),
        ("H3_real_false_use","eligible_world",.15,.30,.0125),
        ("H4_recall_NI","world",.05,.12,.0125),
        ("H4_spec_error_or_precision","world",.08,.18,.0125),
        ("H5_zeroshot_plan","eligible_world",.20,.40,.00625),
        ("H5_post_ABC_plan","eligible_world",.20,.40,.00625),
        ("H5_relation_interventions","eligible_world",.25,.40,.00625),
        ("H6_E0_post_ABC_NI","eligible_world",.05,.25,.025),
        ("H6_E0_recall_NI","world",.05,.12,.025),
        ("H6_E0_base_log_MSE_NI","world",np.log(1.5),.55,.025),
        ("H7_ABC_worse_probability","world",.15,.38,.0125),
        ("H7_E0_return_NI","eligible_world",.05,.25,.025))}
    for name,row in candidates.items():
        if row["independent_unit"]!="eligible_world":
            continue
        reg="E0" if "E0" in name else "E2"
        eligible=physical["per_regime"][reg]
        n=row["n_at_80pct"]
        row["target_eligibility_regime"]=reg
        row["expected_total_seed_draw_at_point_rate"]=int(np.ceil(n/eligible["rate"])) if eligible["rate"] else None
        row["conservative_draw_for_90pct_eligibility_yield"]=next(
            (k for k in range(n,20001) if binom.sf(n-1,k,eligible["one_sided_lower_95"])>=.9),None)
    n=screen["n"]
    summary={}
    for reg, data in screen["regimes"].items():
        diag=data["groups"]["null"]
        summary[reg]=dict(
            B1_ever_false_envs=diag["B1"]["ever_false_envs"],
            B2_ever_false_envs=diag["B2"]["ever_false_envs"],
            B1_ever_slot_fpr=diag["B1"]["ever_slot_fpr"],
            B2_ever_slot_fpr=diag["B2"]["ever_slot_fpr"],
            n=n)
    return dict(status="DEVELOPMENT_ASSUMPTIONS_ONLY",unit="independent environment, one paired summary per seed",
        planning_samples=candidates, null_rare_event=dict(
            endpoint="probability of at least one false approval in a Null environment",
            hypothesis="minimal N such that the one-sided 95% exact upper bound is at most 0.01 if x=0",
            required_if_zero=int(np.ceil(np.log(.05)/np.log(.99))),
            screen_exact_upper_if_zero=1-.05**(1/n),
            illustrative_exact_McNemar_N_80pct=dict(
                discordants_20pct_and_benefit_75pct=mcnemar_size(.20,.75),
                discordants_35pct_and_benefit_80pct=mcnemar_size(.35,.80))),
        null_screen=summary,full_budget_dev_seed_count=full,physics=physical["per_regime"],
        caveats=["Normal paired sizes are planning sensitivities at stated effects, not estimates of achieved power.",
                 "Holm lower-bound alpha made explicit for each scenario; noninferiority uses a one-sided bound.",
                 "Eligibility draw estimates use a point rate or a conservative one-sided rate and 90% binomial yield.",
                 "No positive primary binary rate is inferred from a zero-count development cohort.",
                 "Do not count target or slot records as independent samples."])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--physics-only",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"results/v1010_development")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    c=args.out/"physics_census.json"
    physics=read(c) if c.exists() else census(c)
    print(physics["per_regime"],flush=True)
    if not args.physics_only:
        screen=read(args.out/"screen_v1"/"summary.json")
        completed=len(list((args.out/"full_budget_v1"/"runs").glob("s*.json")))
        atomic_record(args.out/"power_scenarios.json",sizing(physics,screen,completed))


if __name__=="__main__":
    main()
