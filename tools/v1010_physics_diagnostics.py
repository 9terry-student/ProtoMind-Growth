"""Matched physical solvability, no-relation controls, and long stress for the developmental v2 family."""
from pathlib import Path
from time import perf_counter,process_time

import numpy as np

from tools.v1010_common import ROOT,atomic_record,read
from tools.v1010_design import CENSUS_SEEDS
from tools.v1010_experiment import configure_process
from tools.v1010_stability import stress
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_world import STRENGTHS,CrossAxisDynamicsWorld,physical_audit
from track_b_origin.representation import initial
from track_b_v101.generalized_driver_world import GeneralizedDriverSpec,GeneralizedDriverWorld,_oracle_eval

BASE=ROOT/"results/v1010_development"
REC=BASE/"feedback_safe_v2"
RESETS=8
TOL=.12


def templates(spec):
    az1,az2=spec.axes[2],spec.axes[5]
    return (
        ("chain2_h4",4,az1,spec.goal_chain2_h4,("A","B")),
        ("chain2_h5",5,az1,spec.goal_chain2_h5,("A","B")),
        ("branch_h4",4,az2,spec.goal_branch_h4,("A","B_branch")),
        ("chain3_h5",5,az2,spec.goal_chain3_h5,("A","B_mid","C")),
        ("converge_h5",5,az1,spec.goal_converge_h5,("A","D_conv","B")),
    )


def audit_matched(seed,spec):
    rows=[]
    no_cross_spec=StableCrossAxisSpec(seed,"E0")
    for idx,(tag,horizon,axis,goal,required) in enumerate(templates(spec)):
        for attempt in range(RESETS):
            reset_seed=seed+100000+317*idx+101*attempt
            world=CrossAxisDynamicsWorld("ABC",reset_seed,spec)
            null=CrossAxisDynamicsWorld("ABC",reset_seed,spec,null_world=True)
            state=initial(world.reset())
            full=_oracle_eval(world,state,horizon,axis,goal)
            base=_oracle_eval(null,state,horizon,axis,goal)
            unique={}
            if full["best"]<=TOL:
                unique={r:_oracle_eval(CrossAxisDynamicsWorld("ABC",reset_seed,spec,disable=(r,)),
                                       state,horizon,axis,goal)["best"] for r in required}
            diagonal=CrossAxisDynamicsWorld("ABC",reset_seed,no_cross_spec)
            no_cross=_oracle_eval(diagonal,state,horizon,axis,goal)
            rows.append(dict(template=tag,reset_seed=reset_seed,axis=axis,horizon=horizon,goal=goal,
              physical_best_error=full["best"],physical_solution_fraction=full["fraction"],
              physically_reachable=bool(full["best"]<=TOL),unreachable_at_declared_horizon=bool(full["best"]>TOL),
              null_best_error=base["best"],base_only_physically_reachable=bool(base["best"]<=TOL),
              physical_relation_necessary=bool(full["best"]<=TOL and base["best"]>TOL),
              prescribed_relations_individually_necessary=bool(unique and min(unique.values())>=.25),
              preregistration_candidate_eligible=bool(unique and min(unique.values())>=.25 and full["fraction"]<=.5),
              no_cross_physical_best_error=no_cross["best"],individual_removal_best_errors=unique))
    return rows


def resume_v1_witness():
    existing=read(BASE/"physics_stress.json")
    dom=max(existing["rows"],key=lambda row:row["regimes"]["E3"]["relations_on"]["max_abs"])
    peak=dom["regimes"]["E3"]["relations_on"]
    from tools.v1010_world import CrossAxisDynamicsSpec
    out={}
    for variant,sp in (("v1",CrossAxisDynamicsSpec(dom["seed"],"E3")),("v2",StableCrossAxisSpec(dom["seed"],"E3")),
                       ("v2_no_cross",StableCrossAxisSpec(dom["seed"],"E0"))):
        for is_null in (False,True):
            world=CrossAxisDynamicsWorld("ABC",dom["seed"],sp,null_world=is_null)
            state=np.array(peak["max_path_start"],dtype=np.float32)
            previous=-1
            sums={}
            ceiling=float(np.max(np.abs(state)))
            for i in range(2048):
                a=peak["max_path"][i%len(peak["max_path"])]
                state=world.transition(state,np.asarray(a),np.asarray(previous))
                if not np.isfinite(state).all():
                    sums["first_nonfinite_step"] = i+1
                    break
                ceiling=max(ceiling,float(np.max(np.abs(state))))
                previous=a
                if i+1 in (16,256,512,1024,2048):
                    sums[str(i+1)]=ceiling
            out[variant+("_null" if is_null else "_relations_on")]=sums
    return dict(seed=dom["seed"],pattern=peak["max_path"],initial=peak["max_path_start"],maxima_by_horizon=out)


def main():
    configure_process()
    t,c=perf_counter(),process_time()
    original=read(REC/"physics_feedback_safe.json")
    paired_rows=[]
    for item in original["rows"]:
        seed=item["seed"]
        row={}
        for reg in STRENGTHS:
            spec=StableCrossAxisSpec(seed,reg)
            assert spec.directed_union_is_acyclic()
            sr=spec.stability()
            assert sr["driver_gain"]==1 and sr["full_radius"]==1 and sr["non_driver_radius"]<.75
            physical=physical_audit(seed,spec)
            if reg=="E0":
                x=CrossAxisDynamicsWorld("ABC",seed,spec)
                y=GeneralizedDriverWorld("ABC",seed,GeneralizedDriverSpec(seed,"E0"))
                np.testing.assert_array_equal(x.reset(),y.reset())
                for a in tuple(range(5))*12:
                    np.testing.assert_array_equal(x.step(a),y.step(a))
            row[reg]=dict(template_grid=audit_matched(seed,spec),finite_stress={
                "relations_on":item["regimes"][reg]["path_stress"],"null":stress(seed,spec,True)},
                sensor_and_activation=physical,
                no_cross_same_seed_counterfactual="E0, with otherwise unchanged physical parameters")
        paired_rows.append(dict(seed=seed,regimes=row))
    report={}
    for reg in STRENGTHS:
        panel=[r["regimes"][reg] for r in paired_rows]
        items=[x for p in panel for x in p["template_grid"]]
        regime=dict(n_independent_seeds=len(panel),fixed_templates_with_resets=len(items))
        for flag in ("physically_reachable","unreachable_at_declared_horizon","base_only_physically_reachable",
                     "physical_relation_necessary","prescribed_relations_individually_necessary",
                     "preregistration_candidate_eligible"):
            regime[flag]=dict(target_reset_count=sum(i[flag] for i in items),
                              seed_count_any=sum(any(x[flag] for x in p["template_grid"]) for p in panel))
        for key in ("relations_on","null"):
            rp=[p["finite_stress"][key] for p in panel]
            regime[f"stress_{key}"]=dict(max=max(r["max_abs"] for r in rp),
                     worlds_gt20=sum(r["paths_exceed_abs_20"]>0 for r in rp),
                     worlds_nonfinite=sum(r["nonfinite_at"] is not None for r in rp))
        falls=[(sum(p["sensor_and_activation"]["relation_fires"].values()),
                sum(p["sensor_and_activation"]["relation_visits"].values())) for p in panel]
        regime["physical_relation_activation_fraction_over_paired_action_events"]=sum(x for x,_ in falls)/sum(y for _,y in falls)
        report[reg]=regime
    record=dict(stage="development_only",n_seeds=len(paired_rows),grid_resets_per_template=RESETS,
      interpretation="Target/reset outcomes share a physical environment. Only seed is independent. Stress evidence is finite and scoped.",
      summary=report,paired_development_rows=paired_rows,
      archived_v1_long_witness=resume_v1_witness(),sensor_episodes_per_seed_regime=16,
      elapsed_wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    atomic_record(REC/"matched_physics_and_stress.json",record)
    print({r:{p:report[r][p] for p in ("physically_reachable","physical_relation_necessary","base_only_physically_reachable")} for r in report},flush=True)


if __name__=="__main__":
    main()
