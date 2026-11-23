"""Independent stored-data recheck for the v0.10.10 development lanes."""
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys
import os

import numpy as np
from scipy.stats import beta

from tools.v1010_common import ROOT,atomic_record,read,sha
from tools.v1010_design import sizing
from tools.v1010_screen import SCREEN_SEEDS
from tools.v1010_stable_pilot import DEV_SAFE
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_verify import ast_boundary,check_split,physical_plan,physical_stream,separate_plans
from tools.v1010_world import CrossAxisDynamicsSpec
from tools.v109_experiment import v109_code_digest,code_digest
from track_b_origin.persistence import load_checkpoint

BASE=ROOT/"results/v1010_development"


def v2_determinism():
    program = """
import hashlib,json
import torch
from tools.v1010_common import observe,make_model,fit_state,shared_stream,stream_record,plain
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_world import abc_tasks
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
s=2026112310100789
sp=StableCrossAxisSpec(s,'E2')
stream=shared_stream(s,sp,(('ABC',16),),'v2-determinism',True)
m=make_model('B2',s,0,sp)
tr,g=fit_state(s,m)
res=observe(m,tr,g,stream,sp,null=True)
row=dict(stream=stream_record(stream),tasks=abc_tasks(s,sp),res=res,estimated=m.cross_matrix,topology=sp.topology)
print(hashlib.sha256(json.dumps(row,sort_keys=True,default=plain).encode()).hexdigest())
"""
    result={str(h):subprocess.check_output([sys.executable,"-B","-c",program],cwd=ROOT,
            env=dict(os.environ,PYTHONHASHSEED=str(h),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),text=True).strip()
            for h in (0,42,1337)}
    assert len(set(result.values()))==1
    return dict(hash_identical=True,hashes=result,
                scope="v2 E2 test fixture, 16 Null episodes: physical tasks, stream, model coupling, approval trace")


def screen_replay():
    totals=Counter()
    for seed in SCREEN_SEEDS:
        r=read(BASE/"screen_v1"/f"s{seed}.json")
        lock=r["lock"]
        assert lock["seed"]==seed
        assert all(sha(ROOT/rel)==h for rel,h in lock["code"].items())
        for rg,c in r["worlds"].items():
            spec=CrossAxisDynamicsSpec(seed,rg)
            for group,data in c["groups"].items():
                null=group=="null"
                labels=set() if null else {int(x["slot"]) for x in spec.relations.values()}
                totals["observed_transitions"]+=physical_stream(spec,data["stream"],null)
                for row in data["models"].values():
                    check_split(row["trace"],labels)
                    totals["fit_hold_models"]+=1
    return dict(totals)


def stable_null_replay(out):
    totals=Counter()
    for seed in DEV_SAFE:
        r=read(out/f"s{seed}.json")
        assert r["lock"]["seed"]==seed
        assert all(sha(ROOT/"tools"/f"{name}.py")==h for name,h in r["lock"]["code"].items())
        for reg,d in r["regimes"].items():
            spec=StableCrossAxisSpec(seed,reg)
            assert spec.directed_union_is_acyclic()
            np.testing.assert_array_equal(np.asarray(d["offdiag"],dtype=np.float32),spec.offdiag)
            totals["observed_transitions"]+=physical_stream(spec,d["stream"],True)
            totals["held_observed_transitions"]+=physical_stream(spec,d["held"][0],True)
            totals["held_observed_transitions"]+=physical_stream(spec,d["held"][1],False)
            tasks={(t["tag"],t["instance"]):t for t in d["tasks"]}
            for m in d["models"].values():
                check_split(m["trace"],set())
                assert m["budget"]["aux_sgd_updates"]==0
                totals["fit_hold_models"]+=1
                for block in separate_plans(m["planning"]):
                    n,k=physical_plan(spec,block,tasks)
                    totals["plan_records_replayed"]+=n
                    totals["plan_actions_replayed"]+=k
    return dict(totals)


def stable_plans_replay(out):
    totals=Counter()
    for entry in read(out/"selection.json")["selected"]:
        seed=entry["seed"]
        for reg in entry["regimes"]:
            d=out/f"s{seed}_{reg}"
            r=read(d/"evaluation.json")
            p=d/f"input_{reg}.json"
            assert sha(p)==r["input_sha256"]
            assert all(sha(ROOT/"tools"/f"{name}.py")==h for name,h in r["lock"]["code"].items())
            payload=read(p)["payload"]
            tasks={(t["tag"],t["instance"]):t for v in payload["tasks"].values() for t in v}
            spec=StableCrossAxisSpec(seed,reg)
            totals["observed_transitions"]+=physical_stream(spec,payload["controls"]["main"])
            for m in r["models"].values():
                check_split(m["trace"],{int(x["slot"]) for x in spec.relations.values()})
                totals["fit_hold_models"]+=1
                for block in separate_plans(m):
                    n,k=physical_plan(spec,block,tasks)
                    totals["plan_records_replayed"]+=n
                    totals["plan_actions_replayed"]+=k
            for receipt in r["checkpoints"].values():
                checkpoint=d/receipt["file"]
                meta=read(checkpoint.with_suffix(".sha256.json"))
                assert meta["sha256"]==receipt["sha256"]==sha(checkpoint)
                assert load_checkpoint(checkpoint,"cpu")["lock"]==r["lock"]
                totals["checkpoints"]+=1
    return dict(totals)


def main():
    stable=BASE/"feedback_safe_v2"
    v2=read(stable/"physics_feedback_safe.json")
    per={}
    for reg,vals in v2["endpoints"].items():
        n,found=v2["n"],vals["n_worlds_eligible"]
        per[reg]=dict(eligible_envs=found,eligible_goals=vals["total_eligible"],rate=found/n,
                      one_sided_lower_95=float(beta.ppf(.05,found,n-found+1)) if found else 0.0)
    pilot=read(BASE/"screen_v1"/"summary.json")
    provisional=sizing(dict(per_regime=per),pilot,1)
    provisional["scope"]="Scenario sensitivity using v2 physics eligibility and archived v1 screening model counts; no independent sample sizing decision."
    roster=read(stable/"null_summary.json")
    provisional["v2_null_observed_any_false_one_sided_95_upper"]={
        reg:{name:1.0 if vals["n"]==vals["any_false_envs"] else
             float(beta.ppf(.95,vals["any_false_envs"]+1,vals["n"]-vals["any_false_envs"]))
             for name,vals in arms.items()}
        for reg,arms in roster["regimes"].items()
    }
    atomic_record(stable/"power_scenarios.json",provisional)
    i=read(BASE/"v109_baseline_audit.json")["baseline_integrity"]
    assert i["v109_code_sha256"]==v109_code_digest() and i["v101_code_sha256"]==code_digest()
    staged=read(BASE/"full_budget_v1"/"integrity.json")
    assert staged["verified"] and staged["mode"]=="development"
    v1=screen_replay()
    null=stable_null_replay(stable)
    plans=stable_plans_replay(stable/"plan_development")
    tr=read(stable/"ood_development.json")
    integrity=dict(status="PASS_DEVELOPMENT_ONLY",official_confirmatory=False,
                   retained_v109_frozen_sha256=i["v109_code_sha256"],fit_hold_oracle_static=ast_boundary(),
                   development_screen_v1=v1,development_full_budget_v1=staged,
                   v2_stable_null=null,v2_stable_plan=plans,
                   v2_stable_ood=dict(same_e0_observed_transitions_verified=tr["same_e0_observed_transitions_verified"],
                       verified_plan_records=sum(x["verified_plan_records"] for x in tr["models"].values())),
                   v2_cross_process_determinism=v2_determinism())
    atomic_record(BASE/"integrity.json",integrity)
    print(json.dumps(integrity,indent=2))


if __name__=="__main__":
    main()
