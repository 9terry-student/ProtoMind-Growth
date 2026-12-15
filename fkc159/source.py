"""Exact fresh numerical settings only. Git records ancestry, not a learner input."""
from hashlib import sha256
import json,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"fkc157"
BASE="4f7e0a80310d9edb76032d82a8f63dbde1564dd5"
BRANCH="research/protomind-fkc-159-learning-signals"
ARMS=("D",)
SETS={"pilot":[1590001],"confirmatory":list(range(1590002,1590007))}
INPUT_SHA="2a68c230c3f039d3dda7a8c12a981550675a6e6ded5aad2dd187be712446afc0"

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT.parent)

def inputs(c):
    raw=(ROOT/"registry/INPUTS.json").read_bytes()
    assert sha256(raw).hexdigest()==INPUT_SHA
    d=json.loads(raw)
    assert d["git_parent"]==BASE and d["prior_input"] is None and d[c]==SETS[c]
    return d["operational"]

def schedule(c):
    cfg=inputs(c)
    assert cfg["policy_mode"]=="survival" and cfg["periods"]==32 and cfg["law_refresh_periods"]==list(range(4,33,4))
    return dict(cohort=c,seeds=SETS[c],boundary=0,periods=32,blocks=list(range(4,33,4)),minimum=3,
                parent=BASE,review_stride=4,visits=96,allocs_per_period=22500,horizon=9,
                members=list(ARMS),arms=list(ARMS),trajectories_per_seed=1,
                member_roles=["fresh_survival"],envelope_policy="PER_ARM",reserved_inquiry_slots=0,
                primary="D",additional_promotions=0,extra_tasks=0,
                evidence_scope="ORIGINAL_RUN_ONLY",experimental_reproduction=False,
                single_trajectory=True,cohort_origin="FRESH",incoming_trajectory=None,
                input_cfg_sha256=INPUT_SHA,training_sources=[],postfork_trajectories_diverge=False,
                continuation_blocked=True,retained_prior_incomplete=[105,110,111,123,132,139,145,148,154,158],
                acting_head=True,head_volume_limit=4000000,
                choice_volume_limit=4000000, choice_limit=64, intervention_step=0,route_width=8,
                diagnostic_rate_n=3, minimum_primary_histories=3, lots=["R","B"], conditional_subgroups=True,
                head_labels=["L","S","E","U","X","O","G"],head_coding="H7/1",primary_claim="target",cache_word_max=7,operand_word_max=7,access_snapshots=3,return_interval=[21,32],return_limit=64,return_width=8,look_width=0,look_interval=[],first_cap=6144,look_cap=0,route_interval=[25,28],route_input_cap=2560,pair_checks_cap=1024,common_per_side=4,layout_arms=['S'],policies=['E','I'],rate_signals=['visible_per_appointment','supported_per_appointment'],policy_assignment='policy159',shared_tie='tie159',practice_periods=[21,24],practice_min=3,minimum_per_rule=3,practice_cap=256,rank_cap=512,layout_receivers=4,paired_comparisons=4,near_lengths=[3,5],far_lengths=[7],class_cap=4,priority_removed=[29,32],return_lots=["R","B"],return_matched_length=False,return_min_width=2,return_primary="visible_vs_supported_further_credited_result_in_disagreement",passive_block_limit=4,passive_case_limit=256,mask_row_slots=31,mask_prediction_slots=5,mask_commitment_limit=8192,observed_bank_post=True,
                acting_domain=False,domain_comparisons=["G","E","B","U","P","X"],
                domain_volume_limit=4000000,domain_sample=8,panel_limit=80,domain_prefix=[9,5],
                qualification_max=1024,domain_buckets=[[7,4],[5,3],[3,2],[0,0]],qualification_min=4,donor_min=2,
                origin_interval=[17,20],followup=[21,32],fit_openings=[16,20,24,28],
                maximum_body=268435456,maximum_initial=1048576,
                parent_reference=None,joint_reference=None,raw_joint_embedded=True,
                actual_arms=["D"],root_selection="COMMON_EIGHT_SPREAD_PRESELECTED_PAIR_THEN_E_OR_I")

def plan_for(c):
    if (not __debug__ or sys.version_info[:3]!=(3,13,5) or os.getenv("PYTHONHASHSEED")!="0"
            or git("branch","--show-current").decode().strip()!=BRANCH
            or git("diff","--name-only",BASE,"--",".",":(exclude)fkc159")
            or git("rev-parse","HEAD:protomind_core").decode().strip()!="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
            or git("rev-parse","HEAD:fkc158")!=git("rev-parse",BASE+":fkc158")
            or git("rev-parse","HEAD:fkc157")!=git("rev-parse",BASE+":fkc157")):
        raise ValueError("branch, runtime or stable reference changed")
    file=ROOT/"registry"/("PILOT.json"if c=="pilot"else "CONFIRMATORY.json");p=json.loads(file.read_bytes())
    if any(p[k]!=v for k,v in schedule(c).items()):raise ValueError("unexpected plan")
    if git("show","HEAD:fkc159/registry/"+file.name)!=file.read_bytes():raise ValueError("uncommitted plan")
    if c=="confirmatory" and (p["status"]!="PREREGISTERED_CONFIRMATORY" or
                              set(p["seeds"])&set(SETS["pilot"])):raise ValueError("unregistered")
    assert p["pins"] and not git('status','--porcelain','--','fkc159/operational') and not git('diff','--name-only','HEAD','--','fkc159')
    for n,h in p["pins"].items():
        if sha256((ROOT.parent/n).read_bytes()).hexdigest()!=h:raise ValueError("changed source "+n)
    return p
