"""CPU DEV003 natural-state handoff and corrected K1X opening regression."""
import argparse
import concurrent.futures
import copy
import json
import time

import torch

from run_sfk import CONFIG, CONTRACT, REPO, SRC, STUDY, atomic_write_json, check_dev, prepared, run_arm, sha256_file
from core_sfk import Child
from followup_sfk import Handoff, new_task
from life_sfk import ARMS, LENGTH, correction_diagnostic, experience, increment, out, run_life, sign_mask, update_residual
from world_sfk import READ, batch, seed

SPEC_PATH = STUDY/"HANDOFF_CONTRACT.json"
SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
LATENCY = STUDY/"runs/sfkLatency002"


def cases(family,root):
    file = f"{family}__{root}.json"
    original = json.loads((LATENCY/file).read_text(encoding="utf-8"))
    if not original["birth"] or not original["arms"]["ShortComputeMatched"]["certified"]:
        return None
    return original


def replay_candidate(family,root,original):
    ck = LATENCY/original["checkpoint"]["file"]
    if sha256_file(ck)!=original["checkpoint"]["sha256"]:
        raise RuntimeError("Checkpoint provenance mismatch")
    data = torch.load(ck,map_location="cpu",weights_only=True)
    b = original["birth"]["block"]
    base,candidate = Child("state",seed("latency_base",root)),Child("state",seed("latency_trial",root,b))
    base.load_state_dict(data["base"])
    candidate.load_state_dict(data["trial"])
    baseline,optimizer = torch.optim.Adam(base.parameters(),lr=0.008),torch.optim.Adam(candidate.parameters(),lr=0.009)
    baseline.load_state_dict(data["base_adam"])
    optimizer.load_state_dict(data["trial_adam"])
    stopping = original["arms"]["ShortComputeMatched"]
    match=[]
    for age,known in enumerate(stopping["gains"],1):
        index=b+age
        tr=prepared(batch(family,root,901,index,8))
        validation=prepared(batch(family,root,941,index,12))
        update_residual(base,baseline,tr,0.,3)
        with torch.no_grad():
            forecast = out(base,tr)
        update_residual(candidate,optimizer,tr,forecast,9)
        with torch.no_grad():
            gain=increment(out(base,validation),out(candidate,validation),validation)
        if abs(gain-known)>1e-8:
            raise RuntimeError(f"Certification validation differs at {root}/{age}: {gain} != {known}")
        match.append(gain)
    if not all(n>=0.012 for n in match[-3:]) or len(match)!=stopping["restricted_age"]:
        raise RuntimeError("Certificate did not replay")
    return base,candidate.eval().requires_grad_(False),match


def witness(family,root,anchor,candidate):
    current = copy.deepcopy(anchor)
    base_opt = torch.optim.Adam(current.parameters(),lr=0.008)
    for b in range(3):
        tr=prepared(batch(family,root,1191,b,8,"changed"))
        update_residual(current,base_opt,tr,0.,3)
    bins=[]
    for seed_i in (0,1):
        a=prepared(batch(family,root,1193,seed_i,36,"target"))
        b=prepared(batch(family,root,1193,seed_i,36,"changed"))
        row={}
        with torch.no_grad():
            for m in [tuple((ax,s)) for ax in range(3) for s in (-1,1)]:
                older, newer = [], []
                for base in (anchor,current):
                    older.append(increment(out(base,a),out(candidate,a),a,sign_mask(a,m)))
                    newer.append(increment(out(base,b),out(candidate,b),b,sign_mask(b,m)))
                row[m]={"old":older,"changed":newer}
        bins.append(row)
    valid = [option for option in bins[0] if all(min(row[option]["old"])>0.005 and max(row[option]["changed"])< -0.005 for row in bins)]
    diagnostics = {"signed_gains":[[{**v,"bin":option} for option,v in table.items()] for table in bins],
                   "root_scope_detected":bool(valid)}
    if not valid:
        return diagnostics,None
    option=valid[0]
    tr=prepared(batch(family,root,1195,2,12,"changed"))
    old=prepared(batch(family,root,1197,2,40,"target"))
    changed=prepared(batch(family,root,1199,2,40,"changed"))
    low=prepared(batch(family,root,1201,2,40,"changed",intervention=-0.58))
    high=prepared(batch(family,root,1201,2,40,"changed",intervention=0.58))
    expected=high[0][:,READ[0]+1]-low[0][:,READ[0]+1]
    trial=correction_diagnostic("state",root,0,current,[{"model":candidate}],tr,old,changed,option,(low,high,expected))
    saved=trial.pop("parameters")
    diagnostics["correction"]=trial
    return diagnostics,saved


def natural(family,root,directory):
    original=cases(family,root)
    if original is None:
        return {"eligible":False,"arms":{}}
    anchor,parent,replay = replay_candidate(family,root,original)
    original_root = original["birth"]["block"]
    random=Child("state",seed("latency_trial",root,original_root)).eval().requires_grad_(False)
    informed,uninformed=Handoff(None,parent,True),Handoff(None,random,True)
    tr=[new_task(family,root,1111,i,8) for i in range(16)]
    val,new=new_task(family,root,1129,0,48),new_task(family,root,1149,0,64)
    lo,hi=new_task(family,root,1151,0,48,-0.58),new_task(family,root,1151,0,48,0.58)
    paired=hi[0][:,READ[0]+1]-lo[0][:,READ[0]+1]
    arms={}
    for name,teacher,mode in (
        ("Natural",informed,"PredictiveState"),("UntrainedSameInit",uninformed,"PredictiveState"),
        ("Blocked",informed,"Blocked"),("Window32",informed,"Window32"),
    ):
        arms[name],_ = run_arm(mode,seed("natural_handoff",root),{"predictive":teacher},(tr,val,new,lo,hi,paired),None)
    diagnostic,repair=witness(family,root,anchor,parent)
    ck=directory/f"{family}__{root}.pt"
    torch.save({"certified_natural_parent":parent.state_dict(),"certification_time_anchor":anchor.state_dict(),
                "birth_reference":original["checkpoint"],"local_repair":repair,"zero_state_each_episode":True},ck)
    return {"eligible":True,"arms":arms,"replayed_certificate":replay,"witness":diagnostic,
            "checkpoint":{"file":ck.name,"sha256":sha256_file(ck)}}


def legacy_regression(family,root,directory):
    physical = lambda b: b if b < 24 else b+24
    tr = [experience(family,root,301,physical(b),8) for b in range(LENGTH)]
    sel = [experience(family,root,321,physical(b),8) for b in range(LENGTH)]
    val = [experience(family,root,341,physical(b),12) for b in range(LENGTH)]
    old,new=experience(family,root,371,10,32),experience(family,root,381,56,32)
    results,states={},{}
    for a in ARMS:
        results[a],states[a]=run_life(family,root,a,tr,sel,val,old,new,None)
    ck = directory/f"{family}__{root}.pt"
    torch.save({"arms":states,"zero_state_each_episode":True},ck)
    from run_sfk import byte_hash
    return {"arms":results,"checkpoint":{"file":ck.name,"sha256":sha256_file(ck)},
            "shared_prefix_hash":byte_hash(t for d in tr[:24] for t in d[:2]),
            "post_opening_hash":byte_hash(t for d in tr[24:] for t in d[:2])}


def work(mode,family,root,directory,provenance):
    torch.set_num_threads(1)
    check_dev(family,root)
    started=time.perf_counter()
    result=natural(family,root,directory) if mode=="natural" else legacy_regression(family,root,directory)
    result.update({"stage":mode,"family":family,"root":root,"wall_seconds":time.perf_counter()-started,"provenance":provenance})
    atomic_write_json(directory/f"{family}__{root}.json",result)
    return family,root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("natural","repairreg"))
    opt=parser.parse_args()
    name="sfkNatural003" if opt.mode=="natural" else "sfkK1X003"
    result=STUDY/"runs"/name
    result.mkdir(exist_ok=False)
    setup = SPEC["natural_handoff" if opt.mode=="natural" else "k1x_regression_repair"]
    paths=[*(SRC/p for p in ("run_sfk.py","core_sfk.py","world_sfk.py","life_sfk.py","followup_sfk.py","handoff_sfk.py")),
           CONTRACT,SPEC_PATH,STUDY/"FOLLOWUP_CONTRACT.json",STUDY/"LIFECYCLE_CONTRACT.json",
           REPO/"research/omega_v29_kro_neon/src/world_kro.py",
           REPO/"research/omega_v26/krc001_neon/src/infra_v26.py",
           REPO/"research/omega_v26/krc001_neon/src/envs_v26_krc.py"]
    inputs={p.relative_to(REPO).as_posix():sha256_file(p) for p in paths}
    provenance={"run_id":name,"stage":opt.mode,"device":"cpu","torch":str(torch.__version__),"inputs":inputs}
    atomic_write_json(result/"provenance.json",provenance)
    jobs=[(f,r) for f in setup["families"] for r in setup["roots"]]
    started=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        for task in concurrent.futures.as_completed([pool.submit(work,opt.mode,f,r,result,provenance) for f,r in jobs]):
            print(*task.result(),flush=True)
    atomic_write_json(result/"completion.json",{"stage":opt.mode,"jobs":len(jobs),"failed":[],"wall_seconds":time.perf_counter()-started})


if __name__=="__main__":
    main()
