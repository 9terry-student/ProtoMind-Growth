"""Focused functional handoff and autonomous candidate latency experiments."""
import argparse
import concurrent.futures
import copy
import json
import time

import torch

from run_sfk import (CONFIG, CONTRACT, REPO, SRC, STUDY, byte_hash, check_dev, prepared, run_arm,
                     sha256_file, atomic_write_json)
from core_sfk import BUS, Child, Parent, scores, sensory_loss
from life_sfk import increment, out, update_residual
from world_sfk import READ, STEPS, batch, seed

FOLLOWUP = STUDY / "FOLLOWUP_CONTRACT.json"
SPEC = json.loads(FOLLOWUP.read_text(encoding="utf-8"))
REPLICATION = STUDY / "runs/sfkRep001"


class Handoff:
    """The middle function's transition actually invokes its frozen source state."""

    def __init__(self, initial_source, middle, block_edge=False):
        self.source = initial_source
        self.middle = middle
        self.block_edge = block_edge

    def state(self, obs, act, trace=None):
        local = torch.cat((obs[:, :-1], act), dim=-1)
        if self.block_edge:
            bus = local.new_zeros((*local.shape[:-1], BUS))
        else:
            bus = self.source.state(obs, act, trace)
        state, _ = self.middle.cell(torch.cat((local,bus),dim=-1))
        return state[..., :BUS]


def new_task(family, root, stream, index, count, intervention=None):
    obs, act = batch(family, root, stream, index, count, intervention=intervention)
    raw = obs[:, [t+1 for t in READ]].clone()
    a = act[:, READ]
    response = torch.stack((
        0.40 * raw[...,1] + 0.55 * torch.sin(1.3 * raw[...,2] + a[...,0]),
        0.65 * raw[...,0] - 0.28 * raw[...,2] * a[...,1],
        0.53 * torch.tanh(raw[...,1] + raw[...,3] - 0.3 * a[...,0]),
        0.45 * raw[...,1] * a[...,0] + 0.11 * raw[...,3],
    ),dim=-1)
    obs[:,[t+1 for t in READ]] = response
    return prepared((obs,act))


def run_chain(family, root, directory):
    filename = f"{family}__{root}"
    row = json.loads((REPLICATION / f"{filename}.json").read_text(encoding="utf-8"))
    ck = REPLICATION / row["checkpoint"]["file"]
    if sha256_file(ck) != row["checkpoint"]["sha256"]:
        raise RuntimeError("Incorrect replication checkpoint")
    weights = torch.load(ck, map_location="cpu", weights_only=True)
    parent = Parent("state",root)
    parent.load_state_dict(weights["parents"]["predictive"])
    parent.eval().requires_grad_(False)
    source_child = Child("state",root)
    source_child.load_state_dict(weights["children"]["PredictiveState"])
    source_child.eval().requires_grad_(False)
    raw_child = Child("state",root)
    raw_child.load_state_dict(weights["children"]["HistoryGRU"])
    raw_child.eval().requires_grad_(False)
    ordered = Handoff(parent, source_child)
    blocked = Handoff(parent, source_child, True)
    alone = Handoff(parent, raw_child, True)
    tr = [new_task(family,root,811,b,8) for b in range(16)]
    val = new_task(family,root,829,0,48)
    test = new_task(family,root,849,0,64)
    lo = new_task(family,root,851,0,48,-0.58)
    hi = new_task(family,root,851,0,48,0.58)
    effect = hi[0][:,READ[0]+1]-lo[0][:,READ[0]+1]
    arrays = (tr,val,test,lo,hi,effect)
    supply = {"DirectSource":parent,"Composed":ordered,"ComposedEdgeBlocked":blocked,
              "SameHistoryLearned":alone,"FreshBlocked":parent,"Window32":parent}
    results = {}
    end = {}
    initial_seed = seed("second_child",root)
    for arm in SPEC["second_problem"]["arms"]:
        mode = {"FreshBlocked":"Blocked","Window32":"Window32"}.get(arm,"PredictiveState")
        results[arm], model = run_arm(mode, initial_seed, {"predictive":supply[arm]}, arrays, None)
        if arm in ("DirectSource","Composed","ComposedEdgeBlocked"):
            end[arm] = model.state_dict()
        if arm == "Composed":
            def prediction(item, handoff):
                obs, act, trace = item
                return model(obs, act, handoff.state(obs,act,trace), trace)
            with torch.no_grad():
                e = (prediction(hi,blocked)-prediction(lo,blocked))[:,READ[0]]
                results[arm]["after_training_exact_grandparent_removed"] = {
                    "test":scores(prediction(test,blocked),test[0]),
                    "intervention_mse":float((e-effect).square().mean()),
                }
    file = directory / f"{filename}.pt"
    torch.save({"root":root,"source_checkpoint_sha256":sha256_file(ck),"children":end},file)
    return {"arms":results,"source_checkpoint_sha256":sha256_file(ck),
            "checkpoint":{"file":file.name,"sha256":sha256_file(file)}}


def run_latency(family, root, directory):
    length = 50
    tr = [prepared(batch(family,root,901,b,8)) for b in range(length)]
    select = [prepared(batch(family,root,921,b,8)) for b in range(length)]
    valid = [prepared(batch(family,root,941,b,12)) for b in range(length)]
    test = prepared(batch(family,root,981,0,64))
    base = Child("state",seed("latency_base",root))
    opt_b = torch.optim.Adam(base.parameters(),lr=0.008)
    receipt, trial, opt_t = None, None, None
    attempts = []
    for b in range(15):
        with torch.no_grad():
            error = float(sensory_loss(out(base,tr[b]),tr[b][0][:,1:],tr[b][1]))
        update_residual(base,opt_b,tr[b],0.,3)
        if b < 3 or b % 3 or error <= 0.045:
            continue
        trial = Child("state",seed("latency_trial",root,b))
        opt_t = torch.optim.Adam(trial.parameters(),lr=0.009)
        with torch.no_grad():
            training_baseline = out(base,tr[b])
        update_residual(trial,opt_t,tr[b],training_baseline,4)
        with torch.no_grad():
            gain = increment(out(base,select[b]),out(trial,select[b]),select[b])
        attempts.append({"block":b,"selection_gain":gain,"prequential_loss":error})
        if gain >= 0.004:
            receipt = {"block":b,"trial_sha256":byte_hash(trial.state_dict().values()),"selection_gain":gain,
                       "adam_step":int(next(iter(opt_t.state.values()))["step"])}
            break
    arms = {}
    if receipt is None:
        return {"attempts":attempts,"birth":None,"arms":arms,
                "training_sha256":byte_hash(t for d in tr for t in d[:2])}
    b = receipt["block"]
    file = directory / f"{family}__{root}.pt"
    torch.save({"root":root,"base":base.state_dict(),"trial":trial.state_dict(),"base_adam":opt_b.state_dict(),
                "trial_adam":opt_t.state_dict(),"birth":receipt},file)
    for arm,(window, updates) in SPEC["natural_delay"]["arms"].items():
        backbone,b_opt,candidate,c_opt = copy.deepcopy((base,opt_b,trial,opt_t))
        started = time.process_time()
        streak, certificate = 0,None
        curve = []
        for age in range(1,window+1):
            index = b + age
            update_residual(backbone,b_opt,tr[index],0.,3)
            with torch.no_grad():
                bg = out(backbone,tr[index])
            update_residual(candidate,c_opt,tr[index],bg,updates)
            with torch.no_grad():
                gain = increment(out(backbone,valid[index]),out(candidate,valid[index]),valid[index])
            curve.append(gain)
            streak = streak+1 if gain >= 0.012 else 0
            if streak >= 3:
                certificate = age
                break
        with torch.no_grad():
            gain = increment(out(backbone,test),out(candidate,test),test)
        arms[arm] = {"gains":curve,"certified":certificate is not None,"restricted_age":certificate or window,
                     "candidate_updates":updates*len(curve),"test_gain":gain,"training_cpu_seconds":time.process_time()-started}
    return {"attempts":attempts,"birth":receipt,"arms":arms,"checkpoint":{"file":file.name,"sha256":sha256_file(file)},
            "training_sha256":byte_hash(t for d in tr for t in d[:2])}


def work(stage,family,root,directory,provenance):
    torch.set_num_threads(1)
    check_dev(family,root)
    began = time.perf_counter()
    row = run_chain(family,root,directory) if stage == "chain" else run_latency(family,root,directory)
    row.update({"stage":stage,"root":root,"family":family,"provenance":provenance,"wall_seconds":time.perf_counter()-began})
    atomic_write_json(directory / f"{family}__{root}.json",row)
    return family,root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("chain","latency"))
    args = parser.parse_args()
    name = "sfkChain002" if args.stage == "chain" else "sfkLatency002"
    directory = STUDY / "runs" / name
    directory.mkdir(exist_ok=False)
    files = [*(SRC/p for p in ("core_sfk.py","world_sfk.py","run_sfk.py","life_sfk.py","followup_sfk.py")),
             CONTRACT,FOLLOWUP,STUDY/"LIFECYCLE_CONTRACT.json",
             REPO/"research/omega_v29_kro_neon/src/world_kro.py",
             REPO/"research/omega_v26/krc001_neon/src/infra_v26.py",
             REPO/"research/omega_v26/krc001_neon/src/envs_v26_krc.py"]
    provenance = {"run_id":name,"stage":args.stage,"device":"cpu","torch":str(torch.__version__),
                  "inputs":{p.relative_to(REPO).as_posix():sha256_file(p) for p in files}}
    atomic_write_json(directory/"provenance.json",provenance)
    roots = CONFIG["roots"]["replication"] if args.stage=="chain" else SPEC["natural_delay"]["roots"]
    jobs = [(family,root) for family in CONFIG["families"] for root in roots]
    begin = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=8 if args.stage=="chain" else 6) as pool:
        for task in concurrent.futures.as_completed([pool.submit(work,args.stage,f,r,directory,provenance) for f,r in jobs]):
            print(*task.result(),flush=True)
    atomic_write_json(directory/"completion.json",{"stage":args.stage,"jobs":len(jobs),"failed":[],"wall_seconds":time.perf_counter()-begin})


if __name__=="__main__":
    main()
