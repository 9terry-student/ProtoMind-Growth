"""CPU DEV runner preserving root-paired task receipts and learning checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from statistics import median
import sys
import time

import torch

from world_rsl import CONTRACT, DELAY, INTEGRATOR, LIFE, PHASE, PLAN, READ, REPO, SFK, SPEC, STEPS, STUDY, check_dev, counterfactual, make
from core_rsl import BatchGraph, Core, gain, predict
from core_sfk import scores
from edge_rsl import Edge, HORIZON
from run_sfk import atomic_write_json, byte_hash, sha256_file

TARGETS = STUDY / "TARGETS_FROZEN.json"
ARM_SETS = {"calibration":["WarmGRU"],"exploration":SPEC["architecture"]["arms"],
            "replication":SPEC["architecture"]["arms"],"null":["RSL","NoComposition"]}
EPISODES = PLAN["episodes"]


def frozen_targets(directory, rows):
    target = {}
    for family in SPEC["worlds"]:
        target[family] = []
        group = [r["arms"]["WarmGRU"]["curve"] for r in rows if r["family"] == family]
        for b in range(0,LIFE,PHASE):
            first = median(a[b]["heldout"]["nll"] for a in group)
            later = median(a[b+8]["heldout"]["nll"] for a in group)
            target[family].append({"initial":first,"later":later,"target":(first+later)/2 if later<first else None})
    if TARGETS.exists():
        raise FileExistsError(TARGETS)
    atomic_write_json(TARGETS,{"thresholds":target,"calibration_inputs":sha256_file(directory/"provenance.json")})


@torch.no_grad()
def summarize_revisions(core,family,root):
    rows = []
    for r in core.bank.values():
        birth_test = make(family,root,"independent",r.birth,36)
        old_test = make(family,root,"witness",r.birth,32)
        after_test = make(family,root,"witness",4*PHASE+13,32)
        graph = BatchGraph(core.bank,r.witness)
        output,state = graph.run(r.key)
        del state
        seen = graph.bus(r.parent)
        hash_ = byte_hash([output,seen] if seen is not None else [output])
        if hash_ != r.witness_hash:
            raise RuntimeError("Frozen witness could not be reproduced")
        evidence = []
        for base in (r.anchor,core.base):
            row = {}
            for label,item in (("old",old_test),("changed",after_test)):
                effect = BatchGraph(core.bank,item).run(r.key)[0]
                row[label] = gain(predict(base,item),effect,item)
            evidence.append(row)
        added = BatchGraph(core.bank,birth_test).run(r.key)[0]
        rows.append({k:v for k,v in r.receipt().items() if k not in ("state","anchor","witness")}
                    | {"independent_anchor_gain":gain(predict(r.anchor,birth_test),added,birth_test),
                       "crossed_context_gain":evidence})
    return rows


def threshold_cost(curve, thresholds):
    result = []
    for phase, spec in enumerate(thresholds):
        start,end = phase*PHASE,(phase+1)*PHASE
        tau = spec["target"]
        found = next((i for i in range(start+1,end) if tau is not None and
                      curve[i-1]["heldout"]["nll"]<=tau and curve[i]["heldout"]["nll"]<=tau),None)
        stop = end if found is None else found
        if tau is None:
            result.append({"available":False,"phase":phase})
            continue
        keys = ("cpu","train_transitions","selection_transitions","validation_transitions")
        prior = curve[start-1]["resources"] if start else dict.fromkeys(keys,0)
        cost = {k:curve[stop-1]["resources"][k]-prior[k] for k in keys}
        result.append({"phase":phase,"available":True,"censored":found is None,
                       "restricted_blocks":stop-start,"cost":cost})
    return result


def job(stage,family,root,directory,provenance,targets):
    check_dev(family,root,stage)
    torch.set_num_threads(1)
    begin = time.perf_counter()
    cores = {a:Core(root,a) for a in ARM_SETS[stage]}
    curves = {a:[] for a in cores}
    edges = {}
    intervention = {a:[] for a in cores}
    training_hashes = []
    data_cpu = 0.

    for b in range(LIFE):
        @lru_cache(maxsize=None)
        def sample(stream):
            return make(family,root,stream,b,EPISODES["certification" if stream=="validation" else stream])

        start = time.process_time()
        tr,heldout = sample("train"),sample("heldout")
        training_hashes.append(byte_hash(tr[:2]))
        data_cpu += time.process_time()-start
        for name,core in cores.items():
            heldout_scores = scores(core.predict(heldout),heldout[0])
            row,born,overlap = core.step(tr,lambda:sample("selection"),lambda:sample("validation"))
            row["heldout"] = heldout_scores
            curves[name].append(row)
            if name == "RSL" and stage in ("exploration","replication"):
                for edge in edges.values():
                    if edge.alpha<HORIZON:
                        edge.advance(tr,sample("validation"),heldout,overlap,core.base)
                if born is not None and born.parent is not None:
                    bucket = "deep" if core.bank[born.parent].depth else "first"
                    if bucket not in edges:
                        edges[bucket] = Edge(root,family,core.bank,born,heldout)
        if b % PHASE == PHASE-1 and stage not in ("calibration","null"):
            low,high,actual = counterfactual(family,root,b)
            for name,core in cores.items():
                delta = (core.predict(high)-core.predict(low))[:,READ[0]]
                intervention[name].append({"block":b,"effect_mse":float((delta-actual).square().mean())})

    results, checkpoints = {}, {}
    for name,core in cores.items():
        weights = sum(p.numel()*p.element_size() for p in core.base.parameters())
        bank_bytes = sum(sum(t.numel()*t.element_size() for m in (r.model,r.anchor)
                       for t in m.parameters()) for r in core.bank.values())
        witness_bytes = sum(sum(t.numel()*t.element_size() for t in r.witness) for r in core.bank.values())
        replay_bytes = sum(sum(t.numel()*t.element_size() for t in tr) for tr in core.replay)
        results[name] = {"curve":curves[name],"events":core.events,"revisions":summarize_revisions(core,family,root),
                         "intervention":intervention[name],
                         "threshold_cost":threshold_cost(curves[name],targets) if targets else [],
                         "resources":core.resources,"model_bank_bytes":weights+bank_bytes,
                         "witness_bytes":witness_bytes,"replay_bytes":replay_bytes}
        checkpoints[name] = core.checkpoint()
    result = {"family":family,"root":root,"stage":stage,"provenance":provenance,"arms":results,
              "training_hashes":training_hashes,"shared_training_transitions":LIFE*EPISODES["train"]*STEPS,
              "external_heldout_transitions":LIFE*EPISODES["heldout"]*STEPS,"external_training_data_cpu":data_cpu,
              "edges":{k:v.result() for k,v in edges.items()}}
    if stage == "exploration" and family in (DELAY,INTEGRATOR):
        from life_sfk import LENGTH, run_life
        args = ([make(family,root,s,b,EPISODES["certification" if s=="validation" else s])
                 for b in range(LENGTH)] for s in ("train","selection","validation"))
        legacy,state = run_life(family,root,"Continue",*args,make(family,root,"independent",3,32),
                                make(family,root,"independent",LENGTH-1,32),None)
        result["legacy_SFK_42"] = legacy
        checkpoints["legacy_SFK_42"] = state
    if stage != "calibration":
        name = directory / f"{family}__{root}.pt"
        torch.save({"arms":checkpoints,"edges":{k:v.checkpoint() for k,v in edges.items()},
                    "zero_state_each_episode":True,"environment":"regenerable by exact source/root/block",
                    "cpu_rng_state":torch.get_rng_state()},name)
        result["checkpoint"] = {"file":name.name,"sha256":sha256_file(name)}
    result["wall_seconds"] = time.perf_counter()-begin
    atomic_write_json(directory / f"{family}__{root}.json",result)
    return result if stage=="calibration" else (family,root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=list(ARM_SETS))
    parser.add_argument("run_id")
    parser.add_argument("--workers",type=int,choices=range(1,9),default=8)
    args = parser.parse_args()
    if not args.run_id.isalnum():
        parser.error("Expected an alphanumeric run ID")
    directory = STUDY / "runs" / args.run_id
    directory.mkdir(parents=True,exist_ok=False)
    targets = json.loads(TARGETS.read_bytes())["thresholds"] if args.stage in ("exploration","replication") else {}
    sources = [*PathSrc(),CONTRACT,SFK/"core_sfk.py",SFK/"world_sfk.py",SFK/"run_sfk.py",SFK/"life_sfk.py",
               REPO/"research/omega_v26/krc001_neon/src/infra_v26.py",
               REPO/"research/omega_v26/krc001_neon/src/envs_v26_krc.py",
               REPO/"research/omega_v26/krc001_neon/src/omega_v26_krc_core.py",
               REPO/"research/omega_v29_kro_neon/src/world_kro.py"]
    if targets:
        sources.append(TARGETS)
    provenance = {"id":args.run_id,"stage":args.stage,"device":"cpu","torch":str(torch.__version__),
                  "python":sys.version,"torch_threads":1,"inputs":{p.relative_to(REPO).as_posix():sha256_file(p)
                                                                 for p in sources}}
    atomic_write_json(directory/"provenance.json",provenance)
    worlds = SPEC["negative_worlds"] if args.stage=="null" else SPEC["worlds"]
    pairs = [(f,r) for f in worlds for r in SPEC["roots"][args.stage]]
    begin = time.perf_counter()
    done,failed=[],[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(job,args.stage,f,r,directory,provenance,targets.get(f)): (f,r) for f,r in pairs}
        from concurrent.futures import as_completed
        for task in as_completed(jobs):
            f,r = jobs[task]
            try:
                done.append(task.result())
                print(f"{len(done)}/{len(pairs)} {f} {r}: OK",flush=True)
            except Exception as error:
                failed.append({"family":f,"root":r,"error":str(error)})
                print(f"{f} {r}: {error!r}",flush=True)
    atomic_write_json(directory/"completion.json",{"stage":args.stage,"jobs":len(pairs),"completed":len(done),
                                                   "failed":failed,"wall_seconds":time.perf_counter()-begin})
    if failed:
        raise SystemExit(1)
    if args.stage=="calibration":
        frozen_targets(directory,done)


def PathSrc():
    return [(STUDY/"src"/name) for name in ("world_rsl.py","core_rsl.py","edge_rsl.py","run_rsl.py")]


if __name__ == "__main__":
    main()
