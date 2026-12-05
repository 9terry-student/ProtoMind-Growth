"""Freeze training, evaluate checkpoints, and run exact controls separately."""
import argparse
import json
from pathlib import Path
import platform
from time import get_clock_info

import numpy as np

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import direct_bulk, setup
from fkc018.theory import mask, radix
from fkc018.transfer import sample
from fkc019.construct import Constructor
from fkc020.witness import Agenda

from .agenda import advance, begin, branch, contrast, early, feature_vector, preparations, read
from .policy import nearest, pick, should_replay
from .source import PARAMS, POLICIES, inherited


def foundations():
    old,formulas,prior,recipes = inherited()
    k,_,primitive = setup()
    ctor = Constructor(k,PARAMS["width"],[{"mask":int(f["mask"],16)} for f in formulas],primitive)
    return old,prior,recipes,k,primitive,ctor


def get_samples(original,prior,k,seeds,n):
    settings = {"seeds":seeds,"contexts_per_rank":n,"sample_attempt_cap":PARAMS["sample_attempt_cap"]}
    return sample(k,PARAMS["width"],original["context"],original["rules"],settings,prior)


def prepare(case,ctor,compiled,budget):
    base = (np.array(case["basis"]) @ radix(ctor.k,ctor.width)).tolist()
    upper = ctor.inductive_hull(mask(base))
    prefix = begin(base,int(upper["mask"],16),ctor.product,budget)
    return {"case":case,"upper":upper,"upper_gap":(int(upper["mask"],16)&~mask(base)).bit_count(),
            "features":feature_vector(prefix,compiled)},prefix


def build_groups(original,prior,k,ctor,compiled,seed):
    n = PARAMS["cycles"]*PARAMS["episodes_per_cycle"]//2
    count = PARAMS["alternatives"]
    cases = get_samples(original,prior,k,{"3":2*seed,"4":2*seed+1},n*count)
    ranks = {rank:[c for c in cases if c["rank"]==rank] for rank in (3,4)}
    profiles, states = [],[]
    for i in range(n):
        for rank in (3,4):
            group = ranks[rank][i*count:(i+1)*count]
            prepared = [prepare(c,ctor,compiled,PARAMS["train_budget"]) for c in group]
            profile,prefix = zip(*prepared,strict=True)
            profiles.append(profile)
            states.append(prefix)
    return profiles,states


def acquire(profiles,prefixes,policy,recipes):
    records, memory = [],[]
    for group,states in zip(profiles,prefixes,strict=True):
        chosen = pick(policy,group,memory)
        prefix = states[chosen]
        b = PARAMS["train_budget"]
        a,r = branch(prefix,recipes,False,b),branch(prefix,recipes,True,b)
        evidence = {"features":group[chosen]["features"],"label":contrast(a,r)}
        records.append({"choice":chosen,"fresh":a,"deferred":r,"evidence":evidence,
                        "shared_work":len(prefix.events),
                        "paid_work":a["work"]+r["work"]-len(prefix.events)})
        memory.append(evidence)
    return records


def train(directory):
    time = {}
    original,prior,recipes,k,_,ctor = measure(time,"auth_and_theory_setup",foundations)
    compiled = measure(time,"compile_recipe_profiles",lambda: preparations(recipes))
    pilot = measure(time,"pilot_reservation",lambda: get_samples(original,prior,k,PARAMS["pilot_seeds"],
                                                                 PARAMS["pilot_count_per_rank"]))
    held = measure(time,"probe_reservation",lambda: get_samples(original,prior+pilot,k,PARAMS["probe_seeds"],
                                                               PARAMS["probe_count_per_rank"]))
    lines = {}
    for seed in PARAMS["lineage_seeds"]:
        profiles,prefix = measure(time,f"{seed}_environments",
                                  lambda: build_groups(original,prior+pilot+held,k,ctor,compiled,seed))
        arms = {}
        for policy in POLICIES:
            arms[policy] = measure(time,f"{seed}_{policy}_learn",lambda: acquire(profiles,prefix,policy,recipes))
        lines[str(seed)] = {"profiles":profiles,"acquisitions":arms}
    directory.mkdir(parents=True,exist_ok=False)
    dump(directory/"learner.json",{"recipes":recipes,"pilot":pilot,"reserved":held,"lines":lines,
                                 "timing":time,"environment":{"platform":platform.platform(),
                                 "python":platform.python_version(),"numpy":np.__version__,
                                 "elapsed_clock":vars(get_clock_info("perf_counter")),
                                 "cpu_clock":vars(get_clock_info("process_time"))}})


def deploy(profiles,prefixes,memory,recipes,budget,contextual):
    decisions = []
    outcomes = []
    global_replay = should_replay([r["label"] for r in memory])
    for row,prefix in zip(profiles,prefixes,strict=True):
        use = (should_replay([label for _,label in nearest(memory,row["features"])])
               if contextual else global_replay)
        decisions.append(use)
        outcomes.append(branch(prefix,recipes,use,budget))
    return decisions,outcomes


def probes(directory):
    clock = {}
    _,_,recipes,_,_,ctor = measure(clock,"setup",foundations)
    data = json.loads((directory/"learner.json").read_bytes())
    compiled = measure(clock,"compile",lambda: preparations(recipes))
    response = {}
    for b in PARAMS["probe_budgets"]:
        profiles,states = zip(*measure(clock,f"{b}_profiles",lambda: [
            prepare(case,ctor,compiled,b) for case in data["reserved"]]),strict=True)
        controls = {}
        for name in ("fresh","deferred"):
            controls[name] = measure(clock,f"{b}_{name}",
                                     lambda: [branch(p,recipes,name=="deferred",b) for p in states])
        controls["early"] = measure(clock,f"{b}_early",lambda: [
            early(p.seeds,p.upper,p.operation,recipes,b) for p in states])
        decisions = {}
        for seed,line in data["lines"].items():
            decisions[seed] = {}
            for policy,history in line["acquisitions"].items():
                selected = {}
                for cycle in (range(PARAMS["cycles"]+1) if b==PARAMS["train_budget"] else [PARAMS["cycles"]]):
                    memory = [r["evidence"] for r in history[:cycle*PARAMS["episodes_per_cycle"]]]
                    selected[str(cycle)] = {}
                    for gate in ("local","global"):
                        choices,values = measure(clock,f"{b}_{seed}_{policy}_{cycle}_{gate}",
                                                  lambda: deploy(profiles,states,memory,recipes,b,gate=="local"))
                        expected = [controls["deferred" if u else "fresh"][i] for i,u in enumerate(choices)]
                        if expected != values:
                            raise ValueError("Timed deployment diverged from its recorded native branch")
                        selected[str(cycle)][gate] = choices
                decisions[seed][policy] = selected
        response[str(b)] = {"profiles":profiles,"controls":controls,"decisions":decisions}
    dump(directory/"probes.json",{"response":response,"timing":clock})


def controls(directory):
    _,_,_,k,primitive,ctor = foundations()
    data = json.loads((directory/"learner.json").read_bytes())
    cases = data["reserved"]
    ordinary = direct_bulk(k,primitive,cases)
    history = []
    baseline = None
    for _ in range(PARAMS["timing_repetitions"]):
        times = {}

        def exact():
            agendas = []
            for c in cases:
                seeds = (np.asarray(c["basis"]) @ radix(k,ctor.width)).tolist()
                a = Agenda(seeds,ctor.full,ctor.product)
                advance(a,ctor.rows**2)
                agendas.append(read(a,[]))
            return agendas

        current = measure(times,"same_kernel",exact)
        if baseline is None:
            baseline = current
        if baseline != current or not all(r["certificate"] for r in current):
            raise ValueError("The direct same-kernel control failed")
        history.append(times)
    dump(directory/"controls.json",{"original":ordinary,"same_kernel":{"raw":baseline,"timing":history}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("train","probes","controls"))
    parser.add_argument("directory",type=Path)
    opts = parser.parse_args()
    {"train":train,"probes":probes,"controls":controls}[opts.arm](opts.directory)
