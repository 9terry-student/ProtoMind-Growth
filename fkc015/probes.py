"""Paid native probe construction guided by previously acquired proof premises."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import sqrt
from pathlib import Path
from random import Random
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc006.observations import restore
from fkc013.properties import evaluate
from fkc013.source import orbit

from .closure import dependent
from .source import E1, WORLD, clauses, histories


def install_known(agent, known):
    for s, item in sorted(known.items()):
        if s not in agent.world.ops:
            agent.bank.add_sym(s,item["arity"],str(s))
            agent.world.add_op(s,item["arity"],item["table"])


def native_cases(symbol, truth, obligations):
    return [(j, (symbol in truth[p]) == val) for j,r in enumerate(obligations)
            if all((symbol in truth[i]) == sign for i,sign in r["premises"])
            for p,val in [r["consequent"]]]


def explore(parent, learned, claims, name, cfg, seed):
    started = process_time_ns()
    a = restore(WORLD,parent,seed,cfg)
    k,primitives = make_prims(WORLD)
    known = {int(s):o for s,o in learned["ops"].items()}
    install_known(a,known)
    arity = cfg["role_arity"]
    atoms = learned["predicates"]["RECOVER"]
    occupied = {o["orbit"] for o in known.values() if o["arity"] == arity}
    pool = [(a.bank.from_nested(x["body"]),1.0) for x in known.values() if x["arity"] == arity]
    b = a.bank
    ev = a.evaluator(arity)
    rng = Random(seed+113)
    operators = a.syms()
    probes = []
    failures = set()
    essential_failures = set()
    checks = 0
    draws = 0
    budget = started + cfg["cpu_ns"]
    milestones = {}
    while process_time_ns() < budget:
        for _ in range(cfg["batch"]):
            draws += 1
            if name != "FLAT" and rng.random() < 0.5:
                term = rng.choices(pool,weights=[w for _,w in pool] if name=="GUIDED" else None)[0][0]
                sym = rng.choice(operators)
                args = [rng.randrange(arity) for _ in range(b.arity[sym])]
                if args:
                    args[rng.randrange(len(args))] = term
                candidate = b.mk(sym,tuple(args))
            else:
                candidate = a.random_term(rng.randint(1,cfg["max_size"]),arity)
            if b.size[candidate] > cfg["max_size"]:
                candidate = a.random_term(rng.randint(1,cfg["max_size"]),arity)
            table = ev.ev(candidate)
            code = orbit(k,arity,table).hex()
            if code not in occupied:
                occupied.add(code)
                operator = {"body":b.to_nested(candidate),"orbit":code,"arity":arity,"table":table.tolist(),
                            "essential":dependent(k,arity,table)}
                truth = evaluate(k,primitives,atoms,{0:operator})
                cases = native_cases(0,truth,claims)
                failed = {i for i,yes in cases if not yes}
                new = failed - failures
                failures |= failed
                if operator["essential"]:
                    essential_failures |= failed
                checks += len(cases)
                pool.append((candidate,1+sqrt(len(new))))
                probes.append({"operator":operator,"cases":cases,"draw":draws})
            if draws in cfg["checkpoints"]:
                milestones[str(draws)] = {"orbits":len(probes),"failures":len(failures),
                                          "essential_failures":len(essential_failures)}
    return {"probes":probes,"actual_cpu_ns":process_time_ns()-started,"draws":draws,
            "checks":checks,"milestones":milestones}


def lineage(i,p,raw,model,cfg):
    plans = clauses(model)
    calls = {}
    order = cfg["arms"][i:]+cfg["arms"][:i]
    for name in order:
        calls[name] = explore(p,raw,plans,name,cfg,cfg["seed"]+i)
    return {"seed_id":i,"premises":plans,"arms":calls}


def run(cfg):
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(lineage,i,p,raw,model,cfg) for i,p,raw,model in histories()]
        return {"rows":[x.result() for x in tasks]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    dump(a.out,run(json.loads(E1.read_bytes())["learning"]))
