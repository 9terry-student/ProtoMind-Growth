"""Fixed learning of conditions plus a genuinely new native discovery task."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from random import Random
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import instance, restore, slots

from .properties import evaluate, features, fits, learn
from .source import REGISTRY, WORLD, ancestors, generate, history, inventory


def bindings(types, operations):
    columns = [[i for i, d in operations.items() if d["arity"] == a] for a in types]
    return [b for b in product(*columns) if len(set(b)) == len(b)]


def add(agent, operations, things, stage):
    changed = set()
    for d in things:
        i = max(operations) + 1
        agent.bank.add_sym(i, d["arity"], str(i))
        agent.world.add_op(i, d["arity"], d["table"])
        operations[i] = dict(d, sym=i, stage=stage)
        changed.add(i)
    return changed


def detect(agent, shape, bound):
    result = agent.valid(*instance(agent.bank, shape, bound))
    if result is None:
        raise ValueError("The registered operator test did not settle")
    return bool(result)


def source_families(episode, cfg, rng):
    past = history(episode, cfg["role_arity"])
    picked = []
    for pair_roles, cap in ((True, cfg["two_role_families"]), (False, cfg["other_families"])):
        candidates = sorted(s for s, known in past.items() if (slots(s) == [3, 3]) == pair_roles
                            and sum(known.values()) >= 2 and False in known.values())
        picked.extend(rng.sample(candidates, min(cap, len(candidates))))
    return picked, past


def tests_for(agent, ops, truth, conditions, shapes, fresh, mode, cfg, deadline, rng):
    began = process_time_ns()
    tasks = []
    for i, obj in enumerate(shapes):
        for bound in bindings(obj["arities"], ops):
            if fresh.isdisjoint(bound):
                continue
            estimated = mode == "CONDITIONAL" and fits(conditions[i], bound, truth)
            tasks.append((estimated, obj["frequency"], rng.random(), i, bound))
    tasks.sort(reverse=True)
    plan = process_time_ns() - began
    run = []
    for predicted, _, _, i, task in tasks:
        if process_time_ns() >= deadline:
            break
        actual = detect(agent, shapes[i]["family"], task)
        run.append({"family_index": i, "binding": task, "planned_guard": predicted, "valid": actual})
    k = min(cfg["fixed_tests"], len(run))
    return {"plan_cpu_ns": plan, "possible": len(tasks), "trials": run, "fixed_completed": k,
            "fixed_confirmed": sum(t["valid"] for t in run[:k]),
            "all_confirmed": sum(t["valid"] for t in run)}


def fit(i, parent, episode, inherited_ns, cfg):
    seed = cfg["seed"] + 1000*i
    start = process_time_ns()
    a = restore(WORLD, parent, seed, cfg)
    ops = inventory(a)
    role = cfg["role_arity"]
    original = {x["orbit"] for x in ops.values() if x["arity"] == role}
    train = generate(a, role, cfg["draws"], cfg["max_size"], original, cfg["train_new"], essential=True)
    add(a, ops, train, "TRAIN")
    shapes, history_rows = source_families(episode, cfg, Random(seed))
    examples = []
    for s in shapes:
        types = slots(s)
        rows = [(b, detect(a, s, b)) for b in bindings(types, ops)]
        if any(b in history_rows[s] and v != history_rows[s][b] for b, v in rows):
            raise ValueError("A historical observation did not reproduce")
        examples.append({"family": s, "arities": types, "frequency": sum(v for _, v in rows)/len(rows),
                         "bindings": rows})
    evidence_cpu = process_time_ns() - start
    train_ops = dict(ops)
    # Generate follow-up constructs before either scheduling policy sees labels.
    started = process_time_ns()
    unseen = generate(a, role, cfg["draws"], cfg["max_size"],
                      {x["orbit"] for x in ops.values() if x["arity"] == role},
                      cfg["downstream_new"], essential=True)
    new = add(a, ops, unseen, "DOWNSTREAM")
    new_cpu = process_time_ns() - started
    arms = {}
    learned = None
    for name in (("CONDITIONAL", "FREQUENCY") if i != 1 else ("FREQUENCY", "CONDITIONAL")):
        start = process_time_ns()
        # Each arm restores the same native verification state and pays for it.
        agent = restore(WORLD, parent, seed+7, cfg)
        universe = inventory(agent)
        add(agent, universe, train, "TRAIN")
        add(agent, universe, unseen, "DOWNSTREAM")
        cognition = process_time_ns()
        definitions = [None] * len(examples)
        truth = []
        if name == "CONDITIONAL":
            prims = [(n, ar, agent.world.ops[s][1]) for s, n, ar in agent.world.prims]
            predicates = features(agent.k, prims, train_ops)
            learned = [learn(e["arities"], e["bindings"], predicates, train_ops, cfg["minimum_support"])
                       for e in examples]
            definitions = [g["SIGNED"] for g in learned]
            truth = evaluate(agent.k, prims, predicates, universe)
        prepared = process_time_ns()
        results = tests_for(agent, universe, truth, definitions, examples, new, name, cfg,
                            start + cfg["action_cpu_ns"], Random(seed+42))
        arms[name] = dict(results, setup_cpu_ns=cognition-start, learning_cpu_ns=prepared-cognition,
                          actual_cpu_ns=process_time_ns()-start)
    return {"seed_id": i, "operators": ops, "predicates": predicates, "guards": learned, "sources": examples,
            "downstream": arms, "source_cpu_ns": inherited_ns, "evidence_cpu_ns": evidence_cpu,
            "new_constructions_cpu_ns": new_cpu}


def run(config):
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(fit, i, p, e, cost, config) for i, p, e, cost in ancestors()]
        return {"rows": [job.result() for job in jobs]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, run(json.loads(REGISTRY.read_bytes())["learning"]))
