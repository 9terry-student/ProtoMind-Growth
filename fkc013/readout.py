"""Independent executions of inherited conditions, new bindings and counterexamples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.construction_readout import symbols
from fkc005.headroom import primitive_ops
from fkc006.observations import restore, slots
from fkc007.readout import vector_oracle
from fkc012.readout import from_shape

from .experiment import bindings
from .source import REGISTRY, WORLD, ancestors, generate, history, orbit


def is_essential(k, d):
    a = d["arity"]
    x = np.asarray(d["table"], dtype=np.uint8).reshape((k,) * a)
    return all(not np.all(x == np.take(x, [0], axis=j)) for j in range(a))


def relation(oracle, shape, assigned):
    l, r = from_shape(shape, assigned)
    return oracle(l), oracle(r)


def accepted(guard, binding, truth):
    return bool(guard) and all(truth[p, binding[slot]] == expected for slot, p, expected in guard)


def predicates(operators, atoms, k, prims):
    truth = {}
    for j, f in enumerate(atoms):
        l, r = f["equation"]
        formal = len(prims)
        if not (symbols(l) | symbols(r)) <= set(range(formal+1)):
            raise ValueError("Property template contains a learned operator identity")
        if formal not in symbols(l) | symbols(r):
            raise ValueError("Property template does not probe its operator")
        for i, d in operators.items():
            if d["arity"] != f["arity"]:
                continue
            ev = vector_oracle(k, f["variables"], prims + [(d["arity"], d["table"])])
            truth[j, i] = bool(np.array_equal(ev(l), ev(r)))
        observed = [i for i,d in operators.items() if d["stage"] in ("INHERITED", "TRAIN")
                    and truth.get((j,i), False)]
        if sorted(observed) != sorted(f["training_true"]):
            raise ValueError("The executable atom disagrees with its learner truth signature")
    return truth


def conditions_audit(row, known, atoms, truth, operators, cfg, oracle):
    key = set()
    guessed = {"SIGNED": 0, "POS_ONLY": 0}
    for data, guards in zip(row["sources"], row["guards"], strict=True):
        shape = tuple_shape(data["family"])
        expected = set(bindings(data["arities"], operators))
        if set(tuple(b) for b, _ in data["bindings"]) != expected or data["arities"] != slots(shape):
            raise ValueError("Training did not complete the exact inventory")
        original = known[shape]
        if shape in key or sum(original.values()) < 2 or False not in original.values():
            raise ValueError("A source is missing positive or negative historical support")
        key.add(shape)
        for bound, native in data["bindings"]:
            l, r = relation(oracle, shape, bound)
            if np.array_equal(l, r) != native or original.get(tuple(bound), native) != native:
                raise ValueError("Native evidence failed independent verification")
        for arm, rule in guards.items():
            if not rule:
                continue
            if len(rule) > 2 or any(atoms[p]["arity"] != data["arities"][slot] for slot,p,_ in rule):
                raise ValueError("Unregistered guard grammar")
            support = [b for b, y in data["bindings"] if y and accepted(rule, b, truth)]
            if len(support) < cfg["minimum_support"] or any(
                    len({operators[b[slot]]["orbit"] for b in support}) < 2 for slot,_,_ in rule):
                raise ValueError("A guard memorizes an operator identity")
            if arm == "SIGNED" and any(accepted(rule, b, truth) and not y for b,y in data["bindings"]):
                raise ValueError("A signed guard violates known negative evidence")
            if arm == "POS_ONLY" and len(support) != sum(y for _,y in data["bindings"]):
                raise ValueError("A positive-only guard omitted its support")
            guessed[arm] += 1
    return guessed


def tuple_shape(x):
    return tuple(map(tuple_shape, x)) if isinstance(x, list) else x


def evaluate_panel(row, trial_ops, test_ids, truth, oracle, arity, k):
    predictions, counterexamples = [], []
    for i, (item, guards) in enumerate(zip(row["sources"], row["guards"], strict=True)):
        for b in bindings(item["arities"], trial_ops):
            if test_ids.isdisjoint(b):
                continue
            a, z = relation(oracle, item["family"], b)
            valid = bool(np.array_equal(a, z))
            yes = {method: accepted(g, b, truth) for method,g in guards.items()}
            predictions.append({"family_index": i, "binding": b, "valid": valid, "prediction": yes,
                                "two_unseen": len(b) == 2 and set(b) <= test_ids, "frequency": item["frequency"]})
            if yes["SIGNED"] and not valid and len(counterexamples) < 8:
                idx = int(np.flatnonzero(a != z)[0])
                counterexamples.append({"family_index": i, "binding": b,
                    "assignment": [int(x) for x in np.unravel_index(idx, (k,) * arity)],
                    "outputs": [int(a[idx]), int(z[idx])]})
    rankings = [(p["frequency"], Random(130715+j).random(), p["valid"]) for j,p in enumerate(predictions)]
    rankings.sort(reverse=True)
    def result(picked):
        return {"positive_predictions": len(picked), "verified_positive": sum(picked),
                "precision": sum(picked)/len(picked) if picked else None}
    meas = {m: result([x["valid"] for x in predictions if x["prediction"][m]])
            for m in ("SIGNED", "POS_ONLY")}
    n = meas["SIGNED"]["positive_predictions"]
    meas["FAMILY_MATCHED"] = result([correct for _,_,correct in rankings[:n]])
    meas["ARITY"] = result([x["valid"] for x in predictions])
    both = [x for x in predictions if x["two_unseen"]]
    meas["SIGNED_TWO_UNSEEN"] = result([x["valid"] for x in both if x["prediction"]["SIGNED"]])
    return {"cases": len(predictions), "two_unseen_cases": len(both), "measures": meas,
            "counterexamples": counterexamples, "ledger": predictions}


def downstream(row, truth, ops, oracle, cfg):
    result = {}
    active = {s for s, d in ops.items() if d["stage"] == "DOWNSTREAM"}
    for mode, r in row["downstream"].items():
        seen = set()
        reuse = {}
        positive_families = set()
        possible = sum(not active.isdisjoint(b) for x in row["sources"] for b in bindings(x["arities"], ops))
        if possible != r["possible"]:
            raise ValueError("Live arms had different agendas")
        for t in r["trials"]:
            i, b = t["family_index"], tuple(t["binding"])
            if (i,b) in seen or active.isdisjoint(b):
                raise ValueError("Unqualified downstream substitution")
            seen.add((i,b))
            q, z = relation(oracle,row["sources"][i]["family"],b)
            if np.array_equal(q,z) != t["valid"]:
                raise ValueError("A downstream discovery failed independent validation")
            predicted = mode == "CONDITIONAL" and accepted(row["guards"][i]["SIGNED"], b, truth)
            if predicted != t["planned_guard"]:
                raise ValueError("The claimed use of a guard is inconsistent")
            if t["valid"]:
                positive_families.add(i)
                if predicted:
                    for slot, p, sign in row["guards"][i]["SIGNED"]:
                        reuse.setdefault((p,sign),set()).add(i)
        fixed = min(cfg["fixed_tests"],len(r["trials"]))
        if (sum(t["valid"] for t in r["trials"][:fixed]) != r["fixed_confirmed"]
                or sum(t["valid"] for t in r["trials"]) != r["all_confirmed"]):
            raise ValueError("The discovery counts do not reproduce")
        result[mode] = dict(r, trial_count=len(seen), positive_families=len(positive_families),
                            repeated_predicate_count=sum(len(x)>=2 for x in reuse.values()),
                            tested_guard_true=sum(t["planned_guard"] for t in r["trials"]),
                            verified_guard_true=sum(t["planned_guard"] and t["valid"] for t in r["trials"]))
        del result[mode]["trials"]
    c,f = result["CONDITIONAL"],result["FREQUENCY"]
    count = min(c["fixed_completed"], f["fixed_completed"])
    advantage = sum(t["valid"] for t in row["downstream"]["CONDITIONAL"]["trials"][:count]) - sum(
                t["valid"] for t in row["downstream"]["FREQUENCY"]["trials"][:count])
    return {"arms": result, "matched_prefix": count, "confirmation_margin": advantage,
            "registered_win": advantage >= 5}


def score(i, parent, episode, paid, row, cfg):
    start = process_time_ns()
    k, primitives = make_prims(WORLD)
    prims = primitive_ops(primitives)
    a = restore(WORLD, parent, cfg["seed"]+80000+i, cfg)
    ops = {int(s): v for s,v in row["operators"].items()}
    if row["source_cpu_ns"] != paid or row["seed_id"] != i:
        raise ValueError("Wrong E1 history")
    tables = []
    for s,d in sorted(ops.items()):
        if s != len(tables) or orbit(k,d["arity"],d["table"]).hex() != d["orbit"]:
            raise ValueError("Wrong native operator identity")
        if d["stage"] == "INHERITED":
            r,t = a.world.ops[s]
            if r != d["arity"] or t.tolist() != d["table"]:
                raise ValueError("The starting vocabulary changed")
        else:
            if any(prior["orbit"] == d["orbit"] and prior["arity"] == d["arity"]
                   for old,prior in ops.items() if old<s):
                raise ValueError("A previously seen operator orbit reentered the live inventory")
            ev = vector_oracle(k,d["arity"],tables)
            if ev(d["body"]).tolist() != d["table"] or not is_essential(k,d):
                raise ValueError("A learner-generated table failed independent compilation")
        tables.append((d["arity"],d["table"]))
    train = {s:d for s,d in ops.items() if d["stage"] in ("TRAIN","INHERITED")}
    old_truth = predicates(ops,row["predicates"],k,prims)
    oracle = vector_oracle(k,cfg["arity"],tables)
    guarded = conditions_audit(row, history(episode,cfg["role_arity"]), row["predicates"],
                               old_truth, train,cfg,oracle)
    live = downstream(row, old_truth, ops, oracle,cfg)
    shown = {v["orbit"] for v in ops.values() if v["arity"] == cfg["role_arity"]}
    held = generate(a,cfg["role_arity"],cfg["draws"],cfg["max_size"],shown)
    added = {}
    for d in held:
        j = len(ops)+len(added)
        ev = vector_oracle(k,d["arity"],[(r,t) for r,t in a.world.ops.values()])
        if ev(d["body"]).tolist() != d["table"] or d["orbit"] in shown:
            raise ValueError("The independent challenge inventory is contaminated")
        added[j] = dict(d,sym=j,stage="EXTERNAL")
    combined = ops | added
    additional_ops = [(d["arity"],d["table"]) for d in added.values()]
    ev = vector_oracle(k,cfg["arity"],tables+additional_ops)
    truth = predicates(combined,row["predicates"],k,prims)
    test = {}
    for name in ("essential","unrestricted"):
        challenge = {j for j,d in added.items() if name == "unrestricted" or is_essential(k,d)}
        panel = train | {j:added[j] for j in challenge}
        test[name] = evaluate_panel(row,panel,challenge,truth,ev,cfg["arity"],k)
        test[name]["operator_count"] = len(challenge)
    m = test["essential"]["measures"]
    passes = m["SIGNED"]["positive_predictions"] >=20 and m["SIGNED"]["precision"] >= (
        m["FAMILY_MATCHED"]["precision"]+0.05)
    return {"seed_id":i,"fitted":guarded,"holdout":test,"heldout_operators":added,"transfer_signal":passes,
            "live":live,"source_cpu_ns":paid,"evidence_cpu_ns":row["evidence_cpu_ns"],
            "new_constructions_cpu_ns":row["new_constructions_cpu_ns"],"assessment_cpu_ns":process_time_ns()-start}


def readout(raw):
    cfg = json.loads(REGISTRY.read_bytes())["learning"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(score,i,p,e,c,raw["rows"][i],cfg) for i,p,e,c in ancestors()]
        rows = [x.result() for x in jobs]
    return {"seeds":rows,"transfer_signal":sum(x["transfer_signal"] for x in rows)>=2,
            "downstream_signal":sum(x["live"]["registered_win"] for x in rows)>=2}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    dump(args.out,readout(json.loads(args.raw.read_bytes())))
