"""Independent finite semantics for representation recovery and higher-order proofs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.headroom import primitive_ops
from fkc006.observations import restore
from fkc007.readout import vector_oracle
from fkc012.readout import from_shape
from fkc013.experiment import bindings
from fkc013.source import generate

from .source import E1, E2, WORLD, evidence, precedents


def evaluate_atoms(k, base, atoms, ops, inventory_ids):
    out = []
    for atom in atoms:
        types = atom["arity"]
        l, r = atom["equation"]
        yes = set()
        for j, op in ops.items():
            if op["arity"] == types:
                exact = vector_oracle(k, atom["variables"], base + [(types,op["table"])])
                if np.array_equal(exact(l),exact(r)):
                    yes.add(j)
        if yes & inventory_ids != set(atom["training_true"]):
            raise ValueError("Incorrect native truth signature")
        out.append(yes)
    return out


def accepted(rule, b, truth):
    return bool(rule) and all((b[role] in truth[j]) == val for role,j,val in rule)


def relation(exact, shape, assignment):
    l,r = from_shape(shape,assignment)
    return bool(np.array_equal(exact(l),exact(r)))


def prepare_challenges(i, p, ops, cfg, k, primitives):
    a = restore(WORLD,p,cfg["seed"]+i,cfg)
    arity = cfg["role_arity"]
    known = {op["orbit"] for op in ops.values() if op["arity"] == arity}
    fresh = generate(a,arity,cfg["draws"],cfg["max_size"],known)
    oracle = vector_oracle(k,arity,primitives+[(c["arity"],c["table"]) for c in p["concepts"]])
    result = {}
    for i,op in enumerate(fresh,len(ops)):
        truth = oracle(op["body"])
        if op["table"] != truth.tolist() or op["orbit"] in known:
            raise ValueError("Nonindependent challenge operator")
        base = truth.reshape((k,) * arity)
        essential = all(not np.all(base == np.take(base,[0],axis=j)) for j in range(arity))
        result[i] = dict(op, sym=i, essential=essential)
    return result


def report_panel(hist, guesses, vocab, ops, held, exact):
    buckets = {}
    records = {arm: [] for arm in guesses}
    raw = 0
    for i, group in enumerate(hist):
        for point in bindings(group["arities"], ops):
            if set(point).isdisjoint(held):
                continue
            raw += 1
            true = relation(exact,group["family"],point)
            both = len(point) == 2 and set(point) <= held
            for arm, q in guesses.items():
                if accepted(q[i],point,vocab[arm]):
                    records[arm].append((true,both,i,point))
    for arm, r in records.items():
        true = sum(a[0] for a in r)
        positive_both = sum(x and y for x,y,_,_ in r)
        count_both = sum(t[1] for t in r)
        exceptions = [{"family_index":i, "binding":b} for x,_,i,b in r if not x][:8]
        buckets[arm] = {"predictions": len(r),"correct":true,"false":len(r)-true,
                        "net":2*true-len(r),"precision":true/len(r) if r else None,
                        "two_unseen_predictions":count_both,"two_unseen_correct":positive_both,
                        "counterexamples":exceptions}
    return {"cases":raw,"arms":buckets}


def rule_ok(r,sym,truth):
    holds = all((sym in truth[j]) == b for j,b in r["premises"])
    j,b = r["consequent"]
    return holds, (sym in truth[j]) == b


def property_transfer(r, panel, truth):
    positive, counter = [],[]
    for s in panel:
        before, after = rule_ok(r,s,truth)
        if before and after:
            positive.append(s)
        if before and not after:
            counter.append(s)
    return positive,counter


def audit_logic(row, propositions, vocab, subjects, unseen, essential, prior, ops):
    checks = []
    unary,binary = row["unary"],row["binary"]
    allowed = {j for p in prior["guards"] if p["SIGNED"] for _,j,_ in p["SIGNED"]}
    represented = {frozenset(s for s in subjects if (s in vocab[j]) == flag)
                   for j,d in enumerate(propositions) if d["arity"] == 3 for flag in (True,False)}
    for r in unary+binary:
        pos,fail = property_transfer(r,subjects,vocab)
        if fail or len(pos) != r["support"] or len(set(ops[s]["orbit"] for s in pos))<2:
            raise ValueError("Invalid precise inventory support")
        if "support_subjects" in r:
            if pos != r["support_subjects"] or (frozenset(pos) not in represented) != r["new_extension"]:
                raise ValueError("Compound extension differs from the stored proof")
            for s, (j,flag) in zip(r["singleton_counterexamples"],r["premises"],strict=True):
                z,q = r["consequent"]
                if ((s in vocab[j]) != flag or (s in vocab[z]) == q):
                    raise ValueError("Invalid irreducibility witness")
    for r in row["chains"]:
        a,b = binary[r["binary_rule"]],unary[r["unary_rule"]]
        if (r["premises"] != a["premises"] or b["premises"] != [a["consequent"]]
                or r["consequent"] != b["consequent"]):
            raise ValueError("A claimed Horn chain is invalid")
        live, fail = property_transfer(r,subjects,vocab)
        if fail or not live:
            raise ValueError("A derived rule fails on the original finite evidence")
        inherited = {lit[0] for x in (a,b) for lit in (*x["premises"],x["consequent"])} & allowed
        if bool(inherited) != r["reuses_prior_guard_atom"]:
            raise ValueError("Inaccurate prior property provenance")
        panels = {}
        for name,test in (("essential",essential),("unrestricted",unseen)):
            positives, negatives = property_transfer(r,test,vocab)
            messages = []
            for s in negatives:
                pa,qa = rule_ok(a,s,vocab)
                pb,qb = rule_ok(b,s,vocab)
                if pa and not qa:
                    broken = "COMPOUND"
                elif pb and not qb:
                    broken = "LINK"
                else:
                    raise ValueError("A counterexample did not falsify a proof premise")
                messages.append({"symbol":s,"failed_premise":broken})
            panels[name] = {"exact_support":positives,"counterexamples":messages,
                            "transferred":len(positives)>=2 and not negatives}
        checks.append(dict(r,panels=panels))
    return {"unary_rules":len(unary),"irreducible_candidates":row["irreducible_candidates"],
            "stored_compounds":len(binary),"new_compound_extensions":sum(x["new_extension"] for x in binary),
            "chains":len(checks),"chains_reusing_old_concepts":sum(x["reuses_prior_guard_atom"] for x in checks),
            "essential_transfer":sum(x["panels"]["essential"]["transferred"] for x in checks),
            "unrestricted_transfer":sum(x["panels"]["unrestricted"]["transferred"] for x in checks),
            "essential_nonvacuous":sum(bool(x["panels"]["essential"]["exact_support"]
                                     or x["panels"]["essential"]["counterexamples"]) for x in checks),
            "chains_with_essential_counterexample":sum(bool(x["panels"]["essential"]["counterexamples"])
                                                        for x in checks),
            "witnesses":checks,"costs_ns":{name:value for name,value in row.items() if name.endswith("_cpu_ns")}}


def assess(i, p, prior, one, two, cfg, role):
    started = process_time_ns()
    if one["seed_id"] != i or two["seed_id"] != i:
        raise ValueError("Incorrect source lineage")
    ops, hist = evidence(prior)
    if json.dumps(ops) != json.dumps(one["ops"]) or json.loads(json.dumps(hist)) != one["histories"]:
        raise ValueError("E1 did not use the enrolled later native evidence")
    k,prims = make_prims(WORLD)
    base = primitive_ops(prims)
    old_ids = {j for j,x in ops.items() if x["stage"] != "DOWNSTREAM"}
    known = set(ops)
    novel = prepare_challenges(i,p,ops,cfg,k,base)
    all_ops = ops | novel
    exact = vector_oracle(k,cfg["arity"],[(d["arity"],d["table"]) for _,d in sorted(all_ops.items())])
    vocab = {m:evaluate_atoms(k,base,v,all_ops,known) for m,v in one["predicates"].items()}
    vocab["FROZEN"] = evaluate_atoms(k,base,prior["predicates"],all_ops,old_ids)
    confirmed_splits = []
    following = known - old_ids
    for row in one["distinctions"]:
        true = vocab["RECOVER"][row["new_index"]]
        if sorted(true & old_ids) != row["old_truth"]:
            raise ValueError("A recovered distinction was observable earlier")
        j = row["old_index"]
        if j is not None:
            different = (true ^ vocab["FROZEN"][j]) & following
        else:
            expected = bool(row["old_truth"])
            arity = one["predicates"]["RECOVER"][row["new_index"]]["arity"]
            different = {s for s in following if ops[s]["arity"] == arity and (s in true) != expected}
        if not different:
            raise ValueError("No later evidence witnesses this recovered distinction")
        confirmed_splits.append(dict(row, witnessed_symbols=sorted(different)))
    witnessed_violations = {}
    for m,guards in one["guards"].items():
        failures = 0
        for group,g in zip(hist,guards,strict=True):
            for b,y in group["bindings"]:
                if relation(exact,group["family"],b) != y:
                    raise ValueError("Independent learner evidence verification failed")
                if not y and accepted(g,b,vocab[m]):
                    failures += 1
        if m != "FROZEN" and failures:
            raise ValueError("Refit retained known violations")
        witnessed_violations[m] = failures
    essential = {j for j,d in novel.items() if d["essential"]}
    panels = {}
    for tag,selected in (("essential",essential),("unrestricted",set(novel))):
        view = ops | {j:novel[j] for j in selected}
        panels[tag] = report_panel(hist,one["guards"],vocab,view,selected,exact)
    inference = {}
    for name, model in two["arms"].items():
        subjects = sorted(j for j,d in ops.items() if d["arity"] == role)
        if model["subjects"] != subjects:
            raise ValueError("Wrong proof universe")
        inference[name] = audit_logic(model,one["predicates"][name],vocab[name],subjects,novel,essential,prior,ops)

    return {"seed_id":i, "panels":panels,"guard_counts":{m:sum(bool(q) for q in g) for m,g in one["guards"].items()},
            "heldout_operators":novel,"distinctions":confirmed_splits,"observed_violations":witnessed_violations,
            "inference":inference, "costs_ns":{n:v for n,v in one.items() if n.endswith("_cpu_ns")},
            "assessment_cpu_ns":process_time_ns()-started}


def readout(raw, relations):
    cfg = json.loads(E1.read_bytes())["challenge"]
    typ = json.loads(E2.read_bytes())["learning"]["role_arity"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(assess,i,p,r,raw["rows"][i],relations["rows"][i],cfg,typ)
                for i,p,r in precedents()]
        scores = [j.result() for j in jobs]
    gain = [s["panels"]["essential"]["arms"]["RECOVER"]["net"] -
            s["panels"]["essential"]["arms"]["REFIT"]["net"] for s in scores]
    return {"seeds":scores,"essential_recovery_gains":gain,
            "recovery_signal":sum(x>=10 for x in gain)>=2}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("e1",type=Path)
    p.add_argument("e2",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    dump(a.out,readout(json.loads(a.e1.read_bytes()),json.loads(a.e2.read_bytes())))
