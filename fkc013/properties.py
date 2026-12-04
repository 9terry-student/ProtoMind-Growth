"""Discover and learn reusable, identity-free equational predicates."""
from itertools import combinations

import numpy as np

from fkc001.core.bank import Bank
from fkc001.core.world import Evaluator, World
from fkc007.abstraction import shallow_terms


def syntax(k, primitives, arity):
    bank = Bank()
    world = World(k, primitives)
    for sym, name, r in world.prims:
        bank.add_sym(sym, r, name)
    slot = len(primitives)
    bank.add_sym(slot, arity, "ROLE")
    return bank, world, slot


def features(k, primitives, operators):
    """Enumerate generic equalities and keep their shortest distinct training semantics."""
    results = []
    for arity in sorted({x["arity"] for x in operators.values()}):
        members = sorted(s for s, op in operators.items() if op["arity"] == arity)
        b, w, slot = syntax(k, primitives, arity)
        candidates = {}
        for size, m in ((2, 2), (1, 3)):
            terms = sorted({t for t in shallow_terms(b, m) if b.size[t] <= size},
                           key=lambda t: b.key[t])
            has_slot = {t for t in terms if any(b.sym[u] == slot for u in b.occurrences(t))}
            evaluations = []
            for sym in members:
                w.add_op(slot, arity, operators[sym]["table"])
                oracle = Evaluator(w, b, m)
                evaluations.append([oracle.ev(t) for t in terms])
            evaluated = np.asarray(evaluations).transpose(1, 0, 2)
            for x, y in combinations(range(len(terms)), 2):
                l, r = terms[x], terms[y]
                if l not in has_slot and r not in has_slot:
                    continue
                truth = tuple(s for s, same in zip(members, np.all(evaluated[x] == evaluated[y], axis=1))
                              if same)
                if not truth or len(truth) == len(members):
                    continue
                rank = (b.size[l] + b.size[r], b.weight[l] + b.weight[r], m, b.key[l], b.key[r])
                if truth not in candidates or rank < candidates[truth][0]:
                    candidates[truth] = rank, (m, l, r)
        for truth, (_, (m, l, r)) in sorted(candidates.items(), key=lambda row: row[1][0]):
            results.append({"arity": arity, "variables": m,
                            "equation": [b.to_nested(l), b.to_nested(r)], "training_true": truth})
    return results


def evaluate(k, primitives, property_list, ops):
    sets = []
    for atom in property_list:
        arity = atom["arity"]
        b, w, slot = syntax(k, primitives, arity)
        l, r = map(b.from_nested, atom["equation"])
        yes = set()
        for sym, op in ops.items():
            if op["arity"] == arity:
                w.add_op(slot, arity, op["table"])
                ev = Evaluator(w, b, atom["variables"])
                if np.array_equal(ev.ev(l), ev.ev(r)):
                    yes.add(sym)
        sets.append(yes)
    return sets


def fits(guard, binding, truth):
    return bool(guard) and all((binding[role] in truth[p]) == sign for role, p, sign in guard)


def learn(arity, rows, properties, operators, minimum):
    """Fit a bounded conjunction with no operator identifier in its syntax."""
    pos = sum(1 << i for i, (_, label) in enumerate(rows) if label)
    literals = []
    for role, typ in enumerate(arity):
        for p, atom in enumerate(properties):
            if atom["arity"] != typ:
                continue
            yes = set(atom["training_true"])
            for sign in (True, False):
                mask = sum(1 << i for i, (b, _) in enumerate(rows) if (b[role] in yes) == sign)
                if (mask & pos).bit_count() >= minimum:
                    literals.append(((role, p, sign), mask))

    def viable(mask, roles):
        members = [(i, b) for i, (b, label) in enumerate(rows) if label and mask & (1 << i)]
        return all(len({operators[b[r]]["orbit"] for _, b in members}) >= 2 for r in roles)

    best = {}
    singles = [((lit,), mask) for lit, mask in literals]
    # Masks are precomputed so every pair compares the same exact training ledger.
    pairs = (((x, y), a & b) for (x, a), (y, b) in combinations(literals, 2))
    for chain in (singles, pairs):
        for rule, mask in chain:
            count = (mask & pos).bit_count()
            if count < minimum:
                continue
            roles = {literal[0] for literal in rule}
            ranked = {}
            if mask & ~pos == 0:
                ranked["SIGNED"] = (-count, len(rule), rule)
            if (mask & pos) == pos:
                ranked["POS_ONLY"] = (mask.bit_count(), len(rule), rule)
            if ranked and viable(mask, roles):
                for name, rank in ranked.items():
                    if name not in best or rank < best[name][0]:
                        best[name] = rank, rule
    return {name: best.get(name, (None, None))[1] for name in ("SIGNED", "POS_ONLY")}
