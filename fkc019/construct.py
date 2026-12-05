"""A fixed constructor for the intersection and inductive hull of theories."""
from itertools import combinations
from random import Random

import numpy as np

from fkc018.compound import reindex
from fkc018.theory import mask, members, operation_table, point_permutations

from .source import E1


class Constructor:
    def __init__(self, k, width, formulas, primitive):
        self.k, self.width = k, width
        self.rows = k**width
        self.full = (1 << self.rows)-1
        self.all_clauses = (1 << len(formulas))-1
        self.refuted_by = [mask(i for i, formula in enumerate(formulas) if not (formula["mask"] >> row) & 1)
                           for row in range(self.rows)]
        self.product = operation_table(k, width, primitive)
        self.permutations = point_permutations(k, width)

    def hull(self, observed):
        applicable = self.all_clauses
        for row in members(observed):
            applicable &= ~self.refuted_by[row]
        return mask(i for i, failed in enumerate(self.refuted_by) if not (applicable & failed))

    def inductive_hull(self, seed, pair_cap=None):
        current = self.hull(seed)
        initial = current
        checks, counterexamples = 0, []
        while True:
            models = list(members(current))
            if pair_cap is not None and checks + len(models)**2 > pair_cap:
                return {"initial": format(initial, "x"), "mask": None,
                        "primitive_pairs": checks, "counterexamples": counterexamples}
            composed = self.product[np.ix_(models, models)]
            checks += len(models)**2
            output = mask(np.unique(composed).tolist())
            if not (output & ~current):
                break
            failed = next((i, j, int(p)) for i, row in zip(models, composed, strict=True)
                          for j, p in zip(models, row, strict=True) if not (current >> int(p)) & 1)
            current = self.hull(current | output)
            counterexamples.append({"pair_and_output": failed, "next": format(current, "x")})
        return {"initial": format(initial, "x"), "mask": format(current, "x"),
                "primitive_pairs": checks, "counterexamples": counterexamples}

    def orbit(self, theory):
        return min(reindex(theory, self.permutations))


def discover(constructor, rules, seed, recursive):
    limit = E1["parameters"]
    founders = Random(seed).sample(range(len(rules)), limit["founders"])
    selection = Random(seed)
    stock = [{"mask": rules[i]["mask"], "archive_id": i, "depth": 0} for i in founders]
    values = [int(row["mask"], 16) for row in stock]
    known = {constructor.orbit(x) for x in values}
    pair_set, ledger, used = set(), [], 0
    stop = "proposal_cap"

    for _ in range(limit["proposal_cap"]):
        parent_count = len(stock) if recursive else len(founders)
        eligible = [(i, j) for i,j in combinations(range(parent_count), 2) if (i,j) not in pair_set
                    and (values[i] & values[j]) and (values[i] & ~values[j]) and (values[j] & ~values[i])]
        if not eligible:
            stop = "no_eligible_pairs"
            break
        left, right = selection.choice(eligible)
        pair_set.add((left, right))
        a, b = values[left], values[right]
        joined = constructor.inductive_hull(a | b, limit["primitive_pair_cap"]-used)
        used += joined["primitive_pairs"]
        step = {"parents": [left, right], "join_proof": joined, "outputs": {}}
        ledger.append(step)
        if joined["mask"] is None:
            stop = "primitive_pair_cap"
            break
        for kind, candidate in (("meet", a & b), ("join", int(joined["mask"], 16))):
            if candidate in (0, constructor.full):
                step["outputs"][kind] = {"disposition": "trivial"}
                continue
            key = constructor.orbit(candidate)
            if key in known:
                step["outputs"][kind] = {"disposition": "known"}
                continue
            step["outputs"][kind] = {"disposition": "retained", "id": len(stock)}
            stock.append({"mask": format(candidate, "x"), "parents": [left, right],
                          "kind": kind, "depth": 1 + max(stock[left]["depth"], stock[right]["depth"])})
            values.append(candidate)
            known.add(key)

    return {"theories": stock, "ledger": ledger, "stop": stop, "primitive_pairs": used}
