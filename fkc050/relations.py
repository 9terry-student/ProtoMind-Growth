"""Construct current, witnessed relationships between equations without a total hierarchy."""
from collections import defaultdict, deque

from fkc046.run import blob
from protomind_core.core import _match_pat, eq_key_str


def identity(law):
    return eq_key_str(law["lhs"], law["rhs"])


def pair(law):
    return [law["lhs"], law["rhs"]]


def signature(law):
    column = "revision_parents" if law.get("revision_parents") else "parent_laws"
    return column, law.get(column, [])


def instance(general, specific):
    for i, sides in enumerate((specific, specific[::-1])):
        env = {}
        if _match_pat(general[0], sides[0], env) and _match_pat(general[1], sides[1], env):
            return [i, sorted(env.items())]
    return None


def clause(law):
    child = pair(law)
    cid = identity(law)
    source, witnesses = signature(law)
    out = []
    for premise in witnesses:
        pid = eq_key_str(*premise)
        if pid == cid:
            continue
        out.append(["revision" if source == "revision_parents" else "construction", pid, cid, None])
        forward, reverse = instance(premise, child), instance(child, premise)
        if forward is not None and reverse is None:
            out.append(["specialization", pid, cid, forward])
        if reverse is not None and forward is None:
            out.append(["specialization", cid, pid, reverse])
    return sorted(out, key=blob)


def inventory(pools):
    return {identity(law):(i, law) for i in reversed(range(len(pools))) for law in pools[i]}


class Relations:
    def __init__(self):
        self.rows = {}

    def update(self, population):
        for k in self.rows.keys() - population.keys():
            del self.rows[k]
        for k, (_, law) in population.items():
            sig = signature(law)
            if k not in self.rows or self.rows[k][0] != sig:
                edges = clause(law)
                if edges:
                    self.rows[k] = (sig, edges)
                else:
                    self.rows.pop(k, None)
        return self.export()

    def export(self):
        return {k: edges for k, (_, edges) in sorted(self.rows.items())}


def demand(population):
    return {k: edges for k, (_, law) in sorted(population.items()) if (edges := clause(law))}


def changed(before, after):
    # Pool, equation, and witness changes are relevant. Accounting metadata is not.
    def sign(values):
        return {k:(i, signature(law)) for k, (i, law) in values.items()}
    left, right = sign(before), sign(after)
    return {k for k in left.keys() | right.keys() if left.get(k) != right.get(k)}


def affected(original, updated, seeds, current):
    neighbors = defaultdict(set)
    for rows in (original, updated):
        for entries in rows.values():
            for _, parent, child, _ in entries:
                neighbors[parent].add(child)
                neighbors[child].add(parent)
    seen = set(seeds)
    remaining = deque(sorted(seeds))
    while remaining:
        for end in sorted(neighbors[remaining.popleft()] - seen):
            seen.add(end)
            remaining.append(end)
    return (seen - seeds) & current.keys()
