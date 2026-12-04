"""Finite proof construction over properties of operators."""
from itertools import combinations


def literals(props, ops, truth, arity):
    subjects = sorted(i for i, row in ops.items() if row["arity"] == arity)
    full = (1 << len(subjects))-1
    results = {}
    for j, prop in enumerate(props):
        if prop["arity"] != arity:
            continue
        mask = sum(1 << i for i, sym in enumerate(subjects) if sym in truth[j])
        if mask not in (0, full):
            results[(j, True)] = mask
            results[(j, False)] = full ^ mask
    return subjects, results


def scope(mask, subjects, ops):
    return len({ops[s]["orbit"] for i,s in enumerate(subjects) if mask & (1<<i)})


def build(subjects, masks, ops, minimum, max_base):
    """Form nonvacuous literal links and irreducible conjunction implications."""
    base = []
    links = []
    primitive_rule_keys = set()
    for x, mx in masks.items():
        for y, my in masks.items():
            if x != y and mx != my and mx & ~my == 0 and scope(mx, subjects, ops) >= minimum:
                links.append({"premises": (x,), "consequent": y, "support": mx.bit_count()})
    represented = set(masks.values())
    for (x, mx), (y, my) in combinations(masks.items(), 2):
        if mx == my or x[0] == y[0]:
            continue
        intersection = mx & my
        if scope(intersection, subjects, ops) < minimum or intersection in (mx, my):
            continue
        for z, mz in masks.items():
            if mx & ~mz and my & ~mz and intersection & ~mz == 0:
                pair = tuple(sorted((x,y)))
                if (pair,z) in primitive_rule_keys:
                    continue
                primitive_rule_keys.add((pair,z))
                base.append({"premises": pair, "consequent": z, "support": intersection.bit_count(),
                             "new_extension": intersection not in represented,
                             "support_subjects": [s for i,s in enumerate(subjects) if intersection & (1<<i)],
                             "singleton_counterexamples": [
                                 next(s for i,s in enumerate(subjects) if masks[a] & ~mz & (1<<i))
                                 for a in pair]})
    # A fixed structural order, with no information about transfer, limits live rule storage.
    base.sort(key=lambda r: (-r["support"], not r["new_extension"], r["premises"], r["consequent"]))
    # Keep one proof premise per observed evidence pattern. This is a storage
    # bound and does not identify the corresponding formulae as equivalent.
    distinct = {}
    for r in base:
        x, y = r["premises"]
        sig = (tuple(sorted((masks[x], masks[y]))), masks[r["consequent"]])
        distinct.setdefault(sig, r)
    return links, list(distinct.values())[:max_base], len(base)


def compose(links, binary, limit, masks=None):
    """Derive a consequence of a compound property by forward chaining two rules."""
    extensions = {}
    for i, rule in enumerate(links):
        extensions.setdefault(rule["premises"][0], []).append((i, rule["consequent"]))
    seen = {(r["premises"], r["consequent"]) for r in binary}
    shortcuts = {(r["premises"][0],r["consequent"]) for r in links}
    result = []
    patterns = set()
    for j, rule in enumerate(binary):
        p = rule["premises"]
        for i, z in extensions.get(rule["consequent"], ()):
            if z in p or (p,z) in seen or any((x,z) in shortcuts for x in p):
                continue
            if masks is not None and any(masks[x] == masks[z] for x in p):
                continue
            if masks is not None:
                sig = (tuple(sorted(masks[x] for x in p)), masks[z])
                if sig in patterns:
                    continue
                patterns.add(sig)
            seen.add((p,z))
            result.append({"premises": p, "consequent": z, "binary_rule": j, "unary_rule": i})
            if len(result) >= limit:
                return result
    return result
