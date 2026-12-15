"""Cross-cell transfer; Z readouts stay passive, endorsement gates separately. Only qualification rows supply scope labels."""
from collections import Counter

from .formation import checksum, exact
from .forward import project
from .transduction import compile_case
from .two_input import _prefix


_WIDTH = 8
_PANELS = 80
_PROOF = 1024
_LEVELS = ((7, 4), (5, 3), (3, 2), (0, 0))


def _role(seed, key):
    return "DQZ"[int(checksum(["cross-cell", seed, key]), 16) % 3]


def _coarse(key):
    left, right = (side.split(",") for side in key.split("/"))
    for a, b in _LEVELS:
        yield ",".join(left[:a]) + "/" + ",".join(right[:b])


def _two_sided(code):
    pending = [code]
    sides = set()
    while pending:
        node = pending.pop()
        op = node[0]
        if op == "s":
            path = node[1]
            if not path:
                return False
            sides.add(path[0])
        elif op == "a":
            pending.extend((node[1], node[2]))
        elif op == "l":
            pending.append(node[1])
        else:
            exact(op == "q", "unknown domain instruction")
    return sides == {0, 1}


def _choose(panels, donors, field, seen):
    # Donors are in lexical order; never count support rows or guard variants.
    groups = {}
    for key in donors:
        program = (panels[key]["case"] or {}).get(field)
        if not program or not _two_sided(program["code"]):
            continue
        signature = checksum(program["code"])
        spec = (program["code"], program["n"])
        exact(seen.setdefault(signature, spec) == spec, "inconsistent cross-cell code")
        groups.setdefault(signature, []).append(key)
    choices = [(-len(keys), seen[s][1], s) for s, keys in groups.items() if len(keys) >= 2]
    if not choices:
        return None, []
    keys = groups[min(choices)[2]]
    first = panels[keys[0]]["case"][field]
    return dict(code=first["code"], n=first["n"]), keys


def _qualify(program, rows, read, bounded, digest):
    cost = Counter()
    proof, available = [], []
    for r, key, f, x, y in reversed(rows):
        state, word = project(program, (read(f), read(x)), bounded, cost, "qual_G")
        stamp = digest(word) if word is not None else None
        correct = None
        if state == "available":
            correct = stamp == digest(read(y))
            available.append((key, correct))
        proof.append([r, state, stamp, correct])

    # Rotate across the chronological available stream, not within buckets.
    tables = [{} for _ in _LEVELS]
    for i, (key, correct) in enumerate(available):
        rotated = available[(i + 1) % len(available)][1]
        for table, coarse in zip(tables, _coarse(key)):
            counts = table.setdefault(coarse, [0, 0, 0])
            counts[0] += 1
            counts[1] += correct
            counts[2] += rotated
    return proof, tables, dict(cost)


def fit(seed, cut, cache, read, bounded, digest):
    exact(type(seed) is int and type(cut) is int and cut >= 0 and cut % 4 == 0,
          "invalid cross-cell boundary")
    through = len(cache)
    sizes = Counter()
    left, right = {}, {}
    for (f, x), y in cache.items():
        if y is None or f < 2 or f == x:
            continue
        if f not in left:
            left[f] = _prefix(read(f), 9)
        if x not in right:
            right[x] = _prefix(read(x), 5)
        sizes[left[f] + "/" + right[x]] += 1

    samples = {key: [] for key, n in sizes.items() if n >= _WIDTH}
    qrows, qcounts, roles = [], Counter(), {}
    for offset, ((f, x), y) in enumerate(reversed(cache.items())):
        if y is None or f < 2 or f == x:
            continue
        key = left[f] + "/" + right[x]
        r = through - 1 - offset
        # Qualification ignores both operand matching and the panel cap.
        if len(qrows) < _PROOF:
            if key not in roles:
                roles[key] = _role(seed, key)
            if roles[key] == "Q" and qcounts[key] < _WIDTH:
                qrows.append((r, key, f, x, y))
                qcounts[key] += 1
        sample = samples.get(key)
        if sample is not None and len(sample) < _WIDTH:
            if all(f != a and x != b for _, a, b in sample):
                sample.append((r, f, x))

    ranked = sorted((key for key, rows in samples.items() if len(rows) == _WIDTH),
                    key=lambda key: (-sizes[key], checksum(["two-input", seed, cut, key]), key))
    effort, panels = Counter(), {}
    for key in ranked[:_PANELS]:
        examples = tuple((r, (read(f), read(x)), read(cache[f, x]))
                         for r, f, x in reversed(samples[key]))
        cost = Counter()
        case = compile_case(examples, None, cost)
        effort.update(cost)
        panels[key] = dict(n=sizes[key], rows=[e[0] for e in examples], case=case)

    dkeys = sorted(key for key in panels if _role(seed, key) == "D")
    seen = {}
    broad, donors = _choose(panels, dkeys, "learner", seen)
    first, early = _choose(panels, dkeys, "early", seen)
    proof, tables, qcost = _qualify(broad, qrows, read, bounded, digest)
    exact(len(cache) == through, "cross-cell boundary drift")
    return dict(seed=seed, cut=cut, through=through, eligible=len(ranked), panels=panels,
                effort=dict(B=dict(effort), Q=qcost), G=broad, E=first, donors=donors,
                early=early, proof=proof, tables=tables)


def _bucket(tables, key):
    for level, coarse in enumerate(_coarse(key)):
        counts = tables[level].get(coarse)
        if counts and counts[0] >= 4:
            return [level, *counts]
    return [-1, 0, 0, 0]


def commit(block, f, x, models, read, bounded, digest, cost):
    left, right = read(f), read(x)
    key = _prefix(left, 9) + "/" + _prefix(right, 5)
    if _role(block["seed"], key) != "Z":
        return None
    pair = (left, right)
    case = block["panels"].get(key, {}).get("case") or {}
    primary = models.get(f, {}).get("learner")
    unguarded = dict(primary, guard=None) if primary else None
    readings, versions = {}, {}
    for label, program, operand in (("G", block["G"], pair), ("E", block["E"], pair),
                                    ("B", case.get("learner"), pair),
                                    ("U", case.get("unguarded"), pair),
                                    ("P", primary, right), ("X", unguarded, right)):
        state, word = project(program, operand, bounded, cost, "domain_" + label)
        readings[label] = [state, digest(word) if word is not None else None]
        versions[label] = checksum([program["code"], program.get("guard")]) if program else None
    return dict(cut=block["cut"], key=key, versions=checksum(versions), readings=readings,
                bucket=_bucket(block["tables"], key))
