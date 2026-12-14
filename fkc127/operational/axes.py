"""Matched panels of observed calls, indexed by either fixed operand.

Changing the index changes only the variable shown to the native learner.
The physical order (f, x) and the measured answer y never change.
"""
from collections import Counter, deque

from .formation import checksum, exact
from .transduction import compile_case
from .forward import project


_WIDTH = 8
_LIMIT = 128


def _qualified(cache):
    # Exclusions do not renumber later physical receipts.
    for row, ((f, x), y) in enumerate(cache.items()):
        if y is not None and f >= 2 and f != x:
            yield row, f, x, y


def fit(seed, cut, cache, read):
    exact(type(seed) is int and type(cut) is int and cut >= 0 and cut % 4 == 0,
          "invalid axes boundary")
    through = len(cache)
    counts = {"H": Counter(), "V": Counter()}
    for _, f, x, _ in _qualified(cache):
        counts["H"][f] += 1
        counts["V"][x] += 1

    eligible = {axis: sum(n >= _WIDTH for n in table.values())
                for axis, table in counts.items()}
    size = min(_LIMIT, eligible["H"], eligible["V"])
    selected = {}
    for axis, table in counts.items():
        keys = (key for key, n in table.items() if n >= _WIDTH)
        ranked = sorted(keys, key=lambda key: (
            -table[key], checksum(["axes", seed, cut, axis, key]), key))
        selected[axis] = {key: deque(maxlen=_WIDTH) for key in ranked[:size]}

    # Keep bounded tails only for selected keys. The variable in V is the
    # original head; there is no query to the reversed application.
    if size:
        for row, f, x, y in _qualified(cache):
            if f in selected["H"]:
                selected["H"][f].append((row, x, y))
            if x in selected["V"]:
                selected["V"][x].append((row, f, y))

    panels, effort = {}, {}
    for axis, tails in selected.items():
        panel = {}
        total = Counter()
        for key, tail in tails.items():
            exact(len(tail) == _WIDTH, "incomplete axes sample")
            examples = tuple((row, read(variable), read(y)) for row, variable, y in tail)
            cost = Counter()
            case = compile_case(examples, None, cost)
            total.update(cost)
            panel[str(key)] = dict(n=counts[axis][key], rows=[r for r, _, _ in tail], case=case)
        panels[axis] = panel
        effort[axis] = dict(total)
    exact(len(cache) == through, "axes boundary drift")
    return dict(cut=cut, through=through, eligible=eligible, panels=panels, effort=effort)


def commit(block, f, x, models, read, bounded, digest, cost):
    h = block["panels"]["H"].get(str(f))
    v = block["panels"]["V"].get(str(x))
    if h is None and v is None:
        return None
    horizontal = h["case"] if h is not None else {}
    vertical = v["case"] if v is not None else {}
    primary = models.get(f, {}).get("learner")
    unguarded = dict(primary, guard=None) if primary is not None else None
    left, right = read(f), read(x)
    readings, signatures = {}, {}
    for key, model, operand in (("V", vertical.get("learner"), left),
                                ("E", vertical.get("early"), left),
                                ("S", vertical.get("single"), left),
                                ("H", horizontal.get("learner"), right),
                                ("G", horizontal.get("early"), right),
                                ("J", horizontal.get("single"), right),
                                ("P", primary, right), ("X", unguarded, right)):
        state, word = project(model, operand, bounded, cost, "axes_" + key)
        readings[key] = [state, digest(word) if word is not None else None]
        signatures[key] = checksum([model["code"], model.get("guard")]) if model else None
    return dict(cut=block["cut"], versions=checksum(signatures), readings=readings)
