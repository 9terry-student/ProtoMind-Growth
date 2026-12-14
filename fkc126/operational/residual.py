"""Equal-size fits on observed errors and two same-head comparison samples.

Only the supplied, closed review history enters training. Readouts are made
for the one selected argument and never enter a decision or the example set.
"""
from collections import Counter

from .formation import checksum, exact
from .transduction import compile_case
from .forward import project


def _identity(model):
    if model is None:
        return None
    return checksum([model["code"], model.get("guard")])


def fit(seed, cut, cache, models, read):
    exact(type(cut) is int and cut >= 0 and cut % 4 == 0, "invalid residual cut")
    through = len(cache)
    history = {}
    for f, case in models.items():
        incumbent = case["learner"]
        if f >= 2 and incumbent is not None and incumbent.get("guard") is not None:
            history[f] = {}

    # Enumerate before filtering: even unanswered rows occupy physical IDs.
    for row, ((f, x), y) in enumerate(cache.items()):
        if f in history and y is not None:
            exact(type(x) is int and x >= 0 and type(y) is int and y >= 0,
                  "invalid residual evidence")
            history[f][row] = (x, y)

    heads = {}
    effort = {key: Counter() for key in ("A", "B", "C")}
    for f in sorted(history):
        measured = history[f]
        primary = models[f]["learner"]
        adverse = primary["adverse"]
        exact(all(type(r) is int and 0 <= r < through and r in measured for r in adverse)
              and len(adverse) == len(set(adverse)), "unbound residual row")
        if len({measured[r][1] for r in adverse}) < 2:
            continue

        # Ranking is blind to the answers. Restore chronological order before
        # each fit, including comparisons that overlap the adverse sample.
        k = len(adverse)
        rows = list(measured)
        blind = sorted(rows, key=lambda r: (checksum(["sample", seed, cut, f, r]), r))
        source = dict(A=sorted(adverse), B=sorted(blind[:k]), C=rows[-k:])
        trained = {}
        for key, sample in source.items():
            examples = tuple((r, read(measured[r][0]), read(measured[r][1])) for r in sample)
            cost = Counter()
            trained[key] = compile_case(examples, None, cost)
            effort[key].update(cost)
        heads[str(f)] = dict(base=_identity(primary), source=source, trained=trained)
    exact(len(cache) == through, "residual boundary drift")
    return dict(cut=cut, through=through, heads=heads,
                effort={k: dict(total) for k, total in effort.items()})


def commit(block, f, x, models, bounded, digest, cost):
    entry = block["heads"].get(str(f))
    if entry is None:
        return None
    case = models[f]
    primary = case["learner"]
    exact(primary is not None and primary.get("guard") is not None
          and _identity(primary) == entry["base"], "stale residual incumbent")
    programs = {key: entry["trained"][key]["learner"] for key in ("A", "B", "C")}
    programs.update(P=primary, X=dict(primary, guard=None), R=case.get("rival"),
                    E=case.get("early"), S=case.get("single"))
    readings = {}
    for key, program in programs.items():
        state, word = project(program, x, bounded, cost, "residual_" + key)
        readings[key] = [state, digest(word) if word is not None else None, _identity(program)]
    return dict(cut=block["cut"], base=entry["base"], readings=readings)
