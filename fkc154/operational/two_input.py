"""Matched fits on two operands, or either one alone, from the same calls.

The pair is only an input representation. No application is performed here.
"""
from collections import Counter, deque

from .formation import checksum, exact
from .transduction import compile_case
from .forward import project


_WIDTH = 8
_LIMIT = 80
_LEFT = 9
_RIGHT = 5


def _prefix(tree, limit):
    queue = deque([tree])
    tokens = []
    while queue and len(tokens) < limit:
        node = queue.popleft()
        if type(node) is int:
            tokens.append(str(node))
        else:
            exact(type(node) is tuple and len(node) in (1, 2), "invalid input syntax")
            tokens.append(str(-len(node)))
            queue.extend(node)
    return ",".join(tokens)


def _qualified(f, x, y):
    return y is not None and f >= 2 and f != x


def fit(seed, cut, cache, read):
    exact(type(seed) is int and type(cut) is int and cut >= 0 and cut % 4 == 0,
          "invalid two-input boundary")
    through = len(cache)
    sizes = Counter()
    left, right = {}, {}
    for (f, x), y in cache.items():
        if not _qualified(f, x, y):
            continue
        if f not in left:
            left[f] = _prefix(read(f), _LEFT)
        if x not in right:
            right[x] = _prefix(read(x), _RIGHT)
        sizes[left[f] + "/" + right[x]] += 1

    # Count before matching. Rows rejected by either role do not reserve the
    # other operand, and IDs used on opposite sides do not conflict.
    samples = {key: [] for key, n in sizes.items() if n >= _WIDTH}
    for offset, ((f, x), y) in enumerate(reversed(cache.items())):
        if not _qualified(f, x, y):
            continue
        sample = samples.get(left[f] + "/" + right[x])
        if sample is None or len(sample) == _WIDTH:
            continue
        if all(f != prev_f and x != prev_x for _, prev_f, prev_x in sample):
            sample.append((through - 1 - offset, f, x))

    ranked = sorted((key for key, rows in samples.items() if len(rows) == _WIDTH),
                    key=lambda key: (-sizes[key], checksum(["two-input", seed, cut, key]), key))
    panels = {}
    totals = {label: Counter() for label in ("B", "L", "R")}
    for key in ranked[:_LIMIT]:
        # Only now access the measured output syntax. Restore chronology
        # before invoking the native compiler, even for a constant history.
        sample = [(r, read(f), read(x), cache[f, x]) for r, f, x in reversed(samples[key])]
        cases = {}
        for label in totals:
            examples = tuple((r, (a, b) if label == "B" else a if label == "L" else b, read(y))
                             for r, a, b, y in sample)
            cost = Counter()
            cases[label] = compile_case(examples, None, cost)
            totals[label].update(cost)
        panels[key] = dict(n=sizes[key], rows=[r for r, _, _, _ in sample], cases=cases)
    exact(len(cache) == through, "two-input boundary drift")
    return dict(cut=cut, through=through, eligible=len(ranked), panels=panels,
                effort={k: dict(v) for k, v in totals.items()})


def commit(block, f, x, models, read, bounded, digest, cost):
    left, right = read(f), read(x)
    key = _prefix(left, _LEFT) + "/" + _prefix(right, _RIGHT)
    panel = block["panels"].get(key)
    if panel is None:
        return None
    pair = (left, right)
    cases = panel["cases"]
    both = cases["B"]
    primary = models.get(f, {}).get("learner")
    # U is the fitted unrestricted candidate, not B with its guard removed.
    unguarded = dict(primary, guard=None) if primary is not None else None
    readings, versions = {}, {}
    for label, program, operand in (("B", both.get("learner"), pair),
                                    ("E", both.get("early"), pair),
                                    ("S", both.get("single"), pair),
                                    ("U", both.get("unguarded"), pair),
                                    ("L", cases["L"].get("learner"), left),
                                    ("R", cases["R"].get("learner"), right),
                                    ("P", primary, right), ("X", unguarded, right)):
        state, word = project(program, operand, bounded, cost, "dual_" + label)
        readings[label] = [state, digest(word) if word is not None else None]
        versions[label] = checksum([program["code"], program.get("guard")]) if program else None
    return dict(cut=block["cut"], key=key, versions=checksum(versions), readings=readings)
