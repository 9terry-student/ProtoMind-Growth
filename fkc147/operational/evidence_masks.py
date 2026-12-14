"""Fit and inspect one prefiltered witness view, without applying the program."""

from collections import Counter

from .formation import checksum, exact
from .transduction import features, guard_domain, locate, token


def _criterion(path, value):
    exact(len(path) <= 4 and all(type(i) is int and i in (0, 1) for i in path)
          and type(value) is int and value >= -2, "invalid witness criterion")


def _charge(cost, **amounts):
    for key in amounts:
        old = cost.get(key, 0)
        exact(type(old) is int and old >= 0, "invalid witness counter")
    for key, amount in amounts.items():
        cost[key] += amount


def train(rows, read, cost):
    """Train exactly one mask on retained rows in physical order."""
    exact(type(rows) is list and 1 <= len(rows) <= 255, "invalid witness row count")
    positive, adverse, undefined = [], [], []
    parts = {"+": positive, "-": adverse, "?": undefined}
    operands, last = set(), -1
    for row in rows:
        exact(type(row) is list and len(row) == 4, "invalid witness row")
        r, x, y, label = row
        exact(all(type(i) is int and i >= 0 for i in (r, x, y))
              and r > last and x not in operands, "invalid witness IDs or order")
        exact(type(label) is str and label in parts, "invalid witness label")
        parts[label].append((r, x, y))
        operands.add(x)
        last = r

    # Materialize only what the native depth-four traversal emits.
    by_operand, used = {}, 0
    for _, x, _, _ in rows:
        block = tuple(features(read(x)))
        exact(1 <= len(block) <= 31 and block[0][0] == (), "invalid witness feature block")
        for path, value in block:
            _criterion(path, value)
        by_operand[x] = block
        used += len(block)

    scratch = Counter()
    fit = guard_domain(positive, adverse + undefined, by_operand.__getitem__, scratch)
    tokens = scratch["tokens_scored"]
    exact(type(tokens) is int and 0 <= tokens <= used, "invalid witness token count")
    guard = None
    if not adverse:
        # Undefined rows alone never switch on the domain restriction.
        mode, support = "all", [r for r, _, _ in positive]
    elif fit is None:
        mode, support = "absent", []
    else:
        (path, value), support = fit
        _criterion(path, value)
        mode, guard = "guard", [list(path), value]
        good = {r for r, _, _ in positive}
        exact(type(support) is list and len(support) >= 2 and tokens > 0
              and all(type(r) is int and r in good for r in support)
              and all(a < b for a, b in zip(support, support[1:])), "invalid witness support")

    sizes = [len(positive), len(adverse), len(undefined)]
    model = dict(mode=mode, guard=guard, evidence=checksum(rows), sizes=sizes,
                 support=[len(support), checksum(support)], used=used, tokens=tokens)
    _charge(cost, train=1, rows=len(rows), slots=31 * len(rows), used=used, tokens=tokens)
    return model


def decision(model, tree, cost):
    """Inspect at most the retained path; absence is not a rejection."""
    exact(type(model) is dict and model.keys() == {
        "mode", "guard", "evidence", "sizes", "support", "used", "tokens"},
        "invalid witness model")
    mode, guard = model["mode"], model["guard"]
    sizes, support = model["sizes"], model["support"]
    used, tokens = model["used"], model["tokens"]
    exact(type(sizes) is list and len(sizes) == 3
          and all(type(n) is int and n >= 0 for n in sizes)
          and type(support) is list and len(support) == 2
          and type(support[0]) is int and 0 <= support[0] <= sizes[0]
          and type(used) is int and type(tokens) is int and 0 <= tokens <= used
          and 1 <= sum(sizes) <= 255 and sum(sizes) <= used <= 31 * sum(sizes),
          "invalid witness sizes")
    for stamp in (model["evidence"], support[1]):
        exact(type(stamp) is str and len(stamp) == 64
              and all(c in "0123456789abcdef" for c in stamp), "invalid witness hash")
    if mode == "guard":
        exact(sizes[1] > 0 and support[0] >= 2 and tokens > 0
              and type(guard) is list and len(guard) == 2
              and type(guard[0]) is list, "invalid witness guard")
        path, value = guard
        _criterion(path, value)
        observed = token(locate(tree, path))
        exact(observed is None or type(observed) is int and observed >= -2,
              "invalid witness observation")
        result = 1 if observed == value else -1
    else:
        exact(guard is None and ((mode == "all" and not sizes[1] and support[0] == sizes[0])
              or (mode == "absent" and sizes[1] and not support[0])), "invalid witness mode")
        result = 1 if mode == "all" else 0
    _charge(cost, decisions=1, test_slots=5, tests=int(mode == "guard"))
    return result
