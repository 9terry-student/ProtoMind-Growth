"""Audit two recorded omission views against their visible rows and measured inputs."""
from collections import Counter
from hashlib import sha256
import json


_CUTS = (20, 24, 28)
_PARTITIONS = (("positive", "+"), ("adverse", "-"), ("undefined", "?"))
_FIELDS = {"mode", "guard", "evidence", "sizes", "support", "used", "tokens"}
_CHARGES = {"mask_" + view + "_" + key for view in "AB"
            for key in ("train", "rows", "slots", "used", "tokens",
                        "decisions", "test_slots", "tests")}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(v):
    return type(v) is int and v >= 0


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                     allow_nan=False)
    return sha256(raw.encode("ascii")).hexdigest()


def _rows(cuts, b, h, error, good, cache, end, size):
    case = cuts[b]["procedures"][str(h)]
    current = case["learner"]
    prior = cuts[b - 4]["procedures"][str(h)]["learner"]
    _check(case["status"] == "REVISE"
           and all(_nat(m["n"]) and m["n"] > 0 for m in (current, prior))
           and current["n"] == prior["n"]
           and _digest(current["code"]) == _digest(prior["code"])
           and _digest(current.get("guard")) != _digest(prior.get("guard")),
           "not a guard-only revision")
    objections = case["incumbent_objections"]
    _check(type(objections) is list and all(map(_nat, objections)) and error in objections,
           "unacknowledged error")

    labels, operands = {}, set()
    for key, label in _PARTITIONS:
        indices = current[key]
        _check(type(indices) is list and len(indices) <= 256, "invalid partition")
        last = -1
        for r in indices:
            _check(_nat(r) and last < r < end and r not in labels, "invalid witness row")
            last = r
            labels[r] = label
    _check(2 <= len(labels) <= 256 and labels.get(error) == "-" and labels.get(good) == "+",
           "wrong omission pair or population")
    rows = []
    for r in sorted(labels):
        item = cache[r]
        _check(type(item) is list and len(item) == 3
               and all(_nat(v) and v < size for v in item), "invalid cache triple")
        f, x, y = item
        _check(f == h and x not in operands and (r not in (error, good) or x != h),
               "wrong receiver, duplicate input or self witness")
        operands.add(x)
        rows.append([r, x, y, labels[r]])
    return rows


def _token(node):
    if _nat(node):
        return node
    _check(type(node) in (tuple, list) and len(node) in (1, 2), "invalid syntax node")
    return -len(node)


def _count(tree):
    # Count just the occupied positions of a depth-four feature block.
    level, used = [tree], 0
    for depth in range(5):
        following = []
        for node in level:
            used += 1
            if _token(node) < 0 and depth < 4:
                following.extend(node)
        level = following
    return used


def _matches(tree, guard):
    path, token = guard
    node = tree
    for i in path:
        if _token(node) >= 0 or i >= len(node):
            return False
        node = node[i]
    return _token(node) == token


def _model(model, rows, shapes, prefix, bill):
    """Verify the supplied criterion, not whether another one could be found."""
    _check(type(model) is dict and set(model) == _FIELDS, "wrong mask fields")
    mode, guard = model["mode"], model["guard"]
    sizes = [sum(row[3] == label for row in rows) for _, label in _PARTITIONS]
    _check(type(model["sizes"]) is list and all(map(_nat, model["sizes"]))
           and model["sizes"] == sizes and model["evidence"] == _digest(rows),
           "wrong retained examples")
    _check(mode in ("all", "guard", "absent") and (mode == "all") == (sizes[1] == 0),
           "wrong view mode")
    if mode == "guard":
        _check(type(guard) is list and len(guard) == 2 and type(guard[0]) is list
               and len(guard[0]) <= 4 and all(_nat(i) and i <= 1 for i in guard[0])
               and type(guard[1]) is int and guard[1] >= -2, "invalid guard")
    else:
        _check(guard is None, "unexpected guard")

    used, accepted, answers = 0, [], set()
    for r, x, y, label in rows:
        tree = shapes[x]
        used += _count(tree)
        if mode == "all" and label == "+":
            accepted.append(r)
        elif mode == "guard" and _matches(tree, guard):
            _check(label == "+", "guard admits negative or undefined evidence")
            accepted.append(r)
            answers.add(y)
    _check(mode != "guard" or len(answers) >= 2, "insufficient positive answer diversity")
    support = model["support"]
    _check(type(support) is list and len(support) == 2 and _nat(support[0])
           and support == [len(accepted), _digest(accepted)], "wrong support")
    tokens = model["tokens"]
    _check(_nat(model["used"]) and model["used"] == used and _nat(tokens)
           and tokens <= used and (mode != "guard" or tokens > 0), "wrong mask work")
    for key, value in (("train", 1), ("rows", len(rows)), ("slots", 31 * len(rows)),
                       ("used", used), ("tokens", tokens)):
        bill[prefix + key] += value
    return mode, guard


def _opening(seed, page, cuts, b, panel, cache, shapes, bill):
    ticket = page["witness"]
    _check(type(ticket) is dict and set(ticket) == {"data", "seal"}, "invalid witness envelope")
    data = ticket["data"]
    _check(type(data) is dict and set(data) == {"cut", "seed", "models"}
           and _nat(data["cut"]) and data["cut"] == b
           and _nat(data["seed"]) and data["seed"] == seed
           and ticket["seal"] == _digest(data), "wrong witness commitment")
    models = data["models"]
    _check(type(panel) is list and type(models) is list and len(models) == len(panel) <= 4,
           "wrong witness panel size")
    active = {}
    last = 1
    for key, entry in zip(panel, models, strict=True):
        _check(type(key) is list and len(key) == 4 and all(map(_nat, key[:3]))
               and type(key[3]) is bool and last < key[0] < len(shapes),
               "wrong witness coordinates or order")
        _check(type(entry) is list and len(entry) == 6 and all(map(_nat, entry[:3]))
               and type(entry[3]) is bool and entry[:4] == key, "wrong model alignment")
        h, error, good, _ = key
        last = h
        rows = _rows(cuts, b, h, error, good, cache, page["rows_before"], len(shapes))
        # A retains the objection. B retains the matched positive.
        active[h] = tuple(_model(model, [r for r in rows if r[0] != skip], shapes, prefix, bill)
                          for model, skip, prefix in ((entry[4], good, "mask_A_"),
                                                      (entry[5], error, "mask_B_")))
    return active


def _decision(view, tree, prefix, bill):
    mode, guard = view
    bill[prefix + "decisions"] += 1
    bill[prefix + "test_slots"] += 5
    if mode == "guard":
        bill[prefix + "tests"] += 1
        return 1 if _matches(tree, guard) else -1
    return 1 if mode == "all" else 0


def _audit(seed, pages, cuts, panels, cache, shapes):
    _check(_nat(seed) and len(pages) == 32 and isinstance(panels, dict)
           and set(panels) == set(_CUTS) and all(map(_nat, panels)), "invalid audit inputs")
    active, records = {}, {}
    end = 0
    for t, page in enumerate(pages, 1):
        _check(_nat(page["period"]) and page["period"] == t
               and _nat(page["rows_before"]) and end <= page["rows_before"] <= len(cache),
               "wrong page frontier")
        end = page["rows_before"]
        bill = Counter()
        b = t - 1
        _check(("witness" in page) == (b in _CUTS), "misplaced or missing witness block")
        if b in _CUTS:
            active = _opening(seed, page, cuts, b, panels[b], cache, shapes, bill)
        last = (0, 0)
        for event in page["decisions"]:
            pre = event["pre"]
            ep, step = pre["ep"], pre["step"]
            _check(_nat(ep) and _nat(step) and ep >= 1 and last < (ep, step),
                   "invalid measurement order")
            last = ep, step
            pair = pre["pair"]
            _check(type(pair) is list and len(pair) == 2
                   and all(_nat(v) and v < len(shapes) for v in pair), "invalid measured pair")
            h, x = pair
            eligible = h in active and h != x
            _check(("om" in pre) == eligible, "misplaced or missing omission code")
            if not eligible:
                continue
            code = pre["om"]
            _check("head" in pre and _nat(code) and code <= 8, "missing head or invalid code")
            first, second = active[h]
            a = _decision(first, shapes[x], "mask_A_", bill)
            z = _decision(second, shapes[x], "mask_B_", bill)
            _check(code == 3 * (a + 1) + (z + 1), "wrong shadow decisions")
            records[t, ep, step] = (h, x, a, z)

        cost = page["cost"]
        _check(isinstance(cost, dict) and all(k in _CHARGES for k in cost if k.startswith("mask_")),
               "unknown mask charge")
        for k in _CHARGES:
            value = cost.get(k, 0)
            _check(_nat(value) and value == bill[k], "wrong charge: " + k)
    return records


def audit(seed, pages, cuts, panels, cache, shapes):
    """Return only enrolled measured contacts. Do not decode any head or inspect outcomes."""
    try:
        return _audit(seed, pages, cuts, panels, cache, shapes)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError("malformed omission ledger") from exc
