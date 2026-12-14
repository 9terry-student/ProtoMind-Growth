"""Independent, one-pass reader for two-step forecast receipts.

Compare only signed observations. A digest identifies an operand for an
equality check; it is never converted back to an unrealized syntax tree.
"""
from collections import Counter, deque, namedtuple
from hashlib import sha256
import json


_LABELS = ("G1", "E1", "P1", "X1", "G2", "E2", "P2", "X2", "SKIP", "HEAD")
_CALLS = ("available", "missing", "bound")
_COSTS = {"twice_" + label + suffix for label in _LABELS for suffix in ("_calls", "_weight")}
_Program = namedtuple("_Program", "signature bare weight")
_LEVELS = ((7, 4), (5, 3), (3, 2), (0, 0))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(n):
    return type(n) is int and n >= 0


def _digest(data):
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


def _versions(model):
    """Keep program identities and weights only, including guard-free identity."""
    if model is None:
        return None, None
    code, n = model["code"], model["n"]
    _check(code and _nat(n) and 1 <= n <= 32, "bad program record")
    bare = _digest([code, None])
    free = _Program(bare, bare, n)
    guard = model.get("guard")
    if guard is None:
        return free, free
    path, tag = guard
    _check(len(path) <= 4 and all(_nat(i) and i <= 1 for i in path)
           and type(tag) is int and tag >= -2, "bad guard")
    return _Program(_digest([code, guard]), bare, n), free


def _programs(block, procedures):
    general, early = (_versions(block[k])[0] for k in ("G", "E"))
    _check(all(not p or p.signature == p.bare for p in (general, early)),
           "guard on broad program")
    memo = {}

    def local(f):
        if f not in memo:
            memo[f] = _versions(procedures.get(str(f), {}).get("learner"))
        return memo[f]

    def slots(f, g):
        return (general, early, *local(f), general, early, *local(g), general, general)

    return slots


def _prefix(tree, width):
    nodes = deque([tree])
    tokens = []
    while nodes and len(tokens) < width:
        node = nodes.popleft()
        if _nat(node):
            tokens.append(str(node))
        else:
            _check(type(node) is tuple and len(node) in (1, 2), "invalid syntax node")
            tokens.append(str(-len(node)))
            nodes.extend(node)
    return ",".join(tokens)


def _coarse(key):
    left, right = (half.split(",") for half in key.split("/"))
    for a, b in _LEVELS:
        yield ",".join(left[:a]) + "/" + ",".join(right[:b])


def _bucket(key, tables):
    for level, group in enumerate(_coarse(key)):
        counts = tables[level].get(group)
        if counts is not None and counts[0] >= 4:
            return [level, *counts]
    return [-1, 0, 0, 0]


def _right_prefix(text):
    """Validate a signed BFS fragment without constructing the missing word."""
    tokens = text.split(",")
    _check(1 <= len(tokens) <= 5, "wrong prospective prefix length")
    pending = 1
    for token in tokens:
        _check(pending > 0, "tokens after tree exhaustion")
        pending -= 1
        if token in ("-1", "-2"):
            pending += 1 if token == "-1" else 2
        else:
            _check(token.isascii() and token.isdecimal() and (token == "0" or token[0] != "0"),
                   "invalid prefix token")
    _check(len(tokens) == 5 or pending == 0, "prematurely truncated prefix")


def _scope(record, key, block):
    role = "DQZ"[int(_digest(["cross-cell", block["seed"], key]), 16) % 3]
    bucket = _bucket(key, block["tables"])
    _check(type(record) is list and record == [key, role, bucket]
           and all(type(n) is int for n in record[2]), "bad scope, role or counts")
    return role


def _scopes(m, block, shapes, names):
    pre = m["pre"]
    note = pre["twice"]
    readings = note["readings"]
    f, x = pre["pair"]
    key = _prefix(shapes[f], 9) + "/" + _prefix(shapes[x], 5)
    role = _scope(note["first"], key, block)
    _check(("domain" in pre) == (role == "Z"), "inconsistent passive coverage")
    if role == "Z":
        domain = pre["domain"]
        _check(domain["cut"] == block["cut"] and domain["key"] == key
               and domain["bucket"] == note["first"][2], "wrong passive scope")
        for k in ("G", "E", "P", "X"):
            _check(readings[k + "1"][:2] == domain["readings"][k], "passive reading drift")
    second = note["second"]
    word = readings["G1"][1]
    if word is None:
        _check(second is None, "second scope without a first word")
        return
    _check(type(second) is list and len(second) == 3 and type(second[0]) is str,
           "missing second scope")
    left, right = second[0].split("/")
    _check(left == _prefix(shapes[pre["g"]], 9), "wrong outer operand prefix")
    _right_prefix(right)
    _scope(second, second[0], block)
    y = m["answer"]
    if word == m["returned"] and y is not None:
        _check(_nat(y) and y < len(names) and names[y] == word
               and right == _prefix(shapes[y], 5), "measured intermediate prefix mismatch")


def _readings(pre, models, names, first, observed, bill):
    note = pre["twice"]
    _check(type(note) is dict and set(note) == {"cut", "versions", "readings", "first", "second"}
           and _nat(note["cut"]) and note["cut"] == pre["review"]
           and type(note["readings"]) is dict and set(note["readings"]) == set(_LABELS),
           "invalid two-step commitment")
    versions = {k: p.signature if p else None for k, p in zip(_LABELS, models, strict=True)}
    _check(note["versions"] == _digest(versions), "wrong program version map")
    readings = note["readings"]
    f, x = pre["pair"]
    left, right, outer = names[f], names[x], names[pre["g"]]
    operands = dict(G1=(left, right), E1=(left, right), P1=right, X1=right,
                    SKIP=(outer, right), HEAD=(outer, left))
    bank = pre["bank"]
    for label, program in zip(_LABELS, models, strict=True):
        slot = readings[label]
        _check(type(slot) is list and len(slot) == 3 and type(slot[2]) is bool,
               "invalid slot structure or novelty flag")
        state, word, novel = slot
        if label.endswith("2"):
            preceding = readings[label[0] + "1"][1]
            if preceding is None:
                _check(slot == ["blocked", None, False], "missing or charged blocked slot")
                continue
            operand = (outer, preceding) if label[0] in ("G", "E") else preceding
        else:
            operand = operands[label]
        _check(state in (*_CALLS, "absent", "outside")
               and (state == "absent") == (program is None), "invalid model state")
        if state == "available":
            _check(type(word) is str and len(word) == 64
                   and all(c in "0123456789abcdef" for c in word), "bad word digest")
        else:
            _check(word is None, "word without an emission")
        _check(novel is (word is not None and first.get(word, bank) >= bank),
               "wrong live-bank novelty")
        if program is None:
            continue
        # Equal observed calls must agree. Novelty is recomputed separately
        # because the bank may have grown between two otherwise equal calls.
        result = state, word
        _check(observed.setdefault((program.signature, operand), result) == result,
               "inconsistent equal program and operand")
        if state == "outside":
            _check(program.signature != program.bare, "unguarded abstention")
            continue
        # A guard that passed did not change the computation. A guard that
        # failed above makes no claim about the guard-free return value.
        _check(observed.setdefault((program.bare, operand), result) == result,
               "inconsistent equal code and operand")
        bill["twice_" + label + "_calls"] += 1
        bill["twice_" + label + "_weight"] += program.weight


def audit(seed, boundary, pages, events, cuts, shapes, names):
    """Return every eligible contact in original order, even on a rowless stop."""
    _check(type(seed) is int and _nat(boundary) and boundary % 4 == 0
           and len(pages) == 8 and len(shapes) == len(names), "bad audit interval")
    first, observed = {}, {}
    for i, name in enumerate(names):
        first.setdefault(name, i)
    for t in (boundary, boundary + 4, boundary + 8):
        _check(cuts[t]["period"] == t and _nat(cuts[t]["through"]), "wrong review")
    previous = None
    checked = last_bank = 0
    records = []
    for i, page in enumerate(pages):
        t = boundary + i + 1
        cut = (t - 1) // 4 * 4
        lo, hi = cuts[cut]["through"], cuts[cut + 4]["through"]
        start = page["rows_before"]
        end = hi if t == cut + 4 else pages[i + 1]["rows_before"]
        _check(page["period"] == t and page["cut"] == cut and _nat(start)
               and lo <= start <= end <= hi and ("domain" in page) == (t == cut + 1),
               "wrong page or interval")
        if t == cut + 1:
            block = page["domain"]
            _check(block["seed"] == seed and block["cut"] == cut and len(block["tables"]) == 4
                   and block["through"] == start == lo, "wrong domain opening")
            programs = _programs(block, cuts[cut]["procedures"])
        bill = Counter()
        frontier = start
        for m in page["decisions"]:
            pre = m["pre"]
            at = t, pre["ep"], pre["step"]
            _check(_nat(at[1]) and at[1] > 0 and _nat(at[2]) and (previous is None or previous < at)
                   and events.get(at) == m and pre["review"] == cut and _digest(pre) == m["seal"],
                   "wrong event order, index, review or seal")
            checked += 1
            previous = at
            bank = pre["bank"]
            f, x = pre["pair"]
            g = pre["g"]
            _check(_nat(bank) and last_bank <= bank <= len(names)
                   and all(_nat(k) and k < bank for k in (f, x))
                   and (g is None or (_nat(g) and g < bank)), "operand outside live bank")
            last_bank = bank
            _check(_nat(pre["before"]) and _nat(m["after"])
                   and frontier <= pre["before"] <= m["after"] <= end,
                   "wrong observation frontier")
            if m["row"] is not None:
                _check(_nat(m["row"]) and pre["before"] <= m["row"] < m["after"],
                       "row outside signed observation interval")
            frontier = m["after"]
            eligible = f >= 2 and f != x and g is not None and g >= 2
            _check(("twice" in pre) == eligible, "missing or extraneous two-step trace")
            if not eligible:
                continue
            _readings(pre, programs(f, g), names, first, observed, bill)
            _scopes(m, block, shapes, names)
            note = pre["twice"]
            records.append(dict(at=list(at), cut=cut, pair=[f, x], g=g, seal=m["seal"],
                                readings=note["readings"], first=note["first"], second=note["second"],
                                versions=note["versions"]))
        _check(all(k in _COSTS for k in page["cost"] if k.startswith("twice_")),
               "unexpected two-step charge")
        for key in _COSTS:
            value = page["cost"].get(key, 0)
            _check(_nat(value) and value == bill[key], "bad projection cost: " + key)
    _check(checked == len(events), "extra event outside current window")
    return records
