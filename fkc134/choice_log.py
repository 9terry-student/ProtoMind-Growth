"""Audit the original pre-PUSH slates. No policy, projection or outcome scoring."""
from collections import Counter
from hashlib import sha256
import json


_FIELDS = {"period", "ep", "step", "f", "before", "bank", "cut", "model",
           "ordinary", "tests", "W", "R", "lot", "chosen"}
_COSTS = {"trial_" + slot + suffix for slot in "LX" for suffix in ("_calls", "_weight")}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(n):
    return type(n) is int and n >= 0


def _digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


def _slate(seed, at, ticket, actions, legal, model, first, observed, bill):
    period, ep, f, before, bank, cut = at
    _check(type(ticket) is dict and set(ticket) == {"data", "seal"}, "invalid envelope")
    d = ticket["data"]
    _check(type(d) is dict and set(d) == _FIELDS and ticket["seal"] == _digest(d),
           "invalid probe fields or seal")
    coords = ("period", "ep", "f", "before", "bank", "cut", "step")
    _check(all(_nat(d[k]) for k in coords) and tuple(d[k] for k in coords) == (*at, 7),
           "wrong probe position or frontier")
    signature = _digest([model["code"], model["guard"]])
    n = model["n"]
    _check(d["model"] == signature and _nat(n) and n > 0, "wrong guarded version or weight")
    ordinary = d["ordinary"]
    _check(_nat(ordinary) and 1 <= ordinary <= len(actions), "invalid ordinary PUSH")
    tests = d["tests"]
    _check(type(tests) is list and len(tests) == len(legal), "incomplete probe")
    pool = {"W": [], "R": []}
    by_action = {}
    for a, test in zip(legal, tests, strict=True):
        x = actions[a - 1]
        _check(type(test) is list and len(test) == 5 and _nat(test[0]) and test[0] == a,
               "invalid test or action order")
        _, guarded, bare, word, new = test
        _check(bare in ("available", "missing", "bound") and guarded in (bare, "outside"),
               "invalid trial states")
        if bare == "available":
            _check(type(word) is str and len(word) == 64
                   and all(c in "0123456789abcdef" for c in word), "invalid trial digest")
        else:
            _check(word is None, "non-emission with digest")
        _check(new is (word is not None and first.get(word, bank) >= bank),
               "invalid pre-PUSH novelty")
        # Scope and prediction are fixed for (version, x), but novelty can change.
        reading = guarded, bare, word
        _check(observed.setdefault((signature, x), reading) == reading,
               "inconsistent repeated trial")
        bill["trial_X_calls"] += 1
        bill["trial_X_weight"] += n
        if guarded != "outside":
            bill["trial_L_calls"] += 1
            bill["trial_L_weight"] += n
        if new:
            group = "R" if guarded == "outside" else "W"
            rank = _digest(["F134/order", seed, period, ep, f, x])
            pool[group].append((rank, a))
        by_action[a] = test

    w, r = (min(pool[k])[1] if pool[k] else None for k in "WR")
    lot = None
    if w is not None:
        lot = "WRN"[int(_digest(["F134/lot", seed, period, ep]), 16) % 3]
    chosen = w if lot == "W" else r if lot == "R" and r is not None else ordinary
    _check(all(d[k] is None or _nat(d[k]) for k in ("W", "R")) and _nat(d["chosen"])
           and (d["W"], d["R"], d["lot"], d["chosen"]) == (w, r, lot, chosen),
           "wrong ranking, assignment or PUSH")
    return d, by_action.get(chosen)


def _follow(d, route, x, test, index, events, trace):
    period, ep, f = d["period"], d["ep"], d["f"]
    at = period, ep, 8
    _check(route[7] == d["chosen"], "chosen PUSH not taken")
    if len(route) == 8:
        _check(at not in trace and at not in events, "contact after censored PUSH")
        return
    _check(_nat(route[8]) and route[8] == 0 and at in trace, "missing forced APPLY")
    cached = index.get((f, x), d["before"]) < d["before"]
    item = trace[at]
    _check(item["pair"] == [f, x] and all(map(_nat, item["pair"]))
           and item["mode"] == ("cached" if cached else "measured")
           and (at in events) == (not cached), "wrong contact or cache visibility")
    if cached:
        return
    pre = events[at]["pre"]
    _check(pre["pair"] == [f, x] and all(map(_nat, pre["pair"]))
           and _nat(pre["before"]) and _nat(pre["bank"])
           and pre["before"] == d["before"] and pre["bank"] == d["bank"],
           "wrong measured pair or frontier")
    if test is not None:
        _, guarded, bare, word, new = test
        readings = pre["head"]["readings"]
        expected = [guarded, None, False] if guarded == "outside" else [guarded, word, new]
        for k, want in (("L", expected), ("X", [bare, word, new])):
            _check(readings[k] == want and readings[k][2] is want[2],
                   "trial differs from pre-APPLY reading")


def audit(seed, pages, opportunities, cache, cuts, names, events, trace):
    """Check every inspected ticket in order, including failures to steer."""
    _check(type(seed) is int and len(pages) == 32, "invalid history")
    for t, q in enumerate(pages, 1):
        actions = q["actions"]
        _check(_nat(q["period"]) and q["period"] == t and _nat(q["cut"])
               and q["cut"] == (t - 1) // 4 * 4 and type(q["probes"]) is list
               and len(q["probes"]) <= 64, "invalid page or probe count")
        _check(type(actions) is list and len(actions) <= 38
               and all(_nat(x) and x < len(names) for x in actions)
               and len(set(actions)) == len(actions), "invalid menu")
    # Membership includes NONE rows. An index at or beyond 'before' is invisible.
    index = {}
    for i, (f, x, _) in enumerate(cache):
        _check(_nat(f) and _nat(x) and (f, x) not in index, "invalid physical key")
        index[f, x] = i
    first, observed = {}, {}
    for i, name in enumerate(names):
        first.setdefault(name, i)
    bills = {t: Counter() for t in range(1, 33)}
    used = Counter()
    records = []
    previous, cursor, size = (0, 0), 0, 0
    for t, ep, f, before, bank in opportunities:
        _check(all(map(_nat, (t, ep, f, before, bank))) and 17 <= t <= 24
               and previous < (t, ep) and cursor <= before <= len(cache)
               and size <= bank <= len(names) and f < bank, "invalid opportunity")
        previous, cursor, size = (t, ep), before, bank
        q = pages[t - 1]
        actions, cut = q["actions"], q["cut"]
        _check(1 <= ep <= len(q["turns"]) and all(x < bank for x in actions),
               "unavailable menu or episode")
        route = q["turns"][ep - 1]
        _check(8 <= len(route) <= 9 and _nat(route[7]) and 1 <= route[7] <= len(actions),
               "missing opportunity PUSH")
        if f < 2 or used[t] == 64:
            continue
        model = cuts[cut]["procedures"].get(str(f), {}).get("learner")
        if not model or not model.get("guard"):
            continue
        legal = [a for a, x in enumerate(actions, 1)
                 if x != f and index.get((f, x), before) >= before]
        if len(legal) < 2:
            continue
        _check(used[t] < len(q["probes"]), "missing eligible probe")
        ticket = q["probes"][used[t]]
        at = t, ep, f, before, bank, cut
        d, test = _slate(seed, at, ticket, actions, legal, model, first, observed, bills[t])
        _follow(d, route, actions[d["chosen"] - 1], test, index, events, trace)
        used[t] += 1
        records.append(d)

    for t, q in enumerate(pages, 1):
        _check(used[t] == len(q["probes"]), "extra or misplaced probe")
        cost = q["cost"]
        _check(all(k in _COSTS for k in cost if k.startswith("trial_")), "extra trial cost")
        for k in _COSTS:
            value = cost.get(k, 0)
            _check(_nat(value) and value == bills[t][k], "wrong trial cost: " + k)
    return records
