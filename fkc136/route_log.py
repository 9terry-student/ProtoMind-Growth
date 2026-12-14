"""Original pre-choice and routed-contact receipts. No policy or forecast replay."""
from collections import Counter
from hashlib import sha256
import json


_PROBE = {"period", "ep", "step", "f", "before", "bank", "cut", "model", "guarded",
          "ordinary", "tests", "W", "B", "lot", "chosen", "next", "total"}
_SECOND = {"ticket", "period", "ep", "step", "f", "u", "ordinary", "chosen", "before", "bank"}
_COSTS = {"trial_pairs", "trial_L_calls", "trial_L_weight", "trial_X_calls", "trial_X_weight"}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(n):
    return type(n) is int and n >= 0


def _digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


def _open(ticket, fields):
    _check(type(ticket) is dict and set(ticket) == {"data", "seal"}, "invalid envelope")
    data = ticket["data"]
    _check(type(data) is dict and set(data) == fields and ticket["seal"] == _digest(data),
           "invalid receipt fields or seal")
    return data


def _routes(f, actions, prior, cache):
    # The order here is by action codes, not operand IDs or physical row numbers.
    menu = set(actions)
    routes = {}
    for a, u in enumerate(actions, 1):
        for b, v in enumerate(actions, 1):
            row = prior.get((u, v))
            if row is None:
                continue
            y = cache[row][2]
            if y is not None and y != f and y not in menu and (f, y) not in prior:
                routes.setdefault(y, (a, b, row))
    return routes


def _probe(seed, at, ticket, routes, width, model, known, observed, bill):
    t, ep, f, before, bank, cut = at
    d = _open(ticket, _PROBE)
    coords = ("period", "ep", "f", "before", "bank", "cut", "step", "total")
    _check(all(_nat(d[k]) for k in coords)
           and tuple(d[k] for k in coords) == (*at, 5, len(routes)), "wrong probe context")
    guard, n = model.get("guard"), model["n"]
    signature = _digest([model["code"], guard])
    _check(d["model"] == signature and d["guarded"] is bool(guard)
           and _nat(n) and n > 0, "invalid version, guard or weight")
    ordinary = d["ordinary"]
    _check(_nat(ordinary) and 1 <= ordinary <= width, "invalid first stock draw")

    def rank(y):
        return _digest(["F135/slate", seed, t, ep, f, y]), y

    ids = sorted(routes, key=rank)[:16]
    tests = d["tests"]
    _check(type(tests) is list and len(tests) == len(ids), "wrong slate size")
    blind, w_target = ids[0], None
    by_target = {}
    for y, test in zip(ids, tests, strict=True):
        a, b, _ = routes[y]
        _check(type(test) is list and len(test) == 7 and all(map(_nat, test[:3]))
               and test[:3] == [y, a, b], "wrong target, rank or first route")
        local, bare, word, new = test[3:]
        _check(bare in ("available", "missing", "bound")
               and (local == bare or (local == "outside" and bool(guard))),
               "invalid projection states")
        if bare == "available":
            _check(type(word) is str and len(word) == 64
                   and all(c in "0123456789abcdef" for c in word), "invalid trial digest")
        else:
            _check(word is None, "non-emission with digest")
        _check(new is (word is not None and word not in known), "wrong pre-choice novelty")
        # Repeated readings may change novelty, not the underlying prediction.
        result = local, bare, word
        _check(observed.setdefault((signature, y), result) == result,
               "inconsistent repeated trial")
        bill["trial_X_calls"] += 1
        bill["trial_X_weight"] += n
        if local != "outside":
            bill["trial_L_calls"] += 1
            bill["trial_L_weight"] += n
        if w_target is None and local == "available" and new:
            w_target = y
        by_target[y] = test

    lot, target = None, None
    chosen, second = ordinary, None
    if w_target is not None:
        lot = "WB"[int(_digest(["F135/lot", seed, t, ep]), 16) % 2]
        target = w_target if lot == "W" else blind
        chosen, second, _ = routes[target]
    _check(_nat(d["B"]) and _nat(d["chosen"])
           and all(d[k] is None or _nat(d[k]) for k in ("W", "next"))
           and (d["W"], d["B"], d["lot"], d["chosen"], d["next"])
           == (w_target, blind, lot, chosen, second), "wrong proposals, lottery or route")
    return d, by_target.get(target)


def _follow(d, seal, test, row, q, route, pos, events, trace):
    t, ep, f = d["period"], d["ep"], d["f"]
    actions = q["actions"]
    y, a, b, local, bare, word, new = test
    u, v = actions[a - 1], actions[b - 1]
    for j in (6, 7, 8):
        if j == 6 or j >= len(route):
            key = t, ep, j
            _check(key not in events and key not in trace, "contact at PUSH or after stop")
    if len(route) == 6:
        return None
    _check(pos < len(q["seconds"]), "missing second receipt")
    k = _open(q["seconds"][pos], _SECOND)
    _check(k["ticket"] == seal and all(_nat(k[z]) for z in _SECOND if z != "ticket")
           and (k["period"], k["ep"], k["step"], k["f"], k["u"], k["before"], k["bank"])
           == (t, ep, 6, f, u, d["before"], d["bank"]) and k["ordinary"] <= len(actions)
           and _nat(route[6]) and route[6] == k["chosen"] == b, "wrong second PUSH")
    if len(route) == 7:
        return k

    at = t, ep, 7
    _check(_nat(route[7]) and route[7] == 0 and at in trace and at not in events,
           "missing cache APPLY or extra event")
    hit = trace[at]
    _check(hit["mode"] == "cached" and hit["pair"] == [u, v] and all(map(_nat, hit["pair"]))
           and _nat(hit["row"]) and hit["row"] == row < d["before"]
           and _nat(hit["answer"]) and hit["answer"] == y, "wrong cached material")
    if len(route) == 8:
        return k

    at = t, ep, 8
    _check(_nat(route[8]) and route[8] == 0 and at in trace and at in events,
           "missing measured APPLY")
    contact, pre = trace[at], events[at]["pre"]
    _check(contact["mode"] == "measured" and contact["pair"] == pre["pair"] == [f, y]
           and all(map(_nat, contact["pair"])) and all(map(_nat, pre["pair"]))
           and _nat(pre["before"]) and _nat(pre["bank"])
           and pre["before"] == d["before"] and pre["bank"] == d["bank"],
           "wrong measurement or frontier")
    readings = pre["head"]["readings"]
    expected = [local, None, False] if local == "outside" else [local, word, new]
    for label, want in (("L", expected), ("X", [bare, word, new])):
        _check(readings[label] == want and readings[label][2] is want[2],
               "selected trial differs from pre-APPLY reading")
    return k


def audit(seed, pages, opportunities, cache, cuts, names, events, trace):
    """Reconcile all scanned opportunities and both receipt streams chronologically."""
    _check(type(seed) is int and len(pages) == 32, "invalid history")
    for t, q in enumerate(pages, 1):
        actions = q["actions"]
        _check(_nat(q["period"]) and q["period"] == t and _nat(q["cut"])
               and q["cut"] == (t - 1) // 4 * 4 and type(q["probes"]) is list
               and type(q["seconds"]) is list and len(q["seconds"]) <= len(q["probes"]) <= 64,
               "invalid page or receipt counts")
        _check(type(actions) is list and 2 <= len(actions) <= 38
               and all(_nat(x) and x < len(names) for x in actions)
               and len(set(actions)) == len(actions), "invalid menu")
    prior, known, observed = {}, set(), {}
    bills = {t: Counter() for t in range(1, 33)}
    used, seconds = Counter(), Counter()
    records = []
    previous, cursor, size = (0, 0), 0, 0
    for t, ep, f, before, bank in opportunities:
        _check(all(map(_nat, (t, ep, f, before, bank))) and 17 <= t <= 24
               and previous < (t, ep) and cursor <= before <= len(cache)
               and size <= bank <= len(names) and f < bank, "invalid opportunity")
        # Grow only the visible prefixes. NONE still blocks a second measurement.
        for i in range(cursor, before):
            u, v, y = cache[i]
            _check(_nat(u) and _nat(v) and max(u, v) < bank and (u, v) not in prior
                   and (y is None or (_nat(y) and y < bank)), "invalid prior physical row")
            prior[u, v] = i
        known.update(names[size:bank])
        previous, cursor, size = (t, ep), before, bank
        q = pages[t - 1]
        actions, cut = q["actions"], q["cut"]
        _check(1 <= ep <= len(q["turns"]) and all(x < bank for x in actions),
               "unavailable menu or episode")
        route = q["turns"][ep - 1]
        _check(6 <= len(route) <= 9 and _nat(route[5]) and 1 <= route[5] <= len(actions)
               and (t, ep, 5) not in events and (t, ep, 5) not in trace, "wrong t5 PUSH")
        if f < 2 or used[t] == 64:
            continue
        model = cuts[cut]["procedures"].get(str(f), {}).get("learner")
        if not model:
            continue
        # A failed scan incurs pair cost, not a probe or quota debit.
        bills[t]["trial_pairs"] += len(actions) ** 2
        routes = _routes(f, actions, prior, cache)
        if len(routes) < 2:
            continue
        _check(used[t] < len(q["probes"]), "missing eligible probe")
        ticket = q["probes"][used[t]]
        at = t, ep, f, before, bank, cut
        d, test = _probe(seed, at, ticket, routes, len(actions), model, known, observed, bills[t])
        _check(route[5] == d["chosen"], "first PUSH not taken")
        second = None
        if test is not None:
            row = routes[test[0]][2]
            second = _follow(d, ticket["seal"], test, row, q, route, seconds[t], events, trace)
            if second is not None:
                seconds[t] += 1
        used[t] += 1
        records.append((d, second))

    for t, q in enumerate(pages, 1):
        _check(used[t] == len(q["probes"]) and seconds[t] == len(q["seconds"]),
               "extra or misplaced receipt")
        cost = q["cost"]
        _check(all(k in _COSTS for k in cost if k.startswith("trial_")), "extra trial cost")
        for k in _COSTS:
            value = cost.get(k, 0)
            _check(_nat(value) and value == bills[t][k], "wrong trial cost: " + k)
    return records
