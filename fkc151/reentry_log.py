"""Audit paired current/prior readings and the prefixes of assigned return routes."""
from collections import Counter
from hashlib import sha256
import json


_OFFER = {"period", "ep", "y", "before", "bank", "ordinary", "version", "total",
          "width", "tests", "R", "B", "target", "lot", "word", "rows"}
_DEBIT = {"ticket", "ep", "step", "ordinary", "chosen"}
_COSTS = {"return_history", "return_scan", "return_visits", "return_pairs",
          "return_L_calls", "return_L_weight", "return_C_calls", "return_C_weight"}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(n):
    return type(n) is int and n >= 0


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                         allow_nan=False)
    return sha256(payload.encode("ascii")).hexdigest()


def _open(ticket, fields):
    _check(type(ticket) is dict and set(ticket) == {"data", "seal"}, "invalid envelope")
    data = ticket["data"]
    _check(type(data) is dict and set(data) == fields and ticket["seal"] == _digest(data),
           "wrong receipt fields or seal")
    return data


def _certificates(paths, menu, opening, size):
    # Only check the format of the current opening roster. No search or qualification.
    for y, path in paths.items():
        _check(_nat(y) and y < size and y not in menu and type(path) is tuple
               and len(path) == 2, "invalid return source")
        word, rows = path
        _check(type(word) is tuple and len(word) in (3, 5, 7)
               and all(_nat(a) and a <= len(menu) for a in word)
               and type(rows) is tuple and len(rows) == word.count(0) == len(word) // 2
               and all(_nat(r) and r < opening for r in rows), "invalid return certificate")
        depth = 0
        for a in word:
            depth += 1 if a else -1
            _check(depth >= 1, "invalid postfix word")


def _contrasts(cuts, b, heads):
    """Check even challenged heads absent from every tested panel."""
    _check(isinstance(heads, (set, frozenset)) and all(map(_nat, heads)),
           "invalid challenged set")
    old = {}
    for h in heads:
        current = cuts[b]["procedures"].get(str(h), {}).get("learner")
        previous = cuts[b - 4]["procedures"].get(str(h), {}).get("learner")
        _check(all(isinstance(m, dict) and _nat(m["n"]) and m["n"] > 0
                   for m in (current, previous)), "missing or invalid challenged learner")
        _check(current["n"] == previous["n"]
               and _digest(current["code"]) == _digest(previous["code"])
               and _digest(current.get("guard")) != _digest(previous.get("guard")),
               "not a guard-only change")
        old[h] = previous
    return old


def _panel(seed, at, roster, menu, models, prior, old):
    """Count feasible operands before selecting one, then order its receivers."""
    t, ep, _, _ = at
    total, best, heads = 0, None, []
    for y in roster:
        eligible = [h for h in menu if h >= 2 and h != y and models.get(h)
                    and (h, y) not in prior]
        if len(eligible) < 2:
            continue
        total += 1
        rank = (not any(h in old for h in eligible), _digest(["operand144", seed, t, ep, y]), y)
        if best is None or rank < best:
            best, heads = rank, eligible
    if best is None:
        return 0, None, []
    y = best[2]
    heads.sort(key=lambda h: (h not in old, _digest(["head144", seed, t, ep, y, h]), h))
    return total, y, heads


def _decode(test, i):
    state = test[i]
    return [state, test[3], test[4]] if state == "available" else [state, None, False]


def _offer(seed, at, ticket, menu, models, panel, roster, known, observed, bill, old):
    t, ep, before, bank = at
    total, y, heads = panel
    d = _open(ticket, _OFFER)
    coords = ("period", "ep", "before", "bank", "y", "total", "width")
    _check(all(_nat(d[k]) for k in coords)
           and tuple(d[k] for k in coords) == (*at, y, total, len(heads)), "wrong panel context")
    _check(_nat(d["ordinary"]) and 1 <= d["ordinary"] <= len(menu), "invalid stock PUSH")

    ranked = heads[:16]
    tests = d["tests"]
    _check(type(tests) is list and len(tests) == len(ranked), "wrong receiver slate size")
    versions, nominees = [], {}
    for h, test in zip(ranked, tests, strict=True):
        _check(type(test) is list and len(test) == 5 and _nat(test[0]) and test[0] == h,
               "wrong receiver or rank")
        _, state_l, state_c, digest, new = test
        states = (state_l, state_c)
        _check(all(s in ("available", "bound", "missing", "outside") for s in states)
               and (state_l == state_c or (h in old and "outside" in states)),
               "incompatible current and control states")
        if "available" in states:
            _check(type(digest) is str and len(digest) == 64
                   and all(c in "0123456789abcdef" for c in digest), "invalid syntax digest")
        else:
            _check(digest is None, "unexpected syntax digest")
        _check(new is (digest is not None and digest not in known), "wrong pre-choice novelty")

        # Both readings are billed independently, even for identical programs.
        # A shared digest belongs only to the channels which actually emitted.
        version = [h]
        for label, model, state in (("L", models[h], state_l),
                                    ("C", old.get(h, models[h]), state_c)):
            guard, n = model.get("guard"), model["n"]
            _check(_nat(n) and n > 0 and (state != "outside" or bool(guard)),
                   "invalid receiver weight or guard veto")
            signature = _digest([model["code"], guard])
            version.append(signature)
            result = state, digest if state == "available" else None
            _check(observed.setdefault((signature, y), result) == result,
                   "inconsistent repeated return reading")
            if state != "outside":
                bill["return_" + label + "_calls"] += 1
                bill["return_" + label + "_weight"] += n
            if new and state == "available":
                nominees.setdefault(label, test)
        versions.append(version)

    _check(d["version"] == _digest(versions), "wrong ordered learner versions")
    r = nominees["L"][0] if "L" in nominees else None
    b = nominees["C"][0] if "C" in nominees else None
    selected, target, lot, word, rows = None, None, None, (), ()
    if r is not None and b is not None:
        if r != b:
            earlier = next(iter(nominees.values()))
            _check(earlier[0] in old and "outside" in earlier[1:3], "invalid proposal split")
        lot = "RB"[int(_digest(["lot144", seed, t, ep, y, before, bank]), 16) % 2]
        chosen = nominees["L" if lot == "R" else "C"]
        target = chosen[0]
        control = "O" if target in old else "L"
        selected = (("L", _decode(chosen, 1)), (control, _decode(chosen, 2)))
        word, rows = roster[y]
    _check(all(d[k] is None or _nat(d[k]) for k in ("R", "B", "target"))
           and (d["R"], d["B"], d["lot"], d["target"]) == (r, b, lot, target),
           "wrong return proposals, lottery or target")
    for key, want in (("word", word), ("rows", rows)):
        _check(type(d[key]) is list and all(map(_nat, d[key])) and tuple(d[key]) == want,
               "wrong return path")
    return d, selected


def _legal(a, depth, remaining, width):
    return _nat(a) and (depth >= 2 if a == 0 else a <= width and depth + 1 <= remaining)


def _target(key, pair, d, selected, events, trace):
    _check(key in trace and key in events, "missing target measurement")
    item, pre = trace[key], events[key]["pre"]
    _check(item["mode"] == "measured" and item["pair"] == pre["pair"] == pair
           and all(map(_nat, item["pair"])) and all(map(_nat, pre["pair"]))
           and _nat(pre["before"]) and pre["before"] == d["before"]
           and _nat(pre["bank"]) and pre["bank"] == d["bank"], "wrong target frontier")
    for k, value in (("ep", key[1]), ("step", key[2])):
        if k in pre:
            _check(_nat(pre[k]) and pre[k] == value, "wrong measured position")
    readings = pre["head"]["readings"]
    for channel, expected in selected:
        reading = readings[channel]
        _check(reading == expected and reading[2] is expected[2], "wrong target " + channel)


def _prefix(d, seal, selected, menu, turn, debits, pos, cache, events, trace):
    t, ep, h = d["period"], d["ep"], d["target"]
    # The head PUSH is selected and billed too. Its opcode is not the head ID.
    route = [menu.index(h) + 1] + d["word"] + [0]
    stack, count = [], 0
    for step, code in enumerate(route):
        if step >= len(turn):
            break
        key = t, ep, step
        _check(pos < len(debits), "missing debit")
        z = _open(debits[pos], _DEBIT)
        pos += 1
        _check(z["ticket"] == seal and _nat(z["ep"]) and _nat(z["step"])
               and (z["ep"], z["step"]) == (ep, step), "wrong debit position")
        _check(_legal(z["ordinary"], len(stack), 9 - step, len(menu))
               and (step != 0 or z["ordinary"] == d["ordinary"])
               and _legal(z["chosen"], len(stack), 9 - step, len(menu))
               and _nat(turn[step]) and turn[step] == z["chosen"] == code,
               "wrong or illegal routed action")
        if step > len(d["word"]):
            _target(key, stack, d, selected, events, trace)
            break
        if code:
            _check(key not in events and key not in trace, "contact at PUSH")
            stack.append(menu[code - 1])
        else:
            _check(len(stack) >= 3 and key in trace and key not in events,
                   "missing path hit or extra measurement")
            row = d["rows"][count]
            count += 1
            u, v, y = cache[row]
            hit = trace[key]
            _check(stack[-2:] == [u, v] and _nat(y) and hit["mode"] == "cached"
                   and hit["pair"] == [u, v] and all(map(_nat, hit["pair"]))
                   and _nat(hit["row"]) and hit["row"] == row < d["before"]
                   and _nat(hit["answer"]) and hit["answer"] == y, "wrong physical path hit")
            stack[-2:] = [y]
        if step == len(d["word"]):
            _check(stack == [h, d["y"]] and count == len(d["rows"]),
                   "path failed to recover target")
    for step in range(len(turn), 9):
        _check((t, ep, step) not in trace and (t, ep, step) not in events,
               "contact beyond the executed prefix")
    return pos


def audit(seed, pages, opportunities, cache, cuts, names, events, trace, paths, challenged):
    """Keep every inspected ticket in order, whether or not a target was assigned."""
    _check(_nat(seed) and len(pages) == 32, "invalid history")
    _check(isinstance(paths, dict) and set(paths) == {20, 24, 28} and all(map(_nat, paths)),
           "wrong opening maps")
    _check(isinstance(challenged, dict) and set(challenged) == set(paths)
           and all(map(_nat, challenged)), "wrong challenge cuts")
    opening = 0
    prior, known, observed = set(), set(), {}
    cursor = size = seen = 0
    records = []
    for t, q in enumerate(pages, 1):
        returns, debits = q["returns"], q["debits"]
        _check(_nat(q["period"]) and q["period"] == t and type(returns) is list
               and type(debits) is list and len(returns) <= 64, "invalid page or quota")
        used = pos = 0
        bill = Counter()
        if 21 <= t <= 32:
            b = (t - 1) // 4 * 4
            roster = paths[b]
            menu = q["actions"]
            _check(type(menu) is list and 2 <= len(menu) <= 38
                   and all(_nat(x) and x < len(names) for x in menu)
                   and len(set(menu)) == len(menu), "invalid stock menu")
            if t == b + 1:
                # Refresh the roster, not the cache, novelty or consistency history.
                start = q["rows_before"]
                _check(_nat(start) and max(opening, cursor) <= start <= len(cache),
                       "wrong opening row frontier")
                opening = start
                _certificates(roster, menu, opening, len(names))
                old = _contrasts(cuts, b, challenged[b])
                bill["return_scan"] = 3 * opening
                bill["return_history"] = sum(len(p["decisions"]) for p in pages[b - 4:b])
            high = max(roster, default=-1)
            models = {}
            if roster and q["turns"]:
                cases = cuts[b]["procedures"]
                models = {h: cases.get(str(h), {}).get("learner") for h in menu if h >= 2}
            for ep, turn in enumerate(q["turns"], 1):
                _check(type(turn) is list and 1 <= len(turn) <= 9, "invalid episode length")
                _check(seen < len(opportunities), "missing t0 opportunity")
                at = opportunities[seen]
                seen += 1
                _check(len(at) == 4 and all(map(_nat, at)) and (at[0], at[1]) == (t, ep),
                       "wrong t0 order")
                _, _, before, bank = at
                _check(opening <= before <= len(cache) and cursor <= before
                       and size <= bank <= len(names) and max(high, max(menu)) < bank,
                       "wrong t0 frontier")
                _check(_nat(turn[0]) and 1 <= turn[0] <= len(menu)
                       and (t, ep, 0) not in trace and (t, ep, 0) not in events,
                       "invalid opening PUSH")
                # Extend only the visible prefixes. Even NONE occupies a cache key.
                for i in range(cursor, before):
                    u, v, y = cache[i]
                    _check(_nat(u) and _nat(v) and max(u, v) < bank and (u, v) not in prior
                           and (y is None or (_nat(y) and y < bank)), "invalid prior row")
                    prior.add((u, v))
                known.update(names[size:bank])
                cursor, size = before, bank
                if used == 64:
                    continue
                bill["return_visits"] += len(roster)
                bill["return_pairs"] += len(roster) * len(menu)
                panel = _panel(seed, at, roster, menu, models, prior, old)
                if not panel[0]:
                    continue
                _check(used < len(returns), "missing return ticket")
                ticket = returns[used]
                used += 1
                d, selected = _offer(seed, at, ticket, menu, models, panel, roster,
                                     known, observed, bill, old)
                if selected is not None:
                    pos = _prefix(d, ticket["seal"], selected, menu, turn, debits,
                                  pos, cache, events, trace)
                else:
                    _check(turn[0] == d["ordinary"], "unexpected change to stock draw")
                records.append(d)

        _check(used == len(returns) and pos == len(debits), "extra or misplaced receipt")
        cost = q["cost"]
        _check(all(k in _COSTS for k in cost if k.startswith("return_")), "extra return cost")
        for k in _COSTS:
            value = cost.get(k, 0)
            _check(_nat(value) and value == bill[k], "wrong return cost: " + k)
    _check(seen == len(opportunities), "extra t0 opportunity")
    return records
