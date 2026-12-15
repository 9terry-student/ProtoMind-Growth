"""Audit prior accepted and visible outcomes, fixed pairs and actual return prefixes."""
from collections import Counter
from hashlib import sha256
import json


_OFFER = {"period", "ep", "y", "before", "bank", "ordinary", "version", "total",
          "width", "tests", "look", "cue", "R", "B", "target", "lot", "word", "rows"}
_DEBIT = {"ticket", "ep", "step", "ordinary", "chosen"}
_COSTS = {"return_history", "return_scan", "return_visits", "return_pairs",
          "return_L_calls", "return_L_weight", "return_C_calls", "return_C_weight",
          "return_inputs", "return_comparisons", "return_indexed", "return_appointments",
          "return_supported", "return_visible", "return_rank"}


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


def _middle(seed, t, ep, roster, menu, models, prior, old):
    """Fix four receivers before intersecting their eligible inputs on each side."""
    groups = {}
    for h in menu:
        near, far = set(), set()
        for y, (word, _) in roster.items():
            if h >= 2 and h != y and models.get(h) and (h, y) not in prior:
                (far if len(word) == 7 else near).add(y)
        if len(near) >= 4 and len(far) >= 4:
            groups[h] = near, far
    if len(groups) < 4:
        return 0, 0, [], 0

    def anchor_rank(h):
        return h not in old, _digest(["receiver157", seed, t, ep, h]), h

    anchor = min(groups, key=anchor_rank)
    others = sorted((h for h in groups if h != anchor),
                    key=lambda h: (_digest(["others157", seed, t, ep, anchor, h]), h))
    heads = [anchor] + others[:3]
    near = set.intersection(*(groups[h][0] for h in heads))
    far = set.intersection(*(groups[h][1] for h in heads))
    if len(near) < 4 or len(far) < 4:
        return 0, 0, [], 0

    def order(y):
        return _digest(["source157", seed, t, ep, anchor, y]), y

    inputs = sorted(near, key=order)[:4] + sorted(far, key=order)[:4]
    slots = list(zip(heads * 2, inputs, strict=True))
    return len(groups), len(near) + len(far), slots, 4


def _panel(seed, at, roster, menu, models, prior, old):
    """Return total, untruncated width, retained (head, input) slots and near count."""
    t, ep, _, _ = at
    if 25 <= t <= 28:
        return _middle(seed, t, ep, roster, menu, models, prior, old)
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
        return 0, 0, [], 0
    y = best[2]
    heads.sort(key=lambda h: (h not in old, _digest(["head144", seed, t, ep, y, h]), h))
    return total, len(heads), [(h, y) for h in heads[:8]], 0


def _scalar(n):
    return _nat(n) and n < 10**12


def _syntax(word):
    return (type(word) is str and len(word) == 64
            and all(c in "0123456789abcdef" for c in word))


def _reading(triple, channel, model, signature, operand, known, observed, bill):
    state, word, new = triple
    _check(type(state) is str and state in ("available", "bound", "missing", "outside"),
           "invalid return state")
    _check(_syntax(word) if state == "available" else word is None, "wrong syntax digest")
    _check(new is (word is not None and word not in known), "wrong pre-choice novelty")
    n = model["n"]
    _check(_nat(n) and n > 0 and (state != "outside" or bool(model.get("guard"))),
           "invalid receiver weight or guard veto")
    # A repeated reading can lose novelty as the bank grows.
    result = state, word
    _check(observed.setdefault((signature, operand), result) == result,
           "inconsistent repeated return reading")
    if state != "outside":
        bill["return_" + channel + "_calls"] += 1
        bill["return_" + channel + "_weight"] += n


def _origins(accepted, events, roster, names):
    """Validate precisely the P24 origin ledger, including IDs without short paths."""
    _check(isinstance(accepted, dict) and 24 in accepted, "missing P24 ledger")
    origins = accepted[24]
    _check(isinstance(origins, dict), "invalid accepted ledger")
    for z, key in origins.items():
        _check(_scalar(z) and z < len(names) and type(key) is tuple and len(key) == 3
               and all(map(_scalar, key)) and 21 <= key[0] <= 24 and key[1] >= 1
               and key[2] <= 8 and key in events, "invalid accepted coordinates")
        event = events[key]
        pre = event["pre"]
        pair = pre["pair"]
        _check(type(pair) is list and len(pair) == 2 and all(map(_scalar, pair))
               and 2 <= pair[0] < z and pair[1] < z and pair[0] != pair[1],
               "invalid accepted pair")
        for field, coordinate in (("ep", key[1]), ("step", key[2])):
            if field in pre:
                _check(_scalar(pre[field]) and pre[field] == coordinate, "wrong origin step")
        _check(event["status"] == "ANSWER" and event["kind"] == "DIRECT"
               and _scalar(pre["bank"]) and _scalar(event["answer"])
               and pre["bank"] == event["answer"] == z and _syntax(names[z])
               and event["returned"] == names[z], "wrong accepted outcome")
    _check(all(y in origins for y in roster), "missing return source")
    return origins


def _experience(records, origins, events, roster, bill):
    """Freeze appointments, scheduled support and visible support by early length."""
    _check(len(records) <= 256, "too many early tickets")
    bill["return_indexed"] = len(records)
    counts = {k: [0, 0, 0] for k in (3, 5, 7)}
    for d in records:
        h = d["target"]
        if h is None:
            continue
        # An unfinished or unsuccessful appointment still enters the denominator.
        k = len(d["word"])
        row = counts[k]
        row[0] += 1
        bill["return_appointments"] += 1
        z = d["bank"]
        key = d["period"], d["ep"], k + 1
        if origins.get(z) != key:
            continue
        event = events[key]
        chosen = next(test for test in d["tests"] if test[3])
        _check(chosen[0] == h, "wrong early assignment")
        if event["pre"]["pair"] != [h, d["y"]] or event["returned"] != chosen[2]:
            continue
        row[1] += 1
        bill["return_supported"] += 1
        if z in roster:
            row[2] += 1
            bill["return_visible"] += 1
    return {k: tuple(row) for k, row in counts.items()}


def _pair(tests, split, bill):
    """Compare just the four designated pairs, regardless of availability."""
    best = None
    for i in range(split):
        bill["return_comparisons"] += 1
        a, b = tests[i], tests[split + i]
        _check(a[0] == b[0], "mismatched paired receiver")
        if a[3] and b[3]:
            rank = (a[2] == b[2], i)
            if best is None or rank < best:
                best = rank
    return None if best is None else [best[1], split + best[1]]


def _choice(seed, at, head, pair, look, stats, cue, bill):
    """Recompute both rates without floating point or a preference for length."""
    period, ep, before, bank = at
    i, j = pair
    near, k = look[i]
    far, length = look[j]
    payload = [seed, period, ep, head, near, far, before, bank]
    tie = pair[int(_digest(["tie159"] + payload), 16) % 2]
    a, u, v = stats[k]
    d, t, w = stats[length]
    bill["return_rank"] += 2
    if min(a, d) < 3:
        flag = 0
        e = b = tie
    else:
        x, z = v * d - w * a, u * d - t * a
        e = i if x > 0 else j if x < 0 else tie
        b = i if z > 0 else j if z < 0 else tie
        if x == z == 0:
            flag = 1
        elif z == 0:
            flag = 2
        elif x == 0:
            flag = 3
        else:
            flag = 4 if x * z > 0 else 5
    policy = "EI"[int(_digest(["policy159"] + payload), 16) % 2]
    _check(type(cue) is list and len(cue) == 12 and all(map(_scalar, cue[:11]))
           and type(cue[11]) is str and cue == [i, j, a, u, v, d, t, w, e, b, flag, policy],
           "wrong experience counts, nominations or policy")
    return e if policy == "E" else b


def _offer(seed, at, ticket, menu, models, panel, roster, known, observed, bill, names, stats):
    t, ep, before, bank = at
    total, width, slots, split = panel
    d = _open(ticket, _OFFER)
    _check(len(json.dumps(ticket, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                          allow_nan=False)) <= 2249, "oversized return ticket")
    coords = ("period", "ep", "before", "bank", "total", "width")
    _check(all(_scalar(d[k]) for k in coords)
           and tuple(d[k] for k in coords) == (*at, total, width), "wrong panel context")
    _check(_scalar(d["ordinary"]) and 1 <= d["ordinary"] <= len(menu), "invalid stock PUSH")

    tests, look, cue = d["tests"], d["look"], d["cue"]
    _check(type(tests) is list and len(tests) == len(slots), "wrong return slate size")
    expected = [[y, len(roster[y][0])] for h, y in slots] if split else []
    _check(type(look) is list and all(type(row) is list and all(map(_scalar, row))
                                     for row in look) and look == expected, "wrong input slate")
    versions = []
    for h, y in slots:
        signature = _digest([models[h]["code"], models[h].get("guard")])
        versions.append([h, y, signature] if split else [h, signature])
    _check(d["version"] == _digest(versions), "wrong ordered learner versions")
    bill["return_inputs"] += len(slots) if split else 1
    for (h, y), version, test in zip(slots, versions, tests, strict=True):
        _check(type(test) is list and len(test) == 4 and _scalar(test[0]) and test[0] == h,
               "wrong receiver or rank")
        operand = names[y]
        _check(_syntax(operand), "invalid operand syntax digest")
        _reading(test[1:], "L", models[h], version[-1], operand, known, observed, bill)

    # Display the first input unless an assignment selects a specific slot.
    y = slots[0][1]
    choice = None
    lot = None
    if split:
        pair = _pair(tests, split, bill)
        if pair is None:
            _check(cue is None, "unexpected one-sided pairing")
        else:
            i, j = pair
            choice = _choice(seed, at, slots[i][0], pair, look, stats, cue, bill)
            lot = "R" if choice == i else "B"
    else:
        _check(cue is None, "unexpected outer pairing")
        choice = next((i for i, test in enumerate(tests) if test[3]), None)
        if choice is not None:
            lot = "RB"[int(_digest(["lot144", seed, t, ep, y, before, bank]), 16) % 2]

    selected, target, word, rows = None, None, (), ()
    if choice is not None:
        target, y = slots[choice]
        selected = (("L", tests[choice][1:]),)
        word, rows = roster[y]
    _check(_scalar(d["y"]) and d["y"] == y, "wrong selected operand")
    _check(all(d[k] is None or _scalar(d[k]) for k in ("R", "B", "target"))
           and (d["R"], d["B"], d["lot"], d["target"]) == (target, target, lot, target),
           "wrong return proposals, lottery or target")
    for key, want in (("word", word), ("rows", rows)):
        _check(type(d[key]) is list and all(map(_scalar, d[key])) and tuple(d[key]) == want,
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


def audit(seed, pages, opportunities, cache, cuts, names, events, trace, paths, challenged, accepted):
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
                stats = {}
                if t == 25:
                    origins = _origins(accepted, events, roster, names)
                    stats = _experience(records, origins, events, roster, bill)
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
                                     known, observed, bill, names, stats)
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
