"""Passive audit of two equal-sized, oppositely indexed forecast panels.

Axes change the conditioning key, never the recorded physical call. No
forecast, fit, alternative action or outcome score is calculated here.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json


_AXES = ("H", "V")
_LABELS = ("V", "E", "S", "H", "G", "J", "P", "X")
_CALLS = ("available", "missing", "bound")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(n):
    return type(n) is int and n >= 0


def _digest(data):
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


def _version(item):
    if item is None:
        return None
    _check(item["code"] and _nat(item["n"]) and 1 <= item["n"] <= 32,
           "invalid program receipt")
    guard = item.get("guard")
    if guard is not None:
        path, tag = guard
        _check(len(path) <= 4 and all(_nat(i) and i <= 1 for i in path)
               and type(tag) is int and tag >= -2, "invalid guard")
    return _digest([item["code"], guard])


def _ordered(rows):
    return (isinstance(rows, (list, tuple)) and all(map(_nat, rows))
            and all(a < b for a, b in zip(rows, rows[1:])))


def _diverse(rows, cache):
    return len({cache[r][2] for r in rows}) >= 2


def _pair(pair, scope, cache):
    _check(_ordered(pair) and len(pair) == 2 and set(pair) <= scope
           and _diverse(pair, cache), "bad pair provenance")


def _evidence(item, scope, cache):
    """Positive, adverse and undefined partition the *recorded* fit scope."""
    if item is None:
        return
    for key in ("positive", "adverse", "undefined", "support"):
        _check(_ordered(item[key]), "unordered fitted rows")
    pos, bad, missing = (set(item[k]) for k in ("positive", "adverse", "undefined"))
    _check(pos | bad | missing == scope and len(pos) + len(bad) + len(missing) == len(scope),
           "bad fitted row partition")
    _pair(item["pair"], pos, cache)
    support = set(item["support"])
    _check(support <= pos and _diverse(support, cache), "bad fitted support")
    _check(bool(item.get("guard")) == bool(bad) and (bad or support == pos),
           "inconsistent support or guard")
    # A generating pair need not fall inside the final guard.


def _baselines(case, rows, scope, cache):
    early, single = case["early"], case["single"]
    if early is not None:
        _version(early)
        _pair(early["pair"], scope, cache)
        _check(early["pair"][0] == rows[0] and early.get("guard") is None, "bad early pair")
    if single is not None:
        _version(single)
        _check(list(single["pair"]) == [rows[0]] and single.get("guard") is None,
               "bad singleton")


def _trained(case, rows, cache, bill):
    """Audit the stored candidate table, including work on unretained fits."""
    k = len(rows)
    scope = set(rows)
    winner, rival = case["learner"], case["rival"]
    state = "UNRESOLVED" if winner is None else "PROPOSE"
    _check(case["training"] == k and case["status"] == state
           and not case["incumbent_objections"], "unexpected prior or sample size")
    _baselines(case, rows, scope, cache)
    trace = case["assessed"]
    limit = 16 if _diverse(rows, cache) else 0
    _check(len(trace) <= limit, "too many assessed programs")
    bill["max_pairs"] += limit
    bill["distinct_programs"] += len(trace)
    bill["contested"] += int(rival is not None)
    bill[state] += 1
    meta = {}
    sizes = []
    for rank, (pair, n, pos, bad, missing, eligible) in enumerate(trace):
        _pair(pair, scope, cache)
        key = tuple(pair)
        _check(key not in meta and all(map(_nat, (n, pos, bad, missing, eligible)))
               and 1 <= n <= 32 and 2 <= pos <= k and pos + bad + missing == k
               and (eligible == 0 or 2 <= eligible <= pos)
               and (bad or eligible == pos), "incoherent assessment")
        meta[key] = (n, pos, bad, missing, eligible, rank)
        if eligible:
            sizes.append(eligible)
        if bad:
            bill["token_bound"] += 31 * pos  # At most 1+2+4+8+16 observed feature positions.
        bill["training_applications"] += k
        bill["training_weight"] += n * k
        bill["adverse_predictions"] += bad
        bill["undefined"] += missing
    sizes.sort(reverse=True)
    _check(bool(sizes) == (winner is not None) and (len(sizes) > 1) == (rival is not None),
           "missing or spurious retained program")
    previous_rank = None
    for index, item in enumerate((winner, rival)):
        if item is None:
            continue
        _version(item)
        _evidence(item, scope, cache)
        pair = tuple(item["pair"])
        _check(pair in meta, "unassessed retained program")
        n, pos, bad, missing, eligible, rank = meta[pair]
        _check((n, pos, bad, missing, eligible) == (item["n"], len(item["positive"]),
               len(item["adverse"]), len(item["undefined"]), len(item["support"]))
               and eligible == sizes[index], "rank metadata drift")
        g = item.get("guard")
        ordering = (-eligible, n + (2 + len(g[0]) if g else 0), rank)
        if previous_rank is not None:
            _check(previous_rank < ordering and _digest(winner["code"]) != _digest(item["code"]),
                   "invalid rival order")
        previous_rank = ordering
    early = case["early"]
    if early is not None:
        _check(trace and tuple(early["pair"]) == tuple(trace[0][0])
               and early["n"] == trace[0][1], "unbound early program")
    blind = case["unguarded"]
    _check((blind is not None) == bool(trace), "missing unguarded metadata")
    if blind is not None:
        _version(blind)
        best = min(meta, key=lambda p: (-meta[p][1], meta[p][0], meta[p][5]))
        _check(tuple(blind["pair"]) == best and
               (blind["n"], blind["correct"], blind["wrong"], blind["undefined"])
               == meta[best][:4], "unbound unguarded rank")
    return winner


def _effort(actual, bill):
    _check(all(map(_nat, actual.values())), "negative training effort")
    for label in ("distinct_programs", "contested", "PROPOSE", "UNRESOLVED",
                  "training_applications", "training_weight", "adverse_predictions", "undefined"):
        _check(actual.get(label, 0) == bill[label], "bad training effort: " + label)
    # Unsuccessful pair inductions and individual guard tests are not logged
    # as programs. Do not manufacture their exact counts by replaying a fit.
    _check(bill["distinct_programs"] <= actual.get("pair_trials", 0) <= bill["max_pairs"],
           "pair effort outside native limits")
    _check(actual.get("tokens_scored", 0) <= bill["token_bound"], "guard effort outside native limits")


def _opening(seed, cut, through, block, history, cache):
    _check(set(block) == {"cut", "through", "eligible", "panels", "effort"}
           and block["cut"] == cut and block["through"] == through, "wrong panel frontier")
    for field in ("eligible", "panels", "effort"):
        _check(set(block[field]) == set(_AXES), "missing or extra axis")
    ranking = {}
    for axis in _AXES:
        groups = history[axis]
        eligible = [key for key, rows in groups.items() if len(rows) >= 8]
        count = block["eligible"][axis]
        _check(_nat(count) and count == len(eligible), "wrong eligible key count")
        ranking[axis] = sorted(eligible, key=lambda key: (
            -len(groups[key]), _digest(["axes", seed, cut, axis, key]), key))
    limit = min(128, len(ranking["H"]), len(ranking["V"]))
    active = {axis: {} for axis in _AXES}
    records = []
    for axis in _AXES:
        panel = block["panels"][axis]
        keys = sorted(ranking[axis][:limit])
        _check(set(panel) == {str(key) for key in keys}, "panel selection mismatch")
        bill = Counter()
        for key in keys:
            earlier = history[axis][key]
            rows = earlier[-8:]
            item = panel[str(key)]
            _check(set(item) == {"n", "rows", "case"} and _nat(item["n"])
                   and item["n"] == len(earlier) and _ordered(item["rows"])
                   and list(item["rows"]) == rows, "wrong latest sample")
            case = item["case"]
            model = _trained(case, rows, cache, bill)
            programs = (model, case["early"], case["single"])
            names = ("H", "G", "J") if axis == "H" else ("V", "E", "S")
            versions = {name: _version(p) for name, p in zip(names, programs, strict=True)}
            # Selection remains active even if all three readings abstain.
            active[axis][key] = programs
            records.append(dict(cut=cut, axis=axis, key=key, n=len(earlier), rows=rows,
                                versions=versions, pair=list(model["pair"]) if model else [],
                                support=list(model["support"]) if model else []))
        _effort(block["effort"][axis], bill)
    return records, active


def _contact(note, cut, horizontal, vertical, primary, bill):
    _check(set(note) == {"cut", "versions", "readings"} and note["cut"] == cut
           and set(note["readings"]) == set(_LABELS), "wrong axes contact")
    readings = note["readings"]
    ungated = dict(primary, guard=None) if primary is not None else None
    programs = (*vertical, *horizontal, primary, ungated)
    versions = {name: _version(p) for name, p in zip(_LABELS, programs, strict=True)}
    _check(note["versions"] == _digest(versions), "joint signature mismatch")
    statuses = {}
    for name, item in zip(_LABELS, programs, strict=True):
        state, word = readings[name]
        _check(state in (*_CALLS, "outside", "absent") and (state == "absent") == (item is None),
               "invalid model reading")
        if state == "outside":
            _check(item.get("guard"), "unguarded abstention")
        if state == "available":
            _check(type(word) is str and len(word) == 64 and
                   all(c in "0123456789abcdef" for c in word), "invalid projected digest")
        else:
            _check(word is None, "non-vote with a word")
        if state in _CALLS:
            bill["axes_" + name + "_calls"] += 1
            bill["axes_" + name + "_weight"] += item["n"]
        statuses[name] = state
    if statuses["P"] != "outside":
        _check(tuple(readings["P"]) == tuple(readings["X"]), "gate contrast drift")
    return statuses


def audit(seed, boundary, pages, events, cache, cuts):
    """Bind signed contacts to the in-force review and its sealed samples."""
    _check(_nat(boundary) and boundary % 4 == 0 and len(pages) == 8, "wrong window")
    for t in (boundary, boundary + 4, boundary + 8):
        view = cuts[t]
        _check(view["period"] == t and _nat(view["through"]) and view["through"] <= len(cache),
               "bad review cutoff")
    history = {axis: defaultdict(list) for axis in _AXES}
    successful = defaultdict(set)
    inventory, contacts = [], []
    cursor = checked = 0
    previous = None
    for i, page in enumerate(pages):
        t = boundary + i + 1
        cut = (t - 1) // 4 * 4
        lo, hi = cuts[cut]["through"], cuts[cut + 4]["through"]
        _check(page["period"] == t and page["cut"] == cut and lo <= page["rows_before"] <= hi
               and ("axes" in page) == (t == cut + 1), "misplaced page or axes block")
        if t == cut + 1:
            _check(page["rows_before"] == lo and cursor <= lo, "wrong opening frontier")
            for r in range(cursor, lo):
                f, x, output = cache[r]
                _check(_nat(f) and _nat(x) and (output is None or _nat(output)),
                       "invalid historical IDs")
                if output is None:
                    continue
                successful[f].add(r)
                if f >= 2 and f != x:
                    history["H"][f].append(r)
                    history["V"][x].append(r)
            cursor = lo
            primaries = {}
            opened, active = _opening(seed, cut, lo, page["axes"], history, cache)
            inventory.extend(opened)
        bill = Counter()
        frontier = page["rows_before"]
        endrow = hi if t == cut + 4 else pages[i + 1]["rows_before"]
        _check(frontier <= endrow <= hi, "bad page interval")
        for m in page["decisions"]:
            u = m["pre"]
            f, x = u["pair"]
            at = (t, u["ep"], u["step"])
            _check(_nat(f) and _nat(x) and _nat(at[1]) and at[1] > 0 and _nat(at[2])
                   and (previous is None or previous < at) and u["review"] == cut
                   and at in events and events[at] == m and _digest(u) == m["seal"],
                   "bad measurement or signature")
            previous = at
            checked += 1
            _check(_nat(u["before"]) and frontier <= u["before"] <= endrow,
                   "bad pre-observation frontier")
            frontier = u["before"]
            r = m["row"]
            if r is not None:
                _check(_nat(r) and frontier <= r < endrow and cache[r][:2] == [f, x],
                       "measurement outside its interval")
                frontier = r + 1
            h, v = f in active["H"], x in active["V"]
            _check(("axes" in u) == (h or v), "missing or extraneous axes contact")
            if not (h or v):
                continue
            # The full-history primary is keyed by the actual head, including
            # when only the vertical key is selected or the call is a self-call.
            if f not in primaries:
                primary = cuts[cut]["procedures"].get(str(f), {}).get("learner")
                _evidence(primary, successful.get(f, set()), cache)
                primaries[f] = primary
            horizontal = active["H"].get(f, (None, None, None))
            vertical = active["V"].get(x, (None, None, None))
            statuses = _contact(u["axes"], cut, horizontal, vertical, primaries[f], bill)
            contacts.append(dict(at=list(at), cut=cut, f=f, x=x, h=h, v=v, statuses=statuses))
        for label in _LABELS:
            for suffix in ("_calls", "_weight"):
                key = "axes_" + label + suffix
                value = page["cost"].get(key, 0)
                _check(_nat(value) and value == bill[key], "bad projection cost: " + key)
    _check(checked == len(events), "extra event outside the current window")
    return {"inventory": inventory, "contacts": contacts}
