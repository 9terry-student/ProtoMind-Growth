"""Independent receipt audit for the two-input and one-input forecasts.

Read only historical cell membership, fitted evidence and signed contacts.
No program is induced or applied, and no result is forecast here.
"""
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json


_CHANNELS = ("B", "L", "R")
_LABELS = ("B", "E", "S", "U", "L", "R", "P", "X")
_CALLS = ("available", "missing", "bound")
_COSTS = {"dual_" + label + suffix for label in _LABELS for suffix in ("_calls", "_weight")}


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
    _check(_nat(case["training"]) and case["training"] == k and case["status"] == state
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
        _check(blind.get("guard") is None, "guarded unrestricted fit")
        _version(blind)
        best = min(meta, key=lambda p: (-meta[p][1], meta[p][0], meta[p][5]))
        _check(tuple(blind["pair"]) == best and
               (blind["n"], blind["correct"], blind["wrong"], blind["undefined"])
               == meta[best][:4], "unbound unguarded rank")


def _effort(actual, bill):
    exact = {"distinct_programs", "contested", "PROPOSE", "UNRESOLVED",
             "training_applications", "training_weight", "adverse_predictions", "undefined"}
    _check(set(actual) <= exact | {"pair_trials", "tokens_scored"}
           and all(map(_nat, actual.values())), "unexpected training effort")
    for label in exact:
        _check(actual.get(label, 0) == bill[label], "bad training effort: " + label)
    # Unsuccessful pair inductions and individual guard tests are not logged
    # as programs. Do not manufacture their exact counts by replaying a fit.
    _check(bill["distinct_programs"] <= actual.get("pair_trials", 0) <= bill["max_pairs"],
           "pair effort outside native limits")
    _check(actual.get("tokens_scored", 0) <= bill["token_bound"], "guard effort outside native limits")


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


def _index(shapes):
    left, right = {}, {}

    def cell(f, x):
        if f not in left:
            left[f] = _prefix(shapes[f], 9)
        if x not in right:
            right[x] = _prefix(shapes[x], 5)
        return left[f] + "/" + right[x]

    return cell


def _sample(history, cache):
    """Only accepted rows consume IDs, separately on the left and on the right."""
    heads, arguments, chosen = set(), set(), []
    for r in reversed(history):
        f, x, _ = cache[r]
        if f in heads or x in arguments:
            continue
        heads.add(f)
        arguments.add(x)
        chosen.append(r)
        if len(chosen) == 8:
            return chosen[::-1]
    return None


def _opening(seed, cut, through, block, history, cache):
    _check(set(block) == {"cut", "through", "eligible", "panels", "effort"}
           and _nat(block["cut"]) and block["cut"] == cut
           and _nat(block["through"]) and block["through"] == through,
           "wrong panel frontier")
    eligible = {}
    for key, earlier in history.items():
        if len(earlier) >= 8:
            sample = _sample(earlier, cache)
            if sample is not None:
                eligible[key] = sample
    _check(_nat(block["eligible"]) and block["eligible"] == len(eligible),
           "wrong eligible cell count")
    ranked = sorted(eligible, key=lambda k: (
        -len(history[k]), _digest(["two-input", seed, cut, k]), k))
    selected = sorted(ranked[:80])
    _check(set(block["panels"]) == set(selected), "wrong cell selection")
    _check(set(block["effort"]) == set(_CHANNELS), "wrong effort channels")
    bills = {channel: Counter() for channel in _CHANNELS}
    active, records = {}, []
    for key in selected:
        item = block["panels"][key]
        n, rows = len(history[key]), eligible[key]
        _check(set(item) == {"n", "rows", "cases"} and _nat(item["n"]) and item["n"] == n
               and _ordered(item["rows"]) and list(item["rows"]) == rows,
               "wrong cell population or ordered sample")
        cases = item["cases"]
        _check(set(cases) == set(_CHANNELS), "missing or extra fit")
        for channel in _CHANNELS:
            _trained(cases[channel], rows, cache, bills[channel])
        both = cases["B"]
        model = both["learner"]
        programs = (model, both["early"], both["single"], both["unguarded"],
                    cases["L"]["learner"], cases["R"]["learner"])
        versions = {k: _version(p) for k, p in zip(_LABELS[:6], programs, strict=True)}
        active[key] = programs   # A cell stays active even if every learner is absent.
        records.append(dict(cut=cut, key=key, n=n, rows=rows, versions=versions,
                            pair=list(model["pair"]) if model else [],
                            support=list(model["support"]) if model else []))
    for channel in _CHANNELS:
        _effort(block["effort"][channel], bills[channel])
    # Pair trials depend on the shared ordered targets, not on the input representation.
    _check(len({a.get("pair_trials", 0) for a in block["effort"].values()}) == 1,
           "inconsistent pair effort across channels")
    return records, active


def _contact(note, cut, key, panel, primary, bill):
    _check(set(note) == {"cut", "key", "versions", "readings"}
           and _nat(note["cut"]) and note["cut"] == cut and note["key"] == key
           and set(note["readings"]) == set(_LABELS), "wrong dual contact")
    readings = note["readings"]
    ungated = dict(primary, guard=None) if primary is not None else None
    programs = (*panel, primary, ungated)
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
            bill["dual_" + name + "_calls"] += 1
            bill["dual_" + name + "_weight"] += item["n"]
        statuses[name] = state
    if statuses["P"] != "outside":
        _check(tuple(readings["P"]) == tuple(readings["X"]), "gate contrast drift")
    return statuses


def audit(seed, boundary, pages, events, cache, cuts, shapes):
    """Join each original measurement to the panel already in force at its opening."""
    _check(type(seed) is int and _nat(boundary) and boundary % 4 == 0 and len(pages) == 8,
           "wrong window")
    for t in (boundary, boundary + 4, boundary + 8):
        view = cuts[t]
        _check(view["period"] == t and _nat(view["through"]) and view["through"] <= len(cache),
               "bad review cutoff")
    cell = _index(shapes)
    history = defaultdict(list)
    successful = defaultdict(set)
    inventory, contacts = [], []
    cursor = checked = 0
    previous = None
    for i, page in enumerate(pages):
        t = boundary + i + 1
        cut = (t - 1) // 4 * 4
        lo, hi = cuts[cut]["through"], cuts[cut + 4]["through"]
        _check(page["period"] == t and page["cut"] == cut and _nat(page["rows_before"])
               and lo <= page["rows_before"] <= hi and ("dual" in page) == (t == cut + 1),
               "misplaced page or dual block")
        if t == cut + 1:
            _check(page["rows_before"] == lo and cursor <= lo, "wrong opening frontier")
            for r in range(cursor, lo):
                f, x, output = cache[r]
                _check(_nat(f) and _nat(x) and max(f, x) < len(shapes)
                       and (output is None or _nat(output)), "invalid historical IDs")
                if output is None:
                    continue
                successful[f].add(r)
                if f >= 2 and f != x:
                    history[cell(f, x)].append(r)
            cursor = lo
            primaries = {}
            opened, active = _opening(seed, cut, lo, page["dual"], history, cache)
            inventory.extend(opened)
        bill = Counter()
        frontier = page["rows_before"]
        endrow = hi if t == cut + 4 else pages[i + 1]["rows_before"]
        _check(frontier <= endrow <= hi, "bad page interval")
        for m in page["decisions"]:
            u = m["pre"]
            f, x = u["pair"]
            at = (t, u["ep"], u["step"])
            _check(_nat(f) and _nat(x) and max(f, x) < len(shapes)
                   and _nat(at[1]) and at[1] > 0 and _nat(at[2])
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
                _check(_nat(r) and frontier <= r < endrow and tuple(cache[r][:2]) == (f, x),
                       "measurement outside its interval")
                frontier = r + 1
            if "after" in m:
                _check(_nat(m["after"]) and frontier <= m["after"] <= endrow, "bad post frontier")
                frontier = m["after"]
            # No training exclusions apply to contacts, even on a rowless stop.
            key = cell(f, x)
            _check(("dual" in u) == (key in active), "missing or extraneous dual contact")
            if key not in active:
                continue
            if f not in primaries:
                primary = cuts[cut]["procedures"].get(str(f), {}).get("learner")
                _evidence(primary, successful.get(f, set()), cache)
                primaries[f] = primary
            statuses = _contact(u["dual"], cut, key, active[key], primaries[f], bill)
            contacts.append(dict(at=list(at), cut=cut, f=f, x=x, key=key, statuses=statuses))
        _check(all(k in _COSTS for k in page["cost"] if k.startswith("dual_")),
               "unknown projection charge")
        for key in _COSTS:
            value = page["cost"].get(key, 0)
            _check(_nat(value) and value == bill[key], "bad projection cost: " + key)
    _check(checked == len(events), "extra event outside the current window")
    return {"inventory": inventory, "contacts": contacts}
