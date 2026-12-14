"""Independent receipt arithmetic for the passive residual fits and readings.

Only the two opening prefixes supply training evidence. This module never
fits, projects, reconstructs a selector or scores a prediction as a result.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json


_ARMS = ("A", "B", "C")
_LABELS = _ARMS + ("P", "X", "R", "E", "S")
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
    limit = min(16, k * (k - 1) // 2)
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


def _opening(seed, cut, block, review, history, cache):
    _check(set(block) == {"cut", "through", "heads", "effort"} and block["cut"] == cut
           and block["through"] == review["through"] and set(block["effort"]) == set(_ARMS),
           "bad residual opening")
    expected = {}
    for head, case in review["procedures"].items():
        f = int(head)
        primary = case["learner"]
        if f < 2 or not primary or not primary.get("guard"):
            continue
        adverse = primary["adverse"]
        _check(_ordered(adverse) and set(adverse) <= set(history.get(f, ())),
               "adverse evidence outside successful prefix")
        if _diverse(adverse, cache):
            _check(head == str(f), "noncanonical head")
            expected[f] = case
    _check(set(block["heads"]) == {str(f) for f in expected}, "residual eligibility mismatch")
    bills = {label: Counter() for label in _ARMS}
    records, active = [], {}
    for f in sorted(expected):
        case = expected[f]
        primary = case["learner"]
        rows = history[f]
        full = set(rows)
        _evidence(primary, full, cache)
        _evidence(case["rival"], full, cache)
        _baselines(case, rows, full, cache)
        note = block["heads"][str(f)]
        _check(set(note) == {"base", "source", "trained"}
               and set(note["source"]) == set(note["trained"]) == set(_ARMS)
               and note["base"] == _version(primary), "bad head binding")

        # Hash the paid historical row IDs, never their outcomes. No redraw
        # and no restriction on overlap with the adverse set.
        adverse = list(primary["adverse"])
        k = len(adverse)
        blind = sorted(rows, key=lambda r: (_digest(["sample", seed, cut, f, r]), r))[:k]
        samples = {"A": adverse, "B": sorted(blind), "C": rows[-k:]}
        programs, pairs, support = {}, {}, {}
        for label, sample in samples.items():
            source = note["source"][label]
            _check(_ordered(source) and list(source) == sample, "wrong historical sample")
            model = _trained(note["trained"][label], sample, cache, bills[label])
            programs[label] = model
            pairs[label] = list(model["pair"]) if model else []
            support[label] = list(model["support"]) if model else []
        programs.update(P=primary, X=dict(primary, guard=None), R=case["rival"],
                        E=case["early"], S=case["single"])
        versions = {label: _version(item) for label, item in programs.items()}
        _check(versions["P"] != versions["X"], "missing gate contrast")
        overlap = {label: len(set(adverse).intersection(samples[label])) for label in ("B", "C")}
        records.append(dict(cut=cut, f=f, k=k, base=note["base"], overlap=overlap,
                            versions=versions, pairs=pairs, support=support))
        active[f] = (programs, versions)
    for label in _ARMS:
        _effort(block["effort"][label], bills[label])
    return records, active


def _contact(note, cut, programs, versions, bill):
    _check(set(note) == {"cut", "base", "readings"} and note["cut"] == cut
           and note["base"] == versions["P"] and set(note["readings"]) == set(_LABELS),
           "wrong residual contact")
    readings = note["readings"]
    statuses = {}
    for label in _LABELS:
        item = programs[label]
        state, word, version = readings[label]
        _check(version == versions[label] and state in (*_CALLS, "outside", "absent")
               and (state == "absent") == (item is None), "invalid model reading")
        if state == "outside":
            _check(item.get("guard"), "unguarded abstention")
        if state == "available":
            _check(type(word) is str and len(word) == 64 and
                   all(c in "0123456789abcdef" for c in word), "invalid projected digest")
        else:
            _check(word is None, "non-vote with a word")
        if state in _CALLS:
            bill["residual_" + label + "_calls"] += 1
            bill["residual_" + label + "_weight"] += item["n"]
        statuses[label] = state
    if statuses["P"] != "outside":
        _check(tuple(readings["P"][:2]) == tuple(readings["X"][:2]), "gate contrast drift")
    return statuses


def audit(seed, boundary, pages, events, cache, cuts):
    """Bind signed contacts to the in-force review and its sealed samples."""
    _check(_nat(boundary) and boundary % 4 == 0 and len(pages) == 8, "wrong window")
    for t in (boundary, boundary + 4, boundary + 8):
        view = cuts[t]
        _check(view["period"] == t and _nat(view["through"]) and view["through"] <= len(cache),
               "bad review cutoff")
    history = defaultdict(list)
    inventory, contacts = [], []
    cursor = checked = 0
    previous = None
    for i, page in enumerate(pages):
        t = boundary + i + 1
        cut = (t - 1) // 4 * 4
        lo, hi = cuts[cut]["through"], cuts[cut + 4]["through"]
        _check(page["period"] == t and page["cut"] == cut and lo <= page["rows_before"] <= hi
               and ("residual" in page) == (t == cut + 1), "misplaced page or residual block")
        if t == cut + 1:
            _check(page["rows_before"] == lo and cursor <= lo, "wrong opening frontier")
            for r in range(cursor, lo):
                f, _, output = cache[r]
                if output is not None:
                    history[f].append(r)
            cursor = lo
            opened, active = _opening(seed, cut, page["residual"], cuts[cut], history, cache)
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
            _check(("residual" in u) == (f in active), "missing or extraneous residual")
            if f not in active:
                continue
            programs, versions = active[f]
            statuses = _contact(u["residual"], cut, programs, versions, bill)
            contacts.append(dict(at=list(at), cut=cut, f=f,
                                 outside=statuses["P"] == "outside", statuses=statuses))
        for label in _LABELS:
            for suffix in ("_calls", "_weight"):
                key = "residual_" + label + suffix
                value = page["cost"].get(key, 0)
                _check(_nat(value) and value == bill[key], "bad projection cost: " + key)
    _check(checked == len(events), "extra event outside the current window")
    return {"inventory": inventory, "contacts": contacts}
