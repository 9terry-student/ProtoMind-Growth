"""Duration and reuse of signed revisions, from the observation ledger only.

A contact belongs to the version active *before* its period's review. The
following review can supply a support label, never an earlier forecast.
"""
from collections import Counter
from hashlib import sha256
import json


_ALTERNATIVES = ("early", "single", "rival")
_LABELS = ("curr", "old") + _ALTERNATIVES
_CHARGED = ("available", "bound", "missing")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _nat(value):
    return type(value) is int and value >= 0


def _digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                     separators=(",", ":")).encode("ascii")
    return sha256(raw).hexdigest()


def _identity(item):
    return None if item is None else _digest([item["code"], item.get("guard")])


def _models(origin, current, displaced):
    models = {"curr": current["learner"], "old": displaced,
              **{key: current[key] for key in _ALTERNATIVES}}
    versions = {}
    for key, item in models.items():
        if item is None:
            versions[key] = (None, 0, False)
        else:
            _require(_nat(item["n"]) and item["n"] > 0, "invalid recorded size")
            versions[key] = (_identity(item), item["n"], bool(item.get("guard")))
    _require(versions["curr"][0] == origin["new"] and versions["old"][0] == origin["old"],
             "displaced or active version drift")
    return versions


def _check(pre, origin, versions, cost):
    note = pre["contrast"]
    _require(type(note) is dict and set(note) == {"origin", "through", "rows", "readings"},
             "bad contrast receipt")
    _require(_nat(note["origin"]) and note["origin"] == origin["origin"]
             and _nat(note["through"]) and note["through"] == origin["through"] == pre["review"],
             "stale contrast period")
    _require(type(note["rows"]) is list and all(map(_nat, note["rows"]))
             and note["rows"] == origin["rows"], "wrong objection rows")
    readings = note["readings"]
    _require(set(readings) == set(_LABELS), "incomplete readings")
    cost["contrast_observed"] += 1
    for name in _LABELS:
        state, word, version = readings[name]
        expected, weight, guarded = versions[name]
        _require(version == expected and (state == "absent") == (expected is None),
                 "inconsistent model identity or absence")
        _require(state in (*_CHARGED, "absent", "outside")
                 and (state != "outside" or guarded), "invalid projection state")
        if state == "available":
            _require(type(word) is str and len(word) == 64
                     and all(c in "0123456789abcdef" for c in word), "bad word digest")
        else:
            _require(word is None, "non-vote with a word")
        if state in _CHARGED:
            cost["contrast_" + name + "_calls"] += 1
            cost["contrast_" + name + "_weight"] += weight
    a = pre.get("assembly")
    if a is not None:
        _require(tuple(a[:2]) == tuple(readings["curr"][:2]), "assembly disagreement")
    if "echo" in pre:
        # The previous cut in echo.before need not be the displaced version.
        for name in _ALTERNATIVES:
            _require(tuple(pre["echo"][name]) == tuple(readings[name]), "echo disagreement")


def _prices(page, cost):
    for key in ("contrast_observed", *(f"contrast_{k}_{s}" for k in _LABELS
                                      for s in ("calls", "weight"))):
        charged = page["cost"].get(key, 0)
        _require(_nat(charged) and charged == cost[key], "bad price: " + key)


def _birth(R, f, prior, case, direct):
    old, new = prior.get("learner"), case["learner"]
    _require(old is not None and new is not None, "revision without both learners")
    old_id, new_id = _identity(old), _identity(new)
    _require(old_id != new_id, "unchanged version called a revision")
    objections = case["incumbent_objections"]
    _require(all(map(_nat, objections)) and len(set(objections)) == len(objections),
             "invalid or repeated objection")
    rows = sorted(r for r in objections if direct.get(r) == f)
    if not rows:
        return None
    support, adverse = set(new["support"]), set(new["adverse"])
    _require(not support.intersection(adverse), "conflicting recorded roles")
    return dict(origin=R, f=f, rows=rows,
                support=[r for r in rows if r in support],
                adverse=[r for r in rows if r in adverse],
                old=old_id, new=new_id, code_change=_digest(old["code"]) != _digest(new["code"]),
                through=R, retired=None)


def audit(past, pages, events, cache, boundary):
    """Return all qualifying (origin, head) cases and only current contacts."""
    _require(_nat(boundary) and boundary >= 8 and boundary % 4 == 0
             and len(past["pages"]) == len(pages) == 8, "wrong inquiry window")
    start = boundary - 8
    history = [*past["pages"], *pages]
    first = past["header"]["frontier"]
    _require(first["period"] == start and _nat(first["through"]), "wrong prior frontier")
    cuts = {start: first}
    for t, page in enumerate(history, start + 1):
        _require(page["period"] == t and ("review" in page) == (t % 4 == 0),
                 "off-cycle page")
        if t % 4 == 0:
            review = page["review"]
            _require(review["period"] == t and _nat(review["through"])
                     and cuts[t - 4]["through"] <= review["through"] <= len(cache),
                     "invalid review boundary")
            cuts[t] = review

    cases, contacts, active = [], [], {}
    previous = None
    checked = 0
    for offset in range(0, len(history), 4):
        cut = start + offset
        R = cut + 4
        before, after = cuts[cut], cuts[R]
        now, following = before["procedures"], after["procedures"]
        # Inspect following membership only to label next_support. Do not
        # advance or retire any origin before processing the last period.
        views = {}
        for f, origin in active.items():
            h = str(f)
            _require(origin["through"] == cut and origin["retired"] is None,
                     "interrupted version history")
            old = cuts[origin["origin"] - 4]["procedures"][h]["learner"]
            versions = _models(origin, now[h], old)
            keep = following[h]["status"] == "MAINTAIN"
            if keep:
                model = following[h]["learner"]
                _require(_identity(model) == origin["new"], "false maintenance")
                supported = set(model["support"])
            else:
                supported = set()
            arguments = {cache[r][1] for r in origin["rows"]}
            views[f] = (versions, arguments, supported)

        direct = {}
        last_row = before["through"] - 1
        for page in history[offset:offset + 4]:
            t = page["period"]
            cost = Counter()
            for m in page["decisions"]:
                u = m["pre"]
                f, x = u["pair"]
                at = (t, u["ep"], u["step"])
                _require(_nat(f) and _nat(x) and _nat(u["ep"]) and u["ep"] > 0
                         and _nat(u["step"]) and u["review"] == cut
                         and (previous is None or previous < at), "out-of-order contact")
                previous = at
                _require(m["seal"] == _digest(u), "broken measurement commitment")
                answered = m["status"] == "ANSWER"
                row = m["row"]
                if answered:
                    _require(_nat(row) and last_row < row < after["through"]
                             and _nat(m["answer"]) and cache[row] == [f, x, m["answer"]],
                             "bad answer or physical chronology")
                    last_row = row
                    if m["kind"] == "DIRECT":
                        direct[row] = f
                if t <= boundary:
                    continue
                _require(at in events and events[at] == m, "wrong current event binding")
                checked += 1
                _require(("contrast" in u) == (f in active), "missing or extraneous contrast")
                if f not in active:
                    continue
                origin = active[f]
                versions, arguments, supported = views[f]
                _check(u, origin, versions, cost)
                birth = origin["origin"]
                contacts.append(dict(at=list(at), origin=birth, f=f, cut=cut,
                                     held=cut >= birth + 4,
                                     distinct=x != f and x not in arguments,
                                     next_support=answered and row in supported))
            if t > boundary:
                _prices(page, cost)

        # Version identity, not support size, controls continuity. A change
        # closes the former case even if its old code later reappears.
        survivors = {}
        for f, origin in active.items():
            if following[str(f)]["status"] == "MAINTAIN":
                origin["through"] = R
                survivors[f] = origin
            else:
                origin["retired"] = R
        births = []
        for h, case in following.items():
            f = int(h)
            if f < 2 or case["status"] != "REVISE":
                continue
            origin = _birth(R, f, now.get(h, {}), case, direct)
            if origin is not None:
                _require(f not in survivors, "multiple live origins")
                survivors[f] = origin
                births.append(origin)
        cases.extend(sorted(births, key=lambda a: a["f"]))
        active = survivors
    _require(checked == len(events), "extra measurement outside current pages")
    return {"cases": cases, "contacts": contacts}
