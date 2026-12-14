"""Training-row membership and subsequent use in logged FKC-130 decisions.

Only selected physical responses contribute anchors. A row role is not a
causal attribution. A shared review/head has one record, not two trials.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json


_LOTS = ("A", "C")
_ENDPOINTS = ("revision", "later", "increment", "correction")
_OTHERS = ("early", "single", "rival")
_FIELDS = ("pair", "support", "positive", "adverse", "undefined")
_BREAKDOWN = (
    "assignments", "applied", "contact_rows", "opportunities", "shared_contact",
    "hit", "wrong", "prior_objection", "maintain", "withdraw", "changed",
    "unsupported", "support", "pair", "objection_adverse", "objection_to_support",
    "shared_revision", "terminal", "window", "no_distinct_application",
    "exposed", "direct", "fresh", "forecast_on_fresh",
    "increment_concrete", "increment_abstention", "other_match",
    "others_all_missed", "others_partial_abstention", "others_all_abstained",
)


def _identity(model):
    if model is None:
        return None
    data = json.dumps([model["code"], model.get("guard")], sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(data.encode("ascii")).hexdigest()


def _word(value):
    assert type(value) is str and len(value) == 64
    assert all(c in "0123456789abcdef" for c in value)


def _row(note, cut, cuts, events, fresh, desc):
    """Bind one already paid receipt to the actual event and active version."""
    at = tuple(note["at"])
    t, ep, j = at
    m = events[at]
    u = m["pre"]
    row = m["row"]
    assert cut < t <= cut + 4 and (u["review"], u["ep"], u["step"]) == (cut, ep, j)
    assert note["receipt"] == desc(m) and note["pair"] == u["pair"]
    assert note["status"] == m["status"] == "ANSWER" and note["direct"] is True
    assert note["kind"] == m["kind"] == "DIRECT" and note["fresh"] is fresh(m)
    assert type(row) is int and row == note["row"] == u["before"] == m["after"] - 1
    assert cuts[cut]["through"] <= row < cuts[cut + 4]["through"]
    assert note["answer"] == m["answer"] and 0 <= m["answer"] <= u["bank"]
    assert note["returned"] == m["returned"]
    a = u["assembly"]
    assert a == note["assembly"] and a[0] == "available"
    _word(a[1])
    _word(m["returned"])
    learner = cuts[cut]["procedures"][str(u["pair"][0])]["learner"]
    assert learner and note["program"]["signature"] == _identity(learner)
    return m


def _change(old, case):
    current = case["learner"]
    if current is None:
        assert case["status"] == "WITHDRAW"
        return []
    changed = [field for field in ("code", "guard") if current[field] != old[field]]
    assert case["status"] == ("REVISE" if changed else "MAINTAIN")
    return changed


def _anchor(entry, cuts, events, fresh, desc):
    lot = entry["chosen"]
    cut = entry["cut"]
    R = cut + 4
    source, observation = entry["source_event"], entry["measurement"]
    prior = _row(source, cut, cuts, events, fresh, desc)
    m = _row(observation, cut, cuts, events, fresh, desc)
    t, ep, j = observation["at"]
    f, x = m["pre"]["pair"]
    assert entry["slot"] == [t, ep] == [entry["t"], entry["ep"]]
    assert entry["step"] == j and source["at"][:2] == [t, ep - 1]
    assert source["fresh"] and prior["row"] < m["row"] and prior["answer"] == x
    assert prior["pre"]["assembly"][1] == prior["returned"]
    assert entry["strict_source"] and entry["direct"] and entry["root"] == [f, x]
    committed = entry["options"][lot]
    assert committed["f"] == f and committed["program"] == observation["program"]["signature"]
    predicted = m["pre"]["assembly"][1]
    assert entry["predicted"] == committed["forecast"] == predicted
    actual = m["returned"]
    hit = predicted == actual
    assert entry["actual"] == actual and entry["hit"] is hit
    case = cuts[R]["procedures"][str(f)]
    model = case["learner"]
    r = m["row"]
    objection = r in case["incumbent_objections"]
    assert objection == (not hit)
    # A generating pair can be outside the guard. Positive alone is not
    # credited. Withdrawal has no active membership, not a negative label.
    members = None
    roles = []
    if model is not None:
        members = [k for k in _FIELDS if r in model[k]]
        assert sum(k in members for k in ("positive", "adverse", "undefined")) == 1
        roles = [k for k in ("pair", "support") if k in members]
        assert not roles or "positive" in members
        if objection and "adverse" in members and case["status"] == "REVISE":
            roles.append("objection_adverse")
    credited = case["status"] == "REVISE" and bool(roles)
    return (R, f), dict(lot=lot, at=[t, ep, j], source_row=prior["row"], row=r,
                        pair=[f, x], answer=m["answer"], old_answer=m["answer"] < m["pre"]["bank"],
                        fresh=observation["fresh"], predicted=predicted, actual=actual, hit=hit,
                        prior_objection=objection, members=members, roles=roles, credited=credited)


def _classify(echo, models, signatures, actual):
    # Concrete comparisons and non-votes remain distinguishable. No control
    # is evaluated here, including a control that made no prediction.
    assert set(echo) == set(signatures)
    result = {}
    for k, (state, word, signature) in echo.items():
        assert state in ("available", "absent", "outside", "missing", "bound")
        assert signature == signatures[k] and (state == "absent") == (signature is None)
        if state == "outside":
            assert models[k].get("guard")
        if state == "available":
            _word(word)
            result[k] = "match" if word == actual else "different"
        else:
            assert word is None
            result[k] = state
    return result


def _following(R, f, rows, selected, old, case, cuts, fresh, desc):
    excluded = {a["pair"][1] for a in rows if a["credited"]}
    controls = {"before": old, **{name: case[name] for name in _OTHERS}}
    signatures = {name: _identity(model) for name, model in controls.items()}
    seen = dict(selected=0, direct=0, fresh=0, forecast_on_fresh=0)
    evidence = []
    for at, m in sorted(selected, key=lambda z: z[0]):
        u = m["pre"]
        head, x = u["pair"]
        assert u["review"] == R and head == f and R < at[0] <= R + 4
        assert tuple(at[1:]) == (u["ep"], u["step"])
        if x in excluded:
            continue
        seen["selected"] += 1
        direct = m["status"] == "ANSWER" and m["kind"] == "DIRECT"
        seen["direct"] += int(direct)
        observed = fresh(m)
        seen["fresh"] += int(observed)
        a = u["assembly"]
        if not a or a[0] != "available" or a[2] is not True:
            continue
        _word(a[1])
        test = _classify(u["echo"], controls, signatures, m["returned"])
        if not observed:
            continue
        seen["forecast_on_fresh"] += 1
        assert direct and cuts[R]["through"] <= m["row"] < cuts[R + 4]["through"]
        if a[1] != m["returned"]:
            continue
        alternatives = [test[k] for k in _OTHERS]
        votes = alternatives.count("different")
        if "match" in alternatives:
            contrast = "other_match"
        elif votes == 3:
            contrast = "others_all_missed"
        elif votes:
            contrast = "others_partial_abstention"
        else:
            contrast = "others_all_abstained"
        evidence.append(dict(at=list(at), receipt=desc(m), word=m["returned"],
                             controls=test, contrast=contrast, increment=test["before"] != "match"))
    return seen, evidence


def audit_revision(register, cuts, events, fresh, desc, end):
    """One credit per (review, secondary head) in each attributed lot."""
    if not __debug__:
        raise RuntimeError("receipt checks require assertions")
    totals = {lot: Counter(dict.fromkeys(_ENDPOINTS + _BREAKDOWN, 0)) for lot in _LOTS}
    grouped = defaultdict(dict)
    for entry in register["episodes"]:
        lot = entry["lot"]
        if lot not in _LOTS:
            continue
        assert entry["chosen"] == lot
        totals[lot]["assignments"] += 1
        if not entry["applied"]:
            continue
        totals[lot]["applied"] += 1
        assert entry["contact"] is (entry["strict_source"] and entry["direct"])
        if not entry["contact"]:
            continue
        assert entry["cut"] in (end - 8, end - 4)
        key, anchor = _anchor(entry, cuts, events, fresh, desc)
        recorded = grouped[key].setdefault(anchor["row"], anchor)
        assert recorded == anchor

    # Index only the realized next-window measurements. Never import a prior
    # trajectory or select a new argument as an opportunity.
    following = defaultdict(list)
    for at, m in events.items():
        u = m["pre"]
        key = (u["review"], u["pair"][0])
        if key in grouped and key[0] < end:
            following[key].append((at, m))

    records = []
    for (R, f), by_row in sorted(grouped.items()):
        rows = [by_row[r] for r in sorted(by_row)]
        assert all(a["at"] < b["at"] for a, b in zip(rows, rows[1:]))
        old = cuts[R - 4]["procedures"][str(f)]["learner"]
        case = cuts[R]["procedures"][str(f)]
        status = case["status"]
        changed = _change(old, case)
        lots = sorted({a["lot"] for a in rows})
        credited = sorted({a["lot"] for a in rows if a["credited"]})
        seen, later = None, []
        if not credited:
            window = "UNSUPPORTED" if changed else status
        elif R == end:
            window = "TERMINAL"
        else:
            seen, later = _following(R, f, rows, following[R, f], old, case, cuts, fresh, desc)
            window = "EXPOSED" if seen["selected"] else "NO_DISTINCT_APPLICATION"
        concrete = any(w["controls"]["before"] == "different" for w in later)
        abstained = any(w["increment"] and w["controls"]["before"] != "different" for w in later)
        decisions = {}
        for lot in lots:
            s = totals[lot]
            own = [a for a in rows if a["lot"] == lot]
            involved = [a for a in own if a["credited"]]
            objection = any(a["prior_objection"] for a in involved)
            revision = bool(involved)
            decision = dict(revision=revision, later=revision and bool(later),
                            increment=revision and (concrete or abstained),
                            correction=concrete and objection)
            decisions[lot] = decision
            s.update({k: int(v) for k, v in decision.items()})
            s["contact_rows"] += len(own)
            s["opportunities"] += 1
            s["shared_contact"] += int(len(lots) == 2)
            s["hit"] += int(any(a["hit"] for a in own))
            s["wrong"] += int(any(not a["hit"] for a in own))
            s["prior_objection"] += int(any(a["prior_objection"] for a in own))
            s["maintain"] += int(status == "MAINTAIN")
            s["withdraw"] += int(status == "WITHDRAW")
            s["changed"] += int(bool(changed))
            s["unsupported"] += int(bool(changed) and not revision)
            if not revision:
                continue
            for role in ("support", "pair", "objection_adverse"):
                s[role] += int(any(role in a["roles"] for a in involved))
            s["objection_to_support"] += int(any(a["prior_objection"] and "support" in a["roles"]
                                                   for a in involved))
            s["shared_revision"] += int(len(credited) == 2)
            s["terminal"] += int(R == end)
            if seen is None:
                continue
            s["window"] += 1
            s["no_distinct_application"] += int(not seen["selected"])
            s["exposed"] += int(bool(seen["selected"]))
            for name in ("direct", "fresh", "forecast_on_fresh"):
                s[name] += int(bool(seen[name]))
            s["increment_concrete"] += int(concrete)
            s["increment_abstention"] += int(abstained)
            for contrast in {w["contrast"] for w in later}:
                s[contrast] += 1
        records.append(dict(R=R, f=f, status=status, changed=changed,
                            before=_identity(old), after=_identity(case["learner"]),
                            lots=lots, involved=credited, overlap=len(credited) == 2,
                            anchors=rows, window=window, exposure=seen, witnesses=later,
                            decisions=decisions))
    for s in totals.values():
        assert s["opportunities"] == s["maintain"] + s["withdraw"] + s["changed"]
        assert s["changed"] == s["unsupported"] + s["revision"]
        assert s["revision"] == s["terminal"] + s["window"]
        assert s["window"] == s["exposed"] + s["no_distinct_application"]
        assert s["exposed"] >= s["direct"] >= s["fresh"] >= s["forecast_on_fresh"]
        assert s["forecast_on_fresh"] >= s["later"] >= s["increment"] >= s["correction"]
    return dict(counts={k: totals["A"][k] for k in _ENDPOINTS},
                groups={k: dict(v) for k, v in totals.items()}, records=records)
