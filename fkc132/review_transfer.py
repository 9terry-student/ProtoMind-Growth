"""Score observed transfer through later reviews without running a calculation."""

from collections import defaultdict


TESTS = ("induced", "recovered", "opportunity", "emitted", "first", "double",
         "sustained", "repeated", "use", "dual_use", "linked", "contested")
_OPENINGS = (16, 20)
_CONTROLS = ("E1", "P1", "X1")
_WITNESSES = ("following", "repeated", "use", "dual_use", "linked")


def _novel(slot):
    state, word, new = slot
    return state == "available" and word is not None and new is True


def _continuous(identities, target, start, stop):
    return all(identities[c] == target for c in range(start, stop + 1, 4))


def _witness(at, event):
    return dict(at=list(at), pair=list(event["pre"]["pair"]),
                row=event["row"], answer=event["answer"])


def _outcome(slot, actual):
    state, word, _ = slot
    if state != "available" or word is None:
        return "silence"
    return "correct" if word == actual else "wrong"


def _uses(records, hits, eligible, events, identities, target, shapes, fresh, contains):
    # A second answer can also be the first answer of a separate origin.
    # Index both obligations, without folding one into the other.
    origins = defaultdict(list)
    for record in records:
        if record["flags"]["first"]:
            origins[record["answer"]].append((record, "use"))
        if record["flags"]["double"]:
            origins[record["following"]["answer"]].append((record, "dual_use"))
    if not origins:
        return
    # Use can occur without an eligible forecast: examine actual contacts,
    # not just the two-step rows. The earliest possible use is after P20.
    for at in sorted(k for k in events if 20 < k[0] <= 32):
        m = events[at]
        for operand in dict.fromkeys(m["pre"]["pair"]):
            for record, kind in origins.get(operand, ()):
                cut = record["cut"]
                if at[0] <= cut + 4 or at[:2] == tuple(record["at"][:2]):
                    continue
                if kind in record and (kind == "dual_use" or "linked" in record or at not in hits):
                    continue
                if not fresh(m) or contains(shapes[m["answer"]], shapes[operand]):
                    continue
                if kind not in record:
                    record[kind] = _witness(at, m)
                    record["flags"][kind] = True
                # An earlier unforecast use must not mask a later linked one.
                if (kind == "use" and at in hits
                        and _continuous(identities, target, cut, eligible[at]["cut"])):
                    record["linked"] = _witness(at, m)
                    record["flags"]["linked"] = True


def score(target, identities, rows, events, shapes, fresh, contains):
    """Separate opening counts, origin flags and later witness multiplicity."""
    counts = dict.fromkeys(TESTS, 0)
    counts["induced"] = sum(identities[c] is not None for c in _OPENINGS)
    counts["recovered"] = sum(identities[c] == target for c in _OPENINGS)
    controls = {group: {k: dict(correct=0, wrong=0, silence=0) for k in _CONTROLS}
                for group in ("first", "use")}
    census = dict(eligible=0, next_observed=0, realized_strict_pair=0, tail_eligible=0,
                  late_same_version=0, late_different_version=0, late_abstain=0)
    records, hits = [], set()
    eligible = {}
    later = {c: [] for c in _OPENINGS}
    for row in rows:
        at = tuple(row["at"])
        t, ep, j = at
        cut = row["cut"]
        if not 17 <= t <= 32 or cut != (t - 1) // 4 * 4 or at in eligible:
            raise ValueError("invalid or duplicate two-step coordinate")
        eligible[at] = row
        version = identities[cut]
        recovered = version == target
        m = events[at]
        g1 = row["readings"]["G1"]
        emitted = recovered and _novel(g1)
        strict = bool(fresh(m))
        first = emitted and strict and g1[1] == m["returned"]
        if first:
            hits.add(at)
        if t >= 25:
            # Count tail contacts once, not once per earlier origin.
            census["tail_eligible"] += 1
            if version is None:
                census["late_abstain"] += 1
            elif recovered:
                census["late_same_version"] += 1
            else:
                census["late_different_version"] += 1
            if first:
                for start in _OPENINGS:
                    if _continuous(identities, target, start, cut):
                        later[start].append(at)
            continue

        census["eligible"] += 1
        next_at = (t, ep, j + 1)
        following = events.get(next_at)
        pair = bool(strict and following is not None and fresh(following)
                    and list(following["pre"]["pair"]) == [row["g"], m["answer"]])
        census["next_observed"] += int(following is not None)
        census["realized_strict_pair"] += int(pair)
        g2 = row["readings"]["G2"]
        double = (first and pair and _novel(g2) and g2[1] != g1[1]
                  and following["returned"] == g2[1])
        flags = dict.fromkeys(TESTS, False)
        flags.update(induced=version is not None, recovered=recovered, opportunity=recovered,
                     emitted=emitted, first=first, double=double,
                     sustained=first and identities[cut + 4] == target)
        record = dict(at=list(at), cut=cut, pair=list(row["pair"]), g=row["g"], G=version,
                      row=m["row"], answer=m["answer"], flags=flags)
        if following is not None:
            record["following"] = _witness(next_at, following)
        records.append(record)

    _uses(records, hits, eligible, events, identities, target, shapes, fresh, contains)
    for record in records:
        flags = record["flags"]
        if not flags["first"]:
            continue
        at = tuple(record["at"])
        actual = events[at]["returned"]
        for candidate in later[record["cut"]]:
            tail = events[candidate]
            if (list(eligible[candidate]["pair"]) != record["pair"]
                    and tail["answer"] != record["answer"] and tail["returned"] != actual):
                record["repeated"] = _witness(candidate, tail)
                flags["repeated"] = True
                break
        outcomes = {k: _outcome(eligible[at]["readings"][k], actual) for k in _CONTROLS}
        for k, label in outcomes.items():
            controls["first"][k][label] += 1
            if flags["use"]:
                controls["use"][k][label] += 1
        flags["contested"] = flags["use"] and all(x == "wrong" for x in outcomes.values())

    # Each endpoint contributes at most once per origin, even with multiple uses.
    for name in TESTS[2:]:
        counts[name] = sum(record["flags"][name] for record in records)
    census["unique_rows"] = {
        kind: sorted({r[kind]["row"] for r in records if kind in r and r[kind]["row"] is not None})
        for kind in _WITNESSES
    }
    return dict(counts=counts, records=records, controls=controls, census=census)
