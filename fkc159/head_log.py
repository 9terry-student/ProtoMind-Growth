"""Original receipt checks for the seven pre-observation head readings.

No fitting, predicate evaluation, new forecast, or outcome-based filtering.
"""
from collections import Counter, namedtuple
from .operational.h7 import restore
from hashlib import sha256
import json


_LABELS = ("L", "S", "E", "U", "X", "O", "G")
_CALLS = ("available", "missing", "bound")
_COSTS = {"head_" + k + suffix for k in _LABELS for suffix in ("_calls", "_weight")}
_PRE = {"ep", "step", "pair", "g", "before", "bank", "review"}
_Program = namedtuple("_Program", "signature bare weight guarded")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(n):
    return type(n) is int and n >= 0


def _digest(data):
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


def _program(item):
    if item is None:
        return None
    _check(isinstance(item, dict) and "code" in item and _nat(item["n"]) and item["n"] > 0,
           "invalid program record")
    guard = item.get("guard")
    bare = _digest([item["code"], None])
    signed = bare if guard is None else _digest([item["code"], guard])
    return _Program(signed, bare, item["n"], bool(guard))


def _opening(current, previous, block):
    # Memoize metadata only, never a prediction or the changing bank test.
    broad = _program(block["G"])
    memo = {}

    def versions(f):
        if f not in memo:
            case = current.get(str(f), {})
            learner = _program(case.get("learner"))
            free = (_Program(learner.bare, learner.bare, learner.weight, False)
                    if learner is not None else None)
            old = previous.get(str(f), {}).get("learner")
            programs = (learner, _program(case.get("single")), _program(case.get("early")),
                        _program(case.get("unguarded")), free, _program(old), broad)
            signed = {k: p.signature if p else None for k, p in zip(_LABELS, programs, strict=True)}
            memo[f] = programs, _digest(signed), signed["L"]
        return memo[f]

    return versions


def _contact(at, event, versions, names, first, observed, bill):
    pre = event["pre"]
    f, x = pre["pair"]
    note = restore(pre["head"])
    programs, stamp, learner = versions(f)
    _check(type(note) is dict and set(note) == {"cut", "versions", "readings"}
           and _nat(note["cut"]) and note["cut"] == pre["review"]
           and note["versions"] == stamp and type(note["readings"]) is dict
           and set(note["readings"]) == set(_LABELS), "invalid head commitment")
    readings, bank = note["readings"], pre["bank"]
    for label, program in zip(_LABELS, programs, strict=True):
        slot = readings[label]
        _check(type(slot) is list and len(slot) == 3 and type(slot[2]) is bool,
               "invalid reading or novelty flag")
        state, word, novel = slot
        _check(state in (*_CALLS, "absent", "outside")
               and (state == "absent") == (program is None), "invalid program state")
        if state == "available":
            _check(type(word) is str and len(word) == 64
                   and all(c in "0123456789abcdef" for c in word), "invalid reading digest")
        else:
            _check(word is None, "non-emission with a digest")
        _check(novel is (word is not None and first.get(word, bank) >= bank),
               "incorrect live-bank novelty")
        if program is None:
            continue

        # Only G saw two operands. Compare observed status and identity, not
        # novelty: another contact may have occurred after the bank grew.
        operand = (names[f], names[x]) if label == "G" else names[x]
        result = state, word
        _check(observed.setdefault((program.signature, operand), result) == result,
               "equal program readings disagree")
        if state == "outside":
            _check(program.guarded, "outside without a guard")
            continue
        # A recorded guard rejection says nothing about the unguarded call.
        _check(observed.setdefault((program.bare, operand), result) == result,
               "equal code readings disagree")
        bill["head_" + label + "_calls"] += 1
        bill["head_" + label + "_weight"] += program.weight

    if "domain" in pre:
        prior = pre["domain"]["readings"]
        for label, other in (("G", "G"), ("L", "P"), ("X", "X")):
            _check(readings[label][:2] == prior[other], "domain reading mismatch")
    return dict(at=list(at), cut=note["cut"], pair=[f, x], seal=event["seal"],
                versions=stamp, readings=readings, learner=learner)


def audit(seed, pages, events, cuts, names):
    """Check the active P17..32 ledger once, retaining every eligible event."""
    _check(type(seed) is int and len(pages) == 16, "wrong active window")
    first, observed = {}, {}
    for i, word in enumerate(names):
        first.setdefault(word, i)
    for c in range(12, 33, 4):
        review = cuts[c]
        _check(review["period"] == c and _nat(review["through"])
               and (c == 12 or cuts[c - 4]["through"] <= review["through"]),
               "wrong review frontier")
    records = []
    previous = None
    checked = 0
    for i, page in enumerate(pages):
        t = i + 17
        cut = (t - 1) // 4 * 4
        lo, hi = cuts[cut]["through"], cuts[cut + 4]["through"]
        cursor, bank = page["rows_before"], page["bank_before"]
        end = pages[i + 1]["rows_before"] if t < 32 else hi
        top = pages[i + 1]["bank_before"] if t < 32 else len(names)
        _check(page["period"] == t and page["cut"] == cut
               and all(map(_nat, (cursor, end, bank, top))) and lo <= cursor <= end <= hi
               and bank <= top <= len(names) and ("domain" in page) == (t == cut + 1),
               "misplaced page or opening")
        if t == cut + 1:
            block = page["domain"]
            _check(block["seed"] == seed and block["cut"] == cut
                   and block["through"] == cursor == lo, "wrong domain frontier")
            versions = _opening(cuts[cut]["procedures"], cuts[cut - 4]["procedures"], block)
        bill = Counter()
        for event in page["decisions"]:
            pre = event["pre"]
            at = t, pre["ep"], pre["step"]
            _check(_PRE <= set(pre) <= _PRE | {"domain", "head", "om"}
                   and ("om" not in pre or (t >= 21 and "head" in pre
                        and type(pre["om"]) is int and 0 <= pre["om"] <= 8))
                   and _nat(at[1]) and at[1] >= 1 and _nat(at[2]) and at[2] <= 8
                   and (previous is None or previous < at) and events.get(at) == event
                   and pre["review"] == cut and _digest(pre) == event["seal"],
                   "invalid event index, order, review or seal")
            previous = at
            checked += 1
            f, x = pre["pair"]
            g = pre["g"]
            _check(_nat(pre["bank"]) and _nat(event["bank_after"])
                   and bank <= pre["bank"] <= event["bank_after"] <= top
                   and all(_nat(v) and v < pre["bank"] for v in (f, x))
                   and (g is None or (_nat(g) and g < pre["bank"])), "invalid live bank")
            _check(_nat(pre["before"]) and _nat(event["after"])
                   and cursor == pre["before"] <= event["after"] <= end,
                   "invalid cache frontier")
            row = event["row"]
            if row is not None:
                _check(_nat(row) and cursor <= row < event["after"], "row outside receipt")
            cursor, bank = event["after"], event["bank_after"]
            eligible = f >= 2 and f != x
            _check(("head" in pre) == eligible, "missing or extraneous head commitment")
            if eligible:
                records.append(_contact(at, event, versions, names, first, observed, bill))
        _check(cursor == end, "incomplete page interval")
        _check(all(k in _COSTS for k in page["cost"] if k.startswith("head_")),
               "unexpected head cost")
        for key in _COSTS:
            value = page["cost"].get(key, 0)
            _check(_nat(value) and value == bill[key], "wrong head cost: " + key)
    _check(checked == len(events), "extra event outside the active ledger")
    return records
