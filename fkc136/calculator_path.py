"""Follow a signed local calculation through the original review ledger only."""
from collections import defaultdict
from hashlib import sha256
import json


_KEYS = ("seen", "interrupted", "continuous", "answered", "strict", "nonliteral",
         "forecast", "credited", "tail", "unsponsored", "different", "contrary")
_LABELS = set("LSEUXOG")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(n):
    return type(n) is int and n >= 0


def _hex(word):
    return (type(word) is str and len(word) == 64
            and all(c in "0123456789abcdef" for c in word))


def _position(at, kind):
    _check(type(at) is kind and len(at) == 3 and all(map(_nat, at))
           and 17 <= at[0] <= 32 and at[1] >= 1 and at[2] <= 8, "invalid sample position")
    return tuple(at)


def _pair(pair):
    _check(type(pair) is list and len(pair) == 2 and all(map(_nat, pair))
           and pair[0] >= 2 and pair[0] != pair[1], "invalid head contact")
    return pair


def _review(case):
    status, item = case["status"], case["learner"]
    _check(type(status) is str and status, "invalid review state")
    if item is None:
        return status, None, frozenset()
    payload = json.dumps([item["code"], item.get("guard")], sort_keys=True,
                         separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    signature = sha256(payload.encode("ascii")).hexdigest()
    rows = item["support"]
    _check(type(rows) is list and all(map(_nat, rows)) and len(set(rows)) == len(rows),
           "invalid support rows")
    return status, signature, frozenset(rows)


def _join(at, sample, event, version, strict):
    pre = event["pre"]
    _check(_pair(pre["pair"]) == sample["pair"] and sample["learner"] == version,
           "wrong contact pair or learner")
    for key, expected in (("ep", at[1]), ("step", at[2]), ("review", sample["cut"])):
        if key in pre:
            _check(_nat(pre[key]) and pre[key] == expected, "wrong event position")
    if "seal" in sample and "seal" in event:
        _check(sample["seal"] == event["seal"], "wrong event seal")
    readings = sample["readings"]
    _check(type(readings) is dict and set(readings) == _LABELS, "invalid reading labels")
    if "head" in pre:
        _check(pre["head"]["readings"] == readings, "mismatched readings")
    for slot in readings.values():
        _check(type(slot) is list and len(slot) == 3 and type(slot[2]) is bool,
               "invalid reading")
        state, word, new = slot
        _check(state in ("available", "absent", "outside", "bound", "missing"),
               "invalid reading state")
        _check(_hex(word) if state == "available" else word is None and not new,
               "invalid emitted digest or novelty")
    local = readings["L"]
    _check((local[0] == "absent") == (version is None), "inconsistent learner presence")
    status, kind = event["status"], event["kind"]
    row, answer, returned = event["row"], event["answer"], event["returned"]
    answered = status == "ANSWER"
    _check(type(status) is str and status and type(kind) is str and kind
           and (row is None or _nat(row)), "invalid physical receipt")
    if answered:
        _check(_nat(answer) and _nat(row) and _hex(returned), "invalid answer")
    else:
        _check(answer is None and returned is None, "answer on a non-answer")
    _check(not strict or (answered and kind == "DIRECT"), "invalid strict contact")
    hit = answered and local == ["available", returned, True]
    return answered, hit


def follow(origins, samples, events, cuts, strict, blocked, assigned):
    """Return a separate chronological funnel for each supported source."""
    _check(type(origins) is list and type(samples) is list
           and isinstance(strict, (set, frozenset)) and isinstance(assigned, (set, frozenset)),
           "invalid ledger collections")
    index, by_head = {}, defaultdict(list)
    previous = None
    for sample in samples:
        at = _position(sample["at"], list)
        f, x = _pair(sample["pair"])
        _check((previous is None or previous < at) and _nat(sample["cut"])
               and sample["cut"] == (at[0] - 1) // 4 * 4, "wrong sample order or cut")
        previous = at
        index[at] = sample
        by_head[f].append((at, x))
    for at in strict:
        _check(_position(at, tuple) in index, "strict contact without sample")
    for at in assigned:
        _check(_position(at, tuple)[2] == 8, "invalid assignment position")

    reviews, joins = {}, {}

    def review(f, b):
        if (f, b) not in reviews:
            reviews[f, b] = _review(cuts[b]["procedures"][str(f)])
        return reviews[f, b]

    def maintained(f, b, version, row=None):
        status, current, support = review(f, b)
        return (status == "MAINTAIN" and current == version
                and (row is None or row in support))

    def contact(at):
        if at not in joins:
            sample = index[at]
            version = review(sample["pair"][0], sample["cut"])[1]
            _check(at in events, "missing physical contact")
            joins[at] = _join(at, sample, events[at], version, at in strict)
        return joins[at]

    result = []
    sources = set()
    previous = None
    for origin in origins:
        start = _position(origin["at"], list)
        f, x, y = origin["f"], origin["x"], origin["y"]
        cut, row, version = origin["cut"], origin["row"], origin["version"]
        _check(all(map(_nat, (f, x, y, cut, row))) and _hex(version)
               and (previous is None or previous < start) and row not in sources
               and start in strict and cut in (20, 24) and cut == index[start]["cut"] + 4,
               "invalid or duplicate origin")
        previous = start
        sources.add(row)
        _check(contact(start)[1] and index[start]["learner"] == version
               and index[start]["pair"] == [f, x] and events[start]["answer"] == y
               and events[start]["row"] == row and maintained(f, cut, version, row),
               "unsupported origin or wrong source identity")

        census, first = dict.fromkeys(_KEYS, 0), {}

        def note(key, at):
            census[key] += 1
            if key not in first:
                first[key] = list(at)

        boundary, continuous = cut, True
        for at, arg in by_head[f]:
            if at[0] <= cut or arg == x:
                continue
            answered, hit = contact(at)
            b = index[at]["cut"]
            # Cross even reviews without contacts. Reappearance cannot repair a break.
            while boundary < b:
                boundary += 4
                if not maintained(f, boundary, version):
                    continuous = False
            note("seen", at)
            if not continuous:
                note("interrupted", at)
                continue
            note("continuous", at)
            if not answered:
                continue
            note("answered", at)
            if at not in strict:
                continue
            note("strict", at)
            event = events[at]
            if blocked(y, arg, event["answer"]):
                continue
            note("nonliteral", at)
            if not hit:
                continue
            note("forecast", at)
            if not maintained(f, b + 4, version, event["row"]):
                continue
            note("credited", at)
            if at[0] >= 25:
                note("tail", at)
            if at not in assigned:
                note("unsponsored", at)
            readings = index[at]["readings"]
            emitted = [readings[k][1] for k in "SEG" if readings[k][0] == "available"]
            if event["returned"] not in emitted:
                note("different", at)
                if emitted:
                    note("contrary", at)
        result.append({"census": census, "first": first})
    return result
