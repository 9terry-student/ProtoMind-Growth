"""First use of the opening stack slot, from signed choices and actual rows.

Stack depth uses the paid opcodes only. An APPLY without a corresponding
uncached observation is still reached, but no answer is imputed to it.
"""
from collections import defaultdict
from hashlib import sha256
import json


_FLAGS = ("reached", "observed", "direct", "contact", "first", "production",
          "change", "weighted", "joined", "productive")
_TOTALS = ("n", "strict", "strict_productive", "strict_steps", "strict_allocs")
_EVENT = ("row", "answer", "status", "kind", "returned", "seal")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _nat(value):
    return type(value) is int and value >= 0


def _vector(value, width):
    return type(value) is list and len(value) == width and all(map(_nat, value))


def _position(route, lot, ordinary, size, horizon):
    _require(type(route) is list and 1 <= len(route) <= horizon and
             _nat(ordinary) and 1 <= ordinary <= size, "bad opening")
    _require(route[0] == (-1 if lot == "U" else ordinary), "wrong first charge")
    depth = 0
    position = None
    for j, op in enumerate(route):
        _require(type(op) is int and (0 <= op <= size or
                 (op == -1 and j == 0 and lot == "U")), "unauthorized opcode")
        if op == 0:
            _require(depth >= 2, "APPLY underflow")
            if depth == 2 and position is None:
                position = j
            depth -= 1
        else:
            _require(depth + 1 <= horizon - j, "push outside horizon")
            depth += 1
    return position


def _point(entry, j, head, size, horizon):
    ticket = entry["bottom"]
    _require((ticket is None) == (j is None), "missing or extra bottom receipt")
    if j is None:
        return None
    _require(set(ticket) == {"pre", "seal"}, "bad bottom receipt")
    pre = ticket["pre"]
    _require(set(pre) == {"at", "pair", "before", "bank", "paid", "draw", "legal"},
             "bad bottom fields")
    raw = json.dumps(pre, sort_keys=True, ensure_ascii=True,
                     separators=(",", ":"), allow_nan=False).encode("ascii")
    _require(sha256(raw).hexdigest() == ticket["seal"], "bottom seal mismatch")
    _require(_vector(pre["at"], 3) and pre["at"] == [*entry["slot"], j],
             "not the first bottom APPLY")
    _require(_vector(pre["pair"], 2) and pre["pair"][0] == head
             and _nat(pre["bank"]) and max(pre["pair"]) < pre["bank"], "invalid operands")
    start, delta, paid = entry["paid_before"], entry["paid"], pre["paid"]
    _require(_vector(paid, 4) and all(a <= b <= a + d for a, b, d in zip(start, paid, delta))
             and paid[3] == start[3] + j, "bottom charge out of sequence")
    if j == 2:
        _require(paid[:3] == start[:3], "non-step charge before first APPLY")
    legal = 1 + size if j <= horizon - 3 else 1
    _require(_nat(pre["legal"]) and pre["legal"] == legal
             and pre["draw"] in ("weighted", "forced", "explore")
             and (pre["draw"] == "forced") == (legal == 1), "bad draw or legal count")
    return pre


def _observation(m, ep, step, cache, bank, count):
    u = m["pre"]
    r, z = m["row"], m["answer"]
    _require(u["ep"] == ep and u["step"] == step and _vector(u["pair"], 2)
             and max(u["pair"]) < bank, "measurement at wrong position or invalid operands")
    if r is not None:
        _require(_nat(r) and u["before"] <= r < len(cache) and cache[r][:2] == u["pair"],
                 "measurement outside its row interval")
    if m["status"] != "STOP":
        _require(r is not None and cache[r][2] == z, "mismatched table outcome")
    if m["status"] != "ANSWER":
        _require(m["returned"] is None and z is None, "unanswered measurement with result")
        return False
    _require(_nat(z) and z < count and m["returned"] is not None, "missing observed answer")
    if m["kind"] != "DIRECT":
        return False
    _require(r == u["before"] and z <= bank, "incorrect direct row or answer")
    return True


def audit(register, events, cache, actions, shapes, fresh, common, contains, horizon):
    """One record per actual U/N assignment; productive is episode-wide."""
    _require(horizon == 9, "unexpected horizon")
    groups = {lot: dict.fromkeys(_TOTALS + _FLAGS, 0) for lot in ("U", "N")}
    first = {}
    for r, (f, _, _) in enumerate(cache):
        first.setdefault(f, r)  # Includes earlier no-result and indirect insertions.
    episodes = defaultdict(dict)
    for (t, ep, j), m in events.items():
        episodes[t, ep][j] = m

    records = []
    previous = None
    min_before = min_bank = 0
    min_paid = [0] * 4
    for entry in register["episodes"]:
        lot = entry["lot"]
        if lot not in groups:
            continue
        slot = entry["slot"]
        _require(_vector(slot, 2) and min(slot) > 0 and (previous is None or previous < slot),
                 "invalid slot sequence")
        previous = slot
        t, ep = slot
        strict = entry["strict_source"]
        prev, prior_step, origin, _, producer, y = entry["source"]
        caller, parameter = entry["source_pair"]
        before, bank = entry["before"], entry["bank"]
        _require(_nat(before) and min_before <= before <= len(cache) and
                 _nat(bank) and min_bank <= bank <= len(shapes), "opening chronology")
        _require(type(strict) is bool and prev == ep - 1 and _nat(prior_step)
                 and prior_step < horizon and _nat(origin) and origin < before
                 and _nat(producer) and _nat(parameter) and _nat(y)
                 and caller == producer and max(producer, parameter) < y < bank
                 and cache[origin] == [producer, parameter, y], "invalid source")
        route = entry["route"]
        j = _position(route, lot, entry["ordinary"], len(actions), horizon)
        start, delta = entry["paid_before"], entry["paid"]
        _require(_vector(start, 4) and _vector(delta, 4) and delta[3] == len(route)
                 and all(a >= b for a, b in zip(start, min_paid)), "episode charge chronology")
        min_paid = [a + d for a, d in zip(start, delta)]
        head = y if lot == "U" else actions[entry["ordinary"] - 1]
        _require(_nat(head) and head < bank, "opening ID not live")
        point = _point(entry, j, head, len(actions), horizon)
        rows = episodes.get((t, ep), {})
        _require(all(_nat(i) and i < len(route) and route[i] == 0 for i in rows),
                 "measurement not at APPLY")
        flags = dict.fromkeys(_FLAGS, False)
        flags["reached"] = point is not None
        event = None
        created = {}
        cursor = min_before = before
        min_bank = bank
        for i in range(len(route)):
            m = rows.get(i)
            if i != j and m is None:
                continue
            at = point if i == j else m["pre"]
            next_row = at["before"]
            _require(_nat(next_row) and min_before <= next_row <= len(cache)
                     and _nat(at["bank"]) and min_bank <= at["bank"] <= len(shapes),
                     "inconsistent row or bank chronology")
            # Only check the recorded table growth between receipt frontiers.
            # These intervals are disjoint; no stack values are reconstructed.
            if i == 2:
                _require(next_row == before, "table changed before first APPLY")
            while cursor < next_row:
                result = cache[cursor][2]
                if result is not None:
                    _require(_nat(result) and result <= bank, "missing insertion")
                    bank += int(result == bank)
                cursor += 1
            _require(bank == at["bank"], "inconsistent bank frontier")
            min_before, min_bank = cursor, bank
            if m is None:
                continue
            if i == j:
                _require(all(m["pre"][k] == point[k] for k in ("pair", "before", "bank")),
                         "bottom measurement differs from commitment")
                flags["observed"] = True
                event = {k: m[k] for k in _EVENT}
            direct = _observation(m, ep, i, cache, bank, len(shapes))
            r, z = m["row"], m["answer"]
            if r is not None:
                min_before = r + 1
            if m["status"] == "ANSWER":
                min_bank = max(bank, z + 1)
            if not direct:
                continue
            f, v = m["pre"]["pair"]
            new = bool(fresh(m))
            eligible = bool(common(m))
            changed = ((new or eligible) and not contains(shapes[z], shapes[f])
                       and not contains(shapes[z], shapes[v]))
            if eligible and changed:
                flags["productive"] = True
            if i == j:
                contact = strict and f != v
                first_call = contact and first[f] == r
                production = first_call and new
                change = production and changed
                flags.update(direct=True, contact=contact, first=first_call, production=production,
                             change=change, weighted=change and point["draw"] == "weighted",
                             joined=change and v not in (y, parameter) and v in created
                             and created[v] < r)
            if new and j is not None and i < j:
                created[z] = r

        records.append(dict(slot=list(slot), lot=lot, strict=strict, y=y, producer=producer,
                            parameter=parameter, paid=list(delta), point=point, event=event, flags=flags))
        group = groups[lot]
        group["n"] += 1
        group["strict"] += int(strict)
        for name, value in flags.items():
            group[name] += int(value)
        if strict:
            group["strict_productive"] += int(flags["productive"])
            group["strict_steps"] += delta[3]
            group["strict_allocs"] += delta[0] + delta[1]
    return {"groups": groups, "records": records}
