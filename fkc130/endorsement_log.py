"""Receipt-only audit of an optional APPLY endorsement.

We can check the two recorded mixtures on the disclosed draw. Nothing
here discovers eligibility at another position or predicts a result.
"""
from collections import deque
from hashlib import sha256
from math import isfinite
import json


_LOTS = ("scope", "novelty", "ordinary")
_PRE = {"at", "cut", "pair", "before", "bank", "paid", "key", "role", "bucket",
        "G", "forecast", "weights", "base", "draw", "lot", "views"}
_RESERVED = ("addresses", "intents", "prospects", "carry")
_LEVELS = ((7, 4), (5, 3), (3, 2), (0, 0))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _nat(n):
    return type(n) is int and n >= 0


def _digest(data):
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)
    return sha256(text.encode("ascii")).hexdigest()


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


def _index(seed, shapes):
    left, right, roles = {}, {}, {}

    def cell(f, x):
        if f not in left:
            left[f] = _prefix(shapes[f], 9)
        if x not in right:
            right[x] = _prefix(shapes[x], 5)
        return left[f] + "/" + right[x]

    def role(key):
        if key not in roles:
            roles[key] = "DQZ"[int(_digest(["cross-cell", seed, key]), 16) % 3]
        return roles[key]

    return cell, role


def _coarse(key):
    left, right = (half.split(",") for half in key.split("/"))
    for a, b in _LEVELS:
        yield ",".join(left[:a]) + "/" + ",".join(right[:b])


def _scope(block, key):
    tables = block["tables"]
    _check(len(tables) == len(_LEVELS), "bad domain levels")
    for level, group in enumerate(_coarse(key)):
        counts = tables[level].get(group)
        if counts is None:
            continue
        n, hits, rotated = counts
        _check(all(map(_nat, counts)) and n > 0 and max(hits, rotated) <= n,
               "inconsistent domain counts")
        if n >= 4:
            return [level, n, hits, rotated]
    raise ValueError("endorsement without qualification")


def _vector(values, n):
    return type(values) is list and len(values) == n and all(map(_nat, values))


def _number(text):
    _check(type(text) is str and len(text) < 64, "bad saved float")
    try:
        x = float.fromhex(text)
    except (OverflowError, ValueError) as exc:
        raise ValueError("bad saved float") from exc
    _check(isfinite(x) and x >= 0 and x.hex() == text, "invalid saved mass or draw")
    return x


def _outcome(weights, base, draw, masks, extra):
    """Recover one cumulative threshold crossing, including its endpoint convention."""
    one, two = masks
    total = one.bit_count() + two.bit_count()
    threshold = draw * (base * (1 + bool(total) + extra))
    cumulative = 0.0
    for j, mass in enumerate(weights):
        if total:
            tokens = ((one >> j) & 1) + ((two >> j) & 1)
            mass += base * (tokens / total)
        if extra and j == 0:
            mass += base
        cumulative += mass
        if cumulative >= threshold:
            return j
    return len(weights) - 1


def _choices(seed, pre, offer, action, width):
    _check(type(pre["weights"]) is list and width > 1 and len(pre["weights"]) == width
           and _vector(offer["legal"], 2)
           and offer["legal"] == [0, width] and offer["sampled"] == "weighted",
           "not a weighted optional APPLY")
    weights = [_number(w) for w in pre["weights"]]
    base, draw = _number(pre["base"]), _number(pre["draw"])
    total = 0.0
    for mass in weights:
        total += mass
    _check(total == base > 0 and draw < 1 and offer["draw"] == pre["draw"],
           "wrong ordinary weight sum or draw")
    possible = offer["possible"]
    _check(_nat(possible) and not (possible & 1) and possible.bit_length() <= width,
           "bad PUSH mask")
    d, h, e = offer["scores"]
    for masks in (d, h, e):
        _check(_vector(masks, 2) and not (masks[1] & ~masks[0])
               and not (masks[0] & ~(1 | possible)), "bad priority mask")
    for i in (0, 1):
        _check(d[i].bit_count() == h[i].bit_count() and (d[i] & 1) == (h[i] & 1),
               "shift changed token allocation")
        for masks, words in ((d, offer["d"]), (e, offer["e"])):
            _check(len(words) == 2 and bool((masks[i] >> action) & 1) == (words[i] is not None),
                   "profile not bound to actual action")
    ordinary = [_outcome(weights, base, draw, masks, False) for masks in (d, h, e, (0, 0))]
    _check(_vector(offer["views"], 4) and offer["views"] == ordinary and ordinary[0] > 0,
           "inconsistent ordinary choice")
    _check(_outcome(weights, base, draw, d, True) == 0, "extra mass would not choose APPLY")
    t, ep, _ = pre["at"]
    index = int(_digest(["endorsement", seed, t, ep]), 16) % len(_LOTS)
    _, n, hits, _ = pre["bucket"]
    views = [0 if 2 * hits > n else ordinary[0], 0, ordinary[0]]
    _check(_vector(pre["views"], 3) and pre["views"] == views and pre["lot"] == _LOTS[index]
           and action == views[index], "bad assigned lot, views or move")
    return bool(d[0] & 1)


def _commitment(pre, block, cell, role, first):
    f, x = pre["pair"]
    key = cell(f, x)
    bucket = _scope(block, key)
    program = block["G"]
    _check(program and set(program) == {"code", "n"} and program["code"]
           and _nat(program["n"]) and 1 <= program["n"] <= 32
           and pre["G"] == _digest(program["code"]), "wrong broad program")
    _check(pre["key"] == key and pre["role"] == role(key)
           and _vector(pre["bucket"], 4) and pre["bucket"] == bucket,
           "bad cell, role or scope")
    word = pre["forecast"]
    _check(type(word) is str and len(word) == 64 and all(c in "0123456789abcdef" for c in word)
           and first.get(word, pre["bank"]) >= pre["bank"], "forecast already present or invalid")


def _event(m, pre, ticket, row, hi, cache, names):
    """Only actual observations are joined. A stop can have no physical row."""
    u, offer = m["pre"], ticket["pre"]
    _, ep, step = pre["at"]
    _check(_digest(u) == m["seal"] and u["ticket"] == ticket["seal"]
           and (u["ep"], u["step"], u["review"]) == (ep, step, pre["cut"])
           and u["pair"] == pre["pair"]
           and all(u[k] == offer[k] for k in ("g", "d", "e", "before", "bank"))
           and not ({"issue", "intent", "prospect", "carry"} & set(u)),
           "observation not bound to the selected offer")
    _check(("domain" in u) == (pre["role"] == "Z"), "wrong passive event coverage")
    if "domain" in u:
        note = u["domain"]
        _check(all(note[k] == pre[k] for k in ("cut", "key", "bucket"))
               and note["readings"]["G"] == ["available", pre["forecast"]],
               "passive and endorsed forecasts disagree")
    r, status = m["row"], m["status"]
    _check(status in ("ANSWER", "NONE", "STOP") and _nat(m["after"])
           and pre["before"] <= m["after"] <= hi, "bad observation status or interval")
    if r is not None:
        _check(_nat(r) and row == r and pre["before"] <= r < m["after"],
               "wrong observation row")
    if status != "STOP":
        _check(r is not None and cache[r][2] == m["answer"]
               and (status == "ANSWER") == (m["answer"] is not None), "bad answer receipt")
    if status == "ANSWER":
        y = m["answer"]
        _check(_nat(y) and y < len(names) and m["returned"] == names[y], "wrong observed digest")
    else:
        _check(m["returned"] is None, "unanswered observation has a digest")


def _links(page, tickets):
    """Index only the ordinary tickets carrying an endorsement reference."""
    linked = {}
    for ticket in page["offers"]:
        u = ticket["pre"]
        if "endorsement" not in u:
            continue
        at = (page["period"], u["ep"], u["step"])
        _check(at not in linked and set(ticket) == {"pre", "seal"} and tickets.get(at) == ticket
               and ticket["seal"] == _digest(u), "unbound or duplicate ordinary offer")
        linked[at] = ticket
    return linked


def audit(seed, boundary, pages, events, cache, shapes, tickets, actions, names):
    """Return the ordered, unfiltered assignment receipts, including declined votes."""
    _check(type(seed) is int and _nat(boundary) and boundary % 4 == 0 and len(pages) == 8
           and len(names) == len(shapes), "bad review window or syntax index")
    cell, role = _index(seed, shapes)
    first = {}
    for i, name in enumerate(names):
        first.setdefault(name, i)
    # Only index relevant roots. A physical row at or after the offer is legal.
    roots = {tuple(a["pre"]["pair"]) for q in pages for a in q["endorsements"]}
    row_at = {}
    if roots:
        for r, (f, x, _) in enumerate(cache):
            if (f, x) in roots:
                _check((f, x) not in row_at, "duplicate cache root")
                row_at[f, x] = r
    references = {at for at, ticket in tickets.items() if "endorsement" in ticket["pre"]}
    records = []
    width = len(actions) + 1
    for i, page in enumerate(pages):
        t = boundary + i + 1
        cut = (t - 1) // 4 * 4
        _check(page["period"] == t and page["cut"] == cut
               and ("domain" in page) == (t == cut + 1), "wrong active cut")
        lo, base = page["rows_before"], page["bank_before"]
        hi = pages[i + 1]["rows_before"] if i + 1 < len(pages) else len(cache)
        top = pages[i + 1]["bank_before"] if i + 1 < len(pages) else len(names)
        _check(all(map(_nat, (lo, hi, base, top))) and lo <= hi <= len(cache)
               and base <= top <= len(names), "bad page frontiers")
        if t == cut + 1:
            block = page["domain"]
            _check(block["seed"] == seed and block["cut"] == cut and block["through"] == lo,
                   "wrong domain frontier")
        reserved = {a["pre"]["episode"] for label in _RESERVED for a in page[label]}
        links = _links(page, tickets)
        previous = 0
        for entry in page["endorsements"]:
            pre = entry["pre"]
            _check(set(entry) == {"pre", "seal", "end_paid"} and set(pre) == _PRE
                   and entry["seal"] == _digest(pre) and _vector(pre["at"], 3),
                   "invalid assignment seal or structure")
            at = tuple(pre["at"])
            period, ep, step = at
            _check(period == t and pre["cut"] == cut and previous < ep <= len(page["turns"])
                   and ep not in reserved and at in links and at in references,
                   "out of order, reserved, duplicated or unlinked assignment")
            previous = ep
            references.remove(at)
            ticket = links.pop(at)
            offer = ticket["pre"]
            route = page["turns"][ep - 1]
            _check(step < len(route) and _nat(route[step]) and route[step] < width,
                   "bad assigned turn")
            action = route[step]
            _check(offer["endorsement"] == entry["seal"] and offer["cut"] == cut
                   and offer["before"] == pre["before"] and offer["bank"] == pre["bank"]
                   and not ({"on", "off", "response_from", "match", "issue"} & set(offer)),
                   "misbound ordinary ticket or prior response")
            # Later questions in this episode do not invalidate the assignment.
            for j in range(step + 1):
                pos = (t, ep, j)
                _check("issue" not in tickets.get(pos, {}).get("pre", {})
                       and "issue" not in events.get(pos, {}).get("pre", {}),
                       "question already in progress")
            before, bank = pre["before"], pre["bank"]
            _check(_vector(pre["pair"], 2) and _nat(before) and lo <= before <= hi
                   and _nat(bank) and base <= bank <= top, "bad assignment frontier")
            f, x = pre["pair"]
            row = row_at.get((f, x))
            _check(2 <= f < bank and x < bank and f != x and (row is None or row >= before),
                   "unavailable or already measured root")
            _check(all(_nat(offer[k]) and offer[k] < bank for k in ("f", "x"))
                   and (offer["g"] is None or (_nat(offer["g"]) and offer["g"] < bank)),
                   "ordinary address outside bank")
            if action:
                _check((offer["g"], offer["f"]) == (f, x) and offer["x"] == actions[action - 1],
                       "bad PUSH addresses")
            else:
                _check((offer["f"], offer["x"]) == (f, x), "bad APPLY addresses")
            _commitment(pre, block, cell, role, first)
            priority = _choices(seed, pre, offer, action, width)
            paid, end = pre["paid"], entry["end_paid"]
            _check(_vector(paid, 4) and _vector(end, 4), "bad paid counters")
            delta = [v - u for u, v in zip(paid, end, strict=True)]
            _check(min(delta) >= 0 and delta[3] == len(route) - step, "bad remaining payment")
            lo, base = before, bank
            if at in events:
                _check(action == 0, "PUSH with an APPLY observation")
                _event(events[at], pre, ticket, row, hi, cache, names)
                lo = events[at]["after"]
            records.append(dict(at=list(at), cut=cut, pair=[f, x], before=before, bank=bank,
                                key=pre["key"], role=pre["role"], bucket=list(pre["bucket"]),
                                G=pre["G"], forecast=pre["forecast"], lot=pre["lot"],
                                views=list(pre["views"]), seal=entry["seal"], offer=ticket["seal"],
                                applied=action == 0, action=action, priority=priority, paid=delta))
        _check(not links, "unclaimed page endorsement reference")
    _check(not references, "unclaimed endorsement ticket")
    return records
