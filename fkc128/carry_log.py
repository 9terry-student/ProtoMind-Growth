"""Audit FKC-121 working-input receipts from the checked original log only.

The offered menus (including the empty first draw) are not reconstructed.
The stream is a commitment, not evidence of the content of unseen entries.
No model, projection, alternative action or physical operation is run here.
"""
from collections import Counter
from hashlib import sha256
import json


_LOTS = ("A", "C", "N", "U")
_CONTROLS = ("single", "early", "rival")
_COUNTS = ("examined", "valid", "unseen", "matched", "reads")
_BASE = {"episode", "source", "before", "bank", "paid", "ordinary", "examined",
         "valid", "unseen", "pool", "stream", "lot"}
_MATCH = {"width", "focal_rank", "peer_size", "peer_rank", "A", "C"}


def _seal(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _code(tag, seed, period, episode):
    text = f"carry_{tag}:{seed}:{period}:{episode}"
    return int.from_bytes(sha256(text.encode("ascii")).digest()[:8], "big")


def _hash(value):
    assert type(value) is str and len(value) == 64
    assert all(c in "0123456789abcdef" for c in value)


def _nat(n):
    return type(n) is int and n >= 0


def _delta(after, before):
    for row in (before, after):
        assert type(row) is list and len(row) == 4 and all(map(_nat, row))
    diff = [a - b for a, b in zip(after, before, strict=True)]
    assert min(diff) >= 0
    return diff


def _qualifies(m):
    pre = m["pre"]
    f, x = pre["pair"]
    a = pre["assembly"]
    return (m["status"] == "ANSWER" and m["kind"] == "DIRECT"
            and m["answer"] == pre["bank"] and f >= 2 and f != x
            and m["returned"] is not None and type(a) is list and len(a) == 4
            and a[0] == "available" and a[1] == m["returned"]
            and a[2] is True and type(a[3]) is bool)


def _role(value, pair):
    return [side for side, operand in zip(("left", "right"), pair, strict=True)
            if operand == value]


def _signature(model):
    return _seal([model["code"], model.get("guard")]) if model else None


def audit(doc, p, pages, cache, cuts, events, by_ep, row_at, demand,
          physical, fresh, desc, choice, first):
    """Count logged opportunities, not inferred availability or counterfactuals."""
    if not __debug__:
        raise RuntimeError("receipt checks require assertions")
    seed = doc["seed"]
    stock = doc["state"]["actions"]
    size = len(stock)
    horizon = p["horizon"]
    assert horizon == 9
    stats = Counter(dict.fromkeys(("offered", "paired", "recall", "contact",
                                   "chain", "discretionary", "specific",
                                   "extension", "advantage"), 0))
    for lot in _LOTS:
        for key in ("n", "product", "immediate", "applied", "declared_new",
                    "steps", "allocs", "uses"):
            stats[key + "_" + lot] = 0
    reports = []
    marked = set()
    costs = Counter()
    models = {}

    def program(cut, f):
        # Check signatures, constructor tags and cited historical rows, not
        # the result of evaluating the expression or the truth of its guard.
        key = (cut, f)
        if key in models:
            return models[key]
        review = cuts[cut]
        case = review["procedures"][str(f)]
        item = case["learner"]
        assert item and len(item["pair"]) == 2
        tags = set()
        work = [item["code"]]
        while work:
            tag, *args = work.pop()
            assert tag in ("a", "l", "q", "s")
            tags.add(tag)
            if tag in ("a", "l"):
                work.extend(args)
        assert "s" in tags and tags.intersection(("a", "l"))
        assert item["assembled"] is ("a" in tags)
        for r in item["pair"]:
            assert _nat(r) and r < review["through"] and cache[r][0] == f
            assert cache[r][2] is not None and r in item["positive"]
        models[key] = dict(signature=_signature(item), pair=item["pair"],
                           binary=item["assembled"])
        return models[key]

    def receipt(pos, m, value=None):
        t, ep, j = pos
        u = m["pre"]
        f, x = u["pair"]
        assert (u["ep"], u["step"], u["review"]) == (ep, j, (t - 1) // 4 * 4)
        assert events[pos] == m and m["seal"] == _seal(u)
        assert _nat(f) and _nat(x) and max(f, x) < u["bank"]
        r = m["row"]
        if m["status"] == "ANSWER":
            _hash(m["returned"])
            assert _nat(m["answer"]) and _nat(r) and u["before"] <= r < m["after"]
            assert row_at[f, x] == r and cache[r] == [f, x, m["answer"]]
        else:
            assert m["returned"] is None
        if physical(m):
            assert r == u["before"] == m["after"] - 1
        out = dict(at=list(pos), receipt=desc(m), pair=u["pair"], row=r,
                   status=m["status"], kind=m["kind"], answer=m["answer"],
                   returned=m["returned"], direct=physical(m), fresh=fresh(m),
                   assembly=u["assembly"])
        if value is not None:
            out["roles"] = _role(value, u["pair"])
        if u["assembly"] is not None:
            auth = program(u["review"], f)
            assert u["assembly"][3] is auth["binary"]
            out["program"] = auth
        return out

    def authenticate(option, q, pr, source_f, y):
        f = option["f"]
        width = pr["width"]
        assert set(option) == {"f", "route", "forecast", "candidate", "program", "compare"}
        assert _nat(f) and 2 <= f < q["bank_before"] and f not in (source_f, y)
        assert row_at.get((f, y), len(cache)) >= pr["before"]
        script = option["route"]
        assert len(script) == width
        stack = []
        for op, val, r in script:
            assert _nat(op) and _nat(val) and val < q["bank_before"]
            if op:
                assert op <= size and r is None and choice(op) == val
            else:
                assert len(stack) >= 2 and _nat(r) and r < q["rows_before"]
                x, head = stack.pop(), stack.pop()
                assert cache[r] == [head, x, val] and row_at[head, x] == r
            stack.append(val)
        assert stack == [f]
        word = option["forecast"]
        _hash(word)
        assert option["candidate"] is (first.get(word, pr["bank"]) >= pr["bank"])
        cut = q["cut"]
        auth = program(cut, f)
        assert option["program"] == auth["signature"]
        case = cuts[cut]["procedures"][str(f)]
        assert set(option["compare"]) == set(_CONTROLS)
        for name, (state, forecast) in option["compare"].items():
            assert state in ("absent", "outside", "missing", "bound", "available")
            assert (state == "absent") == (case[name] is None)
            if state == "outside":
                assert case[name].get("guard")
            if state == "available":
                _hash(forecast)
            else:
                assert forecast is None
        return dict(option, learner=auth,
                    control_programs={k: _signature(case[k]) for k in _CONTROLS})

    def later(slot, m):
        used = []
        z = m["answer"]
        for at, child in events.items():
            if at[:2] <= slot or z not in child["pre"]["pair"] or not physical(child):
                continue
            assert child["row"] > m["row"] and z < child["pre"]["bank"]
            used.append(receipt(at, child, z))
        return used

    # Absolute paid steps can be tied to positions even across empty episodes.
    # The other three costs are receipts, not estimates from the branch label.
    previous = None
    step_origin = None
    elapsed = 0
    for q in pages:
        t, cut = q["period"], q["cut"]
        turns = q["turns"]
        assert cut == (t - 1) // 4 * 4 and cut >= p["boundary"]
        lo, hi, base, bank_end = doc["periods"][str(t)]
        assert lo == q["rows_before"] >= cuts[cut]["through"]
        assert base == q["bank_before"]
        occupied = {a["pre"]["episode"] for name in ("addresses", "intents", "prospects")
                    for a in q[name]}
        offers = {(entry["pre"]["ep"], entry["pre"]["step"]): entry for entry in q["offers"]}
        observed = {}
        counters = Counter()
        last = 1
        for ticket in q["carry"]:
            pr = ticket["pre"]
            ep = pr["episode"]
            assert _nat(ep) and last < ep <= len(turns) and ep not in occupied
            observed[ep] = ticket
            last = ep
        for ep, route in enumerate(turns, 1):
            start = elapsed
            elapsed += len(route)
            assert 1 <= len(route) <= horizon and all(type(a) is int and -1 <= a <= size for a in route)
            if ep not in observed:
                assert -1 not in route
                continue
            ticket = observed[ep]
            pr = ticket["pre"]
            lot = pr["lot"]
            issued = lot in ("A", "C")
            assert set(ticket) == ({"pre", "seal", "end_paid"} | ({"arrival", "choice"} if issued else set())
                                   | ({"bottom"} if lot in ("U", "N") else set()))
            assert set(pr) == (_BASE | (_MATCH if lot is not None else set()))
            assert ticket["seal"] == _seal(pr) and 1 <= pr["ordinary"] <= size
            assert _nat(pr["ordinary"]) and _nat(pr["before"]) and _nat(pr["bank"])
            assert lo <= pr["before"] <= hi and base <= pr["bank"] <= bank_end
            delta = _delta(ticket["end_paid"], pr["paid"])
            assert delta[3] == len(route)
            if previous is not None:
                _delta(pr["paid"], previous)
            previous = ticket["end_paid"]
            if step_origin is None:
                step_origin = pr["paid"][3] - start
            assert step_origin >= 0 and pr["paid"][3] == step_origin + start

            # Last qualifying observation, not necessarily the last row. Later
            # observations in that episode may also have grown the bank.
            prior = by_ep.get((t, ep - 1), ())
            at, src = next((k, m) for k, m in reversed(prior) if _qualifies(m))
            assert at[:2] == (t, ep - 1) and turns[ep - 2][at[2]] == 0
            src_f, _ = src["pre"]["pair"]
            y = src["answer"]
            assert pr["source"] == [ep - 1, at[2], src["row"], src["seal"], src_f, y]
            src_note = receipt(at, src)
            assert src_note["direct"] and first[src["returned"]] == y
            assert y not in stock and base <= y < pr["bank"]
            assert lo <= src["row"] < pr["before"] == prior[-1][1]["after"]
            frontier = y
            for r in range(src["row"], pr["before"]):
                result = cache[r][2]
                if result is not None:
                    assert _nat(result) and result <= frontier
                    frontier += int(result == frontier)
            assert frontier == pr["bank"]
            strict = src_note["fresh"]
            rows = by_ep.get((t, ep), ())
            if rows:
                u = rows[0][1]["pre"]
                assert (u["before"], u["bank"]) == (pr["before"], pr["bank"])
            inside = [receipt(k, m, y) for k, m in rows]
            uses = [z for z in inside if z["direct"] and z["roles"]]
            products = [z for z in uses if strict and z["fresh"] and z["answer"] != y
                        and z["pair"][1] == y and z["pair"][0] != src_f
                        and z["assembly"] and z["assembly"][0] == "available"
                        and z["assembly"][1] == z["returned"]]
            for key in ("examined", "valid", "unseen", "pool"):
                assert _nat(pr[key])
            assert pr["pool"] <= pr["unseen"] <= pr["valid"] <= pr["examined"] <= 8192
            assert (pr["pool"] > 0) == (lot is not None)
            _hash(pr["stream"])
            if not pr["valid"]:
                assert pr["stream"] == sha256(b"").hexdigest()
            for key in ("examined", "valid", "unseen"):
                counters[key] += pr[key]
            stats["offered"] += 1
            stats["strict_offered"] += int(strict)
            rec = dict(t=t, ep=ep, slot=[t, ep], cut=cut, lot=lot, seal=ticket["seal"],
                       source=pr["source"], source_pair=src["pre"]["pair"],
                       source_event=src_note, strict_source=strict,
                       before=pr["before"], bank=pr["bank"], route=route,
                       ordinary=pr["ordinary"], paid=delta, paid_before=pr["paid"],
                       paid_after=ticket["end_paid"], inside=inside, uses=uses,
                       menu={k: pr[k] for k in ("examined", "valid", "unseen", "pool", "stream")},
                       chosen=None, declined=None, root=None, applied=False)
            reports.append(rec)
            if lot is None:
                assert -1 not in route and route[0] == pr["ordinary"]
                stats["unmatched"] += 1
                continue

            codes = {key: _code(key, seed, t, ep) for key in ("focal", "peer", "assignment")}
            assert lot == _LOTS[codes["assignment"] % 4]
            width = pr["width"]
            assert _nat(width) and width in (1, 3, 5, 7)
            assert _nat(pr["peer_size"]) and 2 <= pr["peer_size"] <= pr["valid"]
            assert _nat(pr["focal_rank"]) and pr["focal_rank"] == codes["focal"] % pr["pool"]
            assert _nat(pr["peer_rank"]) and pr["peer_rank"] == codes["peer"] % (pr["peer_size"] - 1)
            assert pr["A"]["candidate"] is True and pr["A"]["f"] != pr["C"]["f"]
            options = {key: authenticate(pr[key], q, pr, src_f, y) for key in ("A", "C")}
            assert 1 + int(options["C"]["candidate"]) <= pr["pool"]
            assert pr["pool"] + int(not options["C"]["candidate"]) <= pr["valid"]
            counters["matched"] += 1
            stats["paired"] += 1
            stats["n_" + lot] += 1
            stats["strict_" + lot] += int(strict)
            stats["steps_" + lot] += delta[3]
            stats["allocs_" + lot] += delta[0] + delta[1]
            stats["uses_" + lot] += int(bool(uses))
            stats["product_" + lot] += int(bool(products))
            rec.update(codes=codes, width=width, focal_rank=pr["focal_rank"],
                       peer_size=pr["peer_size"], peer_rank=pr["peer_rank"],
                       options=options, products=products)
            if lot in ("N", "U"):
                if lot == "N":
                    assert -1 not in route and route[0] == pr["ordinary"]
                else:
                    assert route.count(-1) == 1 and route[0] == -1
                    counters["reads"] += 1
                rec["bottom"] = ticket["bottom"]
                continue

            target = options[lot]
            f = target["f"]
            n = width + 1
            assert n < len(route) and route.count(-1) == 1
            assert route[:n] == [step[0] for step in target["route"]] + [-1]
            assert all(k[2] >= n for k, m in rows)
            assert all((ep, j) not in offers for j in range(n))
            arrival = ticket["arrival"]
            assert set(arrival) == {"step", "root", "legal", "paid"}
            assert arrival["step"] == n and arrival["root"] == [f, y]
            assert arrival["legal"] == (1 if n == horizon - 1 else size + 1)
            prefix = _delta(arrival["paid"], pr["paid"])
            assert prefix == [0, 0, (width - 1) // 2, n]
            _delta(ticket["end_paid"], arrival["paid"])
            op, draw, issue = ticket["choice"]
            assert _nat(op) and op == route[n] and draw in ("forced", "weighted", "explore")
            assert (draw == "forced") == (arrival["legal"] == 1)
            if draw == "forced":
                assert op == 0
            offer = offers.get((ep, n))
            if offer:
                point = offer["pre"]
                assert point["sampled"] == draw and offer["seal"] == _seal(point)
                assert (point["before"], point["bank"]) == (pr["before"], pr["bank"])
                assert issue == point.get("issue", {}).get("seal")
            else:
                assert issue is None
            counters["reads"] += 1
            stats["recall"] += int(lot == "A")
            stats["declared_new_" + lot] += int(target["candidate"])
            stats["at_" + draw + "_" + lot] += 1
            rec.update(chosen=lot, declined=bool(op), root=[f, y], step=n, choice=op,
                       draw=draw, issue=issue, prefix_paid=prefix, arrival=arrival,
                       compare=target["compare"], predicted=target["forecast"])
            if op:
                stats["declined_" + lot] += 1
                continue

            key = (t, ep, n)
            m = events[key]
            u = m["pre"]
            assert key not in marked and rows and rows[0][0] == key
            marked.add(key)
            assert u["pair"] == [f, y] and u["before"] == pr["before"] and u["bank"] == pr["bank"]
            assert u["carry"] == [ticket["seal"], lot, n, target["forecast"]]
            assert u["assembly"] == ["available", target["forecast"], target["candidate"],
                                       target["learner"]["binary"]]
            assert u["ticket"] == (offer["seal"] if offer else None)
            actual = m["returned"]
            direct = physical(m)
            contact = strict and direct
            hit = actual is not None and actual == target["forecast"]
            chain = contact and hit and fresh(m) and m["answer"] != y
            stats["applied_" + lot] += 1
            stats["answered_" + lot] += int(actual is not None)
            stats["direct_" + lot] += int(direct)
            stats["immediate_" + lot] += int(chain)
            rec.update(applied=True, measurement=inside[0], actual=actual,
                       direct=direct, hit=hit, contact=contact, immediate=chain)
            if lot == "A":
                stats["contact"] += int(contact)
            if not chain:
                continue
            assert inside[0] in products
            compare = target["compare"]
            voted = [k for k in _CONTROLS if compare[k][0] == "available"]
            correct = [k for k in voted if compare[k][1] == actual]
            children = later((t, ep), m)
            extension = any(row["fresh"] for row in children)
            rec.update(voted=voted, correct=correct, later=children, extension=extension)
            if lot != "A":
                continue
            stats["chain"] += 1
            stats["discretionary"] += int(draw == "weighted")
            stats["specific"] += int(not correct)
            stats["specific_all_voted"] += int(not correct and len(voted) == 3)
            stats["specific_partial"] += int(not correct and 0 < len(voted) < 3)
            stats["specific_no_vote"] += int(not voted)
            stats["extension"] += int(extension)
            for name in _CONTROLS:
                stats[name + "_voted"] += int(name in voted)
                stats[name + "_correct"] += int(name in correct)
        for name in _COUNTS:
            key = "carry_" + name
            assert q["cost"].get(key, 0) == counters[name]
            costs[key] += counters[name]

    assert marked == {key for key, m in events.items() if "carry" in m["pre"]}
    assert all(demand.get(key, 0) == count for key, count in costs.items())
    assert stats["paired"] == sum(stats["n_" + lot] for lot in _LOTS)
    assert stats["recall"] == stats["n_A"] and stats["chain"] == stats["immediate_A"]
    stats["qualified"] = int(all(stats["n_" + lot] >= 2 for lot in _LOTS))
    stats["advantage"] = int(stats["chain"] >= 1 and stats["qualified"] and all(
        stats["product_A"] * stats["n_" + lot] > stats["product_" + lot] * stats["n_A"]
        for lot in ("C", "N")))
    return {"counts": dict(stats), "episodes": reports}
