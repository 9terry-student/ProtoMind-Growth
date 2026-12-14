"""Provenance of literal selector occurrences in observed successful chains.

Walk recorded code against its recorded image, never generate an answer.
Positions are edge sequences in relative trees; equal fragments at different
positions remain separate. No previous bank entries are searched here.
"""
from hashlib import sha256
import json


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _indices(values, size):
    _check(type(values) is list and len(values) == size
           and all(type(i) is int and i >= 0 for i in values), "invalid indices")
    return tuple(values)


def _position(values):
    t, ep, step = _indices(values, 3)
    _check(t and ep and step < 9, "invalid receipt position")
    return t, ep, step


def _at(tree, path):
    _check(type(path) is list, "invalid path")
    for i in path:
        _check(type(i) is int and i in (0, 1) and type(tree) is tuple
               and i < len(tree), "missing recorded child")
        tree = tree[i]
    return tree


def _match(source, observed, container):
    # Quotes use JSON arrays, selections use the bank's tuples. Compare in
    # lockstep, including open relative variables, without recursive equality.
    work = [(source, observed)]
    while work:
        left, right = work.pop()
        if type(right) is int:
            _check(type(left) is int and left == right >= 0, "wrong relative variable")
        else:
            _check(type(right) is tuple and type(left) is container
                   and len(left) == len(right) in (1, 2), "wrong literal shape")
            work.extend(zip(left, right, strict=True))


def _scan(code, argument, observed):
    constructors = set()
    selections = []
    work = [(code, observed, ())]
    while work:
        expr, image, give = work.pop()
        _check(type(expr) is list and expr, "invalid committed syntax")
        tag, *args = expr
        if tag == "q":
            literal, = args
            _match(literal, image, list)
        elif tag == "s":
            take, = args
            _match(_at(argument, take), image, tuple)
            selections.append((tuple(take), give))
        else:
            arity = 1 if tag == "l" else 2 if tag == "a" else 0
            _check(arity and type(image) is tuple and len(image) == len(args) == arity,
                   "wrong constructor image")
            constructors.add(give)
            for i in reversed(range(arity)):
                work.append((args[i], image[i], give + (i,)))
    _check(constructors and selections, "missing assembled selection")
    return constructors, selections


def _receipt(short, actual, size):
    at = _position(short["at"])
    row = short["row"]
    f, x = _indices(short["pair"], 2)
    out = short["answer"]
    _check(type(row) is int and row >= 0 and type(out) is int and 0 <= out < size
           and max(f, x) < size, "invalid receipt IDs")
    _check(all(short[k] == actual[k] for k in ("at", "row", "pair", "answer"))
           and actual["direct"] is True and actual["status"] == "ANSWER"
           and actual["kind"] == "DIRECT" and actual["receipt"][:5] ==
           [[f, x], out, row, "ANSWER", "DIRECT"], "disconnected physical receipt")
    _check(type(actual["fresh"]) is bool, "malformed fresh flag")
    if actual["fresh"]:
        _check(f >= 2 and f != x and max(f, x) < out, "invalid fresh receipt")
    return at


def _hit(event):
    # The survey already bound returned to the stored tree. Only equality
    # with an available, precommitted forecast licenses a code inspection.
    a = event["assembly"]
    if a is None:
        return False
    _check(type(a) is list and len(a) == 4 and type(a[2]) is bool and type(a[3]) is bool,
           "malformed forecast")
    if a[0] != "available":
        _check(a[0] in ("outside", "absent", "missing", "bound") and a[1] is None,
               "unknown abstention")
        return False
    _check(type(a[1]) is str and type(event["returned"]) is str, "missing answer word")
    return a[1] == event["returned"]


def _evidence(actual, shapes, cuts):
    f, x = actual["pair"]
    period = actual["at"][0]
    cut = (period - 1) // 4 * 4
    item = cuts[cut]["procedures"][str(f)]["learner"]
    _check(item is not None, "missing active learner")
    code, guard = item["code"], item["guard"]
    data = json.dumps([code, guard], sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("ascii")
    _check(sha256(data).hexdigest() == actual["program"]["signature"],
           "wrong active program")
    argument = shapes[x]
    if guard is not None:
        _check(type(guard) is list and len(guard) == 2 and type(guard[1]) is int,
               "invalid guard")
        node = _at(argument, guard[0])
        token = node if type(node) is int else -len(node)
        _check(guard[1] == token, "recorded input outside guard")
        guard = [list(guard[0]), token]
    made, selections = _scan(code, argument, shapes[actual["answer"]])
    return guard, made, selections


def _pieces(first, second):
    _, created, source = first
    pieces = []
    for take, give in second[2]:
        _check(take and give, "untransformed selector")
        # Stop at a quote or a selector: its literal children are not
        # constructor or selection positions of the emitting program.
        origins = [path for path, pos in source if pos[:len(take)] == take]
        pieces.append(dict(take=list(take), give=list(give), made=take in created,
                           uses=bool(origins), proper=any(origins), thirds=[]))
    return pieces


def _thirds(record, event, pieces, made, shapes, cuts):
    second = record["secondary"]
    z = second["answer"]
    previous = tuple(second["at"])
    prior_row = second["row"]
    # Both receipts are chronologically ordered by the upstream audit.
    # Bind every position, not merely the matching answer or its spelling.
    for short, actual in zip(record["later"], event["later"], strict=True):
        at = _receipt(short, actual, len(shapes))
        row = actual["row"]
        head, arg = actual["pair"]
        n = short["occurrences"]
        _check(at > previous and at[:2] > tuple(record["slot"]) and row > prior_row
               and z in (head, arg) and short["fresh"] is actual["fresh"]
               and type(n) is int and n >= 0 and short["extension"] is (actual["fresh"] and n == 0),
               "inconsistent later receipt")
        previous, prior_row = at, row
        if not short["extension"] or arg != z or not _hit(actual):
            continue
        _, _, selectors = _evidence(actual, shapes, cuts)
        for take, give in selectors:
            _check(take and give, "intact later operand")
            for piece in pieces:
                position = piece["give"]
                if tuple(position[:len(take)]) != take:
                    continue
                built = take in made
                _check(built == (len(take) < len(position)), "invalid selector ancestor")
                piece["thirds"].append(dict(at=list(at), row=row, head=head, w=actual["answer"],
                                             take=list(take), give=list(give), built=built))


def _trace_one(record, event, shapes, cuts):
    t, ep = record["slot"]
    lot, width = record["lot"], record["width"]
    primary, secondary = record["primary"], record["secondary"]
    src, obs = event["source_event"], event["measurement"]
    start = _receipt(primary, src, len(shapes))
    finish = _receipt(secondary, obs, len(shapes))
    f, x = src["pair"]
    g, y = obs["pair"]
    z = obs["answer"]
    _check(lot == event["lot"] == event["chosen"] and lot in ("A", "C")
           and record["slot"] == event["slot"] == [event["t"], event["ep"]]
           and record["cut"] == event["cut"] == (t - 1) // 4 * 4
           and width == event["width"] and width in (1, 3, 5, 7)
           and start[:2] == (t, ep - 1) and finish == (t, ep, width + 1)
           and src["row"] < obs["row"] and src["answer"] == y and f != g
           and event["source_pair"] == [f, x] and event["root"] == [g, y]
           and event["source"] == [ep - 1, start[2], src["row"], src["receipt"][-1], f, y],
           "wrong carry chain")
    _check(event["applied"] and event["contact"] and event["hit"] and event["immediate"]
           and src["fresh"] and obs["fresh"] and _hit(src) and _hit(obs)
           and primary["signature"] == src["program"]["signature"]
           and secondary["signature"] == obs["program"]["signature"] == event["options"][lot]["program"]
           and event["options"][lot]["f"] == g and event["predicted"] == obs["returned"]
           and secondary["occurrences"] == 0, "wrong chain commitment")
    first = _evidence(src, shapes, cuts)
    second = _evidence(obs, shapes, cuts)
    pieces = _pieces(first, second)
    _thirds(record, event, pieces, second[1], shapes, cuts)
    return dict(slot=[t, ep], lot=lot, guard=second[0], x=x, y=y, z=z, pieces=pieces)


def trace(texture, register, shapes, cuts):
    """One record per A/C transformation; multiplicity stays within its row."""
    immediate = (event for event in register["episodes"] if event["applied"] and event["immediate"])
    rows = []
    previous = None
    for record, event in zip(texture["records"], immediate, strict=True):
        slot = _indices(record["slot"], 2)
        _check((previous is None or previous < slot) and record["slot"] == event["slot"]
               and record["lot"] == event["lot"] and type(record["transform"]) is bool
               and record["transform"] == (record["secondary"]["occurrences"] == 0),
               "invalid texture order or transformation")
        previous = slot
        if record["transform"]:
            rows.append(_trace_one(record, event, shapes, cuts))
    return {"records": rows}
