"""Validate the supplied full reference and its measured gates, without fitting."""
from hashlib import sha256
import json


_OPENINGS = (20, 24, 28)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _number(value):
    return type(value) is int and value >= 0


def _sha(value):
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False,
                         separators=(",", ":"))
    return sha256(encoded.encode("ascii")).hexdigest()


def _identifier(name):
    return (type(name) is str and len(name) == 64
            and all(c in "0123456789abcdef" for c in name))


def _admits(shape, guard):
    # Only descend the recorded path. Siblings are not features of this check.
    path, criterion = guard
    for child in path:
        if _number(shape):
            return False
        _require(type(shape) in (list, tuple) and len(shape) in (1, 2), "invalid path node")
        if child >= len(shape):
            return False
        shape = shape[child]
    if _number(shape):
        return shape == criterion
    _require(type(shape) in (list, tuple) and len(shape) in (1, 2), "invalid terminal node")
    return -len(shape) == criterion


def _indices(rows):
    _require(type(rows) is list and all(map(_number, rows))
             and all(a < b for a, b in zip(rows, rows[1:])), "invalid row sequence")
    return rows


def _reference(b, member, cuts, history, shapes, names):
    h, error, good, _ = member
    case = cuts[b]["procedures"][str(h)]
    full = case["learner"]
    old = cuts[b - 4]["procedures"][str(h)]["learner"]
    guard = full["guard"]
    _require(type(guard) is list and len(guard) == 2
             and type(guard[0]) is list and len(guard[0]) <= 4
             and all(_number(j) and j <= 1 for j in guard[0])
             and type(guard[1]) is int and guard[1] >= -2, "invalid full guard")
    _require(case["status"] == "REVISE" and _number(full["n"]) and _number(old["n"])
             and full["n"] == old["n"] > 0 and _sha(full["code"]) == _sha(old["code"])
             and _sha(guard) != _sha(old.get("guard")), "invalid revision")
    objections = case["incumbent_objections"]
    _require(type(objections) is list and all(map(_number, objections)) and error in objections,
             "objection not recorded")
    positive = set(_indices(full["positive"]))
    adverse = set(_indices(full["adverse"]))
    undefined = set(_indices(full["undefined"]))
    _require(2 <= len(history) <= 256 and error in adverse and good in positive
             and len(positive) + len(adverse) + len(undefined) == len(history)
             and positive | adverse | undefined == set(history), "incomplete full labels")

    inputs, reply_ids, reply_names = set(), {}, {}
    admitted, answers = [], set()
    for r, (x, y) in history.items():
        _require(x not in inputs and (r not in (good, error) or x != h),
                 "repeated input or self witness")
        inputs.add(x)
        name = names[y]
        _require(_identifier(name) and reply_ids.setdefault(name, y) == y
                 and reply_names.setdefault(y, name) == name, "ambiguous reply name")
        if _admits(shapes[x], guard):
            _require(r in positive, "full guard admits a nonpositive row")
            admitted.append(r)
            answers.add(name)
    _require(len(answers) >= 2 and _indices(full["support"]) == admitted,
             "invalid full support")
    return _sha([full["code"], guard]), guard


def _references(panels, cuts, pages, cache, shapes, names):
    _require(type(pages) is list and len(pages) == 32 and type(cache) is list
             and type(shapes) is list and type(names) is list and len(shapes) == len(names),
             "invalid history dimensions")
    end = 0
    for t, page in enumerate(pages, 1):
        limit = page["rows_before"]
        _require(_number(page["period"]) and page["period"] == t
                 and _number(limit) and end <= limit <= len(cache), "invalid page boundary")
        end = limit
    _require(isinstance(panels, dict) and set(panels) == set(_OPENINGS)
             and all(map(_number, panels)), "invalid panel cuts")
    _require(isinstance(cuts, dict) and all(map(_number, cuts)), "invalid review indices")
    last_cut = {}
    for b in _OPENINGS:
        panel = panels[b]
        _require(type(panel) is list and len(panel) <= 4, "invalid panel size")
        previous = 1
        for member in panel:
            _require(type(member) is list and len(member) == 4 and all(map(_number, member[:3]))
                     and type(member[3]) is bool and previous < member[0] < len(names),
                     "invalid panel order or member")
            previous = member[0]
            last_cut[previous] = b

    # Stream physical successes up to each opening, never a later fit.
    # For unrelated heads only the receiver ID is needed.
    history = {h: {} for h in last_cut}
    references = {b: {} for b in _OPENINGS}
    cursor = 0
    for b in _OPENINGS:
        if not panels[b]:
            continue
        limit = pages[b]["rows_before"]
        for r in range(cursor, limit):
            row = cache[r]
            h = row[0]
            if last_cut.get(h, 0) < b:
                continue
            _require(type(row) is list and len(row) == 3 and _number(h)
                     and _number(row[1]) and row[1] < len(names), "invalid physical input")
            y = row[2]
            if y is not None:
                _require(_number(y) and y < len(names) and len(history[h]) < 256,
                         "invalid physical answer or excessive evidence")
                history[h][r] = (row[1], y)
        cursor = limit
        for member in panels[b]:
            h = member[0]
            references[b][h] = _reference(b, member, cuts, history[h], shapes, names)
    return references


def _gate(readings, admitted):
    bare = readings["X"]
    _require(type(bare) is list and len(bare) == 3 and type(bare[0]) is str
             and type(bare[2]) is bool, "invalid X reading")
    state, name, fresh = bare
    if state == "available":
        _require(_identifier(name), "invalid X word")
    else:
        _require(state in ("bound", "missing") and name is None and not fresh,
                 "invalid X non-emission")
    current = readings["L"]
    expected = bare if admitted else ["outside", None, False]
    _require(type(current) is list and len(current) == 3
             and all(type(v) is type(w) and v == w for v, w in zip(current, expected)),
             "full reading disagrees with reference")
    return 1 if admitted else -1


def _position(at):
    return (type(at) is tuple and len(at) == 3 and all(map(_number, at))
            and 1 <= at[0] <= 32 and at[1] >= 1 and at[2] <= 8)


def _contacts(tags, index, references, shapes):
    _require(isinstance(tags, dict) and isinstance(index, dict), "invalid contact maps")
    for at, tag in tags.items():
        _require(_position(at) and at[0] >= 21 and type(tag) is tuple and len(tag) == 4
                 and all(_number(i) and i < len(shapes) for i in tag[:2])
                 and all(type(v) is int and v in (-1, 0, 1) for v in tag[2:]),
                 "invalid omission tag")
    result = {}
    for at, sample in index.items():
        _require(_position(at), "invalid contact position")
        if at[0] < 21:
            continue
        b = ((at[0] - 1) // 4) * 4
        panel = references[b]
        if not panel:
            continue
        pair = sample["pair"]
        h = pair[0]
        if h not in panel:
            continue
        _require(at in tags and type(pair) is list and len(pair) == 2 and h != pair[1]
                 and all(map(_number, pair)) and tuple(pair) == tags[at][:2],
                 "missing tag or wrong input pair")
        version, guard = panel[h]
        _require(type(sample["at"]) is list and all(map(_number, sample["at"]))
                 and sample["at"] == list(at) and _number(sample["cut"]) and sample["cut"] == b
                 and sample["learner"] == version, "misaligned reference")
        result[at] = _gate(sample["readings"], _admits(shapes[pair[1]], guard))
    _require(result.keys() == tags.keys(), "unmatched tags")
    return result


def audit(tags, index, panels, cuts, pages, cache, shapes, names):
    """Validate each enrolled fit, even if no measured contact refers to it."""
    try:
        references = _references(panels, cuts, pages, cache, shapes, names)
        return _contacts(tags, index, references, shapes)
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("malformed full-reference evidence") from exc
