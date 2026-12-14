"""Exact literal witnesses in prefixes of the recorded insertion order.

An occurrence may be open. No closure, binder shift, application, projection
or semantic equivalence is inferred. All reported witnesses are bank IDs.
"""
from collections import defaultdict


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _natural(n):
    return type(n) is int and n >= 0


def _path(value, proper=True):
    _require(type(value) is list and (value or not proper)
             and all(type(i) is int and i in (0, 1) for i in value), "invalid path")
    return tuple(value)


def _position(value, width):
    _require(type(value) is list and len(value) == width and all(map(_natural, value))
             and value[0] > 0 and value[1] > 0, "invalid position")
    return tuple(value)


def _token(node):
    if _natural(node):
        return node
    _require(type(node) is tuple and len(node) in (1, 2), "invalid relative tree")
    return -len(node)


def _locate(node, path):
    for i in path:
        if _token(node) >= 0 or i >= len(node):
            return None
        node = node[i]
    _token(node)
    return node


def _guard(value):
    if value is None:
        return None
    _require(type(value) is list and len(value) == 2 and type(value[1]) is int
             and value[1] >= -2, "invalid guard")
    return _path(value[0], proper=False), value[1]


def _accepts(tree, guard):
    if guard is None:
        return True
    path, token = guard
    node = _locate(tree, path)
    return node is not None and _token(node) == token


def _walk(tree, symbols, trie=None, bank_id=None, anywhere=None, matched=None):
    """Intern requested fragments, or look them up during a single bank scan.

    Variables have negative codes. A constructor's positive code identifies
    the exact tuple of child codes, not a digest. Zero means unrecognized:
    a subtree with an unknown child cannot be any requested tree. Only the
    requests populate symbols. The trie follows just the queried positions.
    """
    build = bank_id is None
    stack = [(tree, trie, 0)]
    codes = []
    while stack:
        node, branch, arity = stack.pop()
        if arity:
            right = codes.pop()
            key = (right,) if arity == 1 else (codes.pop(), right)
            code = symbols.setdefault(key, len(symbols) + 1) if build else symbols.get(key, 0)
        elif type(node) is int:
            if node < 0:
                raise ValueError("negative variable")
            code = -node - 1
        else:
            if type(node) is not tuple or len(node) not in (1, 2):
                raise ValueError("invalid relative tree")
            stack.append((None, branch, len(node)))
            if len(node) == 2:
                stack.append((node[1], branch.get(1) if branch else None, 0))
            stack.append((node[0], branch.get(0) if branch else None, 0))
            continue
        codes.append(code)
        if not build and code:
            if code in anywhere and anywhere[code] is None:
                anywhere[code] = bank_id
            if branch and "at" in branch:
                atom = branch["at"].get(code)
                if atom is not None:
                    matched.add(atom)
    return codes.pop()


def _earlier(value, limit):
    return value if value is not None and value < limit else None


def inventory(trace_result, shapes):
    """Find the earliest existential witnesses, preserving occurrence order."""
    symbols, memo, anywhere, trie = {}, {}, {}, {}
    requests = []
    waiting = defaultdict(dict)
    cutoff = 0

    def observed(index, path):
        key = (index, path)
        if key not in memo:
            node = _locate(shapes[index], path)
            _require(node is not None, "missing recorded occurrence")
            memo[key] = _walk(node, symbols)
        return memo[key]

    previous = None
    _require(type(trace_result["records"]) is list, "invalid trace rows")
    for row in trace_result["records"]:
        slot = _position(row["slot"], 2)
        lot = row["lot"]
        x, y, z = row["x"], row["y"], row["z"]
        _require(lot in ("A", "C") and all(map(_natural, (x, y, z)))
                 and x < y < z < len(shapes), "invalid chain")
        if previous is not None:
            _require(previous[0] < slot and previous[1] <= y, "out-of-order chain")
        previous = slot, z
        guard = _guard(row["guard"])
        _require(_accepts(shapes[y], guard), "observed argument outside guard")
        _require(type(row["pieces"]) is list and row["pieces"], "no recorded selections")
        details = []
        cutoff = max(cutoff, y)
        for piece in row["pieces"]:
            take, give = _path(piece["take"]), _path(piece["give"])
            code = observed(y, take)
            _require(code == observed(z, give), "selection image mismatch")
            anywhere[code] = None
            atom = take, code
            branch = trie
            for i in take:
                branch = branch.setdefault(i, {})
            branch.setdefault("at", {})[code] = atom
            thirds = []
            _require(type(piece["thirds"]) is list, "invalid later witnesses")
            for third in piece["thirds"]:
                at = _position(third["at"], 3)
                head, w = third["head"], third["w"]
                _require(at[:2] > slot and _natural(third["row"]) and _natural(head)
                         and _natural(w) and 2 <= head < w and head != z
                         and z < w < len(shapes), "invalid extension")
                source, target = _path(third["take"]), _path(third["give"])
                _require(give[:len(source)] == source, "unrelated extension occurrence")
                larger = observed(z, source)
                # Equality of this entire subtree also certifies the original
                # selection at target + give[len(source):] inside w.
                _require(larger == observed(w, target), "extension image mismatch")
                anywhere[larger] = None
                thirds.append(larger)
                cutoff = max(cutoff, z)
            details.append((atom, thirds))

        # Repeated occurrences remain in details but do not create new
        # constraints. Identical requests share one first-match search.
        required = frozenset(atom for atom, _ in details)
        request = required, guard
        pivot = max(required, key=lambda a: (len(a[0]), a))
        bucket = waiting[pivot]
        bucket[request] = max(y, bucket.get(request, 0))
        requests.append((slot, lot, y, z, request, details))

    same, joint, passed = {}, {}, {}
    for index in range(cutoff):
        tree = shapes[index]
        matched = set()
        _walk(tree, symbols, trie, index, anywhere, matched)
        for atom in matched:
            same.setdefault(atom, index)
            if atom not in waiting:
                continue
            bucket = waiting[atom]
            for request, limit in list(bucket.items()):
                required, guard = request
                if index >= limit:
                    del bucket[request]
                elif required <= matched:
                    joint.setdefault(request, index)
                    if _accepts(tree, guard):
                        passed[request] = index
                        del bucket[request]
            if not bucket:
                del waiting[atom]

    # An ID shared between several queries may be early for one but not
    # another. Never use y itself for either same-position or joint credit.
    records = []
    for slot, lot, y, z, request, details in requests:
        pieces = [dict(old=_earlier(anywhere[atom[1]], y), same=_earlier(same.get(atom), y),
                       thirds=[_earlier(anywhere[v], z) for v in thirds])
                  for atom, thirds in details]
        records.append(dict(slot=list(slot), lot=lot, y=y, z=z,
                            together=_earlier(joint.get(request), y),
                            accepted=_earlier(passed.get(request), y), pieces=pieces))
    return {"records": records}
