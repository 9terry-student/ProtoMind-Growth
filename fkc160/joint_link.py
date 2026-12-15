"""Join two compact occurrence receipts without consulting syntax or forecasts."""


def _nat(value):
    return type(value) is int and value >= 0


def _path(value, limit):
    return type(value) is str and len(value) <= limit and all(c in "01" for c in value)


def _dual_slots(slots, path, mask):
    """Bits participating in at least one opposite-child, disjoint-source pair."""
    bits = 0
    depth = len(path)
    for a, (p, q, _) in enumerate(slots):
        if not mask & (1 << a):
            continue
        for b in range(a):
            if not mask & (1 << b):
                continue
            other, output, _ = slots[b]
            if (q[depth] != output[depth] and not p.startswith(other)
                    and not other.startswith(p)):
                bits |= (1 << a) | (1 << b)
    return bits


def _validate(receipt):
    if type(receipt) is not dict or set(receipt) != {"x", "y", "s", "j"}:
        raise ValueError("invalid receipt fields")
    x, y = receipt["x"], receipt["y"]
    slots, junctions = receipt["s"], receipt["j"]
    if not (_nat(x) and _nat(y) and x < y):
        raise ValueError("invalid bank order")
    if type(slots) is not list or type(junctions) is not list or len(slots) + len(junctions) > 32:
        raise ValueError("invalid occurrence lists")

    previous = None
    sizes = {}
    for slot in slots:
        if type(slot) is not list or len(slot) != 3:
            raise ValueError("invalid slot")
        p, q, n = slot
        if not (_path(p, 5) and _path(q, 31) and _nat(n) and 1 <= n <= 3_200_000):
            raise ValueError("invalid selector path or size")
        # A prefix in lexical order would already conflict with its successor.
        if previous is not None and (q <= previous or q.startswith(previous)):
            raise ValueError("unordered or overlapping selector outputs")
        previous = q
        if sizes.setdefault(p, n) != n:
            raise ValueError("inconsistent size at repeated source")

    previous = None
    dual = []
    for junction in junctions:
        if type(junction) is not list or len(junction) != 4:
            raise ValueError("invalid junction")
        c, closed, n, mask = junction
        if not (_path(c, 30) and type(closed) is bool and _nat(n) and 4 <= n <= 3_200_000
                and _nat(mask) and mask > 0):
            raise ValueError("invalid junction path, closure, size or mask")
        if previous is not None and c <= previous:
            raise ValueError("unordered junctions")
        previous = c
        expected = largest = 0
        for i, (_, q, units) in enumerate(slots):
            if c.startswith(q):
                raise ValueError("junction inside selector output")
            if units > 1 and q.startswith(c):
                expected |= 1 << i
                largest = max(largest, units)
        if mask != expected or n < largest + 2:
            raise ValueError("wrong compound membership or junction size")
        dual.append(_dual_slots(slots, c, mask))
    return dual


def link(left, right, contains_parent, contains_child):
    """Return ordered witnesses; equal content at different slots preserves multiplicity."""
    if (type(contains_parent) is not bool or type(contains_child) is not bool
            or (contains_parent and contains_child)):
        raise ValueError("invalid containment flags")
    left_dual = _validate(left)
    right_dual = _validate(right)
    if left["y"] != right["x"]:
        raise ValueError("different intermediate IDs")

    retained, extended, target, dual = [], [], [], []
    for i, (c, _, n, _) in enumerate(left["j"]):
        for r, (p, _, units) in enumerate(right["s"]):
            if not c.startswith(p):
                continue
            if (p == c and units != n) or (p != c and units <= n):
                raise ValueError("inconsistent retained subtree size")
            retained.append([i, r])
            for k, (_, _, _, mask) in enumerate(right["j"]):
                if not mask & (1 << r):
                    continue
                extended.append([i, r, k])
                if not p or contains_parent or contains_child:
                    continue
                target.append([i, r, k])
                if left_dual[i] and right_dual[k] & (1 << r):
                    dual.append([i, r, k])
    return dict(retained=retained, extended=extended, target=target, dual=dual)
