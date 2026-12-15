"""Mark individual selector occurrences in two certified prefix frames."""


def _nat(n):
    return type(n) is int and n >= 0


def _path(p, limit):
    return type(p) is str and len(p) <= limit and all(bit in "01" for bit in p)


def _parse(word):
    if type(word) is not str or not 1 <= len(word) <= 32:
        raise ValueError("invalid frame length")
    pending, paths, selectors = [""], [], []
    for pos, op in enumerate(word):
        if not pending or op not in "ALSQ":
            raise ValueError("invalid or trailing instruction")
        path = pending.pop()
        paths.append(path)
        if op == "A":
            pending.append(path + "1")
        if op in "AL":
            pending.append(path + "0")
        elif op == "S":
            selectors.append(pos)
    if pending:
        raise ValueError("incomplete frame")
    return paths, selectors


def _validate(receipt, word):
    if (type(receipt) is not dict or len(receipt) != 4
            or any(type(k) is not str or k not in ("x", "y", "s", "j") for k in receipt)):
        raise ValueError("invalid receipt")
    x, y, slots, joints = receipt["x"], receipt["y"], receipt["s"], receipt["j"]
    if not (_nat(x) and _nat(y) and x < y):
        raise ValueError("invalid bank IDs")
    if type(slots) is not list or type(joints) is not list or len(slots) + len(joints) > 32:
        raise ValueError("invalid occurrence lists")

    paths, selectors = _parse(word)
    if len(slots) != len(selectors):
        raise ValueError("wrong selector count")
    for i, slot in enumerate(slots):
        if type(slot) is not list or len(slot) != 3:
            raise ValueError("invalid slot")
        p, q, m = slot
        # S leaves of the parsed tree are already ordered and prefix-free.
        if not (_path(p, 5) and _path(q, 31) and q == paths[selectors[i]]
                and _nat(m) and 1 <= m <= 3_200_000):
            raise ValueError("invalid selector location or size")
        if any(slots[j][0] == p and slots[j][2] != m for j in range(i)):
            raise ValueError("inconsistent repeated selection")

    spans = []
    for joint in joints:
        if type(joint) is not list or len(joint) != 4:
            raise ValueError("invalid junction")
        c, closed, n, mask = joint
        if not (_path(c, 30) and c in paths and type(closed) is bool
                and _nat(n) and 4 <= n <= 3_200_000 and _nat(mask) and mask > 0):
            raise ValueError("invalid junction fields")
        start = paths.index(c)
        if word[start] != "A" or (spans and start <= spans[-1][0]):
            raise ValueError("missing or unordered application")
        expected = 0
        for j, (_, q, m) in enumerate(slots):
            if m > 1 and q.startswith(c):
                expected |= 1 << j
                if n < m + 2:
                    raise ValueError("junction too small")
        if mask != expected:
            raise ValueError("incorrect junction mask")
        stop = start + 1
        while stop < len(paths) and paths[stop].startswith(c):
            stop += 1
        spans.append((start, stop))
    return selectors, spans


def _mark(word, span, pos):
    start, stop = span
    return word[start:pos] + "H" + word[pos + 1:stop]


def join(a, b, wa, wb, target):
    """Preserve target order, then slot order; never infer additional transfers."""
    left, spans_a = _validate(a, wa)
    right, spans_b = _validate(b, wb)
    if a["y"] != b["x"] or type(target) is not list:
        raise ValueError("invalid transfer input")
    previous, result = None, []
    for triple in target:
        if (type(triple) is not list or len(triple) != 3 or not all(map(_nat, triple))
                or (previous is not None and triple <= previous)):
            raise ValueError("invalid or unordered target")
        previous = triple
        i, t, k = triple
        if i >= len(spans_a) or t >= len(right) or k >= len(spans_b):
            raise ValueError("target index out of range")
        c, _, n, mask = a["j"][i]
        p, _, m = b["s"][t]
        if not p or not c.startswith(p) or not b["j"][k][3] & (1 << t):
            raise ValueError("wrong carrying selector")
        if p != c:
            if m <= n:
                raise ValueError("invalid strict container size")
            continue
        if m != n:
            raise ValueError("wrong direct transfer size")
        fb = _mark(wb, spans_b[k], right[t])
        for j, pos in enumerate(left):
            if mask & (1 << j):
                result.append([i, t, k, j, _mark(wa, spans_a[i], pos), fb])
    return result
