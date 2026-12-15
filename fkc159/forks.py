"""Count pairs of distinct measured children and retain their first witnesses."""


def _end(word, start):
    """Find the exclusive end of one complete prefix subtree."""
    pending = 1
    while pending:
        if start == len(word) or word[start] not in "ALQS":
            raise ValueError("invalid or incomplete frame")
        op = word[start]
        if op == "A":
            pending += 1
        elif op != "L":
            pending -= 1
        start += 1
    return start


def _validate(y, rows):
    if type(y) is not int or y <= 0 or type(rows) is not list or len(rows) > 256:
        raise ValueError("invalid parent or child table")
    heads, children, onward = [], [], []
    previous = y
    for row in rows:
        if type(row) is not list or len(row) != 6:
            raise ValueError("invalid child row")
        z, h, sides, proved, word, via = row
        if type(word) is not str or any(type(v) is not int or v < 0
                                        for v in (z, h, sides, proved, via)):
            raise ValueError("invalid child field")
        if z <= previous or h >= z or h == y or h in heads:
            raise ValueError("invalid child order or receiver")
        previous = z
        children.append(z)
        heads.append(h)
        if sides not in (1, 2, 3) or proved not in (0, 1, 2) or (sides & proved) != proved:
            raise ValueError("invalid transfer or proof side")
        if not proved:
            if word or via:
                raise ValueError("frame or onward credit without a proof")
            continue
        if not 3 <= len(word) <= 32 or word[0] != "A":
            raise ValueError("expected application frame")
        right = _end(word, 1)
        if _end(word, right) != len(word) or word[1 if proved == 1 else right] != "S":
            raise ValueError("trailing data or missing immediate selector")
        if via:
            if via <= z or via in onward:
                raise ValueError("invalid onward credit")
            onward.append(via)
    if any(w in children for w in onward):
        raise ValueError("onward credit duplicates a child")


def forks(y, rows):
    """Visit each pair once in increasing output-ID order."""
    _validate(y, rows)
    labels = ("pair", "opposed", "target", "switched", "prior_heads", "third")
    counts = {label: 0 for label in labels}
    first = {label: [] for label in labels}

    def record(label, left, right):
        if not counts[label]:
            first[label] = [left, right]
        counts[label] += 1

    for i, (z, h, sides, proof, word, via) in enumerate(rows):
        for j in range(i + 1, len(rows)):
            other, head, mask, side, frame, onward = rows[j]
            record("pair", z, other)
            if (sides | mask) == 3:
                record("opposed", z, other)
            if proof and side and proof != side:
                record("target", z, other)
                if word != frame:
                    record("switched", z, other)
                if h < y and head < y:
                    record("prior_heads", z, other)
                if via or onward:
                    record("third", z, other)
    return {"n": counts, "first": first}
