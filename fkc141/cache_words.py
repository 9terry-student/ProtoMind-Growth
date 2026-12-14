"""Shortest stock-action witnesses from prefixes of a measured cache."""


def _id(value):
    return type(value) is int and value >= 0


def _validate(menu, cache, cutoffs):
    if (type(menu) is not list or not 2 <= len(menu) <= 38
            or not all(_id(x) for x in menu) or len(set(menu)) != len(menu)):
        raise ValueError("invalid action menu")
    if type(cache) is not list or type(cutoffs) is not list or not cutoffs:
        raise ValueError("expected cache rows and at least one cutoff")
    prior = 0
    for h in cutoffs:
        if not _id(h) or not prior <= h <= len(cache):
            raise ValueError("invalid cache prefix")
        prior = h

    # Check the complete ledger, including failures and rows beyond the last cut.
    seen = set()
    for row in cache:
        if type(row) is not list or len(row) != 3:
            raise ValueError("invalid cache row")
        u, v, z = row
        if not (_id(u) and _id(v) and (z is None or _id(z))):
            raise ValueError("invalid cache ID")
        pair = (u, v)
        if pair in seen:
            raise ValueError("repeated cache input")
        seen.add(pair)


def certify(menu, cache, cutoffs):
    """Return one ID -> (word, physical rows) map per exclusive cutoff."""
    _validate(menu, cache, cutoffs)
    best = {x: ((a,), ()) for a, x in enumerate(menu, 1)}
    result = []
    prior = 0
    for h in cutoffs:
        if h > prior:
            # Earlier witnesses remain valid. Revisit even old edges: a newly
            # shorter or lexicographically earlier operand may improve them.
            for length in (3, 5, 7, 9):
                for i in range(h):
                    u, v, z = cache[i]
                    if z is None:
                        continue
                    old = best.get(z)
                    if old is not None and len(old[0]) < length:
                        continue
                    # Both children are strictly shorter, hence already final
                    # for this prefix. Same-layer updates cannot feed one another.
                    left = best.get(u)
                    right = best.get(v)
                    if left is None or right is None or len(left[0]) + len(right[0]) + 1 != length:
                        continue
                    word = left[0] + right[0] + (0,)
                    if old is None or len(old[0]) > length or word < old[0]:
                        best[z] = (word, left[1] + right[1] + (i,))
            prior = h
        # Keep maps separate even for repeated counts; witness tuples are immutable.
        result.append(best.copy())
    return result
