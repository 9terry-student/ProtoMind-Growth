"""Compact witnesses from an observed selector tape and exact bank metadata."""


def _encode(path, limit):
    if (type(path) is not tuple or len(path) > limit
            or any(type(i) is not int or i not in (0, 1) for i in path)):
        raise ValueError("invalid selector path")
    return "".join(map(str, path))


def _arity(node):
    if type(node) is int and node >= 0:
        return 0
    if type(node) is tuple and len(node) in (1, 2):
        return len(node)
    raise ValueError("invalid visited shape")


def _metadata(lookup, ident, path):
    try:
        record = lookup(ident, path)
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("invalid bank position") from exc
    if type(record) is not tuple or len(record) != 3:
        raise ValueError("invalid position metadata")
    owner, closed, units = record
    if not (type(owner) is int and 0 <= owner <= ident and type(closed) is bool
            and type(units) is int and 1 <= units <= 3_200_000):
        raise ValueError("invalid owner, closure or size")
    return record


def build(x, y, answer, tape, lookup):
    """Join only selected occurrences and their observed application ancestors."""
    if not (type(x) is int and type(y) is int and 0 <= x < y and callable(lookup)):
        raise ValueError("invalid receipt context")
    if type(tape) is not list or len(tape) > 32:
        raise ValueError("invalid selector tape")
    _arity(answer)
    paths = []
    previous = None
    for entry in tape:
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError("invalid selector pair")
        p, q = entry
        source, output = _encode(p, 5), _encode(q, 31)
        if previous is not None and (output <= previous or output.startswith(previous)):
            raise ValueError("unordered or overlapping selector outputs")
        previous = output
        paths.append((p, q, source, output))

    slots, junctions = [], []
    inputs, applications = {}, {}
    for i, (p, q, source, output) in enumerate(paths):
        node = answer
        binary = []
        for depth, step in enumerate(q):
            arity = _arity(node)
            if step >= arity:
                raise ValueError("selector leaves the observed answer")
            if arity == 2:
                binary.append(depth)
            node = node[step]

        arity = _arity(node)
        selected = _metadata(lookup, x, p)
        observed = _metadata(lookup, y, q)
        if selected != observed or inputs.setdefault(source, selected) != selected:
            raise ValueError("inconsistent selector evidence")
        _, closed, units = selected
        if (not arity and (units != 1 or closed)) or units < arity + 1:
            raise ValueError("shape and selector metadata disagree")
        slots.append([source, output, units])
        if units == 1:
            continue

        # Bits refer to all tape positions, including gaps for leaf selections.
        for depth in binary:
            c = output[:depth]
            mask, largest = applications.get(c, (0, 0))
            applications[c] = (mask | (1 << i), max(largest, units))

    for c in sorted(applications):
        mask, largest = applications[c]
        owner, closed, units = _metadata(lookup, y, tuple(map(int, c)))
        if units < largest + 2:
            raise ValueError("application smaller than its selected contribution")
        if owner == y:
            if len(slots) + len(junctions) >= 32:
                raise ValueError("oversized joint receipt")
            junctions.append([c, closed, units, mask])
    return dict(x=x, y=y, s=slots, j=junctions)
