"""Check a single supplied de Bruijn occurrence against observed normal terms."""


def _validate(term):
    pending = [(term, 0)]
    while pending:
        node, depth = pending.pop()
        if type(node) is int:
            if not 0 <= node < depth:
                raise ValueError("invalid or free variable")
        elif type(node) is not tuple or len(node) not in (1, 2):
            raise ValueError("invalid lambda syntax")
        elif len(node) == 1:
            pending.append((node[0], depth + 1))
        else:
            left, right = node
            if type(left) is tuple and len(left) == 1:
                raise ValueError("non-normal application")
            pending.append((right, depth))
            pending.append((left, depth))


def _same(a, b):
    pending = [(a, b)]
    while pending:
        left, right = pending.pop()
        if type(left) is not type(right):
            return False
        if type(left) is int:
            if left != right:
                return False
        elif len(left) != len(right):
            return False
        else:
            pending.extend(zip(left, right))
    return True


def shell(h, y, z, q):
    """Classify the context at q; never construct or reduce an output."""
    if not (type(q) is str and 1 <= len(q) <= 31 and all(c in "01" for c in q)):
        raise ValueError("invalid location")
    for term in (h, y, z):
        _validate(term)
    if not (type(h) is tuple and len(h) == 1 and type(y) is tuple and len(y) == 1
            and type(y[0]) is tuple and len(y[0]) == 2):
        raise ValueError("invalid receiver or body")

    # Check the entire destination before any ordinary context failure.
    destination = z
    for c in q:
        parent = destination
        step = int(c)
        if type(parent) is not tuple or step >= len(parent):
            raise ValueError("missing destination")
        destination = parent[step]
    if len(parent) != 2 or not _same(destination, y[0]):
        raise ValueError("destination is not the supplied application body")

    left, right = h[0], z
    binders = 0
    for c in q:
        if type(left) is not tuple or len(left) != len(right):
            return "context", 0
        step = int(c)
        if len(left) == 1:
            binders += 1
        elif not _same(left[1 - step], right[1 - step]):
            return "context", 0
        left, right = left[step], right[step]

    if not binders:
        return "unbound", 0
    if not (type(left) is tuple and len(left) == 2
            and type(left[0]) is int and left[0] == binders
            and type(left[1]) is int and left[1] == 0):
        return "head", binders
    return "proved", binders
