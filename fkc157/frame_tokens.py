"""Normalize a recorded instruction tree and reconcile its assembly receipt."""


def _check_receipt(a, selectors, applications):
    if not (type(a) is dict and len(a) == 4
            and all(type(k) is str and k in ("x", "y", "s", "j") for k in a)):
        raise ValueError("invalid receipt fields")
    x, y, slots, joints = a["x"], a["y"], a["s"], a["j"]
    if not (type(x) is int and type(y) is int and 0 <= x < y
            and type(slots) is list and type(joints) is list
            and len(slots) == len(selectors) and len(slots) + len(joints) <= 32):
        raise ValueError("invalid receipt IDs or counts")

    # The generated selector destinations are already ordered and prefix-free.
    for i, row in enumerate(slots):
        if type(row) is not list or len(row) != 3:
            raise ValueError("invalid selector slot")
        p, q, m = row
        if not (type(p) is str and type(q) is str and (p, q) == selectors[i]
                and type(m) is int and 1 <= m <= 3_200_000):
            raise ValueError("inconsistent selector slot")
        if any(p == old[0] and m != old[2] for old in slots[:i]):
            raise ValueError("inconsistent source size")

    previous = None
    for row in joints:
        if type(row) is not list or len(row) != 4:
            raise ValueError("invalid junction")
        c, closed, n, mask = row
        if not (type(c) is str and len(c) <= 30 and c in applications
                and (previous is None or previous < c) and type(closed) is bool
                and type(n) is int and 4 <= n <= 3_200_000
                and type(mask) is int and mask > 0):
            raise ValueError("inconsistent junction")
        previous = c
        expected = 0
        for i, (_, q, m) in enumerate(slots):
            if m > 1 and q.startswith(c):
                if n < m + 2:
                    raise ValueError("junction too small")
                expected |= 1 << i
        if mask != expected:
            raise ValueError("inconsistent junction mask")


def normalize(program, price, a):
    """Return the structural frame and payload-preserving tuple program."""
    if type(price) is not int or not 1 <= price <= 32:
        raise ValueError("invalid program price")
    remaining = price
    letters, selectors, applications = [], [], []

    def visit(node, q):
        # Charge before descending: even cyclic inputs stop within 33 visits.
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise ValueError("program exceeds price")
        if q is None:
            if type(node) is int and node >= 0:
                return node
            if type(node) not in (tuple, list) or len(node) not in (1, 2):
                raise ValueError("invalid quoted literal")
            return tuple(visit(child, None) for child in node)

        if not (type(node) in (tuple, list) and len(node) in (2, 3)
                and type(node[0]) is str and node[0] in ("a", "l", "s", "q")):
            raise ValueError("invalid instruction")
        op = node[0]
        if len(node) != (3 if op == "a" else 2):
            raise ValueError("invalid instruction arity")
        letters.append(op.upper())
        if op == "a":
            applications.append(q)
            return op, visit(node[1], q + "0"), visit(node[2], q + "1")
        if op == "l":
            return op, visit(node[1], q + "0")
        if op == "q":
            return op, visit(node[1], None)

        path = node[1]
        if not (type(path) in (list, tuple) and len(path) <= 5
                and all(type(i) is int and i in (0, 1) for i in path)):
            raise ValueError("invalid selector path")
        remaining -= len(path)
        if remaining < 0:
            raise ValueError("selector exceeds price")
        selectors.append(("".join(map(str, path)), q))
        return op, tuple(path)

    exact = visit(program, "")
    if remaining:
        raise ValueError("program under price")
    _check_receipt(a, selectors, applications)
    return "".join(letters), exact
