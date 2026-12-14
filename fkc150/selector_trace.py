"""Check an observed answer against its logged selectors, literals and constructors."""


def _arity(node, lists):
    if type(node) is int and node >= 0:
        return 0
    if (type(node) is tuple or (lists and type(node) is list)) and len(node) in (1, 2):
        return len(node)
    raise ValueError("invalid syntax node")


def _equal(first, second, first_lists, second_lists):
    pending = [(first, second)]
    while pending:
        a, b = pending.pop()
        n = _arity(a, first_lists)
        if n != _arity(b, second_lists):
            return False
        if not n:
            if a != b:
                return False
        else:
            for j in reversed(range(n)):
                pending.append((a[j], b[j]))
    return True


def same(shape1, shape2):
    """Compare exact syntax iteratively; a stored literal may use lists."""
    return _equal(shape1, shape2, True, True)


def _literal_size(literal, remaining):
    # Validate the entire quote independently of the observed answer.
    pending = [literal]
    count = 0
    while pending:
        node = pending.pop()
        count += 1
        if count > remaining:
            raise ValueError("quote exceeds program price")
        if _arity(node, True):
            pending.extend(node)
    return count


def _selected(operand, path):
    if type(path) not in (list, tuple) or len(path) > 5:
        raise ValueError("invalid selector path")
    node = operand
    for j in path:
        if type(j) is not int or j not in (0, 1) or j >= _arity(node, False):
            raise ValueError("invalid selector step")
        node = node[j]
    return node


def trace(program, price, operand, answer):
    """Return every (input path, output path) in logged program order."""
    if type(price) is not int or not 1 <= price <= 32:
        raise ValueError("invalid program price")
    pending = [(program, answer, ())]
    selectors = []
    remaining = price
    while pending:
        code, observed, q = pending.pop()
        if (type(code) not in (list, tuple) or not code or type(code[0]) is not str
                or code[0] not in ("s", "q", "l", "a")
                or len(code) != (3 if code[0] == "a" else 2)):
            raise ValueError("invalid program instruction")
        op = code[0]
        remaining -= 1
        if remaining < 0:
            raise ValueError("program exceeds price")

        if op == "s":
            path = code[1]
            piece = _selected(operand, path)
            remaining -= len(path)
            if remaining < 0 or not _equal(piece, observed, False, False):
                raise ValueError("unfunded or inconsistent selector")
            selectors.append((tuple(path), q))
        elif op == "q":
            literal = code[1]
            remaining -= _literal_size(literal, remaining)
            if not _equal(literal, observed, True, False):
                raise ValueError("quote disagrees with answer")
        else:
            n = 1 if op == "l" else 2
            if _arity(observed, False) != n:
                raise ValueError("wrong answer arity")
            # Right first onto the stack so repeated selectors emerge left first.
            for j in reversed(range(n)):
                pending.append((code[j + 1], observed[j], q + (j,)))
    if remaining:
        raise ValueError("program costs less than recorded")
    return selectors
