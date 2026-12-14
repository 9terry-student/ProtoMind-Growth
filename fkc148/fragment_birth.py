"""Index exact syntax by earliest bank occurrence, without evaluating it."""

from array import array


_MAX_OCCURRENCES = 3_200_000
_MAX_DISTINCT = 1_048_576


def index(shapes, roots):
    """Return new proper-compound counts, a path reader and exact work totals."""
    if type(shapes) is not list or type(roots) is not list:
        raise ValueError("bank and roots must be lists")
    births = {}
    previous = -1
    for y in roots:
        if type(y) is not int or not previous < y < len(shapes):
            raise ValueError("invalid or out-of-order root")
        births[y] = (0, 0)
        previous = y

    # Child IDs are digits in base _MAX_DISTINCT. Negative keys are leaves;
    # a single digit is unary; a nonzero leading digit encodes left + 1.
    intern = {}
    bank = array("I")
    links = array("q")
    owners = array("I")
    units = array("I")
    required = []
    closed = bytearray()
    occurrences = largest = 0

    for y, shape in enumerate(shapes):
        fresh = fresh_closed = 0
        pending = [shape]
        # 0 visits a pending occurrence, 1/2 reduce that many child IDs.
        tasks = bytearray([0])
        done = array("I")
        while tasks:
            arity = tasks.pop()
            if arity == 0:
                if occurrences >= _MAX_OCCURRENCES:
                    raise ValueError("bank occurrence limit exceeded")
                occurrences += 1
                node = pending.pop()
                if type(node) is tuple and len(node) in (1, 2):
                    tasks.append(len(node))
                    if len(node) == 2:
                        pending.append(node[1])
                        tasks.append(0)
                    pending.append(node[0])
                    tasks.append(0)
                    continue
                if type(node) is not int or node < 0:
                    raise ValueError("invalid bank syntax")
                key = -1 - node
            elif arity == 1:
                child = done.pop()
                key = child
            else:
                right, left = done.pop(), done.pop()
                key = (left + 1) * _MAX_DISTINCT + right

            ident = intern.get(key)
            if ident is None:
                ident = len(links)
                if ident >= _MAX_DISTINCT:
                    raise ValueError("bank distinct-node limit exceeded")
                if arity == 0:
                    need, size = node + 1, 1
                elif arity == 1:
                    need = max(0, required[child] - 1)
                    size = 1 + units[child]
                else:
                    need = max(required[left], required[right])
                    size = 1 + units[left] + units[right]
                intern[key] = ident
                links.append(key if arity else -1)
                owners.append(y)
                units.append(size)
                required.append(need)
                closed.append(need == 0)
                # A newly interned compound is counted just once, and the
                # final reduction (no outstanding tasks) is the whole word.
                if arity and tasks:
                    fresh += 1
                    fresh_closed += int(need == 0)
            done.append(ident)

        bank.append(done.pop())
        largest = max(largest, units[bank[-1]])
        if y in births:
            births[y] = (fresh, fresh_closed)

    def lookup(y, p):
        if type(y) is not int or not 0 <= y < len(bank) or type(p) is not tuple:
            raise ValueError("invalid bank lookup")
        ident = bank[y]
        for step in p:
            if type(step) is not int or step not in (0, 1):
                raise ValueError("invalid path component")
            branch = links[ident]
            if branch < 0 or (step and branch < _MAX_DISTINCT):
                raise ValueError("path leaves the shape")
            if branch < _MAX_DISTINCT:
                ident = branch
            elif step:
                ident = branch % _MAX_DISTINCT
            else:
                ident = branch // _MAX_DISTINCT - 1
        return owners[ident], bool(closed[ident]), units[ident]

    work = dict(occurrences=occurrences, distinct=len(links), max_nodes=largest)
    return births, lookup, work
