"""Exact context execution and observation-driven behavioral refinement."""
from itertools import product

from .pilot import direct, kernel


def factored(table, observations, law):
    """Compile the archived carrier law into transitions on one-hole contexts."""
    size = len(table)
    # The hole varies independently at every observation.
    anchors = [tuple(range(size)) * len(observations)]
    anchors.extend(tuple(a for a in column for _ in range(size))
                   for column in zip(*observations, strict=True))
    bounds, side = law["bounds"], law["side"]
    width = len(anchors[0])
    universe = (1 << width) - 1

    def mask(bits):
        return sum(int(b) << i for i, b in enumerate(bits))

    lows = [tuple(bounds[x][0] for x in values) for values in anchors]
    live = [mask(x != y for x, y in zip(values, low, strict=True))
            for values, low in zip(anchors, lows, strict=True)]
    assignments = [tuple(bits) for bits, high in law["minimal_candidates"][0]["table"] if high]
    transfers = {}
    for a, letter in product(range(len(anchors)), range(2 * (len(anchors) - 1))):
        b = 1 + letter // 2
        left, right = (a, b) if letter % 2 == 0 else (b, a)
        head = (left, right)[side]
        base = mask(table[x][y] != lo for x, y, lo in
                    zip(anchors[left], anchors[right], lows[head], strict=True))
        transfers[a, letter] = (head, live[b], base, letter % 2)

    def step(state, letter):
        anchor, level = state
        head, other, base, position = transfers[anchor, letter]
        operands = (level, other, base) if position == 0 else (other, level, base)
        if side == 1:
            operands = (operands[1], operands[0], operands[2])
        result = 0
        for b0, b1, b2 in assignments:
            first, second, third = operands
            result |= (first if b0 else universe ^ first) & (second if b1 else universe ^ second) & (
                third if b2 else universe ^ third)
        return head, result

    def decode(state):
        anchor, bits = state
        values = tuple(hi if bits >> i & 1 else lo for i, (lo, hi) in
                       enumerate(zip(lows[anchor], anchors[anchor], strict=True)))
        return tuple(values[i:i + size] for i in range(0, width, size))

    return (0, live[0]), step, decode


def raw(table, observations):
    return (tuple(range(len(table))),) * len(observations), direct(table, observations), lambda state: state


def close(initial, step, decode, alphabet, cap):
    states, edge_rows, paths = [initial], [], [()]
    index = {initial: 0}
    for i, state in enumerate(states):
        row = []
        for letter in range(alphabet):
            dest = step(state, letter)
            if dest not in index:
                index[dest] = len(states)
                states.append(dest)
                paths.append(paths[i] + (letter,))
            row.append(index[dest])
        edge_rows.append(row)
        if len(states) > cap:
            return {"status": "cutoff", "states_seen": len(states), "transitions": len(edge_rows) * alphabet}
    unpacked = list(map(decode, states))
    return {"status": "complete", "states": states, "decoded": unpacked, "edges": edge_rows,
            "prefixes": paths, "profiles": list(map(kernel, unpacked))}


def groups(signatures):
    index = {}
    return [index.setdefault(signature, len(index)) for signature in signatures]


def witness(edges, layers, first, second, depth):
    letters = []
    while depth:
        partitions = layers[depth - 1]
        chosen, (first, second) = next((letter, pair) for letter, pair in
                                       enumerate(zip(edges[first], edges[second], strict=True))
                                       if partitions[pair[0]] != partitions[pair[1]])
        letters.append(chosen)
        depth -= 1
    return letters


def refine(machine):
    profiles, edges = machine["profiles"], machine["edges"]
    layers = [groups(profiles)]
    splits = []
    while True:
        old = layers[-1]
        new = groups((old[i], tuple(old[j] for j in row)) for i, row in enumerate(edges))
        if new == old:
            break
        by_class = {}
        for i, before in enumerate(old):
            by_class.setdefault(before, {}).setdefault(new[i], i)
        depth = len(layers)
        for reps in by_class.values():
            if len(reps) > 1:
                first, second = list(reps.values())[:2]
                splits.append({"first": first, "second": second, "depth": depth,
                               "suffix": witness(edges, layers, first, second, depth)})
        layers.append(new)
    reps = {}
    for i, group in enumerate(layers[-1]):
        reps.setdefault(group, i)
    final = layers[-1]
    return {"layers": layers, "splits": splits,
            "edges": [[final[j] for j in edges[i]] for i in reps.values()],
            "profiles": [profiles[i] for i in reps.values()]}
