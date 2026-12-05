"""Bit planes for applying any finite binary truth table pointwise."""
from itertools import product


def projections(k, rank):
    points = list(product(range(k), repeat=rank))
    return columns(k, points),len(points)


def columns(k,points):
    return [pack(k, values) for values in zip(*points,strict=True)]


def pack(k,values):
    bits = [0]*k
    for i,value in enumerate(values):
        bits[value] |= 1 << i
    return tuple(bits)


def operation(k, table, universe):
    """Group output preimages by left color, preserving ordinary zero semantics."""
    recipes = []
    for color in range(1,k):
        groups = []
        for left in range(k):
            right = tuple(b for b in range(k) if table[left*k+b]==color)
            if right:
                groups.append((left,right))
        recipes.append(groups)

    def apply(a,b):
        visible = []
        nonzero = 0
        for groups in recipes:
            active = 0
            for left,rights in groups:
                if a[left]:
                    joined = 0
                    for j in rights:
                        joined |= b[j]
                    active |= a[left] & joined
            visible.append(active)
            nonzero |= active
        return (universe ^ nonzero,*visible)

    return apply


def control(roots, primitive, pair_cap, state_cap):
    reached = dict.fromkeys(roots)
    rows = list(reached)
    cursor = 0
    calls = 0
    while cursor < len(rows):
        a = rows[cursor]
        for i in range(cursor+1):
            b = rows[i]
            for x,y in ((a,b),(b,a)) if i!=cursor else ((a,a),):
                if calls == pair_cap:
                    return rows,calls,"work_cutoff"
                candidate = primitive(x,y)
                calls += 1
                if candidate not in reached:
                    if len(rows)==state_cap:
                        return rows,calls,"state_cutoff"
                    reached[candidate] = None
                    rows.append(candidate)
        cursor += 1
    return rows,calls,"complete"
