"""Discover relations on carrier tuples from the inherited term-operation certificate."""
from collections import Counter
from itertools import combinations_with_replacement, permutations, product
from time import process_time_ns

import numpy as np


def seeds(k,width,generators):
    points=list(product(range(k),repeat=width))
    return combinations_with_replacement(points,generators)


def relation_key(rows,width):
    return min(tuple(sorted(tuple(row[i] for i in p) for row in rows))
               for p in permutations(range(width)))


def derive(k,width,tables,generators):
    out={}
    ta=np.array(tables,dtype=np.uint8)
    for basis in seeds(k,width,generators):
        index=np.zeros(width,dtype=np.intp)
        for col in basis:
            index=index*k+np.array(col,dtype=np.intp)
        image={tuple(row) for row in ta[:,index].tolist()}
        if len(image)==k**width:
            continue
        code=relation_key(image,width)
        if code not in out:
            perm=next(p for p in permutations(range(width))
                      if tuple(sorted(tuple(row[i] for i in p) for row in image))==code)
            out[code]=tuple(tuple(row[i] for i in perm) for row in basis)
    return [{"relation":r,"basis":b} for r,b in sorted(out.items(),key=lambda x:(len(x[0]),x[0]))]


def primitive_relation(k,operations,basis):
    reached=set(basis)
    while True:
        more=set(reached)
        for n,p in operations:
            for operands in product(reached,repeat=n):
                if not n:
                    more.add((p[0],)*len(basis[0]))
                    continue
                values=[]
                for operands_at_point in zip(*operands):
                    idx=0
                    for x in operands_at_point:
                        idx=idx*k+x
                    values.append(p[idx])
                more.add(tuple(values))
        if reached==more:
            return tuple(sorted(reached))
        reached=more
