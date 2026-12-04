"""Native construction of a complete finite term-operation universe."""
from itertools import product
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc013.source import orbit

from .source import WORLD


def dependent(k, arity, table):
    a = np.asarray(table, dtype=np.uint8).reshape((k,)*arity)
    return all(not np.all(a == np.take(a, [0], axis=j)) for j in range(arity))


def native_closure(k, prims, arity, limit):
    """Close projection functions under the agent's executable primitive operations."""
    grid = np.indices((k,)*arity,dtype=np.uint8).reshape(arity,-1)
    found = {v.tobytes(): (i,v) for i,v in enumerate(grid)}
    execs = [(r,np.asarray(t,dtype=np.uint8).reshape(-1)) for _,r,t in prims]
    counts = [len(found)]
    checked = 0
    stable = False
    while len(found) < limit:
        current = list(found.values())
        for sym,(r,table) in enumerate(execs):
            for ts in product(current,repeat=r):
                if r:
                    index = ts[0][1].astype(np.intp)
                    for _,value in ts[1:]:
                        index = index*k+value
                    out = table[index]
                else:
                    out = np.full(k**arity,table[0],dtype=np.uint8)
                checked += 1
                key = out.tobytes()
                if key not in found:
                    found[key] = ([sym,*(body for body,_ in ts)],out)
                    if len(found) >= limit:
                        break
            if len(found) >= limit:
                break
        counts.append(len(found))
        if counts[-2] == counts[-1]:
            stable = True
            break
    return {"arity":arity,"stable":stable,"counts":counts,"compositions":checked,
            "operators":[{"arity":arity,"body":b,"table":v.tolist(),
                          "orbit":orbit(k,arity,v).hex(),"essential":dependent(k,arity,v)}
                         for b,v in found.values()]}
