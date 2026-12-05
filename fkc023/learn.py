"""Induce a two-level compositional quotient from a prior action law."""
from itertools import combinations

from fkc022.learn import oriented


def induce(k,primitive,action):
    old = action["proof"]
    if old["reason"]!="certified":
        return {"status":"no_verified_anchor","cause":old["reason"]}
    side = action["anchor_side"]
    h = oriented(k,primitive,side)
    merge = old["merge"]
    fibers = action["fibers"]
    bounds = []
    for a,domain in enumerate(fibers):
        low = [u for u in domain if all(merge[u*k+v]==u for v in domain)]
        if len(low)!=1 or len(domain)>2 or any(merge[a*k+v]!=v for v in domain):
            return {"status":"no_two_level_quotient","anchor":a}
        bounds.append([low[0],a])

    def level(anchor,row):
        lo,hi = bounds[anchor]
        if row==lo:
            return 0
        if row==hi:
            return 1
        raise ValueError("Primitive escaped a certified fiber")

    observations = []
    for a in range(k):
        for b in range(k):
            for u in fibers[a]:
                for v in fibers[b]:
                    e = h[a*k+b]
                    w = h[u*k+v]
                    observations.append({"carrier":[a,b,u,v],
                        "bits":[level(a,u),level(b,v),level(a,e)],"result":level(a,w)})
    candidates, conflicts = [],[]
    for n in range(4):
        for indices in combinations(range(3),n):
            values = {}
            disagreement = None
            for i,row in enumerate(observations):
                key = tuple(row["bits"][j] for j in indices)
                result = row["result"]
                if key in values and values[key][0]!=result:
                    disagreement = [values[key][1],i]
                    break
                values.setdefault(key,(result,i))
            if disagreement is None:
                candidates.append({"features":indices,"table":[[key,values[key][0]] for key in sorted(values)]})
            else:
                conflicts.append({"features":indices,"rows":disagreement})
        if candidates:
            break
    chosen = candidates[0]
    conjunctive = chosen["features"]==(0,1,2) and all(bit==int(all(row)) for row,bit in chosen["table"])
    return {"status":"certified_conjunction" if conjunctive else "different_boolean_rule",
            "side":side,"bounds":bounds,"observations":observations,
            "minimal_candidates":candidates,"failed_subsets":conflicts}
