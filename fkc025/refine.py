"""Fixed counterexample-guided refinement and conditional continuation."""
from collections import Counter
from itertools import product

from .source import P,Q


class Ceiling(Exception):
    """A proof frontier exhausted its paid oracle calls."""


def includes(row,pattern):
    return all(row.get(i)==v for i,v in pattern)


def refinement(k,width,oracle,pins,proven=()):
    memo = {}
    counted = Counter()
    domains = {}
    patterns,trace = [],[]
    status = "exact"

    def ask(partial,purpose):
        query = tuple(sorted((pins|dict(partial)).items()))
        if query not in memo:
            if len(memo)==P["oracle_cap_per_node"]:
                raise Ceiling
            memo[query] = oracle(dict(query))
            counted[purpose] += 1
        else:
            counted["cache_hits"] += 1
        return memo[query]

    def minimize(initial,purpose):
        result = list(initial)
        for cell in initial:
            remaining = [c for c in result if c!=cell]
            if not ask(remaining,purpose):
                result = remaining
        return tuple(result)

    def add(candidate):
        if candidate not in patterns:
            patterns.append(candidate)

    try:
        for i in range(width):
            domains[i] = [pins[i]] if i in pins else [v for v in range(k) if ask([(i,v)],"unary")]
        for clause in proven:
            if any(v not in domains[i] for i,v in clause):
                continue
            remaining = tuple((i,v) for i,v in clause if i not in pins)
            if not any(set(old)<=set(remaining) for old in patterns):
                candidate = minimize(remaining,"inheritance_minimization")
                add(candidate)
                trace.append({"origin":"restriction","supplied":clause,"learned":candidate})

        for valuation in product(*(domains[i] for i in range(width))):
            row = dict(enumerate(valuation))
            if any(includes(row,clause) for clause in patterns):
                counted["rows_pruned"] += 1
                continue
            if ask(row.items(),"membership"):
                counted["witnessed_rows"] += 1
                continue
            pattern = minimize(tuple((i,v) for i,v in row.items() if i not in pins),"refinement")
            add(pattern)
            trace.append({"origin":"counterexample","row":valuation,"learned":pattern})
    except Ceiling:
        status = "cutoff"

    defaults = None
    if status=="exact":
        blocked = {cell for clause in patterns for cell in clause}
        defaults = [next((v for v in domains[i] if (i,v) not in blocked),None) for i in range(width)]
    return {"status":status,"domains":[domains.get(i) for i in range(width)],"patterns":patterns,
            "defaults":defaults,"paid_calls":len(memo),"work":dict(counted),"trace":trace}


def choose(model,pins):
    if model["status"]!="exact":
        return None
    blocked = {i for i,v in enumerate(model["defaults"]) if v is None}
    if not blocked:
        return None
    variables = [i for i,d in enumerate(model["domains"]) if i not in pins and len(d)>1]
    scores = Counter(i for clause in model["patterns"] if any(j in blocked for j,_ in clause)
                     for i,_ in clause if i in variables)
    return min(variables,key=lambda j:(-scores[j],j)) if variables else None


def investigate(k,width,oracle):
    tree = [{"condition":[],"depth":0,"supplied":[]}]
    for node in tree:
        pins = dict(node["condition"])
        inherited = node["supplied"]
        model = refinement(k,width,oracle,pins,inherited)
        node["model"] = model
        if pins:
            node["rebuild"] = refinement(k,width,oracle,pins)
        pivot = choose(model,pins)
        node["children"] = {}
        node["pivot"] = pivot
        if pivot is None or node["depth"]==Q["max_depth"]:
            continue
        options = model["domains"][pivot]
        if len(tree)+len(options)>Q["nodes_per_source"]:
            continue
        for value in options:
            node["children"][str(value)] = len(tree)
            tree.append({"condition":sorted((pins|{pivot:value}).items()),
                         "depth":node["depth"]+1,"supplied":model["patterns"]})
    return tree


def answer(tree,pins,walk=True,i=0):
    node = tree[i]
    model = node["model"]
    condition = dict(node["condition"])
    if any(j in pins and pins[j]!=v for j,v in condition.items()):
        return {"status":"impossible","proof":"context_conflict"}
    current = condition|pins
    if any(model["domains"][j] is not None and v not in model["domains"][j] for j,v in current.items()):
        return {"status":"impossible","proof":"unary"}
    if any(includes(current,clause) for clause in model["patterns"]):
        return {"status":"impossible","proof":"forbidden_pattern"}
    defaults = model["defaults"]
    if defaults is not None and None not in defaults:
        return {"status":"member","row":[current.get(j,v) for j,v in enumerate(defaults)]}
    if walk and node["children"]:
        checked = [answer(tree,current,walk,j) for j in node["children"].values()]
        witness = next((c for c in checked if c["status"]=="member"),None)
        if witness is not None:
            return witness
        if all(c["status"]=="impossible" for c in checked):
            return {"status":"impossible","proof":"conditional_exhaustion"}
    return {"status":"open"}
