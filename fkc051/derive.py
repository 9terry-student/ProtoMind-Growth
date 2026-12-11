"""Unary implication discovery and proof-preserving joint anti-unification."""
from collections import defaultdict
from itertools import combinations

from fkc046.run import blob
from fkc047.observe import digest
from protomind_core.core import eq_key_str


def tuple_term(t):
    return t if isinstance(t,int) else tuple(tuple_term(x) if isinstance(x,(list,tuple)) else x for x in t)


def atom(t):
    return isinstance(t,int)


def variable(t):
    return not atom(t) and t[0]=="V"


def application(t):
    return not atom(t) and not variable(t)


def variables(t):
    if atom(t):
        return frozenset()
    if variable(t):
        return frozenset([t[1]])
    return variables(t[0])|variables(t[1])


def substitute(t,env):
    if atom(t):
        return t
    if variable(t):
        return env[t[1]]
    return (substitute(t[0],env),substitute(t[1],env))


def match(p,t,env):
    if atom(p):
        return p==t
    if variable(p):
        return env.setdefault(p[1],t)==t
    return application(t) and match(p[0],t[0],env) and match(p[1],t[1],env)


def terms(pair):
    return tuple(map(tuple_term,pair))


def orient(pair):
    choices = []
    for swapped, eq in enumerate((pair,pair[::-1])):
        rename = {}
        def ren(t):
            if atom(t):
                return t
            if variable(t):
                return rename.setdefault(t[1],("V",len(rename)))
            return (ren(t[0]),ren(t[1]))
        ordered = tuple(map(ren,eq))
        choices.append((eq_key_str(*json_terms(ordered)),ordered,swapped,rename))
    return min(choices,key=lambda c:c[0])


def json_terms(t):
    return [json_terms(x) for x in t] if isinstance(t,tuple) else t


def instance(general,specific):
    for order,pair in enumerate((specific,specific[::-1])):
        env = {}
        if match(general[0],pair[0],env) and match(general[1],pair[1],env):
            return order,tuple(sorted(env.items()))
    return None


def subterms(t,path=()):
    yield path,t
    if application(t):
        yield from subterms(t[0],path+(0,))
        yield from subterms(t[1],path+(1,))


def patch(t,path,replacement):
    if not path:
        return replacement
    index,*tail = path
    return (patch(t[0],tail,replacement),t[1]) if not index else (t[0],patch(t[1],tail,replacement))


def bucket(t):
    depth = 0
    while application(t):
        depth += 1
        t=t[0]
    return (t,depth) if atom(t) else None


def reverse(trace):
    return tuple((p,1-direction,env) for p,direction,env in trace[::-1])


def direct(bank):
    """Complete bounded search over all laws admitted to this refresh."""
    bins=defaultdict(list)
    for k,(l,r) in sorted(bank.items()):
        for direction,(a,b) in enumerate(((l,r),(r,l))):
            if variables(b)<=variables(a):
                bins[bucket(a)].append((k,direction,a,b))
    memo = {}
    work = 0
    def successors(t):
        nonlocal work
        if t not in memo:
            out = {}
            for path,sub in subterms(t):
                h = bucket(sub)
                candidates = bins[None] if h is None else bins[h]+bins[None]
                for k,direction,a,b in candidates:
                    work += 1
                    env={}
                    if match(a,sub,env):
                        nxt=patch(t,path,substitute(b,env))
                        if nxt!=t:
                            out.setdefault((k,nxt),(path,direction,tuple(sorted(env.items()))))
            memo[t]=out
        return memo[t]

    result = {}
    for b,(l,r) in sorted(bank.items()):
        ls,rs=successors(l),successors(r)
        for (a,t),step in ls.items():
            if a!=b and t==r:
                result.setdefault((a,b),(step,))
        for (a,t),step in rs.items():
            if a!=b and t==l:
                result.setdefault((a,b),reverse((step,)))
        for (a,t),step in ls.items():
            if a!=b and (a,t) in rs:
                result.setdefault((a,b),(step,)+reverse((rs[(a,t)],)))
    return result,{"match_attempts":work,"memoized_terms":len(memo)}


def matches_proof(source,target,trace):
    cur=target[0]
    for path,direction,values in trace:
        env=dict(values)
        a,b=(source,source[::-1])[direction]
        if env.keys()!=variables(a)|variables(b):
            return False
        sub=cur
        for bit in path:
            if not application(sub) or bit not in (0,1):
                return False
            sub=sub[bit]
        if sub!=substitute(a,env):
            return False
        cur=patch(cur,path,substitute(b,env))
    return cur==target[1]


def skeleton(trace):
    return tuple((path,d,tuple(i for i,_ in env)) for path,d,env in trace)


def lifted(a,b,first,second):
    memo={}
    def generalize(x,y):
        if atom(x) and atom(y) and x==y:
            return x
        if application(x) and application(y):
            return (generalize(x[0],y[0]),generalize(x[1],y[1]))
        return memo.setdefault((x,y),("V",len(memo)))

    target=tuple(generalize(x,y) for x,y in zip(a,b,strict=True))
    proof=tuple((path,d,tuple((i,generalize(v,w)) for (i,v),(_,w) in zip(ee,ff,strict=True)))
                for (path,d,ee),(_,_,ff) in zip(first,second,strict=True))
    k,eq,flip,names=orient(target)
    renames = dict(names)
    for _,_,env in proof:
        for _,t in env:
            for n in sorted(variables(t)):
                renames.setdefault(n,("V",len(renames)))
    adjusted=tuple((p,d,tuple((i,substitute(t,renames)) for i,t in e)) for p,d,e in proof)
    return k,eq,reverse(adjusted) if flip else adjusted


def reconcile(previous,bank,fresh,period):
    """Drop unavailable endpoints. Reuse exact prior proof objects without re-proving."""
    survivors = {edge:record for edge,record in previous.items() if all(k in bank for k in edge)}
    reused = 0
    for edge,tape in fresh.items():
        old=survivors.get(edge)
        if old and len(old["trace"])<=len(tape):
            reused += 1
        else:
            survivors[edge]={"trace":tape,"period":period}
    return survivors,{"retired":len(previous)-len(set(previous)&survivors.keys()),
                      "reused_direct":reused,"retained":sum(v["period"]<period for v in survivors.values())}


def synthesize(bank,relations,budget,semantic):
    groups=defaultdict(list)
    for (a,b),proof in sorted(relations.items()):
        groups[(a,skeleton(proof["trace"]))].append((b,proof))
    successes, attempt, replays, verifications = {},0,0,0
    possible = sum(len(g)*(len(g)-1)//2 for g in groups.values())
    for (source,_), group in sorted(groups.items()):
        for (left,one),(right,two) in combinations(group,2):
            if attempt>=budget:
                return successes,{"attempts":attempt,"possible":possible,"replay":replays,
                                  "semantic_verification":verifications,"deferred":possible-attempt}
            attempt+=1
            key,pair,tape=lifted(bank[left],bank[right],one["trace"],two["trace"])
            if key in bank or key in successes or pair[0]==pair[1]:
                continue
            l=instance(pair,bank[left])
            r=instance(pair,bank[right])
            if l is None or r is None or instance(bank[left],pair) or instance(bank[right],pair):
                continue
            replays+=1
            if not matches_proof(bank[source],pair,tape):
                continue
            verifications+=1
            if not semantic(pair):
                continue
            successes[key]={"pair":pair,"source":source,"parents":((left,one["period"]),(right,two["period"])),
                            "parent_proofs":(digest(one["trace"]),digest(two["trace"])),
                            "instances":(l,r),"trace":tape}
    return successes,{"attempts":attempt,"possible":possible,"replay":replays,
                      "semantic_verification":verifications,"deferred":0}
