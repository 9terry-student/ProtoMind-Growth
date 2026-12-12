"""Exploratory only: named tools whose meanings emerge only through opaque compounds."""
from fkc045 import verify as V
from fkc088.retrospective.grounding import clauses


def closure(keys,n,kind):
    rules,terms=clauses(keys,n);solved={};rounds=[]
    def available(t,root=False):
        if not root and t in solved:return True
        if V.is_var(t):return True
        return V.is_app(t) and available(t[0]) and available(t[1])
    while True:
        new={}
        for t,vs,body,key,d in rules:
            if t in solved or t in new or key=="COMPOSE":continue
            if kind=="atoms" and V.is_app(t):continue
            if kind=="open" and not vs:continue
            if kind=="direct" and (V.is_app(t) or not vs):continue
            if available(body):new[t]=(len(rounds)+1,key)
        if not new:break
        solved.update(new);rounds.append(sum(type(t) is int for t in new))
    return {i:solved[i] for i in range(n) if i in solved}


def inspect(keys,n):
    q={kind:closure(keys,n,kind) for kind in ("atoms","open","direct","all")}
    return {k:len(v) for k,v in q.items()},sorted(q["all"].keys()-q["atoms"].keys()),sorted(q["all"].keys()-q["open"].keys())


def halves(keys,n):
    rules,terms=clauses(keys,n);bases={};uses={};controls=closure(keys,n,"atoms")
    def allvars(t):
        if V.is_var(t):return True
        return V.is_app(t) and allvars(t[0]) and allvars(t[1])
    def objects(t):
        if not V.tvars(t):return {t}
        if V.is_var(t):return set()
        return objects(t[0])|objects(t[1])
    for t,vs,body,k,d in rules:
        if k=="COMPOSE" or not vs:continue
        if V.is_app(t) and all(type(i) is int for i in t) and allvars(body):
            bases.setdefault(t,[]).append([k,d,vs,body])
        elif type(t) is int and t not in controls:
            obj=objects(body)
            if len(obj)==1:
                link,=obj
                if V.is_app(link) and all(type(i) is int for i in link):
                    uses.setdefault(link,[]).append([k,d,t,vs,body])
    found=[]
    for link in sorted(set(bases)&set(uses)):
        for a in bases[link]:
            for b in uses[link]:
                h=b[2];status="distinct" if h not in link and len(set(link))==2 else "self" if link==(h,h) else "mixed"
                found.append(dict(link=link,target=h,role=status,first=a,second=b))
    return found
