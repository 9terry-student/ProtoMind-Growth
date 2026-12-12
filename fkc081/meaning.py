"""Describe the stored open operation, not just its latest notation or its proof."""
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import X
from .access import visit


def signature(u):
    names={}
    def go(t):
        if t[0]=="F":return ("F",names.setdefault(t[1],len(names)))
        if t[0]=="B":return t
        return (t[0],*map(go,t[1:]))
    return go(u)


def compare(assay,cases,history):
    requested={};out={};ctx={};seen=set();misses=[]
    for r in cases:
        if r["status"] not in ("YOUNGER_BRIDGE","OTHER_CHRONOLOGY"):continue
        k=r["key"];a,b=V.parse_key(k)
        left=assay.form(a);right=assay.form(b);need(left is not None and left==right,"unverified target")
        ref=signature(left);requested.setdefault(ref,[]).append(k)
        out[k]={"form":ref,"digest":digest(ref)}
    remaining=set(requested)
    def check(t,origin):
        if t in seen:return
        seen.add(t);q=assay.form(t)
        if q is None:misses.append(V.J(t));return
        f=signature(q)
        if f in remaining:
            ctx[f]=[origin,V.J(t)]
            remaining.remove(f)
    if remaining:check(X,["projection"])
    basis=list(range(assay.alg.k))+[len(assay.alg.ids)-2,len(assay.alg.ids)-1]
    for i in basis:
        if not remaining:break
        check((i,X),["named_head",assay.alg.ids[i]]);check((X,i),["named_argument",assay.alg.ids[i]])
    keys=history["extra_observations"]|history["proofs"]
    if remaining:
        for k in sorted(keys,key=lambda u:(keys[u][0],u)):
            if not remaining:break
            for side,t in enumerate(V.parse_key(k)):
                for path,x in visit(t):
                    if not remaining:break
                    if V.tvars(x):check(x,["earlier_open_subterm",k,side,path,keys[k]])
    for form,labels in requested.items():
        for k in labels:
            out[k]["status"]="ALREADY_REPRESENTED" if form in ctx else "UNKNOWN" if misses else "UNMATCHED_IN_BOOK"
            out[k]["first_scanned_match"]=ctx.get(form)
    return {"distinct_queries":len(requested),"distinct_scanned":len(seen),"censored_terms":misses,"outcomes":out}
