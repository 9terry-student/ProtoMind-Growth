"""Alternate literal parsing, proof checking, closure and forecast enumeration."""
from collections import defaultdict
from functools import lru_cache
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need


def literal(t):
    if isinstance(t,int):return str(t)
    if t[0]=="V":return f"v{t[1]}"
    return "("+literal(t[0])+","+literal(t[1])+")"


def spelling(t):
    todo=[(t,0)];out=[]
    while todo:
        v,d=todo.pop()
        if v[0]=="L":out.append("l");todo.append((v[1],d+1))
        elif v[0]=="B":
            need(0<=v[1]<d,"not a closed output")
            out.append(f"{v[1]}.")
        else:
            need(v[0]=="A","not a pure closed term")
            out.append("a");todo.extend([(v[2],d),(v[1],d)])
    return "".join(out)


def alternative(keys,n):
    choices=defaultdict(list);closed=set()
    @lru_cache(None)
    def variables(t):
        if isinstance(t,int):
            need(0<=t<n,"not an opaque earlier name");ans=frozenset()
        elif t[0]=="V":ans=frozenset([t[1]])
        else:ans=variables(t[0])|variables(t[1])
        if not ans:closed.add(t)
        return ans
    for k in sorted(keys):
        a,b=map(L.tree,L.parse_eq(k))
        for d,(t,r) in enumerate(((a,b),(b,a))):
            variables(t);slots=[];u=t
            while L.app(u) and L.var(u[1]):slots.append(u[1][1]);u=u[0]
            if variables(u) or len(set(slots))<len(slots) or (variables(r)-set(slots)):continue
            choices[u].append([k,d,slots[::-1],r])
    for t in closed:
        if L.app(t):choices[t].append(["COMPOSE",None,[],t])
    found={};waves=[]
    while True:
        batch={}
        for t in closed-found.keys():
            for e in choices[t]:
                todo=list(e[3]) if e[0]=="COMPOSE" else [e[3]]
                used=set();valid=True
                while todo:
                    x=todo.pop()
                    if x in found:used.add(x)
                    elif L.app(x):todo.extend(x)
                    elif not L.var(x):valid=False;break
                if valid:
                    batch[t]=(len(waves)+1,e,used);break
        if not batch:break
        waves.append([len(batch),sum(isinstance(x,int) for x in batch)])
        found.update(batch)
    count={"terms":len(closed),"decoded":len(found),"rules":sum(map(len,choices.values())),"waves":waves,
           "named":sum(isinstance(x,int) for x in found),"missing":[i for i in range(n) if i not in found]}
    return found,count


def proof(keys,n,data):
    found,summary=alternative(keys,n)
    need(data["input_digest"]==digest(sorted(keys)) and len(keys)==data["input_keys"] and
         n==data["alphabet"] and summary==data["shape"],"different syntax closure")
    selected={};todo=[i for i in range(n) if i in found]
    while todo:
        t=todo.pop()
        if t not in selected:
            selected[t]=found[t];todo.extend(found[t][-1])
    order=sorted(selected,key=lambda t:(selected[t][0],literal(t)))
    need(len(order)==len(data["warrants"]),"incomplete proofs")
    env={};censored=0
    for t,step in zip(order,data["warrants"],strict=True):
        wave,(k,d,vs,r),used=selected[t]
        need(step[:-1]==[literal(t),wave,k,d,vs,sorted(map(literal,used))],"changed premise or variable")
        for x in used:need(x in env and selected[x][0]<wave,"circular assignment")
        if step[-1] is None:env[t]=None;censored+=1;continue
        def bind(z):
            if z in used:
                need(env[z] is not None,"missing prerequisite");return env[z]
            if L.var(z):return "B",len(vs)-vs.index(z[1])-1
            need(L.app(z),"undefined symbol");return "A",bind(z[0]),bind(z[1])
        q=bind(r)
        for _ in range(len(vs)):q=("L",q)
        v=L.norm(q);need(spelling(v)==step[-1],"incorrect reconstructed meaning")
        env[t]=v
    names={i:env[i] for i in range(n) if i in env and env[i] is not None}
    need(data["normalization_or_inherited_censors"]==censored and
         data["resolved"]==[[i,found[i][0],spelling(v)] for i,v in names.items()] and
         data["unresolved"]==[i for i in range(n) if i not in names] and
         data["direct"]==[i for i in names if found[i][0]==1],"different decoded alphabet")
    return names,env


def matching(names,rows,decode,first,e):
    table={};single={names[i]:i for i in decode};two={};hit={names[i] for i in first}
    for j,(a,b,y) in enumerate(rows):
        need((a,b) not in table,"repeated ordered input")
        table[a,b]=y
        if a in single and b in single and y is not None and y not in single:
            two.setdefault(y,[j,single[a],single[b]])
    while True:
        size=len(hit)
        for a,b,y in rows:
            if y is not None and a in hit and b in hit:hit.add(y)
        if size==len(hit):break
    need(e["rows"]==len(rows) and e["input_digest"]==digest(rows) and e["direct_reached"]==len(hit)
         and e["direct_digest"]==digest(sorted(hit)) and e["double"]==[[i,*two[i]] for i in sorted(two)]
         and e["single_pairs_untried"]==len(single)**2-sum((a in single and b in single) for a,b in table),
         "different control or earlier pair provenance")
    roots={(a,b) for a in single for b in two}|{(b,a) for a in single for b in two}
    want=sorted(roots-table.keys());pred=e["forecasts"]
    need(len(want)==len(pred)==e["root_count"] and digest(pred)==e["table_digest"],"coverage or receipt failure")
    vals={k:decode[x] for k,x in single.items()}
    for t,(_,x,y) in two.items():vals[t]=("A",decode[x],decode[y])
    for pair,(a,b,c,v) in zip(want,pred,strict=True):
        need(pair==(a,b) and v==(not {a,b}<=hit),"changed order, missing pair or incorrect baseline")
        if c is not None:need(spelling(L.norm(("A",vals[a],vals[b])))==c,"different predicted result")
    need(e["unresolved"]==sum(v[2] is None for v in pred) and e["outside_direct"]==sum(v[3] for v in pred),
         "changed prediction denominator")
    return vals
