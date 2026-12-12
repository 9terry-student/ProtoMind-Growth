"""Exact three-map switching; an old branch plus one new branch in the developmental test."""
from collections import Counter,defaultdict
from itertools import combinations,product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc085.retrospective.factor import marker,commute,contains,tup
from fkc085.retrospective.second import noncommuting
from fkc085.retrospective.witness import witness
from fkc085.retrospective.codebooks import alphabet,sides,cheapest,cost
from fkc085.algebra import chain


def census(g,prior=None,previous=None):
    """A fork shares (A,U) and either B or V. A distinct meaning is scored only once per fork."""
    forms,chains,atoms=alphabet(g);links=sides(g)
    edges={(i,j):k for i,j,k,*_ in g["edges"]};T=g["terms"]
    types=defaultdict(lambda:defaultdict(list));spelled={};nodes=Counter()
    for (i,j),labels in links.items():
        for code,choices in labels.items():
            for b,v in choices:
                signature=digest([T[q] for q in (i,j,b,v)])
                ks=[edges[r] for r in ((i,j),(i,v),(b,j))]
                need(signature not in spelled,"duplicate literal branch")
                spelled[signature]=[code,*ks]
                group="initial"
                if previous is not None:
                    if signature in previous["spelled"]:
                        need(previous["spelled"][signature]==spelled[signature],"changed branch semantics")
                        group="survived"
                    elif ks[0] in previous["active"] and sum(k in previous["active"] for k in ks[1:])==1 and sum(k not in prior for k in ks[1:])==1:
                        group="first"
                    else:group="other"
                nodes[group]+=1
                if group=="other":continue
                for kind,z in (("B",b),("V",v)):types[(i,j,kind,z),group][code].append((b,v))
    return {"forms":forms,"chains":chains,"atoms":atoms,"types":types,"spelled":spelled,"nodes":dict(nodes)}


def projection_equations(a,T,item):
    _,i,j,b,v,d,w,_=item
    x,y,A,U,B,Vv,D,W=(b==d,v==w,T[i],T[j],T[b],T[v],T[d],T[w])
    need(x!=y,"not exactly three maps")
    maps=[a.symbol(chain(r,s)) for r,s in ((Vv,A),(U,B),(W,A),(U,D))]
    if None in maps:return None
    need(len(set(maps))==3 and (maps[0]==maps[2])==y and (maps[1]==maps[3])==x,"not three semantic projections")
    return list(map(digest,maps))


def assess(a,g,p,prior=None,previous=None):
    book=census(g,prior,previous);initial=previous is None
    T=list(map(V.T,g["terms"]));forms=book["forms"];chains=book["chains"];types=book["types"]
    probes=[(j,a.values[j]) for j in a.order]
    known=set() if initial else set(previous["atoms"]);trials=[];roles=Counter()
    edges={(i,j):k for i,j,k,*_ in g["edges"]};examples=[]
    forks=sorted({idx for idx,group in types})
    used=set();new_tokens=set()
    for f in forks:
        i,j,kind,z=f
        if initial:
            left=right=types[f,"initial"];pairs=combinations(sorted(left),2)
        else:
            left=types.get((f,"survived"),{});right=types.get((f,"first"),{})
            pairs=product(sorted(left),sorted(right))
        for h,k in pairs:
            roles["compared"]+=1
            need(roles["compared"]<=p["comparison_cap"],"fork assessment limit")
            if h==k:roles["same"]+=1;continue
            H,K=chains[h],chains[k]
            independent=noncommuting(H,K)
            need(independent==(not commute(H,K)),"noncommutation conflict")
            if not independent:roles["commuting"]+=1;continue
            roles["noncommuting"]+=1
            m=marker(probes,forms[h],forms[k])
            if m is None:roles["unmarked"]+=1;continue
            roles["with_marker"]+=1
            novel=sorted({digest(t) for t in K}-known)
            if not initial and not novel:roles["no_new_atom"]+=1;continue
            b,v=cheapest(T,left[h]);d,w=cheapest(T,right[k])
            token=(cost(T,i,j,b,v,d,w),i,j,b,v,d,w,m)
            used.add(f);trials.append((token,h,k));new_tokens.update(novel)
    roles.update(forks_with_passive_link=len(forks),eligible_forks=len(used),eligible=len(trials))
    if not initial:roles["eligible_new_atoms"]=len(new_tokens)
    for token,h,k in sorted(trials)[:p["witness_cap"]]:
        _,i,j,b,v,d,w,probe=token
        keys=[edges[r] for r in ((i,j),(i,v),(b,j),(i,w),(d,j))]
        y=witness(a,T,token,probes,p)
        row={"choice":token,"keys":keys,"forms":[h,k],"witness":y,"three_maps":None}
        if y["status"]=="VERIFIED":
            row["three_maps"]=projection_equations(a,T,token)
            need(row["three_maps"] is not None,"projection witness missing")
        if not initial:
            row["new_atoms"]=sorted({digest(t) for t in chains[k]}-known)
            row["unused_in_all_previous"]=all(not contains(q,a.values[probe]) for q in map(tup,previous["contexts"].values()))
        examples.append(row)
    return {"contexts":forms,"forms":{k:list(map(digest,aa)) for k,aa in chains.items()},"atoms":book["atoms"],"spelled":book["spelled"],
            "nodes":book["nodes"],"counts":dict(roles),"ranking":digest(sorted(trials)),"tests":examples}
