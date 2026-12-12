"""Factor and cross-link only literal sides. Do not identify different spellings of a shared link."""
from collections import defaultdict,Counter
from itertools import combinations
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc085.checks import independently_link
from .factor import tup,factor,marker,commute,contains
from .second import compare,noncommuting


def alphabet(g):
    forms={k:tup(v[0]) for k,v in g["forms"].items() if v[1]=="CLOSED_GROWTH"}
    chains={k:factor(t) for k,t in forms.items()}
    for k,z in chains.items():need(digest(forms[k])==k and compare(forms[k],z),"atom disagreement")
    atoms={digest(v):v for r in chains.values() for v in r}
    need(len(atoms)==len({v for r in chains.values() for v in r}),"atom collision")
    return forms,chains,atoms


def sides(g,only=None):
    edges={(i,j):k for i,j,k,*_ in g["edges"]}
    pairs=independently_link(edges);groups=defaultdict(lambda:defaultdict(list));n=0
    for b,v,nt,category,code,*_ in g["gaps"]:
        if category!="CLOSED_GROWTH":continue
        need(len(pairs[b,v])==nt and g["forms"][code][1]==category,"incomplete group")
        for i,j in pairs[b,v]:
            keys=[edges[i,j],edges[i,v],edges[b,j]]
            if only is None or only(keys,(i,j,b,v)):
                groups[i,j][code].append((b,v))
            n+=1
    need(n==g["counts"]["closed_triples"],"incomplete assembly census")
    return groups


def cost(T,i,j,b,v,d,w):
    return sum(V.size(T[z]) for z in (i,j,i,v,b,j,i,w,d,j))


def cheapest(T,group):
    return min(group,key=lambda pair:(V.size(T[pair[0]])+V.size(T[pair[1]]),pair))


def candidates(g,probes):
    T=list(map(V.T,g["terms"]));forms,chains,atoms=alphabet(g);groups=sides(g)
    rows=[];c=Counter(centers=len(groups),distinct_atoms=len(atoms),forms=len(forms))
    for (i,j),labels in sorted(groups.items()):
        found=False
        for left,right in combinations(sorted(labels),2):
            c["different_form_pairs"]+=1
            F,G=chains[left],chains[right]
            free=not commute(F,G);need(free==noncommuting(F,G),"different commutation tests")
            if not free:c["commuting"]+=1;continue
            probe=marker(probes,forms[left],forms[right])
            if probe is None:c["unmarked"]+=1;continue
            b,v=cheapest(T,labels[left]);d,w=cheapest(T,labels[right])
            rows.append((cost(T,i,j,b,v,d,w),i,j,b,v,d,w,probe))
            c["free_marked"]+=1;found=True
            if b==d or v==w:c["shared_side_in_representatives"]+=1
        if found:c["free_centers"]+=1
    return dict(c),sorted(rows)
