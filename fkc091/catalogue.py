"""Exhaust all five-leaf contexts with at most one prior name; account even for unnormalized expressions."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import comb
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc089.decoder import compact
from fkc089.cross import spelling

H=5
ALLOCATION=4500


@lru_cache(maxsize=150000)
def reduce_pair(a,b):
    # A censor does not identify a value or prove divergence. Store the
    # original application of two beta-eta equivalent representatives.
    t=("A",a,b)
    try:v=Referee(ALLOCATION).full(t)
    except (RecursionError,Censored):return t,False
    try:w=L.norm(t)
    except (RecursionError,AssertionError):return t,False
    need(w==v and spelling(w)==compact(v),"normal forms disagree")
    return v,True


def combine(a,b):
    return reduce_pair(a[0],b[0])


def sizes(n,g):
    cat=comb(2*n-2,n-1)//n
    return (cat*2**n,cat*n*2**(n-1)*g)


def dynamic(names):
    bags={1:[Counter([(L.K,True),(L.S,True)]),Counter((x,True) for x in names)]}
    for n in range(2,H+1):
        now=[Counter(),Counter()]
        for left in range(1,n):
            for i,j in ((0,0),(1,0),(0,1)):
                for (a,u),(b,v) in product(bags[left][i].items(),bags[n-left][j].items()):
                    now[i+j][combine(a,b)]+=u*v
        bags[n]=now
    return bags


def catalogue(names):
    need(len(set(names))==len(names) and L.S not in names and L.K not in names,"not a distinct acquired alphabet")
    bags=dynamic(names);parts=[]
    for n in range(1,H+1):
        need(tuple(c.total() for c in bags[n])==sizes(n,len(names)),"wrong Catalan count")
        for cost,bag in enumerate(bags[n]):
            by_form=sorted([compact(t),complete,k] for (t,complete),k in bag.items())
            need(len({(v,done) for v,done,k in by_form})==len(bag),"ambiguous encoding")
            parts.append({"leaves":n,"charge":cost,"terms":by_form})
    from .witness import check_grammar
    check_grammar(names,bags)
    return {"size":len(names),"names":list(map(compact,names)),"parts":parts,
            "cardinalities":[list(sizes(n,len(names))) for n in range(1,H+1)],"inventory":digest(parts)}


def domain(rec,limit,primitive=H):
    yes=set();uncertain=set()
    for part in rec["parts"]:
        if part["leaves"]>(limit if part["charge"] else primitive):continue
        for term,done,_ in part["terms"]:(yes if done else uncertain).add(term)
    return yes,uncertain


def bound(values,rec,limit):
    good,unknown=domain(rec,limit);outside=values-good
    return {"values":len(values),"resolved":len(good),"residuals":len(unknown),
            "not_in_resolved":len(outside),"lower_bound":max(0,len(outside)-len(unknown)),
            "unmatched_digest":digest(sorted(outside))}


def combine_catalogues(records):
    # A tree uses either no name or one occurrence of one name. Taking
    # the union of the old catalogs therefore equals the full pooled test.
    names=set();r=set();u=set()
    for item in records:
        names.update(item["names"])
        first,uncertain=domain(item,H);r|=first;u|=uncertain
    return {"size":len(names),"names":sorted(names),"resolved":sorted(r),"residuals":sorted(u),
            "trees":sum(sum(sizes(n,len(names))) for n in range(1,H+1))}
