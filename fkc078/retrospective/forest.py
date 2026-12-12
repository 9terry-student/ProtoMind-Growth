"""Interpreting the two active 54113 returns after registration, not part of the learner or primary assay."""
from collections import Counter,defaultdict
from itertools import product
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X,substitute
from fkc078 import index
from fkc078.choice import get
from fkc078.source import ROOT,operational
from fkc078.run import plan_for

F=18
G=(4,18)

def apply(word):
    t=X
    for x in reversed(word):
        t=(F if x=="F" else G,t)
    return t


def split(tree,j):
    """Replace the jth leaf, and no other, with an exposed pair."""
    if tree is None:
        return (None,None) if j==0 else None,j-1
    a,j=split(tree[0],j)
    b,j=split(tree[1],j)
    return (a,b),j


def forest(word):
    t=(None,None)
    for x in reversed(word):
        need(x in "FG","unexpected symbol")
        a,j=split(t[0],int(x=="G"))
        b,j=split(t[1],j)
        need(j<0,"not enough arguments")
        t=a,b
    return t


def open_form(word,closed):
    """Syntactic prediction independent of S/K evaluation, with implicit trailing arguments made explicit."""
    lhs,rhs=forest(word)
    n=len(word)+(3 if closed else 2)
    leaves=iter(range(n-1,-1,-1))
    def app(x,y):return ("A",x,y)
    def node(t):
        if t is None:return ("B",next(leaves))
        return app(node(t[0]),node(t[1]))
    a,b=node(lhs),node(rhs)
    if closed:
        v=app(a,app(b,node(None)))
    else:
        v=app(app(("F",0),a),b)
        if rhs is None:
            # v = λ...a. h a where a is the final argument, used nowhere in h
            n-=1
            def down(u):
                if u[0]=="B":return ("B",u[1]-1)
                if u[0]=="F":return u
                return app(down(u[1]),down(u[2]))
            v=down(v[1])
            if lhs is None:
                v=v[1]
                n-=1
    need(list(leaves)==[],"wrong arity")
    for _ in range(n):v=("L",v)
    return v


def recover(u):
    """Inverse of the ground prediction on B. An overlapping pair cannot constitute two cherries."""
    n=0
    while u[0]=="L":u=u[1];n+=1
    if n<3 or u[0]!="A" or u[2][0]!="A" or u[2][2]!=("B",0):return
    positions=[]
    def read(t):
        if t[0]=="B":
            positions.append(t[1]);return None
        if t[0]!="A":raise ValueError("not a linear tree")
        return (read(t[1]),read(t[2]))
    try:t=(read(u[1]),read(u[2][1]))
    except ValueError:return
    if positions!=list(range(n-1,0,-1)):return
    word=""
    def collapse(a,i):
        if a is None:return None,i+1,""
        if a==(None,None) and i<2:return None,i+2,"FG"[i]
        l,i,p=collapse(a[0],i);r,i,q=collapse(a[1],i)
        return (l,r),i,p+q
    while t!=(None,None):
        l,i,p=collapse(t[0],0);r,i,q=collapse(t[1],i)
        if len(p+q)!=1:return
        word+=p+q;t=(l,r)
    if len(word)+3==n and open_form(word,True)==original(u,n):return word


def original(u,n):
    for _ in range(n):u=("L",u)
    return u


def inspect():
    p=plan_for("confirmatory");s=54113;cs=get(p,s);z,h=operational(p,s)
    cp=z["final_checkpoint"];a=Algebra(p,cp,cp)
    need(a.values[F]==open_form("",True),"local F is not B")
    bank={};ground={};by_word={}
    for n in range(7):
        for letters in product("FG",repeat=n):
            w="".join(letters);t=apply(w);v=a.symbol(t);y=a.probe(t,F)
            need(v==open_form(w,False) and y==open_form(w,True) and recover(y)==w,"wrong forest prediction")
            need(v not in bank and y not in ground,"word collision")
            bank[v]=w;ground[y]=w;by_word[w]=[digest(v),digest(y)]
    need(len(bank)==len(ground)==127,"incomplete word census")
    old=index.read(p,s)["proofs"];seen=defaultdict(list);tally=Counter()
    for k,source in old.items():
        l,r=V.parse_key(k)
        if not (V.tvars(l) and V.tvars(r) and len(V.tvars(l)|V.tvars(r))==1):continue
        tally["unary"]+=1
        v=a.symbol(substitute(l))
        if v is None:
            tally["left_unknown"]+=1;continue
        if v not in bank:continue
        u=a.symbol(substitute(r))
        if u is None:
            tally["right_unknown_if_left_in_scope"]+=1;continue
        need(u==v,"two interpretations disagree")
        seen[bank[v]].append([source[0],k,source[1:]])
    anchors=[]
    for target in cs["ordered_targets"]:
        ids=[]
        for label in ("old_key","new_key","key"):
            k=target[label];m,n=(a.symbol(substitute(t)) for t in V.parse_key(k))
            need(m==n and m in bank and k in old,"unsupported anchor")
            ids.append([bank[m],k,old[k]])
        anchors.append({"ordinal":target["ordinal"],"ordered_old_new_return":ids})
    need([[q[0] for q in row["ordered_old_new_return"]] for row in anchors]==[["FG","GF","GFG"],["FG","GF","FGF"]],"different anchor correspondence")
    rows={w:{"count":len(v),"first":min(v),"other_at_first":sum(a[0]==min(v)[0] for a in v)-1} for w,v in seen.items()}
    return {"scope":"POST_HOC_SINGLE_LINEAGE_54113_THROUGH_P308","checkpoint":h,
            "B":F,"twice_B":V.J(G),"finite_levels":[0,6],"checked_words":len(bank),
            "word_to_open_and_ground_hash":by_word,"anchors":anchors,"census_counts":dict(tally),
            "observed_complete_unary_forms":rows,"comparison_statistics":dict(a.stats)}


if __name__=="__main__":
    z=inspect();write(ROOT/"retrospective"/"forest.json",z)
    print(z["census_counts"],z["comparison_statistics"])
    for w,q in sorted(z["observed_complete_unary_forms"].items(),key=lambda x:(len(x[0]),x[0])):
        print(w,q["count"],q["first"][:2])
