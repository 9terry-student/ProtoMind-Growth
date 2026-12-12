"""A control language for analytical comparisons. No rules enter the learner."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import X,Algebra,substitute,free

HOLE=("F",0)


def assess(h):
    if h is None:return "CENSORED",None
    if not free(h):return "CONSTANT",None
    t=h;lam=0;args=[]
    while t[0]=="L":lam+=1;t=t[1]
    while t[0]=="A":args.append(t[2]);t=t[1]
    args.reverse()
    if t==HOLE:return "FREE_HEAD",None
    need(t[0]=="B" and 0<=t[1]<lam,"bad head")
    direct=[i for i,z in enumerate(args) if z==HOLE]
    if direct:return "EXPOSED",[lam,lam-1-t[1],len(args),direct[0]]
    return "BOUND_HEAD",None


def probe(a,old,s):
    proofs=old["proofs"];counts=Counter();examples={};events=[];meanings={}
    for k,age in sorted(proofs.items(),key=lambda t:(t[1][0],t[0])):
        left,right=V.parse_key(k)
        if not V.tvars(left) or not V.tvars(right) or len(V.tvars(left)|V.tvars(right))!=1:continue
        l,r=substitute(left),substitute(right)
        u,v=a.symbol(l),a.symbol(r)
        if u is None or v is None:h=None
        else:need(u==v,"open discrepancy");h=u
        if h in meanings:continue
        meanings[h]=k
        role,signature=assess(h);counts[role]+=1
        if role not in examples:examples[role]=[age,k,h,signature]
        if role not in ("CONSTANT","FREE_HEAD"):events.append([age[0],role,k])
    named={}
    for i in a.order:
        h=a.symbol((i,X));role,signature=assess(h)
        named.setdefault(role,[]).append([i,h,signature])
    return {"seed":s,"counts":dict(counts),"examples":examples,"early":events[:5],"named":{k:[len(v),v[0]] for k,v in named.items()}}
