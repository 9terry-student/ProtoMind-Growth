"""Exploratory only: can a character of the whole earlier linear-word theory survive a new proof?"""
from collections import Counter,defaultdict
from itertools import chain
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import X,Algebra,substitute,free
from fkc087.source import ROOT,operational
from fkc087.index import read
from fkc087.run import plan_for


def single(t):
    if t==X:return 1
    if isinstance(t,int):return 0
    if V.is_var(t):return None
    l=single(t[0]);r=single(t[1])
    return None if None in (l,r) else l+r


def spine(t):
    if t==X:return []
    l,r=t
    if not V.tvars(l):return spine(r)+[("L",l)]
    return spine(l)+[("R",r)]


def ledger(a,keys,classes):
    unknown=[];words={};steps={}
    for k in sorted(keys):
        l,r=V.parse_key(k)
        if len(V.tvars(l)|V.tvars(r))!=1:continue
        l,r=substitute(l),substitute(r)
        if single(l)!=1 or single(r)!=1:continue
        x,y=spine(l),spine(r)
        for direction,t in x+y:
            if (direction,t) not in classes:
                classes[direction,t]=a.symbol((t,X) if direction=="L" else (X,t))
        if any(classes[d,t] is None for d,t in x+y):
            unknown.append(k);continue
        def apply(w):return tuple(digest(classes[d,t]) for d,t in w if classes[d,t]!=("F",0))
        pair=apply(x),apply(y)
        words[k]=pair;steps[k]=(x,y)
    return words,unknown,steps


def binary(rows):
    labels={};pivots={}
    def vector(pair):
        value=0
        for x in chain(*pair):
            i=labels.setdefault(x,len(labels));value^=1<<i
        return value
    def rem(v):
        while v and (i:=v.bit_length()-1) in pivots:v^=pivots[i]
        return v
    for pair in rows.values():
        z=rem(vector(pair))
        if z:pivots[z.bit_length()-1]=z
    prior=set(labels)
    return len(prior),len(pivots),prior,lambda pair:rem(vector(pair))


def affine(rows,new):
    alphabet=sorted(set(chain.from_iterable(chain.from_iterable(rows.values()))));idx={q:i for i,q in enumerate(alphabet)}
    def pair(xy):return tuple(tuple(idx[c] for c in w) for w in xy)
    old=set(map(pair,rows.values()));fresh={k:pair(q) for k,q in new.items() if set(chain(*q))<=idx.keys()}
    def support(seq):return sum(1<<i for i in set(seq))
    def label(s):return (s,tuple((1<<i) for i in s),support(s))
    laws=[tuple(map(label,q)) for q in old];nxt={k:tuple(map(label,q)) for k,q in fresh.items()}
    U=(1<<len(idx))-1
    def close(A):
        while True:
            before=A
            for (_,_,x),(_,_,y) in laws:
                if not x&~A:A|=y
                if not y&~A:A|=x
            if A==before:return A
    B=close(0)
    def assess(A):
        def coeff(word):
            result=0
            for i in word[1]:
                if not i&A:result=0
                result^=i
            return result
        basis={}
        def reduce(x):
            while x and (j:=x.bit_length()-1) in basis:x^=basis[j]
            return x
        for x,y in laws:
            need(bool(x[2]&~A)==bool(y[2]&~A),"unclosed")
            z=reduce(coeff(x)^coeff(y))
            if z:basis[z.bit_length()-1]=z
        separated={}
        for k,(x,y) in nxt.items():
            if bool(x[2]&~A)!=bool(y[2]&~A):separated[k]="coefficient"
            elif reduce(coeff(x)^coeff(y)):separated[k]="translation"
        return [A.bit_count(),len(basis),len(separated),dict(Counter(separated.values())),list(separated)[:2]]
    before={U,B}
    results=[assess(x) for x in before]
    masks={B|z[2] for q in nxt.values() for z in q if z[2]&~B}
    for mask in sorted(masks)[:20]:
        z=close(mask)
        if z not in before:
            before.add(z);results.append(assess(z))
    return [len(old),len(nxt),len(masks),results[:2],[q for q in results[2:] if q[2]][:2]]


def probe(seed):
    p=plan_for("pilot");old=read(p,seed);cp=operational(p,seed)[0]["final_checkpoint"]
    a=Algebra(p,cp,cp);classes={};known=old["proofs"].keys()|old["extra_observations"].keys()
    d,unk,steps=ledger(a,known,classes);n,r,alphabet,reduce=binary(d);rules=Counter()
    from zipfile import ZipFile
    from fkc087.source import member
    d=ROOT/"results"
    rec,=(r for r in json.loads((d/"pilot_archive_receipts.json").read_bytes()) if r["seeds"]==[seed])
    with ZipFile(d/rec["name"]) as z:tr,_=member(z,rec,f"{seed}/shared-P308.trace.json.gz")
    doc,=(r for r in json.loads((d/"pilot_verification.json").read_bytes())["lineages"] if r["seed"]==seed)
    need(doc["end_state_digest"]==tr["state_digest"] and doc["seed"]==seed,"not verified")
    extra={};where={}
    for i,z in enumerate(tr["relations"]["308"]["events"],1):
        extra.setdefault(z["child"],[i,z["lane"]]);where.setdefault(z["child"],z)
    new,other,fresh=ledger(a,extra.keys()-known,classes)
    qualify=[]
    for k,pair in new.items():
        ordinary=all(x in alphabet for x in chain(*pair))
        piv=reduce(pair)
        rules["known_letters" if ordinary else "other_letters"]+=1
        if ordinary and piv:qualify.append([k,extra[k],where[k]["parents"],bool(free(a.symbol(substitute(V.parse_key(k)[0]))))])
        if ordinary and piv:rules["known_independent"]+=1
        if not ordinary and piv:rules["other_independent"]+=1
    return {"seed":seed,"old":len(d),"letters":n,"rank_F2":r,"nullity":n-r,
            "unknown":[len(unk),len(other)],"new":len(new),"affine":affine(d,new),"counts":dict(rules),"first":qualify[:3],"dead_letters":sum(1 for v in set(classes.values()) if v is not None and not free(v))}
