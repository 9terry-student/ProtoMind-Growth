"""Separate whole-theory certificates from equality restricted to a common finite language."""
from collections import Counter
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import only_named
from .finite import terms


def presentation(x):
    red=set(x["active_red"]);bal=set(x["balanced"]);online=set(x["online"])
    need(online<=red and not red&bal and len(red)+len(bal)==len(x["active_red"]+x["balanced"]) and
         len(x["online"])==len(online),"invalid presentation")
    return red|bal


def containment(a,b):
    image={}
    for j,(x,y) in enumerate(zip(a,b,strict=True)):
        if x in image and b[image[x]]!=y:return [image[x],j]
        image[x]=j
    return None


def pairs(labels):
    return sum(n*(n-1)//2 for n in Counter(labels).values())


def relation(old,new):
    lost=containment(old,new);added=containment(new,old)
    equiv="INCOMPARABLE" if lost and added else "GROWTH" if added else "LOSS" if lost else "EQUAL"
    common=pairs(list(zip(old,new,strict=True)))
    a=pairs(old);b=pairs(new)
    need((a>common)==bool(lost) and (b>common)==bool(added),"invalid witness")
    return {"status":equiv,"lost":lost,"added":added,"earlier_pairs":a,"terminal_pairs":b,"common_pairs":common,
            "lost_pairs":a-common,"added_pairs":b-common}


def score(r,data):
    t=data["terminal"];A=presentation(r);B=presentation(t);U=terms(A|B)
    pos={v:i for i,v in enumerate(U)};n=len(U);h=digest(list(map(V.J,U)))
    prior=len(r["tool_eids"]);fresh=set(data["first"])
    need(n==data["domain_size"] and fresh<=B-A and len(fresh)==len(data["first"]),"changed subterms or freshness")
    counts=Counter(earlier=len(A),terminal=len(B),common=len(A&B),domain=n)
    all_ok={};zipped={};blocked={};mixture=[]
    for side,base,other,keys in [("lost",t,r,A-B),("gained",r,t,B-A)]:
        z=data[side];C=z["certificates"];claims=z["claims"]
        need(keys==claims.keys() and C.keys()=={"red","bal","all"},"partial coverage")
        for g,basis in [("all",presentation(base)),("red",base["active_red"]),("bal",base["balanced"])]:
            f=C[g]
            need(f["scope"]==digest(sorted(basis)) and f["domain"]==h and len(f["labels"])==n and
                 n-len(f["proof"])==len(set(f["labels"])),"different certificate inputs")
        zipped[side]=C["all"]["labels"];retained=0;head=side+"_"
        counts[side]=len(keys);online=set(other["online"]);blocked[side]=[]
        for k,x in claims.items():
            a,b=V.parse_key(k);i,j=pos[a],pos[b]
            d={g:z["labels"][i]==z["labels"][j] for g,z in C.items()}
            need(x["derivations"]==d and (d["all"] or not (d["red"] or d["bal"])),"incorrect proof category")
            need(x["old_vocabulary"]==all(only_named(v,prior) for v in (a,b)) and x["validity"] in {"DUAL","UNKNOWN"}
                 and (k in fresh)==bool(x["first_receipt"]) and (k not in fresh or x["first_receipt"]["key"]==k),"metadata")
            if x["validity"]!="DUAL":counts[head+"unknown_semantics"]+=1
            tag="BOTH_SEPARATE" if d["bal"] and d["red"] else "RED" if d["red"] else "BAL" if d["bal"] else "JOINT" if d["all"] else "OUTSIDE"
            counts[head+tag]+=1
            if d["all"]:retained+=1
            q=x["directed"];need((q is not None)==(k in online),"wrong directed list")
            if q is None:continue
            need(q["status"] in {"ONE","MANY","NO","UNKNOWN"},"invalid directed verdict")
            counts[head+"arrow_"+q["status"]]+=1
            if q["status"]=="NO" and d["all"] and x["validity"]=="DUAL":
                blocked[side].append(k)
                if side=="gained" and x["old_vocabulary"] and k in fresh and tag=="JOINT":mixture.append(k)
        counts[head+"proved"]=retained;counts[head+"blocked_but_proved"]=len(blocked[side])
        all_ok[side]=retained==len(keys)
    counts["mixture"]=len(mixture);finite=relation(zipped["gained"],zipped["lost"])
    need((finite["lost"] is not None or all_ok["lost"]) and
         (finite["added"] is not None or all_ok["gained"]),"generator omitted despite finite inclusion")
    return {"counts":dict(counts),"finite":finite,"old_into_new":all_ok["lost"],"new_into_old":all_ok["gained"],
            "blocked":{k:sorted(v) for k,v in blocked.items()},"mixture":sorted(mixture),
            "H1":all_ok["lost"] and bool(blocked["lost"]),"H2":bool(mixture)}
