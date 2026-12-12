"""A second enumerator for every inability claim and every two-law route; no Core calls here."""
from collections import Counter
from functools import lru_cache
from fkc045 import verify as V
from fkc053.verify import need


def keyindex(t):
    n=0
    while V.is_app(t):t=t[0];n+=1
    return (t if type(t) is int else None),n


class Search:
    def __init__(self,keys,balanced=False):
        entries=[];self.anchored={};self.wild=[]
        for k in keys:
            a,b=V.parse_key(k)
            for flip in range(2 if balanced else 1):
                l,r=(b,a) if flip else (a,b)
                if l==r or V.tvars(r)-V.tvars(l):continue
                item=(k,flip,l,r);h,d=keyindex(l)
                if h is None:self.wild.append((d,item))
                else:self.anchored.setdefault((h,d),[]).append(item)
                entries.append(item)
        self.entries=entries;self.reductions=lru_cache(maxsize=30000)(self.rewrite)

    def rewrite(self,t):
        head,n=keyindex(t);pool=list(self.anchored.get((head,n),[]));pool.extend(u for d,u in self.wild if d<=n)
        out=set()
        for k,i,a,b in pool:
            env={}
            if V.match(a,t,env):out.add((k,i,(),V.subst(b,env)))
        if V.is_app(t):
            left,right=t
            for k,i,p,y in self.reductions(left):out.add((k,i,(0,)+p,(y,right)))
            for k,i,p,y in self.reductions(right):out.add((k,i,(1,)+p,(left,y)))
        return frozenset(out)

    def bare(self,t):
        """No indexing at all. Used to audit a reported impossibility for a positive case."""
        todo=[t]
        while todo:
            v=todo.pop()
            if any(V.match(a,v,{}) for _,_,a,_ in self.entries):return False
            if V.is_app(v):todo.extend(v)
        return True


class Independent:
    def __init__(self,record):
        self.old=Search(record["online"]);self.bal=Search(record["balanced"],True)
        self.entry=record

    def verify(self,z):
        if z["status"]=="OUTSIDE":return
        a,b=V.parse_key(z["key"]);old=self.old.reductions(a)
        if z["status"]=="OLD_STEP":
            q=z["before"]
            need((q["key"],0,tuple(q["position"]),V.T(q["result"])) in old,"old move unverified")
            return
        need(not old and z["before"] is None,"old access missed")
        transitions=self.bal.reductions(a);pairs=set();direct=set()
        for k,i,p,u in transitions:
            if u==b:direct.add((k,i,p));continue
            if u==a:continue
            for rule,_,q,t in self.old.reductions(u):
                if t==b and k!=rule:pairs.add((k,i,p,u,rule,q))
        ref={(x["bridge"],x["direction"],tuple(x["site"]),V.T(x["intermediate"]),x["reducer"],tuple(x["second_site"])) for x in z["supports"]}
        need(ref==pairs and len(ref)==len(z["supports"]) and direct=={(k,i,tuple(p)) for k,i,p in z["direct_balance"]}
             and len(transitions)==z["balanced_matches"],"incomplete old proof search")
        if z["status"]=="YOUNGER_BRIDGE":
            need(self.old.bare(a),"previously usable")
            for t in z["trials"]:
                if t["success"]:
                    u=V.subst(a,{j:t["input"] for j in V.tvars(a)})
                    need(self.old.bare(u),"previously usable ground instance")


def own(item,key,t):
    return item is not None and item["key"]==key and item["position"]==[] and V.T(item["result"])==t


def score(cases,record):
    counts=Counter();dates=record["origins"];seen=set();winners=[];closed=[]
    for q in cases:
        k=q["key"];need(k not in seen,"duplicate proposition");seen.add(k)
        counts["new_online_keys"]+=1
        counts["lane_"+q["receipt"]["lane"]]+=1
        if not q["old_vocabulary"] or not q["open"]:
            need(q["status"]=="OUTSIDE","outside tallied as eligible");counts["OUTSIDE"]+=1;continue
        a,b=V.parse_key(k);counts["eligible"]+=1
        ok=own(q["after"],k,b);need(ok==q["self_selected"],"incorrect priority")
        if q["before"] is not None:
            need(q["status"]=="OLD_STEP" and not q["trials"] and not q["supports"],"prior accessibility")
            counts["OLD_STEP"]+=1;continue
        counts["blocked"]+=1
        if ok:counts["blocked_self_selected"]+=1
        for h in q["supports"]:
            need(h["later_bridge"]==(dates[h["bridge"]][0]>dates[h["reducer"]][0]),"chronology drift")
        valid=[h for h in q["supports"] if h["verified"]]
        recent=[h for h in valid if h["later_bridge"]]
        label=("DIRECT_BALANCE" if q["direct_balance"] else "NO_TWO_STEP" if not q["supports"] else "CENSORED" if not valid else
               "YOUNGER_BRIDGE" if recent else "OTHER_CHRONOLOGY")
        need(label==q["status"],"wrong bridge class")
        counts[label]+=1
        tried=q["trials"];order=record["input_order"]
        need([t["input"] for t in tried]==order[:len(tried)] and bool(tried)==bool(q["supports"] and ok),"unplanned ground inputs")
        for j,t in enumerate(tried):
            x=t["input"];m=V.subst(a,{u:x for u in V.tvars(a)});n=V.subst(b,{u:x for u in V.tvars(b)})
            success=t["before"] is None and m!=n and own(t["after"],k,n)
            need(t["success"]==success and (not success or j==len(tried)-1),"ground gain mismatch")
        hit=bool(tried and tried[-1]["success"])
        need(not tried or hit or len(tried)==len(order),"unsearched applications")
        if valid and not q["direct_balance"]:
            counts["any_chronology"]+=1
            counts["any_selected"]+=int(ok);counts["any_ground"]+=int(hit)
        if ok and label=="YOUNGER_BRIDGE":
            winners.append(k);counts["open_gain"]+=1;counts["nonprojection_gain"]+=int(not q["projection"])
            if hit:closed.append(k);counts["ground_gain"]+=1
            actual=set(q["receipt"]["parents"]);source=q["receipt"]["applied_to"]
            if source:actual.update(source["parents"])
            counts["possible_bridge_in_receipt"]+=int(any(h["bridge"] in actual for h in recent))
            counts["possible_pair_in_receipt"]+=int(any({h["bridge"],h["reducer"]}<=actual for h in recent))
    return {"counts":dict(counts),"open_keys":winners,"ground_keys":closed}
