"""Ask whether a tentative explanation still holds on an earlier result with no action name.
Only the learner's own observed application table supplies the bindings.
"""
from hashlib import sha256
from types import SimpleNamespace
from .answer import Reasoner
from .contrast import rank,memory
from .inquiry import Notebook,close,known,opening
from .paired import PairBook,select as inherited
from .formation import canonical,checksum,exact

SCHEME="observed-bindings.1"
LIMIT=36

def offerings(c):
    ids=c.online_theory.teids
    exact(c.actions[2:]==ids==c.online_law_snapshot["tool_eids"] and c.cfg.horizon==9,"alphabet")
    action={v:i for i,v in enumerate(ids)}
    first={};named=[];other=[]
    for i,((u,v),x) in enumerate(c.app_cache.items()):
        if x is None or x<2 or x in first or u not in action or v not in action:continue
        code=[action[u],action[v]]
        item=dict(row=i,application=[u,v,x],recipe=code,depth=c.id_depth[x],
                  action_depth=[c.action_depth[k+2]for k in code],birth=c.id_period[x])
        first[x]=i
        (named if x in action else other).append(item)
    return named,other

def counter(c,expr):
    # Examine only prior table entries; no new execution and no assessor.
    def past(x,t):
        if type(t)is int:return c.online_theory.teids[t]
        if t[0]=="V":return x
        a=past(x,t[0])
        if a is None:return None
        b=past(x,t[1])
        if b is None:return None
        return c.app_cache.get((a,b))
    for x in range(len(c.id_key)):
        l=past(x,expr[0])
        if l is None:continue
        r=past(x,expr[1])
        if r is not None and r!=l:return [x,l,r]
    return None

def investigate(c,t,book):
    ids=c.online_theory.teids;front=rank(c,book.ignore|book.deferred)
    v=Reasoner(c);ext=c._online_endo_state
    named,other=offerings(c);size=min(len(named),len(other),LIMIT)
    stats=dict(visible=len(front),named=len(named),other=len(other),slots_per_class=size,
               considered=0,settled=0,assignments=0,available=0,paired=0,lookbacks=0,contrary=0)
    objections=[]
    for rank_id,(lack,neg,_,key) in enumerate(front):
        stats["considered"]+=1
        left,right,n=ext.cand_eq[key]
        if n!=1:continue
        label="==".join(key)
        base=dict(proposal=label,rank=rank_id,source=ext.cand_src[key],first_ground=ext.cand_witnesses[key][0],
                  support=-neg,threshold=lack-neg)
        def order(item):
            v=item["application"][2]
            return sha256(f"history/{c.cfg.seed}/{t}/{label}/{v}".encode("ascii")).digest(),v
        buckets=[];origin=None;stop=False
        for pool in (named,other):
            batch=[]
            for d,item in enumerate(sorted(pool,key=order)[:size]):
                stats["assignments"]+=1
                assignment=[item["recipe"]]
                terms=[close(x,assignment)for x in (left,right)]
                values=[known(q,ids,c.app_cache)for q in terms]
                missing=[i for i,x in enumerate(values)if x is None]
                if not missing:continue
                calls=[opening(terms[j],ids,c.app_cache,9)for j in missing]
                if not all(calls) or len({tuple(x[0])for x in calls})!=len(calls):continue
                qs=[{**base,"draw":d,"assignment":assignment,"ground":terms,"side":j,"pair":pair,
                     "actions":actions}for j,(pair,actions)in zip(missing,calls)]
                if len(qs)==1:qs[0]["prediction"]=values[1-missing[0]]
                if any(v.screen(q)!=["UNSETTLED"]or v.instance(q)is not None for q in qs):continue
                if origin is None:
                    memo=book.notes.get(label)
                    if ((memo is not None and all(r in v.active for r in memo[2]["parents"]))
                        or v.explain(label)is not None or (origin:=memory(c,v,qs[0]))is None):
                        stats["settled"]+=1;stop=True;break
                if item["application"][2]==origin["value"]:continue
                batch.append(dict(input=item,calls=qs))
                stats["available"]+=1
            if stop:break
            buckets.append(batch)
        if stop:continue
        names,rest=buckets
        if len(names)<2 or not rest:continue
        def roots(it):return {tuple(q["pair"])for q in it["calls"]}
        def task(it):return [q["side"]for q in it["calls"]]
        def depth(it):
            d=it["input"]
            return [d["depth"],d["action_depth"]]
        def choose():
            for challenger in rest:
                for alias in names:
                    if depth(alias)!=depth(challenger) or task(alias)!=task(challenger):continue
                    used=roots(challenger)|roots(alias)
                    if len(used)!=2*len(task(alias)):continue
                    for anchor in names:
                        if task(anchor)==task(alias) and roots(anchor).isdisjoint(used):
                            return [anchor,alias,challenger]
            return None
        triple=choose()
        if triple is None:continue
        stats["paired"]+=1;stats["lookbacks"]+=1
        old=counter(c,(left,right))
        if old is not None:
            stats["contrary"]+=1;objections.append([label,old]);continue
        return dict(status="MATCH",statistics=stats,proposal=label,origin=origin,options=triple,objections=objections)
    return dict(status="INHERIT",statistics=stats,objections=objections)

def choose(c,t,book):
    test=investigate(c,t,book)
    if test["status"]=="INHERIT":
        earlier=SimpleNamespace(mode="P",ignore=book.ignore,deferred=book.deferred,notes=book.notes)
        plans,summary=inherited(c,t,earlier)
        summary["binding_test"]=test
        return plans,summary
    base,alias,other=test["options"]
    picked=[base,other if book.mode=="A"else alias]
    if len(base["calls"])==2:
        queue=[{**u["calls"][i],"mate":slot if i else None}for i in range(2)for slot,u in enumerate(picked)]
    else:queue=[u["calls"][0] for u in picked]
    exact(len({tuple(q["pair"]) for q in queue})==len(queue)in (2,4),"incompatible plans")
    return queue,dict(binding_test=test,displayed=[test["proposal"]],resolved=[],released=len(book.deferred),
                      deferred_hash=checksum(sorted(book.deferred)))

class HistoryBook(PairBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("A","N") and start%4==0,"invalid challenge fork")
        Notebook.__init__(self,"I",start,anchor)
        old=PairBook.restore(prior,prior["state"],start)
        exact(old.mode=="P"and not old.pending,"not a paired opening")
        self.mode=mode;self.previous=canonical(prior);self.ignore=set(old.ignore)
        self.deferred=set(old.deferred);self.pending=set();self.notes=dict(old.notes)
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)

    def begin(self,c,t):
        exact(self.active is None and self.skeletons is None and
              self.header["start"]+1+len(self.pages)==t,"inquiry sequence")
        plans,report=choose(c,t,self)
        entry=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                   plans=plans,search=report)
        self.active={**entry,"commitment":checksum(entry),"trials":[]}
