"""Two-root forecasts. No output value is supplied to either test before execution.
The matched control breaks only alignment of the second pair of bindings.
"""
from types import SimpleNamespace
from .inquiry import Notebook,close,opening,random_slots,SUB_CAP,outcome
from .contrast import rank,memory,ContrastBook,decide as inherited
from .answer import Reasoner
from .formation import canonical,checksum,exact

SCHEME="independent-open-results.1"
ANCESTOR="F"
ORDERS={"P":[[0,0],[1,0],[0,1],[1,1]],"D":[[0,0],[1,0],[2,1],[3,1]]}

def opportunity(c,t,book):
    ids=c.online_theory.teids
    exact(ids==c.actions[2:] and c.cfg.horizon==9 and c.cfg.online_law_feedback,"unexpected alphabet")
    skipped=book.ignore | book.deferred
    rows=rank(c,skipped);v=Reasoner(c);ext=c._online_endo_state
    stats={"ranked":len(rows),"visited":0,"draws":0,"pairable":0,"unresolved":0,
           "incomplete_groups":0}
    for pos,(deficit,neg,_,pair) in enumerate(rows):
        left,right,n=ext.cand_eq[pair];label="==".join(pair)
        stats["visited"]+=1
        if n!=1:continue
        common={"proposal":label,"rank":pos,"support":-neg,"threshold":deficit-neg,
                "source":ext.cand_src[pair],"first_ground":ext.cand_witnesses[pair][0]}
        four=[];reserved=set();arguments=set();origin=None
        for d in range(SUB_CAP):
            stats["draws"]+=1
            slot=random_slots(f"query/{c.cfg.seed}/{t}/{label}/{d}",1,len(ids))
            if ids[slot[0]]in arguments:continue
            ground=[close(term,slot)for term in (left,right)]
            calls=[opening(x,ids,c.app_cache,c.cfg.horizon)for x in ground]
            if not all(calls):continue
            pairs={tuple(r[0])for r in calls}
            if len(pairs)!=2 or not pairs.isdisjoint(reserved):continue
            stats["pairable"]+=1
            legs=[{**common,"ground":ground,"assignment":slot,"draw":d,"side":i,
                   "actions":a,"pair":k}for i,(k,a)in enumerate(calls)]
            if any(v.screen(q)!=["UNSETTLED"] or v.instance(q) is not None for q in legs):continue
            if not four:
                previous=book.notes.get(label)
                if previous is not None and all(k in v.active for k in previous[2]["parents"]):break
                if v.explain(label)is not None:break
                origin=memory(c,v,legs[0])
                if origin is None:break
            stats["unresolved"]+=1
            reserved.update(pairs);arguments.add(ids[slot[0]]);four.append(legs)
            if len(four)==4:
                return {"status":"QUARTET","earlier":origin,"options":four,"orders":ORDERS,
                        "proposal":label,"statistics":stats}
        if four:stats["incomplete_groups"]+=1
    return {"status":"INHERIT","statistics":stats}

def select(c,t,book):
    group=opportunity(c,t,book)
    if group["status"]=="INHERIT":
        view=SimpleNamespace(mode=ANCESTOR,ignore=book.ignore,deferred=book.deferred,notes=book.notes)
        plans,info=inherited(c,t,view)
        info["two_roots"]=group
        return plans,info
    links=[0,1]if book.mode=="P"else [None,None]
    slate=[{**group["options"][a][b],"mate":None if i<2 else links[i-2]}
           for i,(a,b)in enumerate(group["orders"][book.mode])]
    info={"two_roots":group,"released":len(book.deferred),"deferred_hash":checksum(sorted(book.deferred)),
          "displayed":[group["proposal"]],"resolved":[],"tests_equal":book.mode=="P"}
    exact(len({tuple(q["pair"])for q in slate})==4 and
          all("prediction"not in q for q in slate),"not four distinct unknown results")
    return slate,info


class PairBook(ContrastBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("P","D") and start%4==0,"invalid paired branch")
        Notebook.__init__(self,"I",start,anchor)
        inherited_book=ContrastBook.restore(prior,prior["state"],start)
        exact(inherited_book.mode==ANCESTOR and not inherited_book.pending,"invalid paired boundary")
        self.mode=mode;self.ignore=set(inherited_book.ignore)
        self.previous=canonical(prior);self.notes=dict(inherited_book.notes)
        self.pending=set();self.deferred=set(inherited_book.deferred)
        self.header={"scheme":SCHEME,"mode":mode,"start":start,"anchor":anchor,"prior_seal":prior["seal"]}
        self.tip=checksum(self.header)

    def begin(self,c,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1,"interrupted inquiry")
        plans,search=select(c,t,self)
        block={"period":t,"previous":self.tip,"rows_before":len(c.app_cache),
               "bank_before":len(c.id_key),"plans":plans,"search":search}
        self.active={**block,"commitment":checksum(block),"trials":[]}

    def end_episode(self,c):
        if self.click is None:return
        q,e=self.click
        super().end_episode(c)
        if "mate"not in q or e["status"]!="BLIND_OBSERVATION":return
        known=outcome(c,{**q,"prediction":e["answer"]},e["answer"])
        if known=="UNCHECKED":e["status"]="UNCHECKED";return
        exact(known=="AGREEMENT","a measured leg is invalid")
        if self.mode=="D":
            exact(q["mate"]is None,"control got a relationship")
            e["status"]="DETACHED";return
        if q["mate"]is None:
            e["status"]="FIRST_OBSERVATION";return
        h=self.active["trials"][q["mate"]]
        first=self.active["plans"][q["mate"]]
        exact(h["slot"]+2==e["slot"] and first["assignment"]==q["assignment"]
              and first["ground"]==q["ground"] and first["side"]==0 and q["side"]==1,
              "unwarranted transfer across bindings")
        if h["status"]!="FIRST_OBSERVATION":
            e["status"]="INCOMPLETE_PAIR";return
        # The earlier reply only evaluates a prior commitment. It cannot alter a selected action.
        e["checked_with"]=[h["slot"],h["answer"]]
        e["status"]=outcome(c,{**q,"prediction":h["answer"]},e["answer"])
        if e["status"]=="COUNTEREXAMPLE":self.ignore.add(q["proposal"])
