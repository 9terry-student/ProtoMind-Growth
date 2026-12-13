"""Decide if current experience or an active law already answers a tentative question.
No access to an assessor or to another learner. No mutation from a cache-only inference."""
from hashlib import sha256
import json
from .inquiry import (Notebook, SUB_CAP, SLOTS, rank, close, known, opening,
                      random_slots, verify_sk_dag_nodes)
from .formation import checksum, exact, canonical

MENU=64
SCHEME="inquiry-of-bounded-gaps.1"


def options(c,t,excluded):
    """Earlier sampler order; limit of one *tentative* test per literal and pair."""
    ext=c._online_endo_state;ids=c.online_theory.teids
    exact(ids==c.actions[2:] and c.online_law_snapshot["tool_eids"]==ids and
          c.cfg.online_law_feedback and c.cfg.horizon==9,"unknown alphabet or feedback")
    todo=rank(c,excluded)
    rows=[];busy=set();draws=walk=other=0
    for _,neg,_,k in todo:
        walk+=1
        left,right,n=ext.cand_eq[k];label="==".join(k)
        if n!=1:
            other+=1;continue
        src=ext.cand_src[k]
        for i in range(SUB_CAP):
            draws+=1
            val=random_slots(f"query/{c.cfg.seed}/{t}/{label}/{i}",1,len(ids))
            q=[close(x,val) for x in (left,right)]
            answers=[known(x,ids,c.app_cache)for x in q]
            if answers.count(None)!=1:continue
            side=answers.index(None)
            trial=opening(q[side],ids,c.app_cache,c.cfg.horizon)
            if trial is None or tuple(trial[0]) in busy:continue
            pair,actions=trial
            busy.add(tuple(pair))
            rows.append({"proposal":label,"source":src,"support":-neg,"threshold":ext._thr_for_src(src),
                         "first_ground":ext.cand_witnesses[k][0],"rank":walk-1,"draw":i,
                         "assignment":val,"ground":q,"side":side,"pair":pair,
                         "prediction":answers[1-side],"actions":actions})
            break
        if len(rows)==MENU:break
    return rows,{"visited":walk,"attempted_assignments":draws,"ranked":len(todo),"other_arities":other}


class Prior:
    def __init__(self,c):
        from .core import build_rule_index
        self.host=c
        self.ids=c.online_theory.teids
        self.rules=[(r["lhs"],r["rhs"]) for r in c.online_law_snapshot["laws"]]
        self.index=build_rule_index(self.rules)
        self.cap=c.cfg.online_rewrite_max_steps
        self.evaluated={};self.contrary={}

    def already(self,term):
        from .core import rewrite_with_trace,_psize
        raw=known(term,self.ids,self.host.app_cache)
        if raw is not None:return raw,"R"
        rewritten,path=rewrite_with_trace(term,self.rules,max_steps=self.cap,rule_index=self.index)
        if path and _psize(rewritten)<_psize(term):
            after=known(rewritten,self.ids,self.host.app_cache)
            if after is not None:return after,"A"
        return None,"?"

    def read(self,term):
        key=canonical(term)
        if key not in self.evaluated:self.evaluated[key]=self.already(term)
        return self.evaluated[key]

    def distinct(self,l,r):
        if l==r:return False
        if (l,r) not in self.contrary:
            d,ref,bad,unknown=verify_sk_dag_nodes(self.host.export_minimal_dag([l,r]))
            exact(not bad and not ref,"inconsistent experience")
            self.contrary[l,r]=None if unknown else d[l]!=d[r]
        return self.contrary[l,r]

    def screen(self,q):
        from .core import _match_pat,_subst_pat_int
        pair=tuple(q["proposal"].split("=="))
        a,b,n=self.host._online_endo_state.cand_eq[pair]
        exact(n==1,"unsupported question")
        for j,(l,r) in enumerate(self.rules):
            env={}
            if _match_pat(l,a,env) and _subst_pat_int(r,env)==b:
                return ["OPEN",j]
        for i in range(len(self.ids)):
            x,p=self.read(close(a,[i]));y,s=self.read(close(b,[i]))
            if x is None or y is None:continue
            different=self.distinct(x,y)
            if different is None:return ["UNCHECKED",i,x,y,p+s]
            if different:return ["COUNTER",i,x,y,p+s]
        value,how=self.read(q["ground"][q["side"]])
        return ["ANSWER",value,how] if value is not None else ["UNSETTLED"]


def select(c,t,mode,excluded):
    proposals,work=options(c,t,excluded)
    test=Prior(c)
    labels=[test.screen(q) for q in proposals]
    free=[i for i,reason in enumerate(labels) if reason==["UNSETTLED"]]
    if mode=="G":
        selected=free[:SLOTS]
    elif mode=="P":
        # Spend the same search, then discard the identities of accepted positions.
        order=sorted(range(len(labels)),key=lambda i:sha256(f"chance/{c.cfg.seed}/{t}/{i}".encode()).digest())
        selected=sorted(order[:min(SLOTS,len(free))])
    else:raise ValueError("policy")
    work.update(menu=checksum(proposals),items=len(proposals),checks=labels,
                selected=selected,available=len(free))
    return [proposals[i]for i in selected],work


class GapBook(Notebook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("G","P") and start%4==0,"invalid decision")
        super().__init__("I",start,anchor)
        ancestor=Notebook.restore(prior,prior["state"],start)
        exact(ancestor.mode=="I","not a continuing model")
        self.mode=mode;self.ignore=set(ancestor.ignore)
        self.previous=canonical(prior)
        self.header={"scheme":SCHEME,"mode":mode,"start":start,"anchor":anchor,"prior_seal":prior["seal"]}
        self.tip=checksum(self.header)

    def begin(self,core,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1,"unexpected schedule or input")
        plans,search=select(core,t,self.mode,self.ignore)
        block={"period":t,"previous":self.tip,"rows_before":len(core.app_cache),
               "bank_before":len(core.id_key),"plans":plans,"search":search}
        self.active={**block,"commitment":checksum(block),"trials":[]}

    def export(self,state):
        exact(self.active is None and self.click is None and self.skeletons is None,"incomplete")
        body={"header":self.header.copy(),"pages":[json.loads(x)for x in self.pages],
              "excluded":sorted(self.ignore),"tip":self.tip,"state":state,"prior":json.loads(self.previous)}
        return {**body,"seal":checksum(body)}

    @classmethod
    def restore(cls,payload,state,t):
        h=payload["header"];n=cls(h["mode"],h["start"],h["anchor"],payload["prior"])
        for j,p in enumerate(payload["pages"]):
            exact(p["period"]==h["start"]+j+1 and p["previous"]==n.tip and
                  p["commitment"]==checksum({k:v for k,v in p.items()if k not in ("commitment","trials")}),
                  "history integrity")
            for row in p["trials"]:
                if row["status"]=="COUNTEREXAMPLE":n.ignore.add(p["plans"][row["slot"]]["proposal"])
            n.pages.append(canonical(p));n.tip=checksum(p)
        exact(h["start"]+len(n.pages)==t and n.export(state)==payload,"state link")
        return n
