"""Choose a trial on which an earlier observation and a tentative extension differ.
F and X inspect exactly the same menu and legal bindings on the same state.
Only the committed subset depends on the fork. No evaluator or other agent.
"""
from hashlib import sha256
from .answer import Reasoner
from .inquiry import Notebook,close,SLOTS,SUB_CAP,RANK_CAP,random_slots,known,opening
from .formation import canonical,checksum,exact
from .gap import MENU
from .agenda import AgendaBook

SCHEME="contrast-of-grounded-hypotheses.1"

def rank(core,excluded):
    proposals=core._online_endo_state
    if proposals is None:return []
    past={e["child"] for page in core.formation.history() for e in page["receipts"]}
    old={x for k in past for x in (k,"==".join(k.split("==")[::-1]))}
    order=[]
    for k in proposals.cand_eq:
        key="==".join(k)
        if (key in old or key in excluded or k in proposals.verified_cache
                or k in proposals.proved or k in proposals.refuted_meta):continue
        mode=proposals.cand_src[k]
        sup=proposals.lgg_pair_sup[k] if mode=="plotkin_lgg" else proposals.cand_sup[k]
        bound=proposals._thr_for_src(mode)
        if not 0<sup<bound:continue
        tie=sha256((str(core.cfg.seed)+"/"+key).encode("ascii")).digest()
        order.append((bound-sup,-sup,tie,k))
    order.sort(key=lambda item:(item[2],item[3]))
    return order[:RANK_CAP]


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



def memory(c,engine,q):
    from .core import _match_pat
    lhs,rhs,n=c._online_endo_state.cand_eq[tuple(q["proposal"].split("=="))]
    exact(n==1,"not a unary proposal")
    x,y=q["first_ground"]
    for swap,(a,b) in enumerate(((x,y),(y,x))):
        env={}
        if not (_match_pat(lhs,a,env) and _match_pat(rhs,b,env) and 0 in env):continue
        old,answer,input_rows=[],[],[]
        u=engine.past(a,old);v=engine.past(b,answer);w=engine.past(env[0],input_rows)
        if None in (u,v,w):continue
        exact(u==v and (old or answer),"not a stored success")
        return {"reverse":swap,"operand":env[0],"value":w,"answer":u,"evidence":[old,answer,input_rows]}
    return None


def packs(c,t,engine,pool,unanswered):
    occupied={tuple(q["pair"]) for q in pool}
    names=c.online_theory.teids;extra=0;out=[]
    for i in unanswered:
        q=pool[i];tag=q["proposal"]
        witness=memory(c,engine,q)
        variants=[q]
        a,b,_=c._online_endo_state.cand_eq[tuple(tag.split("=="))]
        # Extend the unspent suffix only; no candidate ever consumes more
        # than the inherited twelve deterministic assignment draws.
        for k in range(q["draw"]+1,SUB_CAP):
            extra+=1
            u=random_slots(f"query/{c.cfg.seed}/{t}/{tag}/{k}",1,len(names))
            terms=[close(z,u)for z in (a,b)]
            forecasts=[known(z,names,c.app_cache)for z in terms]
            if forecasts.count(None)!=1:continue
            side=forecasts.index(None)
            opening_info=opening(terms[side],names,c.app_cache,c.cfg.horizon)
            if opening_info is None:continue
            pair,actions=opening_info
            if tuple(pair) in occupied:continue
            r={**q,"assignment":u,"ground":terms,"side":side,"prediction":forecasts[1-side],
               "pair":pair,"actions":actions,"draw":k}
            if engine.screen(r)!=["UNSETTLED"] or engine.instance(r) is not None:continue
            occupied.add(tuple(pair));variants.append(r)
        choices=[]
        for v in variants:
            novel=(witness is not None and
                   engine.distinct(witness["value"],names[v["assignment"][0]]) is True and
                   engine.distinct(witness["answer"],v["prediction"]) is True)
            choices.append([v,novel])
        out.append({"index":i,"prior":witness,"variants":choices})
    # Sort only by whether a grounded predictive contrast is available.
    base=[[e["index"],0] for e in out[:SLOTS]]
    diff=[];other=[]
    for e in out:
        j=next((j for j,(_,yes)in enumerate(e["variants"])if yes),None)
        if j is None:other.append([e["index"],0])
        else:diff.append([e["index"],j])
    contrast=(diff+other)[:SLOTS]
    exact(len(base)==len(contrast),"trial count mismatch")
    return out,extra,{"F":base,"X":contrast}


def decide(c,t,book):
    proposals,work=options(c,t,book.ignore | book.deferred)
    engine=Reasoner(c)
    labels=[engine.screen(q) for q in proposals]
    resolved=[];chosen=[]
    for i,q in enumerate(proposals):
        if labels[i]!=["UNSETTLED"]:continue
        key=q["proposal"];proof=None;prior=None
        if book.mode in ("F","X"):
            prior=book.notes.get(key)
            if prior is not None and all(k in engine.active for k in prior[2]["parents"]):
                proof=prior[2]
            else:
                prior=None
                proof=engine.explain(key)
        if proof is not None:
            v,rows=engine.reply(q,proof)
            if prior is not None:
                result={"kind":"REUSE","note":[prior[0],prior[1],checksum(proof)],"answer":v,"facts":rows}
            else:
                result={"kind":"EXPLAIN","proof":proof,"answer":v,"facts":rows}
        else:
            one=engine.instance(q)
            if one is None:
                chosen.append(i)
                continue
            result={"kind":"INSTANCE",**one}
        if len(chosen)<SLOTS:
            resolved.append({"index":i,"question":q,"result":result})
    groups,extra,orders=packs(c,t,engine,proposals,chosen)
    picked=orders[book.mode];rows={e["index"]:e for e in groups}
    commitments=[rows[i]["variants"][j][0]for i,j in picked]
    work.update(menu=checksum(proposals),items=len(proposals),checks=labels,selected=[i for i,_ in picked],
                alternatives=groups,schedules=orders,extra_assignments=extra,
                available=sum(v==["UNSETTLED"] for v in labels),resolved=resolved)
    names=[];objections=[]
    for i,(q,flag) in enumerate(zip(proposals,labels,strict=True)):
        tag=q["proposal"];names.append(tag)
        if flag[0]!="COUNTER" or flag[4]!="RR":continue
        _,pos,left,right,_=flag
        a,b,n=c._online_endo_state.cand_eq[tuple(tag.split("=="))]
        rows=[[],[]]
        exact(n==1 and engine.past(close(a,[pos]),rows[0])==left and
              engine.past(close(b,[pos]),rows[1])==right and
              engine.distinct(left,right) is True,"inadmissible objection")
        objections.append([i,pos,left,right,rows])
    work.update(displayed=names,objections=objections,
                released=len(book.deferred),deferred_hash=checksum(sorted(book.deferred)))
    return commitments,work



class ContrastBook(AgendaBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("F","X") and start%4==0,"bad experimental arm")
        Notebook.__init__(self,"I",start,anchor)
        ancestor=AgendaBook.restore(prior,prior["state"],start)
        exact(ancestor.mode=="T" and not ancestor.pending,"not a completed turnover interval")
        self.mode=mode;self.ignore=set(ancestor.ignore)
        self.previous=canonical(prior);self.notes=dict(ancestor.notes)
        self.pending=set();self.deferred=set(ancestor.deferred)
        self.header={"scheme":SCHEME,"mode":mode,"start":start,"anchor":anchor,"prior_seal":prior["seal"]}
        self.tip=checksum(self.header)

    def record(self,page):
        for event in page["search"]["resolved"]:
            key=event["question"]["proposal"];r=event["result"]
            if r["kind"]=="EXPLAIN":
                self.notes[key]=(page["period"],event["index"],r["proof"])
            elif r["kind"]=="REUSE":
                t,j,p=self.notes[key]
                exact(t<page["period"] and [t,j,checksum(p)]==r["note"],"unavailable proof")
            else:exact(r["kind"]=="INSTANCE","invalid inference")
        self.pending.update(page["search"]["displayed"])
        if page["period"]%4==0:
            self.deferred.update(self.pending);self.pending.clear()

    def begin(self,core,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1,"unexpected schedule or outside prompt")
        plans,search=decide(core,t,self)
        block={"period":t,"previous":self.tip,"rows_before":len(core.app_cache),
               "bank_before":len(core.id_key),"plans":plans,"search":search}
        self.active={**block,"commitment":checksum(block),"trials":[]}
