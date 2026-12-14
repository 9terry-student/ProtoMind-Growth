"""Periodic use of earlier pre-existing objections, separate from law reconsideration."""
from .answer import Reasoner,ReasonBook
from .inquiry import Notebook,close,SLOTS
from .formation import canonical,checksum,exact
from .gap import options

SCHEME="screen-evidence-agenda.1"


def decide(c,t,book):
    proposals,work=options(c,t,book.ignore | book.deferred)
    engine=Reasoner(c)
    labels=[engine.screen(q) for q in proposals]
    resolved=[];chosen=[]
    for i,q in enumerate(proposals):
        if labels[i]!=["UNSETTLED"]:continue
        key=q["proposal"];proof=None;prior=None
        if book.mode in ("N","T"):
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
                if len(chosen)==SLOTS:break
                continue
            result={"kind":"INSTANCE",**one}
        resolved.append({"index":i,"question":q,"result":result})
    work.update(menu=checksum(proposals),items=len(proposals),checks=labels,selected=chosen,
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
    return [proposals[i]for i in chosen],work


class AgendaBook(ReasonBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("N","T") and start%4==0,"bad agenda")
        Notebook.__init__(self,"I",start,anchor)
        ancestor=ReasonBook.restore(prior,prior["state"],start)
        exact(ancestor.mode=="U","not an active explanation history")
        self.mode=mode;self.ignore=set(ancestor.ignore)
        self.previous=canonical(prior);self.notes=dict(ancestor.notes)
        self.pending=set();self.deferred=set()
        self.header={"scheme":SCHEME,"mode":mode,"start":start,"anchor":anchor,"prior_seal":prior["seal"]}
        self.tip=checksum(self.header)

    def record(self,page):
        for event in page["search"]["resolved"]:
            key=event["question"]["proposal"];r=event["result"]
            if r["kind"]=="EXPLAIN":
                exact(self.mode in ("N","T"),"unexpected proof")
                self.notes[key]=(page["period"],event["index"],r["proof"])
            elif r["kind"]=="REUSE":
                t,j,p=self.notes[key]
                exact(t<page["period"] and [t,j,checksum(p)]==r["note"],"unavailable proof")
            else:exact(r["kind"]=="INSTANCE","invalid inference")

        display=page["search"]["displayed"]
        if self.mode=="N":
            for i,pos,left,right,rows in page["search"]["objections"]:
                exact(page["search"]["checks"][i]==["COUNTER",pos,left,right,"RR"]
                      and rows and left!=right,"invalid release")
                self.pending.add(display[i])
        elif self.mode=="T":
            self.pending.update(display)
        if page["period"]%4==0:
            self.deferred.update(self.pending);self.pending.clear()

    def begin(self,core,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1,"unexpected schedule or outside prompt")
        plans,search=decide(core,t,self)
        block={"period":t,"previous":self.tip,"rows_before":len(core.app_cache),
               "bank_before":len(core.id_key),"plans":plans,"search":search}
        self.active={**block,"commitment":checksum(block),"trials":[]}
