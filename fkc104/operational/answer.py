"""Internal, prospective reasoning over this model's own earlier experience.
A resolved question is not a new empirical observation or a standing rewrite.
"""
import json
from .formation import canonical,checksum,exact,joint
from .inquiry import SLOTS,Notebook,close
from .gap import Prior,options,GapBook

SCHEME="active-explanation.1"


class Reasoner(Prior):
    def __init__(self,c):
        super().__init__(c)
        self.reps=c._online_endo_state.rep_tree
        self.active={joint(rule)for rule in self.rules}

    def past(self,t,facts):
        if type(t)is int:return self.ids[t]
        if t[0]=="V":return None
        a=self.past(t[0],facts)
        if a is None:return None
        b=self.past(t[1],facts)
        if b is None:return None
        v=self.host.app_cache.get((a,b))
        if v is not None:facts.append([a,b,v])
        return v

    def reduce(self,t):
        from .core import rewrite_with_trace
        y,steps=rewrite_with_trace(t,self.rules,max_steps=self.cap,rule_index=self.index)
        route=[[joint(self.rules[r["law_idx"]]),r["path"]] for r in steps]
        return y,route

    def instance(self,q):
        # No external name map: this representative comes from the periodic extractor.
        from .core import _psize
        before=q["ground"][q["side"]]
        after=[];facts=[]
        for term,eid in zip(before,q["pair"],strict=True):
            rep=self.reps.get(eid)
            if rep is None:return None
            exact(self.past(term,facts)==eid and self.past(rep,facts)==eid,"opaque operand identity")
            after.append(rep)
        y,route=self.reduce(after)
        if not route or _psize(y)>=_psize(after):return None
        value=self.past(y,facts)
        if value is None:return None
        return {"answer":value,"as":after,"route":route,"final":y,"facts":facts}

    def express(self,t,receipt,path):
        if type(t)is int or t[0]=="V":return t
        facts=[];val=self.past(t,facts)
        if val is not None:
            rep=self.reps.get(val)
            if rep is not None and rep!=t:
                exact(self.past(rep,facts)==val,"wrong stored representation")
                receipt.append([path,val,t,rep,facts])
                return rep
            return t
        return [self.express(v,receipt,path+[i]) for i,v in enumerate(t)]

    def explain(self,key):
        # Does NOT inspect the test argument, answer, or candidate support histories.
        a,b,n=self.host._online_endo_state.cand_eq[tuple(key.split("=="))]
        exact(n==1 and joint([a,b])==key,"question changed")
        sides=[];parents=[]
        for term in (a,b):
            incoming=[];outgoing=[]
            x=self.express(term,incoming,[])
            y,route=self.reduce(x)
            z=self.express(y,outgoing,[])
            sides.append({"from":term,"before":incoming,"as":x,"route":route,"after":y,
                          "then":outgoing,"to":z})
            parents.extend(r[0]for r in route)
        if sides[0]["to"]!=sides[1]["to"]:return None
        return {"branches":sides,"parents":parents}

    def reply(self,q,proof):
        # Apply an earlier equality in the needed direction, not an empirical guess.
        grounded=[close(branch["from"],q["assignment"]) for branch in proof["branches"]]
        exact(q["ground"]==grounded and tuple(q["pair"]) not in self.host.app_cache,"wrong grounding")
        support=[]
        v=self.past(grounded[1-q["side"]],support)
        exact(v is not None and q["prediction"]==v,"wrong opposite value")
        return v,support


def decide(c,t,book):
    proposals,work=options(c,t,book.ignore)
    engine=Reasoner(c)
    labels=[engine.screen(q) for q in proposals]
    resolved=[];chosen=[]
    for i,q in enumerate(proposals):
        if labels[i]!=["UNSETTLED"]:continue
        key=q["proposal"];proof=None;prior=None
        if book.mode=="U":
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
    return [proposals[i]for i in chosen],work


class ReasonBook(GapBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("U","C") and start%4==0,"mode or seam")
        Notebook.__init__(self,"I",start,anchor)
        ancestor=GapBook.restore(prior,prior["state"],start)
        exact(ancestor.mode=="G","wrong prehistory")
        self.mode=mode;self.ignore=set(ancestor.ignore)
        self.previous=canonical(prior);self.notes={}
        self.header={"scheme":SCHEME,"mode":mode,"start":start,"anchor":anchor,"prior_seal":prior["seal"]}
        self.tip=checksum(self.header)

    def record(self,page):
        for event in page["search"]["resolved"]:
            key=event["question"]["proposal"];r=event["result"]
            if r["kind"]=="EXPLAIN":
                exact(self.mode=="U","unexpected proof")
                self.notes[key]=(page["period"],event["index"],r["proof"])
            elif r["kind"]=="REUSE":
                t,j,p=self.notes[key]
                exact(t<page["period"] and [t,j,checksum(p)]==r["note"],"unavailable proof")
            else:exact(r["kind"]=="INSTANCE","invalid inference")

    def begin(self,core,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1,"unexpected schedule or outside prompt")
        plans,search=decide(core,t,self)
        block={"period":t,"previous":self.tip,"rows_before":len(core.app_cache),
               "bank_before":len(core.id_key),"plans":plans,"search":search}
        self.active={**block,"commitment":checksum(block),"trials":[]}

    def finish(self,t):
        self.record(self.active)
        super().finish(t)

    @classmethod
    def restore(cls,payload,state,t):
        book=super().restore(payload,state,t)
        for page in payload["pages"]:book.record(page)
        return book
