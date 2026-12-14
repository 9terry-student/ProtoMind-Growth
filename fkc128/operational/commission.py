"""Probe a candidate role before measuring the still-unseen dependent target.

All three physical requests come from a retained empirical comparison.
No role receives an answer from the evaluator, the other role, or an oracle.
A forecast is provisional. It never enters the proof inventory as a fact.
"""
from collections import Counter
from .formation import canonical,checksum,exact
from .conditional import update
from .scope import decode
from .inquiry import Notebook,close,post
from .instrument import InstrumentBook
from .responses import ResponseBook,Contexts,family,tie

SCHEME="commissioned-answers.1"
ROLES=("H","C")
GOOD=("TEST_AGREEMENT","TEST_COUNTEREXAMPLE")

def direct(page):
    out=[]
    for j,e in enumerate(page["trials"]):
        q=page["plans"][j]
        if e["status"]not in GOOD or not ("response"in q or "test"in q):continue
        out.append([q["proposal"],q["conditional"]["value"],q["side"],q["pair"],e["answer"],
                    page["period"],j,e["before"],e["after"]])
    return out

def at(role,x):
    h,n=divmod(role,2)
    return (x,h)if n else(h,x)

def observed(index,pair):
    recipe=[index.recipes[v]for v in pair];rows=[]
    exact([index.trace.value(z,None,rows)for z in recipe]==list(pair),"missing operand")
    return dict(pair=list(pair),recipe=recipe,receipts=rows,actions=post(recipe))

def classify(m,old):
    if old is None:return "FIRST"
    if old["side"]!=m["side"]:return "OTHER_SIDE"
    if any(m[r]["address"]!=old[r]["address"]for r in ROLES):return "REVISED"
    if m["exact"]<=m["blind"]:return "TIE"
    return "CARRIED"

def census(c,book,fit):
    """Ordinary scheduled evidence refresh, restricted to actual preexisting tables."""
    cut=c.completed_periods
    exact(cut==fit["cut"]==book.old["cut"]+4 and cut%4==0,"wrong prior age")
    index=Contexts(c);trace=index.trace;rec=index.recipes
    costs={v:len(post(t))for v,t in rec.items()}
    order=sorted(costs,key=lambda v:(costs[v],v))
    prior={m["key"]:m for m in book.old["models"]}
    counts=Counter();changes=[];models=[];eligible=[];offers=[];intake=[]
    live={}
    for n,case in enumerate(fit["cases"]):
        k=case["key"]
        if k not in book.failed:continue
        counts["physical_origin"]+=1
        side=book.failed[k][6]
        m=family(c,index,case,side,n,counts)
        if not m:continue
        live[k]=m;models.append(m)
        tag=classify(m,prior.get(k));counts[tag]+=1
        if tag=="CARRIED":eligible.append(m)
    for k,m in prior.items():
        z=live.get(k)
        changes.append([k,checksum(m),checksum(z)if z else None,
                  "UNRESOLVED"if not z else
                  "MAINTAIN"if all(m[r]["address"]==z[r]["address"]for r in ROLES)else"MODIFY"])
    received=set()
    for k,x,s,pair,y,t,j,a,b in book.recent:
        root=trace.rows[tuple(pair)]
        exact(a<=root<b<=fit["rows"]and trace.values[tuple(pair)]==y,"prior receipt")
        m=live.get(k)
        got=bool(m and m["side"]==s and any(q[0]==x and q[1]==y and q[3][-1]==root for q in m["support"]))
        if got:received.add(k)
        intake.append([k,x,root,t,j,got])
    for m in eligible:
        k=m["key"];s=m["side"];case=fit["cases"][m["question"]]
        terms=decode(k);a=terms[s];b=terms[1-s]
        if type(a)is int or a[0]=="V":continue
        ids=[m[z]["address"]for z in ROLES]
        exact(ids[0]!=ids[1]and prior[k]["exact"]>prior[k]["blind"],"not a value contest")
        if costs[ids[0]//2]!=costs[ids[1]//2]:continue
        counts["equal_head_price"]+=1
        maxlen=c.cfg.horizon-1-costs[ids[0]//2]
        seen={r[0]for r in case["observed"]}
        seen.update(q["bridge"]["input"]for _,_,q,z in book.links.get(k,[]))
        for x in order:
            if costs[x]>maxlen:break
            if x in seen:continue
            counts["unseen_inputs"]+=1
            probes=[at(u,x)for u in ids]
            if any(p in trace.values for p in probes):continue
            counts["both_missing"]+=1
            reference=trace.value(b,x,[])
            if reference is None:continue
            counts["budgeted_reference"]+=1
            target=tuple(trace.value(term,x,[])for term in a)
            if any(j not in rec for j in target):continue
            if target in trace.values:continue
            if len({*probes,target})!=3:continue
            counts["three_distinct_missing"]+=1
            if sum(costs[v]for v in target)+1>c.cfg.horizon:continue
            counts["affordable"]+=1
            offers.append((int(k not in received),tie("triple",c.cfg.seed,cut,k,s,x),k,x))
    offers.sort()
    used=set();seen_keys=set();selected=[]
    for ordinary,digest,k,x in offers:
        if k in seen_keys:continue
        m=live[k];s=m["side"];terms=decode(k)
        ref=[];operands=[];binding=[]
        y=trace.value(terms[1-s],x,ref)
        target=tuple(trace.value(term,x,operands)for term in terms[s])
        probes={r:at(m[r]["address"],x)for r in ROLES}
        roots={target,*probes.values()}
        if used&roots:continue
        used.update(roots);seen_keys.add(k)
        exact(len(roots)==3 and trace.value(rec[x],None,binding)==x,"bad assignment")
        d=observed(index,target)
        v=dict(value=x,cut=cut,binding=binding,operands=operands,opposite=ref,execution=d["receipts"])
        target_plan=dict(proposal=k,side=s,pair=d["pair"],actions=d["actions"],prediction=y,
              ground=[close(term,[rec[x]])for term in terms],assignment=[rec[x]],conditional=v)
        jobs={r:observed(index,pair)for r,pair in probes.items()}
        exact(len(jobs["H"]["actions"])==len(jobs["C"]["actions"])<=c.cfg.horizon
              and len(d["actions"])<=c.cfg.horizon,"mismatched costs")
        idx=len(selected)
        # Alternate first roles in each pair of issues; random-looking first
        # orientation comes from the seed and the pre-answer review cut only.
        odd=(int(tie("order",c.cfg.seed,cut,idx//2),16)+idx)%2
        sequence=list(ROLES)[::(-1 if odd else 1)]
        selected.append(dict(index=idx,cut=cut,key=k,source=checksum(prior[k]),model=checksum(m),
            order=digest,recent=not ordinary,x=x,step=1+idx//2,sequence=sequence,
            probes=jobs,target=target_plan,recipe=d["recipe"],simple=dict(
                 prior=y,identity=x,mode=m["constant"],last=m["recent"],mistakes=m["failed_mode"])))
        if len(selected)==4:break
    counts["issued"]=len(selected)
    return dict(cut=cut,review=checksum(fit),previous=checksum(book.old),changes=changes,
          models=models,counts=dict(counts),intake=intake,ordered=checksum(offers),selected=selected)

def probes(packet,step):
    out=[]
    for group in packet["selected"]:
        if group["step"]!=step:continue
        for r in group["sequence"]:
            v=group["probes"][r]
            out.append(dict(pair=v["pair"],actions=v["actions"],
                 probe=dict(index=group["index"],role=r,link=checksum(group))))
    return out

def targets(c,book):
    """Commit both replies before target measurement; never rerank based on them."""
    measured={}
    for p in (book.preparation,book.first):
        for q,z in zip(p["plans"],p["trials"],strict=True):
            if "probe"not in q:continue
            meta=q["probe"];i=meta["index"];r=meta["role"]
            if z["status"]!="PROBE_OBSERVATION":continue
            val=z["answer"]
            exact(c.app_cache[tuple(q["pair"])]==val,"probe result changed")
            measured[i,r]=[p["period"],z["slot"],val]
    orders=[]
    for entry in book.old["selected"]:
        i=entry["index"];notes={r:measured.get((i,r))for r in ROLES}
        report={**entry["simple"],**{r:q[2]if q else None for r,q in notes.items()}}
        roles=entry["sequence"]
        report.update(first=report[roles[0]],second=report[roles[1]])
        token=dict(index=i,link=checksum(entry),witness=notes,forecast=report)
        orders.append(dict(entry["target"],test=token))
    return orders

class CommissionBook(InstrumentBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode=="U"and start%4==0,"wrong commission entry")
        Notebook.__init__(self,"I",start,anchor)
        old=ResponseBook.restore(prior,prior["state"],start)
        exact(old.mode=="V"and not old.pending and old.response["cut"]==start-4,"unavailable response book")
        self.mode=mode;self.previous=canonical(prior);self.pending=set()
        self.ignore=set(old.ignore);self.deferred=set(old.deferred);self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed=dict(old.failed);self.past=dict(old.past)
        self.issued=set(old.issued);self.denied=dict(old.denied)
        self.links={k:list(v)for k,v in old.links.items()};self.tested=set(old.tested)
        self.fit=None;self.preparation=None;self.first=None;self.old=old.response
        self.recent=[d for p in prior["pages"][-4:]for d in direct(p)]
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)
    def nominee(self,t):return None
    def begin(self,c,t):
        exact(self.active is None and self.skeletons is None and
           t==self.header["start"]+len(self.pages)+1,"interrupted commission")
        step=t%4
        if not step:return super().begin(c,t,ordinary=True)
        if step==1:
            self.fit=update(c,self,t-1)
            opened=census(c,self,self.fit)
        else:opened=self.old
        exact(opened["cut"]==t-step and opened["review"]==checksum(self.fit),"incorrect cut")
        orders=probes(opened,step)if step<3 else targets(c,self)
        plans=[q for q in orders if tuple(q["pair"])not in c.app_cache]
        if plans:
            section=dict(step=step,fit=checksum(self.fit),work=[],instrumental=False)
            if step==1:section["review"]=self.fit
            search=dict(displayed=[q["proposal"]for q in plans if "test"in q],resolved=[],
                        released=len(self.deferred),deferred_hash=checksum(sorted(self.deferred)),
                        instrument=section)
            self.active=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                             plans=plans,search=search,trials=[])
        else:super().begin(c,t,scheduled=self.fit,ordinary=True)
        block=dict(opening=checksum(opened),orders=orders,used=len(plans))
        if step==1:block["survey"]=opened
        self.active["search"]["commission"]=block
        self.active["commitment"]=checksum({k:v for k,v in self.active.items()if k not in ("commitment","trials")})
    def end_episode(self,c):
        pair=self.click
        super().end_episode(c)
        if pair is None or "test"not in pair[0]:return
        q,z=pair
        if z["status"]not in GOOD:return
        y=z["answer"];pred=q["test"]["forecast"]
        exact(c.app_cache[tuple(q["pair"])]==y and all(
            c.key_id[c.id_key[v]]==v for v in [y,*pred.values()]if v is not None),"no bank value")
        z["exact"]={k:v==y if v is not None else None for k,v in pred.items()}
    def record(self,page):
        super().record(page)
        step=page["period"]%4
        if step:
            b=page["search"]["commission"]
            if step==1:self.old=b["survey"];self.recent=[]
            exact(checksum(self.old)==b["opening"],"altered prior")
            if step==3:self.recent=direct(page)
