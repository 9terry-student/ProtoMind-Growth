"""A counterexample supplies an observed output, not just a negative bit.

Generate provisional response expressions inside the acting Core. No additional
applications run in the search. A table image must have a real earlier receipt.
This ledger never inserts formal facts, rewrites, or inferred graph edges.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from .formation import canonical,checksum,exact
from .conditional import Tape,update
from .scope import decode
from .inquiry import Notebook,post,close
from .instrument import InstrumentBook
from .carry import CarryBook

SCHEME="empirical-response.1"

def tie(*args):
    return sha256(canonical(list(args))).hexdigest()

def most(data):
    counts=Counter(data)
    return min(counts,key=lambda x:(-counts[x],x))

class Contexts:
    def __init__(self,c):
        self.trace=trace=Tape(c)
        self.recipes=trace.recipes()
        self.by_x=defaultdict(list)
        self.images=defaultdict(dict)
        for r,((a,b),y)in enumerate(c.app_cache.items()):
            if y is None:continue
            for x,h,door in ((b,a,0),(a,b,1)):
                if h not in self.recipes:continue
                role=h*2+door
                self.by_x[x].append((role,r,y))
                self.images[role][x]=(r,y)
    def describe(self,role):
        h,door=divmod(role,2);path=[]
        term=self.recipes[h]
        exact(self.trace.value(term,None,path)==h,"unobserved inventoried expression")
        sides=[term,["V",0]]
        if door:sides.reverse()
        return dict(address=role,head=h,order=door,expression=sides,head_receipts=path)

def family(c,index,case,side,where,stats):
    """Compare only training tables with identical domains and signs.
    No eligibility, family order, or neutral tie uses the identity of any
    non-reference response. Require room for exact scores to differ.
    """
    k=case["key"];facts={f[0]:f for f in case["observed"]if f[-1]is None}
    if len(facts)<3:return
    exact(all(z[3+side]for z in facts.values()),"no target receipt")
    actual={x:z[1+side]for x,z in facts.items()}
    ref={x:z[2-side]for x,z in facts.items()}
    signs={x:int(ob==ref[x])for x,ob in actual.items()}
    if len(set(signs.values()))<2:return
    stats["physical_both"]+=1
    blocked={r for f in facts.values()for r in f[3]+f[4]}
    candidates=defaultdict(list)
    for x in sorted(facts):
        for role,r,y in index.by_x.get(x,()):
            if r not in blocked:candidates[role].append(x)
    tables=index.images;groups=defaultdict(list)
    for role,d in candidates.items():
        if len(d)<3 or not 0<sum(signs[x]for x in d)<len(d):continue
        profile=tuple(int(tables[role][x][1]==ref[x])for x in d)
        groups[(tuple(d),profile)].append(role)
    stats["supported_roles"]+=sum(map(len,groups.values()))
    permitted=[]
    for (d,bits),roles in groups.items():
        if len(roles)<2:continue
        stats["same_sign_groups"]+=1
        if not any(not hit and not signs[x]and len({tables[h][x][1]for h in roles})>1
                   for x,hit in zip(d,bits,strict=True)):continue
        sign_score=sum(signs[x]==q for x,q in zip(d,bits,strict=True))
        permitted.append((-len(d),-sign_score,tie("scope",c.cfg.seed,k,side,d,bits),d,bits,roles))
    if not permitted:return
    stats["distinguishable_groups"]+=len(permitted)
    _,neg,order,d,bits,roles=min(permitted)
    roles.sort(key=lambda h:tie("member",c.cfg.seed,k,side,h))
    # The competitor takes the first neutral member of the same selected
    # family. The only new preference signal is the exact past answer.
    scores=[sum(tables[h][x][1]==actual[x]for x in d)for h in roles]
    neutral=roles[0];selected=roles[scores.index(max(scores))]
    images=index.images
    samples=[[x,actual[x],ref[x],facts[x][3+side],facts[x][4-side],
              *images[selected][x],*images[neutral][x]]for x in d]
    stats["family"]+=1
    stats["changed"]+=selected!=neutral
    latest=max(d,key=lambda x:(facts[x][3+side][-1],x))
    return dict(question=where,key=k,side=side,domain=list(d),signs=list(bits),support=samples,
                correct_sign=-neg,order=order,eligible_groups=len(permitted),
                pool=[[h,y]for h,y in zip(roles,scores,strict=True)],exact=max(scores),blind=scores[0],
                H=index.describe(selected),C=index.describe(neutral),
                constant=most([actual[x]for x in d]),recent=actual[latest],
                failed_mode=most([actual[x]for x in d if not signs[x]]),recent_x=latest)

def trials(c,book,index,case,model,stats,cut):
    trace=index.trace;k=case["key"];s=model["side"];terms=decode(k)
    target=terms[s]
    if type(target)is int or target[0]=="V":return []
    seen={z[0]for z in case["observed"]}
    seen.update(q["bridge"]["input"]for _,_,q,z in book.links.get(k,[]))
    guides=[index.images[model[z]["address"]]for z in ("H","C")]
    common=guides[0].keys()&guides[1].keys()&index.recipes.keys()
    options=[];model_pin=checksum(model)
    for x in sorted(common-seen):
        stats["common"]+=1
        source=[];other=trace.value(terms[1-s],x,source)
        if other is None:continue
        use=[];pair=[trace.value(expr,x,use)for expr in target]
        if None in pair or tuple(pair)in trace.values:continue
        stats["fresh"]+=1
        if any(n not in index.recipes for n in pair):continue
        physical=[index.recipes[n]for n in pair]
        actions=post(physical)
        if len(actions)>c.cfg.horizon:continue
        stats["reachable"]+=1
        binding=[];steps=[];sub=index.recipes[x]
        exact(trace.value(sub,None,binding)==x and [trace.value(n,None,steps)for n in physical]==pair,
              "no recipe witness")
        denied=set(source+use+binding+steps)
        (ih,a),(ic,b)=(v[x]for v in guides)
        if ih in denied or ic in denied:continue
        stats["source_separate"]+=1
        if a==other or b==other:continue
        stats["propose_replacement"]+=1
        stats["split"]+=a!=b
        # A single observed application will adjudicate all forecasts.
        cond=dict(value=x,cut=cut,question=model["question"],binding=binding,execution=steps,
                  opposite=source,operands=use,recipe=physical)
        task=dict(family=model_pin,row_H=ih,row_C=ic,
                  forecast={"H":a,"C":b,"mode":model["constant"],"last":model["recent"],
                            "mistakes":model["failed_mode"],"prior":other,"identity":x},
                  split=a!=b,order=tie("response-test",c.cfg.seed,cut,k,s,x))
        options.append(dict(proposal=k,ground=[close(term,[sub])for term in terms],assignment=[sub],
                     side=s,pair=pair,prediction=other,conditional=cond,response=task,actions=actions))
    return options

def commission(c,book,fit,cut):
    exact(c.completed_periods==cut==fit["cut"] and cut%4==0,"outside response review")
    index=Contexts(c);stats=Counter();models=[];options=[]
    for position,case in enumerate(fit["cases"]):
        k=case["key"]
        if k not in book.failed:continue
        stats["direct_origin"]+=1
        side=book.failed[k][6]
        model=family(c,index,case,side,position,stats)
        if model is None:continue
        models.append(model)
        options.extend(trials(c,book,index,case,model,stats,cut))
    options.sort(key=lambda q:(not q["response"]["split"],q["response"]["order"]))
    # At most two tests per issue, one per period. A reserved second test is
    # never changed because the actual first answer was welcome or unwelcome.
    selected=set();plans=[[],[]];used=[set(),set()]
    for q in options:
        pair=tuple(q["pair"]);k=q["proposal"]
        if pair in selected:continue
        for j in (0,1):
            if len(plans[j])==4 or k in used[j]:continue
            used[j].add(k);plans[j].append(q);selected.add(pair);break
        if len(selected)==8:break
    stats["selected"]=len(selected)
    stats["selected_split"]=sum(q["response"]["split"] for group in plans for q in group)
    # Preserve disagreement and support, even when a model is superseded or
    # cannot be adjudicated. Reconsider empirical hypotheses only on this clock.
    old=book.response
    follow=[]
    if old is not None:
        current={m["key"]:m for m in models}
        for v in old["models"]:
            new=current.get(v["key"])
            record=dict(key=v["key"],earlier=checksum(v),H=v["H"]["address"])
            if new is None:record["action"]="UNRESOLVED"
            else:
                record.update(action="MAINTAIN"if new["H"]["address"]==record["H"]else"MODIFY",
                              current=checksum(new),current_H=new["H"]["address"])
            follow.append(record)
    return dict(cut=cut,earlier=checksum(old)if old else None,assessment=follow,
                cases=len(fit["cases"]),models=models,counts=dict(stats),orders=plans,
                ordered=checksum(options),review=checksum(fit))

class ResponseBook(InstrumentBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode=="V"and start%4==0,"wrong response entry")
        Notebook.__init__(self,"I",start,anchor)
        old=CarryBook.restore(prior,prior["state"],start)
        exact(old.mode=="L"and not old.pending,"not an original continuing ledger")
        self.mode=mode;self.previous=canonical(prior);self.pending=set()
        self.ignore=set(old.ignore);self.deferred=set(old.deferred);self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed=dict(old.failed);self.past=dict(old.past)
        self.issued=set(old.issued);self.denied=dict(old.denied)
        self.links={k:list(v)for k,v in old.links.items()};self.tested=set(old.tested)
        self.fit=None;self.preparation=None;self.first=None;self.response=None
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)

    def nominee(self,t):
        return None

    def begin(self,c,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1,"interrupted response cycle")
        step=t%4
        if step not in (1,2):return super().begin(c,t)
        if step==1:
            self.fit=update(c,self,t-1)
            opened=commission(c,self,self.fit,t-1)
        else:opened=self.response
        exact(opened and opened["cut"]==t-step and opened["review"]==checksum(self.fit),"wrong response clock")
        reserved=opened["orders"][step-1]
        plans=[q for q in reserved if tuple(q["pair"])not in c.app_cache]
        if not plans:
            super().begin(c,t,scheduled=self.fit)
        else:
            section=dict(step=step,fit=checksum(self.fit),work=[],instrumental=False)
            if step==1:section["review"]=self.fit
            info=dict(displayed=[q["proposal"]for q in plans],resolved=[],released=len(self.deferred),
                      deferred_hash=checksum(sorted(self.deferred)),instrument=section)
            self.active=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                             plans=plans,search=info,trials=[])
        dispatch=dict(source=checksum(opened),reserved=len(reserved),used=len(plans))
        if step==1:dispatch["survey"]=opened
        self.active["search"]["response"]=dispatch
        self.active["commitment"]=checksum({k:v for k,v in self.active.items()if k not in ("commitment","trials")})

    def end_episode(self,c):
        current=self.click
        super().end_episode(c)
        if current is None or "response"not in current[0]:return
        q,z=current
        if z["status"]not in ("TEST_AGREEMENT","TEST_COUNTEREXAMPLE"):return
        pred=q["response"]["forecast"];y=z["answer"]
        exact(c.app_cache[tuple(q["pair"])]==y and all(c.key_id[c.id_key[k]]==k for k in [y,*pred.values()]),
              "candidate identity lost")
        z["correct"]={key:val==y for key,val in pred.items()}

    def record(self,page):
        super().record(page)
        if page["period"]%4 in (1,2):
            section=page["search"]["response"]
            if page["period"]%4==1:self.response=section["survey"]
            exact(checksum(self.response)==section["source"],"altered response evidence")
