"""Instrumental choice: the learner may ask a question to inform two other tests.
No cross-system input, theorem oracle or revision callback. All decisions use past rows.
"""
from itertools import combinations
from .conditional import ConditionBook,prior_bridges,update,survey,Tape
from .formation import canonical,checksum,exact
from .inquiry import Notebook,close,post,outcome
from .planning import PlanBook
from .scope import decode

SCHEME="instrumental-experiments.1"

def decision(choices,y):
    signs=[bits[int(y==cell)]for cell,bits,base in choices]
    departures=[a!=row[2]for a,row in zip(signs,choices,strict=True)]
    return [signs,int(departures[1]and not departures[0])]

def instruments(c,book,t):
    facts=book.fit
    tr=Tape(c)
    rec=tr.recipes()
    lengths={x:len(post(expr)) for x,expr in rec.items()}
    counts=dict(variable=0,unmeasured=0,single_unknown=0,reachable=0,cheaper=0,
                paired=0,distinct=0,switch=0,strict=0)
    groups={};data={}
    for qi,case in enumerate(facts["cases"]):
        key=case["key"];trees=decode(key)
        g=case["models"][0];adr,cell,counts2,bits,_=g["E"]
        if bits[0]==bits[1]:continue
        counts["variable"]+=1
        features=tr.images[adr]
        data[qi]=([cell,bits,g["baseline"]],{features[x][1]for x,_,_ in g["hits"]})
        old={r[0]for r in case["observed"]}
        old.update(q["bridge"]["input"]for _,_,q,z in book.links.get(key,[]))
        op=tr.ids[adr//2]
        for x,size in lengths.items():
            if x in old or size+2>=c.cfg.horizon:continue
            probe=(x,op)if adr%2 else(op,x)
            if probe in tr.values:continue
            counts["unmeasured"]+=1
            z=[tr.value(expr,x,[])for expr in trees]
            if z.count(None)!=1:continue
            side=z.index(None);lhs=trees[side]
            if type(lhs)is int or lhs[0]=="V":continue
            pair=tuple(tr.value(v,x,[])for v in lhs)
            if None in pair or pair in tr.values or pair==probe:continue
            counts["single_unknown"]+=1
            if not set(pair)<=rec.keys():continue
            cost=lengths[pair[0]]+lengths[pair[1]]+1
            if cost>c.cfg.horizon:continue
            counts["reachable"]+=1
            if size+2>=cost:continue
            counts["cheaper"]+=1
            groups.setdefault((adr,x,cost),[]).append([qi,side,*pair,z[1-side]])
    # Precommit to exactly two distinct unanswered target calls. The second
    # objective for a probe depends on its reply, not on knowing future facts.
    slate=[];options=[]
    for (adr,x,cost),group in sorted(groups.items()):
        if len(group)<2:continue
        counts["paired"]+=1
        ordered=sorted(group,key=lambda e:checksum([c.cfg.seed,t,adr,x,cost,e]))
        for a,b in combinations(ordered,2):
            if a[2:4]==b[2:4]:continue
            counts["distinct"]+=1
            candidates=[data[u[0]][0] for u in (a,b)]
            witnesses=sorted(data[a[0]][1]|data[b[0]][1])
            changes=set();opposition=set()
            for y in witnesses:
                signs,d=decision(candidates,y);changes.add(d)
                if (signs[0]==candidates[0][2])!=(signs[1]==candidates[1][2]):opposition.add(d)
            counts["switch"]+=len(changes)==2;counts["strict"]+=len(opposition)==2
            priority=0 if len(opposition)==2 else 1 if len(changes)==2 else 2
            row=[adr,x,cost,a,b]
            options.append((priority,checksum([c.cfg.seed,t,row]),row))
    options.sort()
    used=set()
    for i,(priority,_,(adr,x,cost,a,b))in enumerate(options):
        op=tr.ids[adr//2];probe=(x,op)if adr%2 else(op,x)
        roots={probe,tuple(a[2:4]),tuple(b[2:4])}
        if used&roots:continue
        used.update(roots)
        assignment=rec[x];binding=[]
        exact(tr.value(assignment,None,binding)==x,"lost probe input")
        alternatives=[];referents=set()
        for qi,side,l,r,pred in (a,b):
            key=facts["cases"][qi]["key"];u=decode(key)
            opp=[];operands=[];physical=[rec[l],rec[r]];routes=[]
            exact(tr.value(u[1-side],x,opp)==pred and
                  [tr.value(z,x,operands)for z in u[side]]==[l,r] and
                  [tr.value(z,None,routes)for z in physical]==[l,r] and len(post(physical))==cost,"changed commitment")
            task=dict(cut=facts["cut"],question=qi,value=x,address=adr,rule=data[qi][0],
                      binding=binding,opposite=opp,operands=operands,recipe=physical,execution=routes)
            alternatives.append(dict(proposal=key,assignment=[assignment],ground=[close(z,[assignment])for z in u],
                                     side=side,pair=[l,r],prediction=pred,actions=post(physical),task=task))
            referents.update(data[qi][1])
        rules=[u["task"]["rule"]for u in alternatives]
        profile=[[y,*decision(rules,y)]for y in sorted(referents)]
        recipe=[rec[z]for z in probe]
        detail=dict(cut=facts["cut"],index=i,tier=priority,address=adr,value=x,
                    recipe=recipe,binding=binding,profiles=profile,alternatives=alternatives)
        slate.append(dict(pair=list(probe),actions=post(recipe),probe=detail))
        if len(slate)==4:break
    return slate,dict(counts=counts,digest=checksum([q for _,_,q in options]),slots=[q["probe"]["index"]for q in slate])

def follow(c,book,t):
    page=book.preparation
    phase=1 if t%4==2 else 2
    first={} if phase==1 else {q["link"]["slot"]:q["link"]for q in book.first["plans"]if "link"in q}
    plans=[];work=[];rows={k:i for i,k in enumerate(c.app_cache)}
    for event in page["trials"]:
        idx=event["slot"]
        if event["status"]!="PROBE_OBSERVATION":continue
        q=page["plans"][idx];spec=q["probe"];target=spec["alternatives"]
        y=event["answer"];pair=tuple(q["pair"]);row=rows[pair]
        exact(c.app_cache[pair]==y and event["before"]<=row<event["after"],"lost measurement")
        if phase==2 and idx not in first:continue
        rules=[r["task"]["rule"]for r in target]
        signs,adapt=decision(rules,y)
        earlier=adapt if book.mode in ("A","Q","H","S","L","C","V")else 0
        choice=earlier if phase==1 else 1-earlier
        if phase==2:exact(first[idx]["choice"]==earlier and first[idx]["signs"]==signs,"different order")
        remain=[tuple(task["pair"])not in c.app_cache for task in target]
        item=dict(period=page["period"],slot=idx,source=page["commitment"],stage=phase,
                  row=row,answer=y,signs=signs,adaptive=adapt,choice=choice,available=remain)
        work.append(item)
        if (phase==1 and all(remain))or(phase==2 and remain[choice]):
            plans.append(dict(target[choice],link=item))
    return plans,work

class InstrumentBook(ConditionBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("A","M") and start%4==0,"instrument seam")
        Notebook.__init__(self,"I",start,anchor)
        old=ConditionBook.restore(prior,prior["state"],start)
        exact(old.mode=="E" and not old.pending,"unverified empirical origin")
        self.mode=mode;self.previous=canonical(prior);self.pending=set()
        self.ignore=set(old.ignore);self.deferred=set(old.deferred);self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed=dict(old.failed);self.past=dict(old.past)
        self.issued=set(old.issued);self.denied=dict(old.denied)
        self.links={k:list(v)for k,v in old.links.items()};self.tested=set(old.tested)
        self.fit=None;self.preparation=None;self.first=None
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)
    def begin(self,c,t,scheduled=None,ordinary=False):
        exact(self.active is None and self.skeletons is None and t==self.header["start"]+len(self.pages)+1,"clock")
        step=t%4
        if step==1:
            self.fit=update(c,self,t-1)if scheduled is None else scheduled
            plans,record=([],[])if ordinary else instruments(c,self,t)
        elif step and not ordinary:
            plans,record=follow(c,self,t)
        else:plans,record=[],[]
        exact(self.fit and self.fit["cut"]==(t-1)//4*4,"fit horizon")
        section=dict(step=step,fit=checksum(self.fit),work=record,instrumental=bool(plans))
        if step==1:section["review"]=self.fit
        if plans:
            search=dict(displayed=[q["proposal"]for q in plans if "task"in q],resolved=[],
                        released=len(self.deferred),deferred_hash=checksum(sorted(self.deferred)))
            self.active=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                             plans=plans,search=search,trials=[])
        else:
            plans,work=survey(c,self,t,self.fit,continuation=True)
            if not plans:
                saved=self.mode
                try:self.mode="W";PlanBook.begin(self,c,t)
                finally:self.mode=saved
            else:
                from .scope import ranges
                from .nested import ordered
                from .formation import joint
                info=dict(displayed=[q["proposal"]for q in plans],resolved=[],
                          released=len(self.deferred),deferred_hash=checksum(sorted(self.deferred)))
                if not step:
                    standard=ranges(c,t,self.failed,self.tried)
                    solved={joint(ev["typed"]["parent_refuted"])for pg in c.formation.history()
                            for ev in pg["receipts"]if ev["source"]=="refutation_spec"}
                    info["ranges"]=standard
                    info["nested"]=ordered(c,t,self.failed,self.issued,self.past,solved,standard)
                self.active=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                                 plans=plans,search=info,trials=[])
            self.active["search"]["conditional"]=work
        self.active["search"]["instrument"]=section
        self.active["commitment"]=checksum({k:v for k,v in self.active.items()if k not in ("commitment","trials")})
    def record(self,page):
        PlanBook.record(self,page);prior_bridges(page,self.links)
        section=page["search"]["instrument"];step=page["period"]%4
        self.tested.update(q["proposal"]for q in page["plans"]if "conditional"in q)
        if step==1:self.fit=section["review"];self.preparation=page;self.first=None
        if step==2:self.first=page
        exact(self.fit and self.fit["cut"]==(page["period"]-1)//4*4 and checksum(self.fit)==section["fit"]
              and step==section["step"],"wrong experiment clock")
    def end_episode(self,c):
        if self.click is None or not ("task"in self.click[0] or "probe"in self.click[0]):
            return super().end_episode(c)
        q,z=self.click;self.click=None;z["after"]=len(c.app_cache)
        if len(z["sampled"])!=len(q["actions"])or tuple(q["pair"])not in c.app_cache:
            z["status"]="INCOMPLETE";return
        y=z["answer"]=c.app_cache[tuple(q["pair"])]
        # Probes have NO forecast; check the actual application independently,
        # including ownership of both operands, without scoring a tautology.
        if "probe"in q:
            v=outcome(c,dict(q,prediction=y),y)
            z["status"]="PROBE_OBSERVATION"if v=="AGREEMENT"else v
        else:
            v=outcome(c,q,y)
            z["status"]="FOLLOW_"+v if v in ("AGREEMENT","COUNTEREXAMPLE")else v
