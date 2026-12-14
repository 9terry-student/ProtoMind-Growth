"""Fallible predicates about old, failed questions. No theorem admission or outside input."""
from hashlib import sha256
from .inquiry import Notebook,close,post,outcome
from .scope import decode,ranges
from .nested import ordered
from .planning import PlanBook
from .formation import canonical,checksum,exact,joint

SCHEME="conditional-experiment.1"
LIMIT=384

def prior_bridges(page,receipts):
    for z in page["trials"]:
        if z["status"] not in ("BRIDGE_AGREEMENT","BRIDGE_COUNTEREXAMPLE"):continue
        q=page["plans"][z["slot"]]
        receipts.setdefault(q["proposal"],[]).append((page["period"],z["slot"],q,z))

class Tape:
    def __init__(self,c):
        self.ids=ids=c.online_theory.teids
        exact(ids==c.actions[2:] and len(set(ids))==len(ids) in (36,37) and c.cfg.horizon==9,"unexpected alphabet")
        self.values=c.app_cache
        self.rows={key:i for i,key in enumerate(c.app_cache)}
        self.images=[{}for _ in range(2*len(ids))]
        position={k:i for i,k in enumerate(ids)}
        for (a,b),z in c.app_cache.items():
            if z is None:continue
            i=self.rows[a,b]
            if a in position:self.images[2*position[a]][b]=(i,z)
            if b in position:self.images[2*position[b]+1][a]=(i,z)
    def value(self,z,x,used):
        if type(z)is int:return self.ids[z]
        if z[0]=="V":return x
        a=self.value(z[0],x,used)
        if a is None:return None
        b=self.value(z[1],x,used)
        if b is None:return None
        y=self.values.get((a,b))
        if y is not None:used.append(self.rows[a,b])
        return y
    def recipes(self):
        from .core import _psize
        recipes={x:i for i,x in enumerate(self.ids)}
        for length in (3,5,7,9):
            more={}
            for (a,b),z in self.values.items():
                if z is None or z in recipes or a not in recipes or b not in recipes:continue
                l,r=recipes[a],recipes[b]
                if _psize(l)+_psize(r)+1==length:more.setdefault(z,[l,r])
            recipes.update(more)
        return recipes

def examples(trace,count,k,terms,attributed):
    samples={}
    for x in range(count):
        left=[];right=[]
        l=trace.value(terms[0],x,left)
        if l is None:continue
        r=trace.value(terms[1],x,right)
        if r is not None:samples[x]=[x,l,r,left,right,None]
    for t,j,q,z in attributed:
        b=q["bridge"];x=b["input"];i=q["side"]
        a=z["answer"];other=q["prediction"]
        pair=tuple(q["pair"]);root=trace.rows[pair]
        exact(q["proposal"]==k and trace.values[pair]==a and z["before"]<=root<z["after"]
              and (a==other)==(z["status"]=="BRIDGE_AGREEMENT"),"incorrectly attributed measurement")
        vals=[other,other];vals[i]=a
        if x in samples:
            exact(samples[x][1:3]==vals,"incompatible labels")
            continue
        uses=[b["opposite"],b["opposite"]];uses[i]=[*b["operands"],root]
        # The period-slot pair identifies the full inference, not a long row.
        samples[x]=[x,*vals,*uses,[t,j,root,checksum(b)]]
    return samples

def models(seed,k,facts,images):
    # Within a comparison all provisional predicates see *exactly* the same
    # earlier inputs and signed answers. No synthetic response is evaluated.
    groups={}
    excl={x:set(z[3]+z[4])for x,z in facts.items()}
    for address,table in enumerate(images):
        domain=tuple(sorted(x for x in facts.keys()&table.keys() if table[x][0]not in excl[x]))
        if len(domain)<3:continue
        positives=sum(facts[x][1]==facts[x][2]for x in domain)
        if not 0<positives<len(domain):continue
        local={}
        for x in domain:
            v=table[x][1];r=local.setdefault(v,[0,0])
            r[int(facts[x][1]==facts[x][2])]+=1
        if len(local)<2:continue
        for v,(neg,pos)in local.items():
            if neg+pos<2:continue
            counts=[[len(domain)-positives-neg,positives-pos],[neg,pos]]
            base=int(2*positives>len(domain))
            labels=[base if no==yes else int(yes>no)for no,yes in counts]
            gain=sum(max(row)for row in counts)-max(positives,len(domain)-positives)
            tie=sha256(f"predicate/{seed}/{k}/{address}/{v}".encode("ascii")).hexdigest()
            groups.setdefault(domain,[]).append((tie,[address,v,counts,labels,gain]))
    out=[]
    for domain,pool in groups.items():
        pool.sort()
        neutral=pool[0][1];guided=max(pool,key=lambda a:a[1][-1])[1]
        common=[sum(facts[x][1]!=facts[x][2]for x in domain),sum(facts[x][1]==facts[x][2]for x in domain)]
        tie=checksum([k,list(domain)])
        rows=[[x,images[guided[0]][x][0],images[neutral[0]][x][0]]for x in domain]
        out.append(dict(hits=rows,baseline=int(common[1]>common[0]),support=common,
                        ordered=checksum([r for _,r in pool]),choices=len(pool),E=guided,B=neutral,tie=tie))
    return sorted(out,key=lambda e:(-len(e["hits"]),e["tie"]))

def update(c,book,period):
    from .core import pat_vars
    exact(period%4==0 and period==c.completed_periods,"unscheduled fit")
    trace=Tape(c);cases=[]
    causes={k:list(q[:2])for k,q in book.failed.items()}
    for k,q in book.denied.items():causes[k]=min(list(q),causes.get(k,list(q)))
    order=sorted(causes,key=lambda k:(-causes[k][0],causes[k][1],k))[:LIMIT]
    counts=dict(failed=len(causes),docket=len(order),unary=0,signed=0,models=0,
                enough=0,contexts=0,comparisons=0,training_improvements=0)
    for k in order:
        terms=decode(k)
        if pat_vars(terms[0])|pat_vars(terms[1])!={0}:continue
        counts["unary"]+=1
        facts=examples(trace,len(c.id_key),k,terms,book.links.get(k,[]))
        signs={a[1]==a[2]for a in facts.values()}
        if len(signs)<2:continue
        counts["signed"]+=1
        if len(facts)<3:continue
        counts["enough"]+=1
        groups=[g for g in models(c.cfg.seed,k,facts,trace.images)if g["choices"]>=2]
        if not groups:continue
        counts["models"]+=1;counts["contexts"]+=sum(d["choices"]for d in groups)
        counts["comparisons"]+=len(groups)
        counts["training_improvements"]+=sum(d["E"][-1]>0 for d in groups)
        cases.append(dict(key=k,cause=causes[k],observed=[facts[x]for x in sorted(facts)],
                          pool=checksum(groups),domains=len(groups),models=groups[:1]))
    return dict(cut=period,rows=len(c.app_cache),bank=len(c.id_key),counts=counts,cases=cases)

def survey(c,book,t,fit,continuation=False):
    trace=Tape(c);recipes=trace.recipes()
    tally=dict(comparable=0,fresh=0,unanswered=0,reachable=0,separate=0)
    options=[]
    for position,case in enumerate(fit["cases"]):
        k=case["key"];terms=decode(k);seen={v[0]for v in case["observed"]}
        seen.update(q["bridge"]["input"]for _,_,q,z in book.links.get(k,[]))
        considered=set()
        for j,g in enumerate(case["models"]):
            ev=trace.images[g["E"][0]];blind=trace.images[g["B"][0]]
            for x in sorted((ev.keys()&blind.keys()&recipes.keys())-seen-considered):
                if x in considered or x in seen:continue
                tally["comparable"]+=1
                uses=[[],[]];vals=[trace.value(term,x,uses[i])for i,term in enumerate(terms)]
                if vals.count(None)!=1:continue
                tally["fresh"]+=1
                side=vals.index(None);expr=terms[side]
                if type(expr)is int or expr[0]=="V":continue
                operands=[];pair=[trace.value(z,x,operands)for z in expr]
                if None in pair or tuple(pair)in c.app_cache:continue
                tally["unanswered"]+=1
                if any(w not in recipes for w in pair):continue
                physical=[recipes[w]for w in pair];actions=post(physical)
                if len(actions)>c.cfg.horizon:continue
                tally["reachable"]+=1
                assignment=recipes[x];binding=[];paths=[]
                exact(trace.value(assignment,None,binding)==x and
                      [trace.value(a,None,paths)for a in physical]==pair,"unwitnessed plan")
                forbidden=set(binding+operands+paths+uses[1-side])
                if ev[x][0] in forbidden or blind[x][0]in forbidden:continue
                tally["separate"]+=1;considered.add(x)
                def forecast(h,tab):
                    i,v=tab[x];test=g[h];out=int(v==test[1])
                    return [i,v,out,test[3][out]]
                e=forecast("E",ev);b=forecast("B",blind)
                test=dict(cut=fit["cut"],question=position,group=j,value=x,
                          E=e,B=b,base=g["baseline"],binding=binding,opposite=uses[1-side],
                          operands=operands,recipe=physical,execution=paths)
                ground=[close(u,[assignment])for u in terms]
                options.append(dict(proposal=k,assignment=[assignment],ground=ground,side=side,pair=pair,
                                    prediction=vals[1-side],actions=actions,conditional=test))
    # First four periods have common hash dispatch. In the next block the
    # provisional forecast may prioritize testing departures from the base.
    def order(q):
        return sha256(f"survey/{c.cfg.seed}/{t}/{q['proposal']}/{q['conditional']['value']}".encode("ascii")).hexdigest()
    options.sort(key=order)
    def balanced():
        # Choose a question, NOT an outcome. Offer the two algorithms symmetric
        # opportunities to be wrong; prefer a forecast crossing and a contrast.
        d={}
        for i,q in enumerate(options):d.setdefault(q["proposal"],[]).append(i)
        slates=[]
        for k,ids in d.items():
            seen=set();used=set();chosen=[];deferred=[]
            for i in ids:
                r=tuple(options[i]["pair"])
                a=options[i]["conditional"];z=a["E"][-1],a["B"][-1]
                if r in used:continue
                if z in seen:deferred.append(i);continue
                used.add(r);seen.add(z);chosen.append(i)
            for i in deferred:
                if len(chosen)>=4:break
                r=tuple(options[i]["pair"])
                if r not in used:chosen.append(i);used.add(r)
            priority=(k in book.tested,len(seen)<2,not any(u!=v for u,v in seen),
                      -len(chosen),ids[0])
            slates.append((priority,chosen))
        return min(slates)[1]if slates else []
    def slate(arm):
        if arm=="survey":return balanced()
        ix=list(range(len(options)))
        if arm!="survey":
            def priority(i):
                u=options[i]["conditional"]
                return u[arm][-1]==u["base"]
            ix.sort(key=priority)
        used=set();out=[]
        for i in ix:
            root=tuple(options[i]["pair"])
            if root in used:continue
            used.add(root);out.append(i)
            if len(out)==4:break
        return out
    orders={m:slate(m)for m in ("survey","E","B")}
    phase="E"if continuation else ("survey"if t<=book.header["start"]+4 else book.mode)
    result=dict(tally=tally,ordered=checksum(options),size=len(options),choices=orders,
                pairs={m:[options[i]["pair"]for i in ix]for m,ix in orders.items()},dispatch=phase,fit=checksum(fit))
    if book.mode=="S" and t==book.header["start"]+4:
        from .carry import commission
        compare=commission(c,book,t,fit,options)
        result["comparison"]=compare
        if compare["orders"]:
            result["dispatch"]="comparison"
            return [options[a["teach"]]for a in compare["orders"]],result
    return [options[i]for i in orders[phase]],result

class ConditionBook(PlanBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("E","B") and start%4==0,"new question seam")
        Notebook.__init__(self,"I",start,anchor)
        old=PlanBook.restore(prior,prior["state"],start)
        exact(old.mode=="W"and not old.pending,"unverified W source")
        self.mode=mode;self.previous=canonical(prior);self.pending=set()
        self.ignore=set(old.ignore);self.deferred=set(old.deferred);self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed=dict(old.failed);self.past=dict(old.past)
        self.issued=set(old.issued);self.denied=dict(old.denied);self.links={};self.fit=None;self.tested=set()
        for pg in prior["pages"]:prior_bridges(pg,self.links)
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)
    def begin(self,c,t):
        exact(self.active is None and self.skeletons is None and t==self.header["start"]+len(self.pages)+1,"clock")
        fresh=(t-1)%4==0
        if fresh:self.fit=update(c,self,t-1)
        exact(self.fit is not None and self.fit["cut"]==(t-1)//4*4,"missing assessment")
        plans,work=survey(c,self,t,self.fit)
        if fresh:work["review"]=self.fit
        if not plans:
            # Do not let the E/B letters change the inherited W policy.
            saved=self.mode
            try:self.mode="W";super().begin(c,t)
            finally:self.mode=saved
        else:
            info=dict(displayed=[q["proposal"]for q in plans],resolved=[],
                      released=len(self.deferred),deferred_hash=checksum(sorted(self.deferred)))
            if not t%4:
                standard=ranges(c,t,self.failed,self.tried)
                solved={joint(ev["typed"]["parent_refuted"])for pg in c.formation.history()
                       for ev in pg["receipts"]if ev["source"]=="refutation_spec"}
                info["ranges"]=standard
                info["nested"]=ordered(c,t,self.failed,self.issued,self.past,solved,standard)
            self.active=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                             plans=plans,search=info,trials=[])
        self.active["search"]["conditional"]=work
        self.active["commitment"]=checksum({k:v for k,v in self.active.items()if k not in ("commitment","trials")})
    def record(self,page):
        super().record(page);prior_bridges(page,self.links)
        section=page["search"]["conditional"]
        self.tested.update(q["proposal"]for q in page["plans"]if "conditional"in q)
        if "review"in section:self.fit=section["review"]
        exact(self.fit and self.fit["cut"]==(page["period"]-1)//4*4 and checksum(self.fit)==section["fit"],
              "wrong fit epoch")
    def end_episode(self,c):
        if self.click is None or "conditional"not in self.click[0]:return super().end_episode(c)
        q,z=self.click;self.click=None;z["after"]=len(c.app_cache)
        if len(z["sampled"])!=len(q["actions"])or tuple(q["pair"])not in c.app_cache:
            z["status"]="INCOMPLETE";return
        z["answer"]=c.app_cache[tuple(q["pair"])]
        flag=outcome(c,q,z["answer"])
        z["status"]=("TEST_"+flag if flag in ("AGREEMENT","COUNTEREXAMPLE")else flag)
