"""A short-lived empirical dispute is not a formal law.

The only inputs are this learner's problem history, fitted predicates and
pre-existing observations. A single outcome may break a tie on a common
training set. Never retract a theorem because a forecast was wrong.
"""
from .formation import exact,canonical,checksum
from .instrument import InstrumentBook
from .naming import DemandBook
from .inquiry import Notebook
from .conditional import update

SCHEME="local-empirical-dispute.1"
RESERVE=12

def forecasts(q):
    v=q["conditional"]
    return [v["E"][-1],v["B"][-1]]

def responds(q):
    a,b=forecasts(q)
    return a!=b

def commission(c,book,t,fit,options):
    """Choose from this actor's ordinary unobserved physical applications.

    Old naming motivations are requests, not guaranteed slots. From equal
    fitting domains, admit a dispute only if a single sign could matter.
    Keep a new validation input out of the empirical update and reserve
    cost-matched alternatives for the next inquiry before any dispatch.
    """
    exact(t==book.header["start"]+4 and fit["cut"]==t-4,"wrong dispute window")
    counts=dict(questions=len(fit["cases"]),options=len(options),opposition=0,
                close_opposition=0,requests=0,eligible_requests=0,
                available_issues=0,retained_requests=0,held_pairs=0,follow_pools=0)
    requests=book.requests;groups={};ties={}
    exact(len(c.actions)in (38,39),"extra grants")
    for i,q in enumerate(options):
        z=q["conditional"];key=q["proposal"];n=z["question"]
        g=fit["cases"][n]["models"][z["group"]]
        gap=g["E"][-1]-g["B"][-1]
        exact(gap>=0 and g["choices"]>=2,"incorrect training score")
        hot=(key,z["value"],q["side"],*q["pair"])in requests
        ties[i]=hot;counts["requests"]+=hot
        counts["opposition"]+=responds(q)
        if gap>1:continue
        group=groups.setdefault(n,([],[]))
        group[1].append(i)
        if responds(q):
            counts["close_opposition"]+=1
            counts["eligible_requests"]+=hot
            group[0].append(i)
    # Distinct questions for the four independent allocations. Break remaining
    # ties by the frozen neutral survey order, not by a desired answer.
    def opening(n):
        return min((not ties[i],i)for i in groups[n][0])
    keys=sorted((n for n,(ids,_)in groups.items()if ids),key=opening)
    counts["available_issues"]=len(keys)
    used=set();orders=[]
    for n in keys:
        dispute,ordinary=groups[n]
        anchors=sorted(dispute,key=lambda i:not ties[i])
        mentor=next((i for i in anchors if tuple(options[i]["pair"])not in used),None)
        if mentor is None:continue
        teach=options[mentor]
        u0=tuple(teach["pair"]);used.add(u0)
        inputs={teach["conditional"]["value"]}
        validation=None
        for i in dispute:
            k=tuple(options[i]["pair"]);x=options[i]["conditional"]["value"]
            if k not in used and x not in inputs:
                validation=i;used.add(k);inputs.add(x);break
        bins={}
        if validation is not None:
            # Choose the largest remaining same-cost set, truncate only
            # by neutral order. Do not require that switching must change it.
            for i in ordinary:
                q=options[i];k=tuple(q["pair"]);x=q["conditional"]["value"]
                if k in used or x in inputs:continue
                cat=bins.setdefault(len(q["actions"]),{})
                cat.setdefault(k,i)
        pool=[]
        if bins:
            price=min(bins,key=lambda v:(-len(bins[v]),v))
            for k,i in bins[price].items():
                x=options[i]["conditional"]["value"]
                if x in inputs:continue
                inputs.add(x);pool.append(i)
                if len(pool)==RESERVE:break
        if len(pool)<2:pool=[]
        used.update(tuple(options[i]["pair"])for i in pool)
        counted=ties[mentor]
        counts["retained_requests"]+=counted
        counts["held_pairs"]+=validation is not None
        counts["follow_pools"]+=bool(pool)
        g=fit["cases"][n]["models"][0]
        orders.append(dict(teach=mentor,question=n,source=teach["proposal"],
                           requested=counted,request=book.requests.get((teach["proposal"],
                             teach["conditional"]["value"],teach["side"],*teach["pair"])),
                           earned=[g["E"][-1],g["B"][-1]],support=g["support"],models=[g["E"],g["B"]],
                           check_index=validation,keep=options[validation]if validation is not None else None,
                           reserved=pool,choices=[options[i]for i in pool]))
        if len(orders)==4:break
    return dict(period=t,origin=checksum(fit),counts=counts,orders=orders)

def signed(page):
    return {u["slot"]:int(u["status"]=="TEST_AGREEMENT")for u in page["trials"]
            if u["status"]in ("TEST_AGREEMENT","TEST_COUNTEREXAMPLE")}

def decide(c,book,t,validation):
    """Both policies compute the same provisional comparison from a
    common physical record. C retains the prior preference only for this
    local series; nothing in history is erased or secretly relabeled.
    """
    source=book.prefix;job=source["search"].get("conditional",{}).get("comparison")
    if job is None:return [],[]
    exact(source["period"]==book.header["start"]==job["period"],"changed predecessor")
    lessons=signed(source);plans=[];notes=[]
    if not validation:
        good=signed(book.preparation)
        voted={q["carry"]["series"]for j,q in enumerate(book.preparation["plans"])
               if j in good and "carry"in q and q["carry"]["action"]=="validate"}
    for j,issue in enumerate(job["orders"]):
        e=dict(series=j,from_page=source["commitment"],usable=j in lessons,
               action="validate"if validation else"choose")
        notes.append(e)
        if j not in lessons:continue
        taught=source["plans"][j];pair=tuple(taught["pair"]);trial=source["trials"][j]
        exact(trial["slot"]==j and trial["answer"]==c.app_cache[pair] and
              (trial["answer"]==taught["prediction"])==bool(lessons[j]) and
              issue["source"]==taught["proposal"] and responds(taught),"unsupported lesson")
        pred=forecasts(taught);score=[a+int(b==lessons[j])for a,b in zip(issue["earned"],pred,strict=True)]
        # The neutral candidate B has the earliest training tie hash,
        # just as in the ordinary fitter. Only an observed response enters.
        learned=int(score[1]>=score[0]);applied=learned if book.mode=="L"else 0
        e.update(trial=j,prior=pred,observed=lessons[j],score=score,learned=learned,applied=applied)
        if validation:
            q=issue["keep"]
            if not q or tuple(q["pair"])in c.app_cache:
                e["reason"]="no fresh validation";continue
            exact(responds(q),"nondiscriminating check")
        else:
            if j not in voted:
                e["reason"]="no common tested comparison";continue
            live=[i for i,q in enumerate(issue["choices"])if tuple(q["pair"])not in c.app_cache]
            e["live"]=live
            if len(live)<2:
                e["reason"]="no live matched alternatives";continue
            # Investigate a possible surviving positive instance of an
            # earlier failed equation. Equal cost, same tie order in both.
            pick=[max(live,key=lambda i:forecasts(issue["choices"][i])[a])for a in (0,1)]
            exact(len({len(issue["choices"][i]["actions"])for i in live})==1,"unequal query cost")
            e["alternatives"]=pick;e["chosen"]=pick[applied];q=issue["choices"][e["chosen"]]
        exact(q["proposal"]==taught["proposal"]and q["conditional"]["value"]!=
              taught["conditional"]["value"]and q["pair"]!=taught["pair"],"not a new application")
        e["forecast"]=forecasts(q)[applied];e["pair"]=q["pair"]
        plans.append(dict(q,carry=e))
    exact(len({tuple(q["pair"])for q in plans})==len(plans)<=4,"overbooked study")
    return plans,notes

class CarryBook(InstrumentBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("S","L","C")and start%4==0,"bad comparison boundary")
        Notebook.__init__(self,"I",start,anchor)
        old=(DemandBook if mode=="S"else CarryBook).restore(prior,prior["state"],start)
        exact(old.mode==("Q"if mode=="S"else"S")and not old.pending,"unmatched history")
        self.mode=mode;self.previous=canonical(prior);self.pending=set()
        self.ignore=set(old.ignore);self.deferred=set(old.deferred);self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed=dict(old.failed);self.past=dict(old.past)
        self.issued=set(old.issued);self.denied=dict(old.denied)
        self.links={k:list(v)for k,v in old.links.items()};self.tested=set(old.tested)
        self.fit=None;self.preparation=None;self.first=None;self.requests={}
        if mode=="S":
            name=prior["pages"][3]["search"]["naming"]
            cases=prior["pages"][0]["search"]["instrument"]["review"]["cases"]
            for ordinal,r in enumerate(name["reasons"]):
                key=cases[r[0]]["key"]
                self.requests[(key,*r[1:5])]=[name["period"],ordinal,checksum(r),name["selected"]]
        else:
            self.prefix=prior["pages"][-1]
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)

    def nominee(self,t):
        return None

    def begin(self,c,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1,"interrupted comparison")
        if self.mode=="S"or len(self.pages)>=2:
            return super().begin(c,t)
        step=t%4
        plans,work=decide(c,self,t,step==1)
        if not plans:
            super().begin(c,t)
            self.active["search"]["deferred_comparison"]=work
        else:
            if step==1:self.fit=update(c,self,t-1)
            exact(self.fit and self.fit["cut"]==self.header["start"] and step in (1,2),"wrong clock")
            section=dict(step=step,fit=checksum(self.fit),work=work,instrumental=False,carried=True)
            if step==1:section["review"]=self.fit
            info=dict(displayed=[q["proposal"]for q in plans],resolved=[],released=len(self.deferred),
                      deferred_hash=checksum(sorted(self.deferred)),instrument=section)
            self.active=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                             plans=plans,search=info,trials=[])
        self.active["commitment"]=checksum({k:v for k,v in self.active.items()if k not in ("commitment","trials")})
