"""Ordinary experience and witnessed calculation induction.

The only measurements are the original application's actual responses.
Predictions never become training evidence. The derived ChoiceBook assigns priorities.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import islice
from time import process_time
import json
from .formation import canonical,checksum,exact
from .transduction import evaluate,prepare,relative,tuples

SCHEME="pure-sk/empirical-transducer/1"
PREDICTORS=("learner","copy","latest","mode","single","early","unguarded","ungated_self","old")

def as_model(group):
    table={}
    for f,spec in group.items():
        for k in ("learner","unguarded","early","single","rival"):
            e=spec.get(k)
            if e:
                e["code"]=tuples(e["code"])
                if e.get("guard"):e["guard"]=tuples(e["guard"])
        table[int(f)]=spec
    return table

class ConstructionBook:
    def __init__(self,mode,start,anchor,prior):
        exact(mode=="T" and start%4==0 and prior["header"]["mode"]=="O","wrong original source")
        exact(checksum({k:v for k,v in prior.items()if k!="seal"})==prior["seal"],"altered history")
        self.mode=mode;self.start=start;self.prior=canonical(prior)
        self.header=dict(mode=mode,start=start,anchor=anchor,scheme=SCHEME,
                         prior_seal=prior["seal"],readouts=list(PREDICTORS))
        self.pages=[];self.tip=checksum(self.header);self.active=None
        self.current={};self.previous={};self.review=None;self.open_event=None
        self.forms={};self.fit_cpu=0.;self.predict_cpu=0.

    def nominee(self,t):return None
    def schedule(self,t):return []
    def view(self,ssig):return ssig
    def committed(self,t,ssig,legal):return None
    def push(self):pass

    def begin(self,c,t):
        exact(self.active is None and self.open_event is None and t==self.start+len(self.pages)+1
              and c.cfg.policy_mode=="survival" and c.cfg.horizon==9,"ordinary policy only")
        self.rows={};self.frequency=defaultdict(Counter);self.last={};self.related={}
        for r,((f,a),y) in enumerate(c.app_cache.items()):self.remember(r,f,a,y)
        self.active=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                         ordered_tasks=0,decisions=[],cost=Counter())

    def remember(self,r,f,a,y):
        self.rows[f,a]=r
        if y is not None:
            self.frequency[f][y]+=1;self.last[f]=y;self.related[f,y]=r

    def start_episode(self,c,number):
        exact(self.open_event is None,"incomplete prediction")
        self.episode=number;self.step=-1

    def observed_choice(self,t,act):
        self.step+=1;self.choice=act
        exact(self.step==t,"wrong decision order")

    def form(self,c,i):
        if i is None:return None
        if i not in self.forms:self.forms[i]=relative(c.id_key[i])
        return self.forms[i]

    def open(self,c,t,rem,stk,fi,ai,nt):
        exact(self.step==t and self.choice==0 and self.open_event is None,"unselected")
        if (fi,ai) in c.app_cache:return
        start=process_time()
        before=len(c.app_cache)
        exact(before==len(self.rows),"unindexed action")
        # Opaque callable address only. Stored canonical structure is read
        # for arguments and past answers, never looked up as callable code.
        x=self.form(c,ai)
        latest=self.last.get(fi);prior=self.frequency.get(fi,{})
        most=max(prior,key=prior.get)if prior else None
        values=evaluate(fi,x,self.current,self.previous,self.active["cost"])
        values.update(copy=x,latest=self.form(c,latest),mode=self.form(c,most))
        pre=dict(ep=self.episode,step=t,pair=[fi,ai],before=before,bank=len(c.id_key),
                 review=self.review,context=[latest,most,self.related.get((fi,latest)),
                     self.related.get((fi,most)),prior.get(most,0)],
                 forecasts={k:checksum(values[k])if values[k] is not None else None for k in PREDICTORS})
        event=dict(pre=pre,seal=checksum(pre))
        self.active["decisions"].append(event);self.open_event=event,values
        self.predict_cpu+=process_time()-start

    def close(self,c,y,ok,kind):
        if self.open_event is None:return
        event,values=self.open_event;self.open_event=None
        item=event["pre"];delta=len(c.app_cache)-item["before"]
        exact(delta>=0 and checksum(item)==event["seal"],"pre-observation commitment drift")
        for pair in reversed(list(islice(reversed(c.app_cache),delta))):
            self.remember(len(self.rows),*pair,c.app_cache[pair])
        pair=tuple(item["pair"])
        if ok:exact(pair in c.app_cache and c.app_cache[pair]==y,"missing original root")
        status="STOP"if not ok else "NONE"if y is None else "ANSWER"
        measured=self.form(c,y)if status=="ANSWER"else None
        event.update(status=status,after=len(self.rows),row=self.rows.get(pair),
                     answer=y,kind=kind,returned=None if measured is None else checksum(measured),
                     exact=[]if measured is None else [k for k in PREDICTORS if values[k]==measured])

    def end_episode(self,c):exact(self.open_event is None,"partial observation")

    def finish(self,c,t):
        z=self.active
        exact(z["period"]==t and len(self.rows)==len(c.app_cache),"unaccounted observation")
        if t%4==0:
            start=process_time()
            # Cached no-result stops are neither positive nor negative examples.
            # Row identities are indices into the immutable original input history.
            groups=defaultdict(list);missing=0
            for r,((f,a),y) in enumerate(c.app_cache.items()):
                if y is None:missing+=1;continue
                groups[f].append((r,self.form(c,a),self.form(c,y)))
            self.previous=self.current
            self.current,cost=prepare(groups,self.previous)
            record=dict(period=t,through=len(c.app_cache),observations=len(c.app_cache)-missing,
                        unanswered=missing,procedures={str(f):s for f,s in self.current.items()},
                        previous_cut=self.review,effort=dict(cost))
            z["review"]=record;self.review=t
            self.fit_cpu+=process_time()-start
        z["cost"]=dict(z["cost"])
        raw=canonical(z);self.tip=sha256(raw).hexdigest();self.pages.append(raw);self.active=None

    def export(self,state):
        exact(self.active is None and self.open_event is None,"unsealed")
        doc=dict(header=self.header.copy(),pages=[json.loads(x) for x in self.pages],
                 prior=json.loads(self.prior),tip=self.tip,state=state)
        return {**doc,"seal":checksum(doc)}

    @classmethod
    def restore(cls,payload,state,t,*,parent_inquiry=None):
        h=payload["header"]
        exact(parent_inquiry is not None,"an authenticated direct parent is mandatory")
        obj=cls(h["mode"],h["start"],h["anchor"],parent_inquiry)
        exact(payload["prior"]==json.loads(obj.prior),"predecessor mismatch")
        for i,z in enumerate(payload["pages"]):
            exact(z["period"]==obj.start+i+1 and z["previous"]==obj.tip,"history break")
            data=canonical(z);obj.tip=sha256(data).hexdigest();obj.pages.append(data)
            if z["period"]%4==0:
                review=json.loads(data)["review"]
                exact(review["period"]==z["period"]and review["previous_cut"]==obj.review,"review break")
                obj.review=z["period"];obj.previous=obj.current;obj.current=as_model(review["procedures"])
        exact(obj.start+len(obj.pages)==t and obj.export(state)==payload,"restore mismatch")
        return obj
