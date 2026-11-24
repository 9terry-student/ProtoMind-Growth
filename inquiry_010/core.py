"""Numeric versioned relation learner. Receives contexts and observations through a narrow wire."""
from copy import deepcopy
import itertools as it
import json
import math
from random import Random
import sys
import time


def size(obj):
    return len(json.dumps(obj,sort_keys=True,separators=(",",":")).encode())


def encode_dag(values):
    nodes, seen = [], {}
    def visit(xs, col):
        if all(x == xs[0] for x in xs):
            return xs[0]
        lo, hi = visit(xs[::2],col+1),visit(xs[1::2],col+1)
        if lo==hi:
            return lo
        key=(col,lo,hi)
        if key not in seen:
            seen[key]=len(nodes)+2
            nodes.append(key)
        return seen[key]
    root = visit(tuple(values),0)
    return {"root":root,"nodes":nodes}


def dag_value(dag,x):
    node=dag["root"]
    while node>1:
        col,lo,hi=dag["nodes"][node-2]
        node=hi if (x>>col)&1 else lo
    return node


def feature_vec(feature, registry):
    kind,a,version=feature
    if kind=="r":
        return [((x>>a)&1) for x in range(64)]
    item=registry[a]
    if item["version"]!=version:
        raise ValueError("stale concept dependency")
    if item["format"]=="dag":
        return [dag_value(item["value"],x) for x in range(64)]
    return item["value"]


RAW=[("r",i,0) for i in range(6)]


def estimate(model, codes, ctx, drop=()):
    values=tuple(c[ctx] for c in codes)
    if not drop:
        n,y=model["stats"].get(values,(0,0))
    else:
        keep=[i for i,f in enumerate(model["features"]) if f not in drop]
        rows=[(n,y) for key,(n,y) in model["stats"].items() if all(key[i]==values[i] for i in keep)]
        n=sum(x[0] for x in rows); y=sum(x[1] for x in rows)
    return (y+0.5)/(n+1)


def fitted(rows, masks, registry):
    vectors={f:feature_vec(f,registry) for f in set(it.chain.from_iterable(masks))}
    models=[]
    for fs in masks:
        codes=[vectors[f] for f in fs]
        stats={}
        for x,bit in rows:
            key=tuple(c[x] for c in codes)
            n,o=stats.get(key,(0,0)); stats[key]=(n+1,o+bit)
        ll=sum(math.lgamma(o+0.5)+math.lgamma(n-o+0.5)-math.lgamma(n+1)-math.log(math.pi)
               for n,o in stats.values())
        models.append({"features":fs,"stats":stats,"evidence":ll-0.8*len(fs)})
    return sorted(models,key=lambda m:(-m["evidence"],m["features"]))


def raw_masks(width):
    return [tuple(fs) for n in range(width+1) for fs in it.combinations(RAW,n)]


def logprob(p,y):
    return math.log(p if y else 1-p)


def predict(model,registry,x,drop=()):
    return estimate(model,[feature_vec(f,registry) for f in model["features"]],x,drop)


def model_storage(model):
    return {"features":model["features"],"counts":[[list(x),n,o] for x,(n,o) in sorted(model["stats"].items())]}


class Learner:
    def __init__(self, arm, live, gates):
        self.arm,self.live,self.gates=arm,live,gates
        self.registry={}
        self.versions={}
        self.models={}
        self.raw={}
        self.ensembles={}
        self.history=[]
        self.events=[]
        self.snapshots={}
        self.rng=Random(925820)
        self.train=[]
        self.validation=[]
        self.pending=None
        self.done=False

    def begin(self, phase, action):
        self.phase,self.action=phase,action
        self.train=[]
        self.validation=[]
        self.frozen=None
        return {"phase":phase,"action":action}

    def validation_forecasts(self, x):
        row=self.frozen
        if self.action<2:
            return [predict(row["source"],{},x)]
        raw=predict(row["raw"],{},x)
        return [raw] if row["candidate"] is None else [raw,predict(row["candidate"],self.registry,x)]

    def batch(self, count, given, validation=False):
        if self.pending is not None:
            raise ValueError("batch already outstanding")
        if validation or given is not None:
            choices=given
        else:
            raw=fitted(self.train,raw_masks(2),{})[0]
            usable=[("c",a,item["version"]) for a,item in self.registry.items()]
            option=raw
            if len(usable)==2 and self.action>=2:
                option=fitted(self.train,[tuple(usable)]+[tuple([*usable,f]) for f in RAW],self.registry)[0]
            support={x:0 for x in self.live}
            for x,_ in self.train:
                support[x]+=1
            tie={x:self.rng.random() for x in self.live}
            risk={}
            for x in self.live:
                p=predict(option,self.registry,x)
                risk[x]=0.45 + p*(1-p)
            choices=[]
            for _ in range(count):
                x=max(self.live,key=lambda k:(risk[k]/(1+support[k]),tie[k]))
                choices.append(x)
                support[x]+=1
        if choices is None or len(choices)!=count or any(x not in self.live for x in choices):
            raise ValueError("inadmissible requested context")
        preds=[self.validation_forecasts(x) for x in choices] if validation else [self.current(x) for x in choices]
        self.pending=(choices,validation,preds)
        return {"contexts":choices,"predictions":preds,"kind":"validation" if validation else "training"}

    def current(self,x):
        if self.action<2:
            return predict(fitted(self.train,raw_masks(1),{})[0],{},x)
        if self.action in self.models:
            return predict(self.models[self.action],self.registry,x)
        return 0.5

    def observe(self,outcomes):
        choices,validate,locked=self.pending
        if len(outcomes)!=len(choices):
            raise ValueError("bad outcome count")
        if validate:
            self.validation.extend(zip(choices,outcomes,locked))
        else:
            self.train.extend(zip(choices,outcomes))
        self.history.append([self.phase,self.action,validate,choices,outcomes])
        self.pending=None
        return {"train_count":len(self.train),"validation_count":len(self.validation)}

    def freeze(self):
        if self.action<2:
            model=fitted(self.train,raw_masks(2),{})[0]
            self.frozen={"source":model}
            return {"source":model_storage(model)}
        candidates=fitted(self.train,raw_masks(3),{})
        baseline=candidates[0]
        candidate=None
        usable=[("c",a,entry["version"]) for a,entry in sorted(self.registry.items())]
        if self.arm not in ("RAW-GROW","FIX-BIG-A") and len(usable)==2:
            # Two concept outputs form a new learned conditional table. No semantic operator is supplied.
            combos=[tuple(usable)]+[tuple([*usable,f]) for f in RAW]
            candidate=fitted(self.train,combos,self.registry)[0]
        self.frozen={"raw":baseline,"candidate":candidate}
        if self.arm=="FIX-BIG-A":
            self.ensembles[self.action]=fitted(self.train,raw_masks(3)+[tuple(RAW)],{})
        return {"raw":model_storage(baseline),"candidate":model_storage(candidate) if candidate else None}

    def close_source(self):
        action=self.action
        ys=[y for _,y,_ in self.validation]
        mean_y=sum(ys)/len(ys)
        null_ll=0.0 if mean_y in (0,1) else sum(logprob(mean_y,y) for y in ys)
        margin=sum(logprob(p[0],y) for _,y,p in self.validation)-null_ll
        model=self.frozen["source"]
        grid=[predict(model,{},x) for x in range(64)]
        signature=[int(v>=0.5) for v in grid]
        passed=margin>=self.gates["source_log_margin"] and max(grid)-min(grid)>=self.gates["source_effect"]
        raw_signature=sum(bit<<i for i,bit in enumerate(signature))
        duplicate=any(a!=action and raw_signature in (entry["signature"], entry["signature"]^((1<<64)-1))
                      for a,entry in self.registry.items())
        passed=passed and not duplicate
        old=self.registry.get(action)
        altered=old is not None and (not passed or old["signature"]!=raw_signature)
        dead=[]
        if self.arm=="TABLE-STALE" and self.phase>0:
            return {"source":action,"margin":margin,"approved":passed,"status":"STALE_CONTROL",
                    "dependency_invalidations":[]}
        if altered:
            del self.registry[action]
            for target,m in self.models.items():
                if any(f[0]=="c" and f[1]==action for f in m["features"]):
                    self.models[target]=self.raw[target]
                    dead.append(target)
        if passed and action not in self.registry and self.arm not in ("RAW-GROW","FIX-BIG-A"):
            v=self.versions.get(action,0)+1
            self.versions[action]=v
            mode="dag" if self.arm.startswith("DAG") else "table"
            if self.arm=="SHUFFLE-REUSE":
                Random(1703+action*97+v).shuffle(signature)
            self.registry[action]={"version":v,"format":mode,
                "value":encode_dag(signature) if mode=="dag" else signature,"signature":raw_signature}
        return {"source":action,"margin":margin,"approved":passed,"changed":altered,
                "active_version":self.registry.get(action,{}).get("version"),
                "dependency_invalidations":dead,"status":"VALIDATED" if passed else "DUPLICATE" if duplicate else "ABSTAIN"}

    def close_target(self):
        raw,cand=self.frozen["raw"],self.frozen["candidate"]
        self.raw[self.action]=raw
        gain=None
        chosen=raw
        rewrite=False
        if cand is not None:
            gain=sum(logprob(p[1],y)-logprob(p[0],y) for _,y,p in self.validation)/len(self.validation)
            if self.arm=="DAG-REWRITE":
                rewrite=gain>=-self.gates["rewrite_tolerance"] and size(model_storage(cand))<size(model_storage(raw))
                if rewrite:
                    chosen=cand
            elif gain>=self.gates["target_log_gain"]:
                chosen=cand
        self.models[self.action]=chosen
        return {"target":self.action,"proper_score_gain":gain,"features":chosen["features"],
                "operation":"COMPRESS_WITH_CONCEPT" if rewrite else "ADOPT" if chosen is cand else "RAW_OR_ABSTAIN",
                "raw_relation_bytes":size(model_storage(raw)),
                "candidate_relation_bytes":size(model_storage(cand)) if cand else None}

    def close(self):
        event=self.close_source() if self.action<2 else self.close_target()
        self.events.append({"phase":self.phase,**event})
        return event

    def checkpoint(self,name):
        self.snapshots[name]=deepcopy((self.registry,self.models,self.raw,self.ensembles))
        return {"name":name,"versions":{a:x["version"] for a,x in self.registry.items()}}

    def readout(self, contexts):
        self.done=True
        out={}
        for name,(registry,models,raw,ensembles) in self.snapshots.items():
            result={}
            for a in (2,3):
                current=models[a]
                dropped=[f for f in current["features"] if f[0]=="c"]
                if self.arm=="FIX-BIG-A":
                    ms=ensembles[a]
                    maxe=ms[0]["evidence"]
                    weights=[math.exp((m["evidence"]-maxe)/2) for m in ms]
                    main=[sum(predict(m,{},x)*w for m,w in zip(ms,weights))/sum(weights) for x in contexts]
                else:
                    main=[predict(current,registry,x) for x in contexts]
                ablate=[predict(current,registry,x,dropped) for x in contexts] if dropped else main
                result[a]={"main":main,"ablate":ablate,"raw":[predict(raw[a],{},x) for x in contexts],
                           "dependencies":dropped,
                           "ablate_single":{str(f[1]):[predict(current,registry,x,[f]) for x in contexts] for f in dropped}}
            out[name]=result
        model_bytes=size({"selected":{a:model_storage(m) for a,m in self.models.items()},
                          "raw":{a:model_storage(m) for a,m in self.raw.items()},
                          "ensemble":{a:[model_storage(m) for m in ms] for a,ms in self.ensembles.items()}})
        concept=size({"registry":self.registry,"versions":self.versions})
        experience=size(self.history)
        ledger=size(self.events)
        return {"predictions":out,"storage":{"relations":model_bytes,"concepts":concept,"experience":experience,
                    "events":ledger,"total":model_bytes+concept+experience+ledger},
                "concepts":self.registry,"events":self.events}


def worker():
    model=None
    start=time.process_time()
    for line in sys.stdin:
        arg=json.loads(line); op=arg.pop("op")
        if op=="finish":
            print(json.dumps({"cpu_seconds":time.process_time()-start}),flush=True)
            return
        if model is not None and model.done:
            raise ValueError("readout terminates learning")
        if op=="init":
            model=Learner(**arg); data={"learned_concepts":0,"learned_relations":0}
        else:
            if op not in ("begin","batch","observe","freeze","close","checkpoint","readout"):
                raise ValueError(op)
            data=getattr(model,op)(**arg)
        print(json.dumps(data,allow_nan=False),flush=True)


if __name__=="__main__":
    worker()
