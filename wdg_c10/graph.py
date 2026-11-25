"""Experience-grown Boolean programs, with frozen structural interventions."""
from hashlib import sha256
from itertools import combinations_with_replacement,combinations
import json
from pathlib import Path

import numpy as np
from wdg01a.common import check,digest,encode

OPS={"xor":np.bitwise_xor,"and":np.bitwise_and,"or":np.bitwise_or}
GRID=np.arange(128)
BASE=np.array([(GRID>>i)&1 for i in range(7)])
WALSH=np.column_stack([np.prod(2*BASE[list(ids)]-1,axis=0)
                       for size in range(4) for ids in combinations(range(7),size)])
ORDER=("bank","fresh","capacity")
MAX_CANDIDATES=850


def literals():
    return [(sign,i) for sign in ("bit","not") for i in range(7)]


def evaluate(expr,bank,override=None):
    kind=expr[0]
    if kind in ("bit","not"):
        return BASE[expr[1]]^(kind=="not")
    if kind=="ref":
        idx=expr[1]
        if override is not None and idx==override[0]:
            return override[1]
        return evaluate(bank[idx]["expr"],bank,override)
    return OPS[kind](evaluate(expr[1],bank,override),evaluate(expr[2],bank,override))


def refs(expr):
    if expr[0]=="ref":
        return [expr[1]]
    return [] if len(expr)==2 else sorted(set(refs(expr[1])+refs(expr[2])))


def complexity(expr):
    return 1 if len(expr)==2 else 1+complexity(expr[1])+complexity(expr[2])


def forecast(bits):
    return np.where(np.asarray(bits),.9,.1)


def ridge(x,y):
    f=WALSH[x]
    w=f.T@np.linalg.solve(f@f.T+1.5*np.eye(len(x)),2*y-1)
    return np.clip(.5+.5*(WALSH@w),.08,.92)


class Growth:
    def __init__(self,seed):
        self.seed=seed
        self.rng=np.random.default_rng(seed)
        self.bank=[]
        self.history=[]

    def state(self):
        return json.loads(encode({"seed":self.seed,"bank":self.bank,"history":self.history,
                                  "rng":self.rng.bit_generator.state,"revision":len(self.history)}))

    @classmethod
    def restore(cls,sha):
        raw=Path("/state/input.json").read_bytes()
        check(sha256(raw).hexdigest()==sha,"state hash mismatch")
        s=json.loads(raw)
        obj=cls(s["seed"])
        obj.bank=s["bank"]
        for row in obj.bank:
            check(row["sha"]==digest(row["expr"]),"expression hash")
        obj.history=s["history"]
        obj.rng.bit_generator.state=s["rng"]
        check(obj.state()==s,"bad state")
        return obj

    def propose(self,x,y,bank_enabled):
        atoms=literals()
        initial=atoms+([("ref",i) for i in range(len(self.bank))] if bank_enabled else [])
        candidates={}
        count=0

        def rank(expr):
            digestible=tuple(evaluate(expr,self.bank).tolist())
            error=float(np.mean(np.asarray(digestible)[x]!=y))
            key=(error+.022*complexity(expr),complexity(expr),encode(expr))
            former=candidates.get(digestible)
            if former is None or key<former[0]:
                candidates[digestible]=(key,expr)
        for e in initial:
            rank(e)
        frontier=initial
        for _ in range(3):
            for e1,e2 in combinations_with_replacement(frontier,2):
                if e1==e2:
                    continue
                for op in OPS:
                    if count>=MAX_CANDIDATES:
                        break
                    rank((op,e1,e2))
                    count+=1
            best=sorted(candidates.values(),key=lambda p:p[0])[:9]
            frontier=list(dict.fromkeys([*initial,*(e for _,e in best)]))
        return [e for _,e in sorted(candidates.values(),key=lambda p:p[0])[:9]],count

    def learn(self,fit,valid):
        x,y=np.asarray(fit).T
        vx,vy=np.asarray(valid).T
        x,y,vx,vy=[a.astype(int) for a in (x,y,vx,vy)]
        def err(expr):
            return float(np.mean(evaluate(expr,self.bank)[vx]!=vy))
        raw=min(literals(),key=lambda e:(float(np.mean(evaluate(e,self.bank)[x]!=y)),e))
        outcomes={}
        expressions={}
        evaluations={}
        for arm in ORDER[:2]:
            options,n=self.propose(x,y,arm=="bank")
            selected=min(options,key=lambda e:(err(e)+.016*complexity(e),complexity(e),encode(e)))
            approved=err(raw)-err(selected)>=.08 and err(selected)<=.25 and complexity(selected)>1
            if not approved and selected[0]!="ref":
                selected=raw
            expressions[arm]=selected
            outcomes[arm]=forecast(evaluate(selected,self.bank)).tolist()
            evaluations[arm]={"tested_compositions":n,"validation_error":err(selected),"selected":selected,
                              "used_prior_ids":refs(selected),"approved":approved}
        outcomes["capacity"]=ridge(np.concatenate((x,vx)),np.concatenate((y,vy))).tolist()
        expr=expressions["bank"]
        outputs=outcomes["bank"]
        ablated=list(outputs)
        sham=list(outputs)
        permuted=list(outputs)
        causal=[]
        for idx in refs(expr):
            values=evaluate(self.bank[idx]["expr"],self.bank)
            rotated=values[self.rng.permutation(len(GRID))]
            altered=forecast(evaluate(expr,self.bank,(idx,rotated))).tolist()
            if altered!=outputs:
                causal=[idx]
                permuted=altered
                ablated=forecast(evaluate(expr,self.bank,(idx,np.zeros(len(GRID),dtype=int)))).tolist()
                break
        outcomes.update(permuted=permuted,usage_blocked=ablated,restored=forecast(evaluate(expr,self.bank)).tolist(),sham=sham)
        check(outcomes["restored"]==outputs,"state-neutral restoration")
        if evaluations["bank"]["approved"]:
            record={"expr":expr,"parents":refs(expr),"sha":digest(expr),"epoch":len(self.history)}
            self.bank.append(record)
        trace={"phase":len(self.history),"arms":evaluations,"intervened_ids":causal,
               "changed_cells":sum(a!=b for a,b in zip(outputs,permuted,strict=True))}
        self.history.append({"trace":trace,"fit":fit,"validation":valid,"forecasts_sha":digest(outcomes)})
        return {"predictions":outcomes,"trace":trace}
