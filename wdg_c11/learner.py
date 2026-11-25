"""A temporal expression bank and two equal-total-experience replay controls."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from wdg01a.common import check,digest,encode

DIM=18
ARMS=("bank","fresh","building_blocked","use_blocked","content_replaced",
      "restored","replay_rff","replay_mlp","current_only")


def matrix(raw):
    return np.asarray(raw,dtype=np.float64)


def regress(x,y,penalty):
    inverse=1/np.asarray(penalty)
    metric=(x*inverse)@x.T
    return (inverse*(x.T@np.linalg.solve(metric+np.eye(len(x)),y))).tolist()


def linear(x,w):
    return x@matrix(w)


def paired(rows):
    return matrix([x for x,y in rows]),matrix([y for x,y in rows])


class Learner:
    def __init__(self,seed):
        self.seed=seed
        self.rng=np.random.default_rng(seed)
        self.bank=[]
        self.history=[]
        self.heads=[]
        self.side=[]

    def basis(self,x):
        rng=np.random.default_rng(self.seed)
        w=rng.normal(0,.69,(DIM,192))
        bias=rng.uniform(-np.pi,np.pi,192)
        return np.column_stack([x,np.cos(x@w+bias)*.14])

    @staticmethod
    def raw(x):
        return np.column_stack([np.ones(len(x)),x,x*x])

    def expression(self,expr,values,n):
        kind,i=expr[:2]
        if kind=="ref":
            return values[i]
        if kind=="square":
            return values[i]**2
        if kind=="soft":
            return np.tanh(values[i])
        j=expr[2]
        return values[i]*values[j] if kind=="product" else (values[i]+values[j])/2

    def node(self,head,x,features,mode="bank"):
        raw=self.raw(x)
        expr=head["expression"]
        if expr:
            n=len(x)
            e=self.expression(expr,features,n)
            raw=np.column_stack((raw,e))
        return linear(raw,head["coefficients"])

    def extract(self,x,epoch=None,swap=None,ablate=None):
        out=[]
        count=len(self.bank) if epoch is None else epoch
        for i,head in enumerate(self.bank[:count]):
            here=x
            if i==swap:
                here=x[:,self.replacement_indices()]
                old=self.extract(here,i)
                out.append(self.node(head,here,old))
            else:
                out.append(np.zeros(len(x)) if i==ablate else self.node(head,here,out))
        return out

    @staticmethod
    def replacement_indices():
        return [*range(9,15),*range(0,9),16,15,17]

    def choose(self,x,y,u,v,limit,blocked):
        options=[None]
        avail=[i for i in range(limit) if i not in blocked]
        for i in avail:
            options.extend([[op,i] for op in ("ref","square","soft")])
        for i,j in combinations(avail,2):
            options.extend([[op,i,j] for op in ("product","mean")])
        xx=self.raw(x)
        uu=self.raw(u)
        wx=self.extract(x)
        wu=self.extract(u)
        ranked=[]
        for e in options:
            f=xx if e is None else np.column_stack([xx,self.expression(e,wx,len(x))])
            g=uu if e is None else np.column_stack([uu,self.expression(e,wu,len(u))])
            p=np.full(f.shape[1],2.2)
            p[0]=.15
            if e is not None:
                p[-1]=.34
            b=regress(f,y,p)
            err=float(np.mean((linear(g,b)-v)**2))
            ranked.append((err+(0.004 if e else 0.),{"expression":e,"coefficients":b,"validation_mse":err,"parents":[] if e is None else e[1:]}))
        _,best=min(ranked,key=lambda t:t[0])
        return best,[{"expression":c["expression"],"validation_mse":c["validation_mse"]} for _,c in ranked]

    def replay_rff(self):
        tasks=np.concatenate([np.repeat(i,len(data)) for i,data in enumerate(self.history)])
        x,y=paired([row for stage in self.history for row in stage])
        f=self.basis(x)
        one=np.eye(4)[tasks]
        g=np.concatenate([f*.55,*[f*one[:,i,None] for i in range(4)],one],axis=1)
        return regress(g,y,np.full(g.shape[1],1.4))

    def replay_mlp(self):
        rng=self.rng
        phase=[paired(rows) for rows in self.history]
        p=len(phase)
        w=rng.normal(0,.21,(DIM,56))
        b=np.zeros(56)
        head=rng.normal(0,.16,(56,4))
        bias=np.zeros(4)
        for t in range(240):
            stage=t%p
            x,y=phase[stage]
            idx=rng.integers(len(x),size=16)
            xxx=x[idx]
            z=np.tanh(xxx@w+b)
            error=(z@head[:,stage]+bias[stage]-y[idx])*(2/len(idx))
            grad=error[:,None]*head[:,stage]*(1-z*z)
            rate=.034/(1+t/480)
            w-=rate*(xxx.T@grad+.001*w)
            b-=rate*grad.sum(0)
            head[:,stage]-=rate*(z.T@error+.001*head[:,stage])
            bias[stage]-=rate*error.sum()
        return [v.tolist() for v in (w,b,head,bias)]

    def fit(self,fit,validation):
        page=len(self.bank)
        check(0<=page<4,"maximum phases")
        x,y=paired(fit)
        u,v=paired(validation)
        best,trace=self.choose(x,y,u,v,page,[])
        restricted=[2] if page==3 else list(range(page))
        cut,alt=self.choose(x,y,u,v,page,restricted)
        fresh,_=self.choose(x,y,u,v,page,list(range(page)))
        self.history.append(fit+validation)
        curr=self.basis(x)
        f_rff=regress(curr,y,np.full(curr.shape[1],2.2))
        self.heads.append({"replay":self.replay_rff(),"dense":self.replay_mlp(),"fresh":fresh,"local":f_rff,"blocked":cut})
        best.update({"phase":page,"training_sha":digest(fit),"validation_sha":digest(validation)})
        best["node_sha"]=digest(best)
        self.bank.append(best)
        result={"phase":page,"current":best,"compared":trace,"blocked_candidates":alt,
                "build_mask":restricted,"model_parameters":{"bank":sum(len(z["coefficients"]) for z in self.bank),
                    "rff":len(self.heads[-1]["replay"]),"mlp":DIM*56+56+56*4+4}}
        self.side.append(result)
        return result

    def predict(self,phase,inputs):
        bank=self.bank[phase]
        heads=self.heads[phase]
        truth={}
        for name,inp in inputs.items():
            x=matrix(inp)
            if name in ("bank","restored","building_blocked","fresh","content_replaced","use_blocked"):
                recipe=heads["blocked"] if name=="building_blocked" else heads["fresh"] if name=="fresh" else bank
                parent=recipe["parents"][0] if recipe["parents"] and name in ("use_blocked","content_replaced") else None
                vals=self.extract(x,phase,swap=parent if name=="content_replaced" else None,
                                  ablate=parent if name=="use_blocked" else None)
                out=self.node(recipe,x,vals)
            elif name=="replay_rff":
                f=self.basis(x)
                g=np.concatenate([f*.55,*[f*(i==phase) for i in range(4)],
                                  np.tile(np.eye(4)[phase],(len(x),1))],axis=1)
                out=linear(g,heads["replay"])
            elif name=="replay_mlp":
                w,b,q,e=[matrix(v) for v in heads["dense"]]
                out=np.tanh(x@w+b)@q[:,phase]+e[phase]
            else:
                check(name=="current_only","invalid arm")
                out=linear(self.basis(x),heads["local"])
            truth[name]=np.clip(out,-3,3).tolist()
        return truth

    def state(self):
        return json.loads(encode({"seed":self.seed,"rng":self.rng.bit_generator.state,"bank":self.bank,
                                  "history":self.history,"heads":self.heads,"trace":self.side,"revision":len(self.bank)}))

    @classmethod
    def restore(cls,stamp):
        raw=Path("/state/input.json").read_bytes()
        check(sha256(raw).hexdigest()==stamp,"checkpoint hash mismatch")
        archive=json.loads(raw)
        obj=cls(archive["seed"])
        obj.rng.bit_generator.state=archive["rng"]
        for key in ("bank","history","heads"):
            setattr(obj,key,archive[key])
        obj.side=archive["trace"]
        check(obj.state()==archive,"checkpoint structure")
        for node in obj.bank:
            check(digest({k:v for k,v in node.items() if k!="node_sha"})==node["node_sha"],"node checksum")
        return obj
