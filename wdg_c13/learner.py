"""Separate receiver and memory tests using numeric earned observations."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from wdg01a.common import check,digest,encode

POLICIES=("focused","coverage","mixed","variance")
CHANNELS=("focused","coverage","mixed","variance","coverage_shuffled","fresh")
MEMORY=("selected","fixed_last","fixed_full","general_rff","blocked","replaced","sham","restored")


def ys(rows):
    return np.asarray([r["guess"]*(1 if r["win"] else -1) for r in rows],dtype=float)


def pscore(y):
    return np.clip(.5+.46*np.asarray(y),.01,.99)


def fit(x,y,reg=.85):
    z=np.column_stack((np.ones(len(x)),x))
    eye=np.eye(z.shape[1])*reg
    eye[0,0]=.5
    return np.linalg.solve(z.T@z+eye,z.T@y).tolist()


def apply(x,w):
    z=np.column_stack((np.ones(len(x)),x))
    return z@np.asarray(w)


def seq(row):
    return np.asarray(row["observations"],dtype=float)


def raw(rows):
    return np.array([seq(r).reshape(-1) for r in rows],dtype=float)


def token(rows,index):
    return np.asarray([seq(r)[index] for r in rows],dtype=float)


def route_matrix(rows):
    return np.eye(4)[[r["route"] for r in rows]]


def series(seed,dim,n):
    r=np.random.default_rng(seed)
    return r.normal(0,.49,(dim,n)),r.uniform(-np.pi,np.pi,n)


def phi(x,seed,n):
    w,b=series(seed,x.shape[1],n)
    t=x.copy()
    return np.column_stack((t,np.cos(t@w+b)*.45))


def answer(p):
    p=float(p)
    return {"p":p,"guess":1 if p>=.5 else -1}


class Agent:
    def __init__(self,seed):
        self.seed=seed
        self.rng=np.random.default_rng(seed)
        self.warm=[]
        self.data={k:[] for k in POLICIES}
        self.source={}
        self.receivers={}
        self.memories={}
        self.audit=[]

    def state(self):
        return json.loads(encode({"seed":self.seed,"rng":self.rng.bit_generator.state,
             "warm":self.warm,"data":self.data,"source":self.source,"receivers":self.receivers,
             "memories":self.memories,"audit":self.audit,"revision":len(self.audit)}))

    @classmethod
    def restore(cls,stamp):
        payload=Path("/state/input.json").read_bytes()
        check(sha256(payload).hexdigest()==stamp,"checkpoint hash mismatch")
        v=json.loads(payload)
        obj=cls(v["seed"])
        obj.rng.bit_generator.state=v["rng"]
        for k in ("warm","data","source","receivers","memories","audit"):
            setattr(obj,k,v[k])
        check(obj.state()==v,"checkpoint structure")
        return obj

    def note(self,tag,payload):
        self.audit.append({"operation":tag,"payload_sha":digest(payload),"seq":len(self.audit)})
        return {"state_sha":digest(self.state()),"revision":len(self.audit)}

    def warmup(self,rows):
        check(len(rows)==32 and not self.warm,"warm budget")
        self.warm=rows
        self.source["current"]={}
        clinical=[]
        for j in range(4):
            part=[r for r in rows if r["route"]==j]
            z=raw(part)
            y=ys(part)
            w=fit(z,y)
            residual=np.mean((pscore(apply(z,w))-(y+1)/2)**2)
            self.source["current"][str(j)]=w
            clinical.append({"route":j,"residual":float(residual),"variance":float(np.mean(z[:,1::3].var(axis=0)))})
        self.source["warm_scores"]=clinical
        return self.note("warm",rows)

    def choose(self,indices,schedule):
        scores=self.source["warm_scores"]
        ordered=sorted(scores,key=lambda r:(r["residual"],r["route"]))
        varied=sorted(scores,key=lambda r:(-r["variance"],r["route"]))
        def mix_top(ranks,i):
            return ranks[i%2]["route"]
        return {"focused":[mix_top(ordered,i) for i in indices],
                "coverage":schedule["coverage"],
                "mixed":[a if i%2==0 else mix_top(ordered,i//2) for a,i in zip(schedule["half"],indices,strict=True)],
                "variance":[mix_top(varied,i) for i in indices],"common_scores":scores}

    def current(self,rows):
        return {k:[answer(pscore(apply(raw([r]),self.source["current"][str(r["route"])])[0])) for r in v]
                for k,v in rows.items()}

    def acquire(self,rows):
        check(set(rows)==set(POLICIES),"acquisition branches")
        for k in POLICIES:
            check(len(self.data[k])+len(rows[k])<=24,"acquisition budget")
            self.data[k].extend(rows[k])
        return self.note("source",rows)

    def representation(self):
        check(all(len(r)==24 for r in self.data.values()),"source count")
        bad=[{**r} for r in self.data["coverage"]]
        perm=[]
        for j in range(4):
            ix=[i for i,r in enumerate(bad) if r["route"]==j]
            rotated=list(ix)
            self.rng.shuffle(rotated)
            if rotated==ix:
                rotated=ix[1:]+ix[:1]
            for old,new in zip(ix,rotated,strict=True):
                bad[old]["aux"]=self.data["coverage"][new]["aux"]
            perm.extend(zip(ix,rotated,strict=True))
        datasets={**self.data,"coverage_shuffled":bad}
        towers={}
        for k,v in datasets.items():
            groups={}
            for a in range(4):
                obs=[r for r in self.warm+v if r["route"]==a]
                groups[str(a)]={"w":fit(raw(obs),np.asarray([r["aux"] for r in obs],dtype=float),1.6),"n":len(obs)}
            towers[k]=groups
        self.source.update(transfer=towers,
                           shuffle={"pairs":perm,"baseline_sha":digest(self.data["coverage"]),"shuffled_sha":digest(bad)})
        return self.note("representation",self.source)

    def receive_features(self,k,rows):
        x=raw(rows)
        if k=="fresh":
            abstract=np.zeros((len(rows),2))
        else:
            group=self.source["transfer"][k]
            abstract=np.array([apply(raw([r]),group[str(r["route"])]["w"])[0] for r in rows])
        return np.column_stack((x*.38,abstract,route_matrix(rows)*.48))

    def fit_receivers(self,rows,tag):
        records={}
        y=ys(rows)
        for k in CHANNELS:
            x=self.receive_features(k,rows)
            records[k]={"ridge":fit(x,y,1.1),"rff":fit(phi(x,self.seed+71,56),y,1.3)}
        self.receivers[tag]=records
        return self.note("target_"+tag,rows)

    def future(self,rows,tag):
        out={}
        for k in CHANNELS:
            x=self.receive_features(k,rows[k])
            pred=self.receivers[tag][k]
            left=pscore(apply(x,pred["ridge"]))
            right=pscore(apply(phi(x,self.seed+71,56),pred["rff"]))
            out[k]=[answer(b)|{"ridge":float(a)} for a,b in zip(left,right,strict=True)]
        return out

    def fit_memory(self,goal,rows):
        arms={}
        for a in range(4):
            part=[r for r in rows if r["route"]==a]
            train,val=part[:8],part[8:]
            check(len(train)==8 and len(val)==4,"memory split")
            y,v=ys(train),ys(val)
            contested=[]
            for t in range(4):
                w=fit(token(train,t),y)
                loss=float(np.mean((pscore(apply(token(val,t),w))-(v+1)/2)**2))
                contested.append({"slot":t,"score":loss,"weights":w})
            winner=min(contested,key=lambda a:(a["score"],a["slot"]))
            w2=fit(raw(train),y)
            w3=fit(phi(raw(train),self.seed+181,52),y,1.25)
            previous=self.memories.get("current",{}).get(str(a),{}).get("selected")
            arms[str(a)]={"selected":winner,"candidates":contested,"full":w2,"rff":w3,
                          "previous":None if previous is None else previous["slot"],
                          "validation_sha":digest(val),"fit_sha":digest(train)}
        self.memories[goal]=arms
        return self.note("memory_"+goal,arms)|{"memory":arms}

    def memory(self,goal,rows):
        result={}
        for name in MEMORY:
            out=[]
            for r in rows[name]:
                d=self.memories[goal][str(r["route"])]
                w=d["selected"]["weights"]
                i=d["selected"]["slot"]
                a=token([r],i)
                if name=="fixed_last":
                    a,w=token([r],3),d["candidates"][3]["weights"]
                elif name=="fixed_full":
                    a,w=raw([r]),d["full"]
                elif name=="general_rff":
                    a,w=phi(raw([r]),self.seed+181,52),d["rff"]
                elif name=="blocked":
                    a=a.copy()
                    a[:,1:]=0.
                elif name=="replaced":
                    a=a.copy()
                    a[:,1:]=token([r],(i+2)%4)[:,1:]
                elif name=="sham":
                    copied=seq(r).copy()
                    copied[(i+1)%4,1:]=0.
                    a=copied[i:i+1]
                elif name=="restored":
                    a=token([r],i).copy()
                out.append(answer(pscore(apply(a,w)[0])))
            result[name]=out
        return result
