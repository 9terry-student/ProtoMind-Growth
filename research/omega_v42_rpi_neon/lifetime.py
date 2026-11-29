"""Actual-stop follow-up from a factual K1 -> K2 state birth."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

from runner import CONTRACT,HERE,digest,put,stamp
from growth import POLES,features,filter_trace,fit,propose,score,serial_states
from state import ridge
import numpy as np
from scipy.stats import t

ARMS=("formed","erased","fixed","full_direct","wide","target_only")
KINDS=("related","unrelated")
THRESH=.16


class Environment:
    def __init__(self, seed, kind, enabled, n):
        rg=np.random.default_rng(seed)
        self.x=rg.normal(0,.048,(n,3))
        self.x[:,:2] += (rg.random((n,2))<.16)*rg.normal(0,.53,(n,2))
        self.x[:,2] += rg.normal(0,.13,n)
        self.noise=rg.normal(0,.05,n)
        self.a=rg.choice(4,n,p=[.2,.2,.3,.3])
        self.n=n
        self.t=0
        self.core=np.zeros(2)
        self.kind=kind
        self.enabled=enabled
        self.amplitude=rg.uniform(.55,.85)

    def sample(self):
        assert self.t<self.n
        return self.x[self.t],int(self.a[self.t])

    def act(self,a):
        assert self.t<self.n
        x=self.x[self.t]
        channel,pole=(1,.993) if self.kind=="related" else (2,.78)
        self.core[0]=.91*self.core[0]+x[0]
        self.core[1]=pole*self.core[1]+x[channel]
        signal=.45*self.core[0]+(.14*x[2] if a==1 else 0.)
        if self.enabled and a>=2:
            signal+=self.amplitude*(1 if a==2 else -1)*self.core[1]
        ret=float(signal+self.noise[self.t])
        self.t+=1
        return ret


def observe(env):
    bank=np.zeros((len(POLES),3))
    x,a,b,y=[],[],[],[]
    while env.t<env.n:
        cue,u=env.sample()
        bank=POLES[:,None]*bank+cue
        v=env.act(u)
        x.append(cue.tolist());a.append(u);b.append(bank.copy());y.append(v)
    return tuple(np.array(v) for v in (x,a,b,y))


def born(seed):
    a,b=seed.spawn(2)
    env=Environment(a,"related",False,144)
    src=observe(env)
    env=Environment(b,"related",True,216)
    child=observe(env)
    start=process_time_ns()
    src=src[0],src[1],filter_trace(src[0]),src[3]
    child=child[0],child[1],filter_trace(child[0]),child[3]
    old=propose(src[2],src[1],src[3])
    fit_child=tuple(x[:144] for x in child)
    val_child=tuple(x[144:] for x in child)
    v0=fit(*fit_child,[old])
    res=fit_child[3]-features(*fit_child[:3],[old])@v0
    new=propose(fit_child[2],fit_child[1],res,exclude=(old[0],))
    v1=fit(*fit_child,[old,new])
    gain=score(*val_child,[old],v0)-score(*val_child,[old,new],v1)
    return src,child,old,new,gain>.035,float(gain),process_time_ns()-start


def setup(arm,source,child,old,new,valid):
    if arm=="fixed":
        hist=source
    elif arm=="target_only":
        hist=tuple(x[:0] for x in source)
    else:
        hist=tuple(np.concatenate(v,axis=0) for v in zip(source,child))
    if len(hist[0]):
        if arm=="fixed":
            potentials=filter_trace(source[0])
        else:
            potentials=np.concatenate([filter_trace(source[0]),filter_trace(child[0])])
        hist=hist[0],hist[1],potentials,hist[3]
    axes=[old]
    if arm=="formed" and valid:
        axes.append(new)
    if arm=="wide":
        first=propose(hist[2],hist[1],hist[3])
        base=fit(*hist,[first])
        second=propose(hist[2],hist[1],hist[3]-features(*hist[:3],[first])@base,exclude=(first[0],))
        axes=[first,second]
    if arm in ("full_direct","target_only"):
        axes=[(i,e) for i in range(len(POLES)) for e in np.eye(3)]
    first=fit(*hist,axes) if len(hist[0]) else np.zeros(features(*source[:3],axes).shape[1])
    return hist,axes,first


def execute(arm,kind,seeds,context):
    src,child,old,new,valid,extra,shared_cpu=context
    tick=process_time_ns()
    hist,axes,initial=setup(arm,src,child,old,new,valid)
    source_cpu=process_time_ns()-tick+(shared_cpu if arm in ("formed","erased") else 0)
    count=len(hist[0])
    active_decay = POLES[[j for j,_ in axes]]
    active_projection = np.stack([v for _,v in axes])
    cpu=source_cpu
    records=[]
    for k,(seed,panel_seed) in enumerate(seeds):
        env=Environment(seed,kind,True,252)
        active_state=np.zeros(len(axes))
        train_x, train_y, history, metrics=[],[],[],[]
        coefficients=initial.copy()
        losses=[]
        core=0
        env_cpu=0
        while env.t<env.n:
            i=env.t
            x,a=env.sample()
            tick=process_time_ns()
            active_state=active_decay*active_state+active_projection@x
            row=np.r_[1.,x,active_state]
            d=np.zeros(len(coefficients))
            d[a*len(row):(a+1)*len(row)]=row
            p=float(d@coefficients)
            core+=process_time_ns()-tick
            tick=process_time_ns()
            y=env.act(a)
            env_cpu+=process_time_ns()-tick
            count+=1
            tick=process_time_ns()
            held=i%84>=60
            if held:
                losses.append((p-y)**2/.25)
            else:
                train_x.append(d.copy()); train_y.append(y)
                if i%84==59:
                    coefficients=ridge(np.array(train_x),np.array(train_y),1.5,initial)
            if i%84==83:
                metrics.append(float(np.mean(losses)))
                losses=[]
            stop=len(metrics)>=2 and max(metrics[-2:])<=THRESH
            core+=process_time_ns()-tick
            history.append({"obs":x.tolist(),"action":a,"value":y,"prediction":p,"validation":held})
            if stop:
                break
        cpu+=core
        tick=process_time_ns()
        e=observe(Environment(panel_seed,kind,True,220))
        valid_data=tuple(v[80:] for v in e)
        risk=score(*valid_data,axes,coefficients)
        eval_cpu=process_time_ns()-tick
        records.append({"life":k,"n":env.t,"observations_cumulative":count,"core_cpu":core,
                        "cpu_cumulative":cpu,"env_cpu":env_cpu,"eval_cpu":eval_cpu,
                        "stop":bool(stop),"censored":not stop,"risk":risk,"goal":bool(stop and risk<=.20),
                        "validation_mse":metrics,"rows":history,"independent":{k:v.tolist() for k,v in zip(("sensor","action","y"),(e[0],e[1],e[3]))},
                        "core_state":{"features":serial_states(axes),"live":active_state.tolist(),"weights":coefficients.tolist()},
                        "parameter_count":int(len(coefficients)+4*len(axes)),
                        "memory_bytes":int(active_state.nbytes+coefficients.nbytes+sum(len(v)*8 for v in train_x)+len(train_y)*8)})
    return {"risk":float(np.mean([x["risk"] for x in records])),"total_observations":count,
            "total_cpu":cpu,"source_cpu":source_cpu,"source_observations":len(hist[0]),"lives":records,
            "stop_fraction":float(np.mean([x["stop"] for x in records])),
            "goal_fraction":float(np.mean([x["goal"] for x in records]))}


def trial(root):
    seeds=np.random.SeedSequence([root,4241]).spawn(11)
    context=born(seeds[0])
    paired=list(zip(seeds[1:6],seeds[6:11]))
    tables={}
    for kind in KINDS:
        arms={arm:execute(arm,kind,paired,context) for arm in ARMS}
        for k in range(5):
            r=[a["lives"][k]["rows"] for a in arms.values()]
            smallest=min(map(len,r))
            def transcript(x):
                return [(v["obs"],v["action"],v["value"]) for v in x[:smallest]]
            assert all(transcript(x)==transcript(r[0]) for x in r)
        tables[kind]=arms
    return {"arms":tables,"source":{"obs":context[0][0].tolist(),"act":context[0][1].tolist(),"y":context[0][3].tolist()},
            "birth":{"obs":context[1][0].tolist(),"act":context[1][1].tolist(),"y":context[1][3].tolist()},
            "lineage":{"validated":context[4],"gain":context[5],"states":serial_states(context[2:4])}}


def main():
    p=argparse.ArgumentParser();p.add_argument("primary",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    primary=json.loads(a.primary.read_bytes())
    have={e["key"] for e in primary["endpoints"] if e["verdict"]=="support"}
    assert primary["stage"]=="rep"
    assert {"Birth-improves","Birth-ablate"}<=have or {"Coordinate-heldout","Coordinate-sham","Coordinate-unsupported-harm"}<=have
    contract=HERE/"LIFETIME_DEV_CONTRACT.json"
    spec=json.loads(contract.read_bytes())
    old=json.loads(CONTRACT.read_bytes())
    lo,hi=spec["roots"]
    roots=list(range(lo,hi+1))
    assert not any(x<=r<=y for x,y in [*old["protected"],*old["roots"].values()] for r in roots)
    a.output.mkdir(parents=True)
    freeze={k:digest(HERE/k) for k in (contract.name,"lifetime.py","growth.py","state.py","runner.py")}
    put(a.output/"PROVENANCE.json",{"id":spec["id"],"at":stamp(),"roots":roots,"freeze":freeze,"entry_sha256":digest(a.primary)})
    cells,hashes=[],{}
    for r in roots:
        try:
            pth=a.output/f"root-{r}.json"
            raw=trial(r)
            put(pth,raw)
            cells.append(raw)
            hashes[r]=digest(pth)
        except BaseException:
            import traceback
            put(a.output/f"FAILURE-{r}.json",{"trace":traceback.format_exc(),"at":stamp()})
            raise
    metrics=("risk","total_observations","total_cpu","goal_fraction","stop_fraction")
    summary={k:{arm:{m:float(np.mean([x["arms"][k][arm][m] for x in cells])) for m in metrics}
                for arm in ARMS} for k in KINDS}
    effects={}
    for b in ("full_direct","wide"):
        effects[b]={}
        for m in metrics[:-1]:
            vector=np.array([(x["arms"]["related"][b][m]-x["arms"]["related"]["formed"][m])*(-1 if m=="goal_fraction" else 1)
                             for x in cells])
            mean=vector.mean()
            err=t.ppf(1-.05/16,len(cells)-1)*vector.std(ddof=1)/np.sqrt(len(cells))
            effects[b][m]=[float(mean),float(mean-err),float(mean+err)]
    put(a.output/"COMPLETE.json",{"id":spec["id"],"n":len(cells),"finished_kst":stamp(),"hashes":hashes,
                                  "means":summary,"effects":effects,"born_fraction":float(np.mean([x["lineage"]["validated"] for x in cells]))})


if __name__=="__main__":
    main()
