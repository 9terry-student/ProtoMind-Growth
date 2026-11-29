"""Fresh causal test of action content versus order using real paired interventions."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

from runner import CONTRACT,HERE,digest,put,stamp
from state import bias,ridge
import numpy as np
from scipy.stats import t


def transforms(rng,case):
    q=np.linalg.qr(rng.normal(size=(2,2)))[0]
    a=np.array([[.83,.60],[0.,.89]])
    b=np.array([[.95,0.],[.55,.78]]) if case=="noncommuting" else .84*np.eye(2)
    sign=np.diag(rng.choice([-1,1],2))
    q=q@sign
    return np.stack([np.eye(2),q.T@a@q,q.T@b@q])


class World:
    def __init__(self, transformations, point, noise):
        self.private=point.copy()
        self.transforms=transformations
        self.step=0
        self.noise=noise

    def act(self,a,read=False):
        self.private=self.private@self.transforms[a]
        self.step+=1
        return (self.private if read else np.zeros(2))+self.noise[self.step-1]


def sample(root,case):
    seeds=np.random.SeedSequence([root,int(case=="commuting"),4266]).spawn(4)
    g,r,n,q=map(np.random.default_rng,seeds)
    mats=transforms(g,case)
    x=r.normal(0,.65,(64,2))
    aa=r.integers(3,size=64)
    source_noise=n.normal(0,.018,(64,2))
    tick=process_time_ns()
    factual=np.array([World(mats,start,noise[None]).act(int(a),read=True) for start,a,noise in zip(x,aa,source_noise)])
    env_cpu=process_time_ns()-tick
    tick=process_time_ns()
    w=np.array([ridge(bias(x[aa==i]),factual[aa==i],.055) for i in range(3)])
    head_time=process_time_ns()-tick
    panel=[]
    for i in range(32):
        seed=q.normal(0,.65,2)
        noise=q.normal(0,.018,(45,2))
        actions_a=[1,2]+[0]*43
        actions_b=[2,1]+[0]*43
        observations=[]
        for route in (actions_a,actions_b):
            tick=process_time_ns()
            actual=World(mats,seed,noise)
            o=np.array([actual.act(a,read=k==44) for k,a in enumerate(route)])
            env_cpu+=process_time_ns()-tick
            observations.append(o)
        assert np.array_equal(observations[0][:-1],observations[1][:-1])
        tick=process_time_ns()
        def predict(seq):
            z=seed.copy()
            for a in seq:
                z=np.r_[1.,z]@w[a]
            return z
        def augmented(W):
            y=np.eye(3)
            y[:,1:]=W
            return y
        # Matching 43 high-duration neutral actions in telemetry. Core
        # estimates the null action rather than receiving exact identity.
        pa,pb=predict(actions_a),predict(actions_b)
        flat=np.r_[1.,seed]
        for a in actions_a:
            flat=flat@augmented(w[a])
        assert np.allclose(pa,flat[1:],rtol=0,atol=1e-12)
        head_time+=process_time_ns()-tick
        avg=(pa+pb)/2
        def risk(p1,p2):
            return float(np.mean((np.array([p1,p2])-np.array(observations)[:,-1])**2)/.25)
        item={"initial":seed.tolist(),"history_actions":[actions_a,actions_b],
              "observation":[v.tolist() for v in observations],"risk_actual":risk(pa,pb),
              "risk_reverse":risk(pb,pa),"risk_count_mean":risk(avg,avg),
              "paired_real_effect":float(np.linalg.norm(observations[0][-1]-observations[1][-1])),
              "predictions":[pa.tolist(),pb.tolist()]}
        panel.append(item)
    return {"source":{"sensor":x.tolist(),"act":aa.tolist(),"outcome":factual.tolist()},"learned":w.tolist(),
            "panels":panel,"core_cpu":head_time,"env_cpu":env_cpu,
            "means":{k:float(np.mean([p[k] for p in panel])) for k in ("risk_actual","risk_reverse","risk_count_mean","paired_real_effect")}}


def main():
    p=argparse.ArgumentParser();p.add_argument("explore",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    exploration=json.loads(a.explore.read_bytes())
    assert exploration["stage"]=="exp"
    contract=HERE/"ORDER_DEV_CONTRACT.json"
    spec=json.loads(contract.read_bytes())
    old=json.loads(CONTRACT.read_bytes())
    lo,hi=spec["roots"]
    roots=list(range(lo,hi+1))
    assert not any(x<=r<=y for x,y in [*old["protected"],*old["roots"].values(),[142401,142432]] for r in roots)
    a.output.mkdir(parents=True)
    put(a.output/"PROVENANCE.json",{"id":spec["id"],"at":stamp(),"roots":roots,
                                    "exploratory_sha256":digest(a.explore),
                                    "freeze":{f:digest(HERE/f) for f in (contract.name,"order.py","runner.py","state.py")}})
    records,hashes=[],{}
    for root in roots:
        try:
            vals={case:sample(root,case) for case in spec["worlds"]}
            f=a.output/f"root-{root}.json";put(f,vals);hashes[root]=digest(f);records.append(vals)
        except BaseException:
            import traceback
            put(a.output/f"FAILURE-{root}.json",{"trace":traceback.format_exc(),"at":stamp()});raise
    def effects(row):
        c,o=(row[k]["means"] for k in ("commuting","noncommuting"))
        forced=o["risk_reverse"]-o["risk_actual"]
        nul=c["risk_reverse"]-c["risk_actual"]
        return forced,forced-nul,o["risk_count_mean"]-o["risk_actual"],-.5*abs(nul)
    effect=np.array([effects(row) for row in records])
    mu=effect.mean(axis=0)
    d=t.ppf(1-.05/8,len(records)-1)*effect.std(axis=0,ddof=1)/np.sqrt(len(records))
    results={x[0]:{"threshold":x[1],"mean":float(y),"simultaneous":[float(y-h),float(y+h)]}
             for x,y,h in zip(spec["tests"],mu,d)}
    aggregate={case:{k:float(np.mean([r[case]["means"][k] for r in records]))
                     for k in records[0][case]["means"]} for case in spec["worlds"]}
    put(a.output/"COMPLETE.json",{"id":spec["id"],"n":len(records),"hashes":hashes,
                                  "results":results,"means":aggregate,"finished_kst":stamp()})


if __name__=="__main__":
    main()
