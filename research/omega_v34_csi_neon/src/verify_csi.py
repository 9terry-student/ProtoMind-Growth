"""Checkpoint, information-boundary and actual-stop readback."""
import json
from itertools import combinations

from common_csi import REPO, SPEC, STUDY, array_hash, dump, roots, sha
import numpy as np

from core_csi import Core, Frame
from evidence_bku import Bet, risk
from guard_csi import matched_iso
from world_csi import World

RUNS=STUDY/"runs"


def verify_archive():
    ck=0
    witnesses=0
    armed=0
    for run in ("csiExplore001","csiRep001","csiGuard003"):
        for file in sorted((RUNS/run).glob("*__*.json")):
            r=json.loads(file.read_bytes())
            p=file.with_suffix(".npz")
            assert sha(p.read_bytes())==r["checkpoint"]["sha256"]
            with np.load(p,allow_pickle=False) as z:
                assert array_hash([z["stream_x"],z["stream_y"]])==r["train_sha"]
                for arm,v in r["arms"].items():
                    ancestry=set()
                    for i,d in enumerate(v["witnesses"]):
                        prefix=f"{arm}/frame{i}"
                        frame=Frame(d["kind"],z[prefix+"/basis"],d["seen"],d["parent"])
                        assert frame.key==d["key"]
                        assert frame.parent is None or frame.parent in ancestry
                        ancestry.add(frame.key)
                        pred=frame.predict(z[prefix+"/fit_x"],z[prefix+"/fit_y"],z[prefix+"/query"])
                        assert array_hash([pred])==d["prediction_sha"]
                        assert np.array_equal(pred,z[prefix+"/prediction"])
                        assert max(abs(x) for x in d["scope"])<=.5
                        _,a,b=matched_iso(frame,z[prefix+"/fit_x"],z[prefix+"/fit_y"],z[prefix+"/query"],True)
                        assert abs(a-b)<1e-5
                        witnesses+=1
                    armed+=bool(ancestry)
            ck+=1
    return {"checkpoint_files":ck,"exact_witnesses":witnesses,"nonempty_arms":armed}


def maximum_null_midpoint(r):
    peak=0.
    for u,v in zip(np.asarray(r["first"]),np.asarray(r["proposed"])):
        lines=[(np.array([1.,0.]),k) for k in (-1.,1.)]+[(np.array([0.,1.]),k) for k in (-1.,1.)]
        for predictor in (u,v):
            lines.extend((predictor[1:],k-predictor[0]) for k in (-1.,1.))
        vertices=[]
        for one,two in combinations(lines,2):
            A=np.stack((one[0],two[0]))
            if abs(np.linalg.det(A))<1e-12:
                continue
            x=np.linalg.solve(A,np.asarray([one[1],two[1]]))
            if np.max(np.abs(x))<=1+1e-12:
                vertices.append(np.r_[1.,x])
        box=np.stack(vertices)
        candidate=(np.clip(box@u,-1,1)+np.clip(box@v,-1,1))/2
        peak=max(peak,float(np.max(np.abs(candidate))))
    return peak

def verify_inquiry():
    raw=json.loads((RUNS/"csiInquiry002R/raw.json").read_bytes())
    paths=0
    bound=0.
    for r in raw:
        if r["mode"]=="NoDifference" and r["policy"]=="Inquiry":
            bound=max(bound,maximum_null_midpoint(r))
        for k in ("first_question","revisit"):
            if k not in r:
                continue
            one=r[k]
            p=one["probabilities"]
            assert all(x>=.20/5-1e-12 for x in p)
            assert abs(sum(p)-1)<1e-10
            assert len(one["query"])==one["observations"]
            bet=Bet(80)
            for i,m in enumerate(one["query"]):
                bet.update(m["score"])
                if bet.decision:
                    assert i==len(one["query"])-1
            assert bet.decision==one["decision"]
            assert np.max(np.abs(bet.wealth-np.asarray(one["wealth"])))<1e-10
            paths+=1
        if "absolute_losses" in r:
            assert len(r["absolute_losses"])==r["adequacy"]
    assert bound+.035<1
    return {"actual_stop_paths":paths,"actual_path_counts_checked":True,"exact_equal_risk_null_midpoint_max":bound}


def verify_isolation():
    w=World("linear",108101)
    stream=list(w.packet())
    x,y=np.stack([a for a,b in stream]),np.asarray([b for a,b in stream])
    a=Core("Recursive")
    b=Core("Recursive")
    for j,k in enumerate(range(0,len(y),8)):
        if j%3:
            a.predict(w.panel(1301+j,15,16,True)[0])
        a.observe(x[k:k+8],y[k:k+8])
        b.observe(x[k:k+8],y[k:k+8])
    assert a.events==b.events and a.signature()==b.signature()
    for scope in ("calibration","exploration","replication","inquiry"):
        assert list(roots(scope))
    return {"same_operational_events":len(a.events),"exact_lifetime_invariance":True,
            "target_scopes_unsealed":True}


def verify_provenance():
    captured={}
    for path in sorted(RUNS.glob("*/provenance.json")):
        d=json.loads(path.read_bytes())
        for f,x in d["sha256"].items():
            loc=REPO/f
            if sha(loc.read_bytes())!=x:
                old=path.parent/"frozen"/loc.name
                assert old.exists() and sha(old.read_bytes())==x,f
        captured[path.parent.name]=len(d["sha256"])
    return captured


if __name__=="__main__":
    out={"checkpoints":verify_archive(),"inquiry":verify_inquiry(),"boundary":verify_isolation(),
         "provenance":verify_provenance()}
    dump(STUDY/"reports/verification.json",out)
    print(out)
