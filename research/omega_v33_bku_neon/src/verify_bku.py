"""Numerical derivatives, no-alias replay and checkpoint/wager readback."""
import json
from pathlib import Path
from zipfile import ZipFile

from common_bku import LUK, STUDY, check, dump, roots, sha, SPEC
import numpy as np

from core_bku import WindowBus, build
from core_luk import BatchGraph, Candidate, Revision, duplicate
from evidence_bku import Bet, risk
from nn_np import Adam, Child, F32, predict, train, weights_hash
from world_luk import EPISODES, byte_hash, make

RUNS=STUDY/"runs"


def diagnostics():
    f="SFK_integrator_dev"
    root=106101
    sample=make(f,root,"train",5,8)
    model=WindowBus(root)
    # Move away from the zero readout to obtain a nontrivial analytic bus gradient.
    opt=Adam(model,.008)
    bus=np.random.default_rng(311).normal(0,.1,(*sample[1].shape[:2],12)).astype(F32)
    train(model,opt,sample,0.,bus,2)
    out,_,cache=model.forward(sample,bus,True)
    d=np.random.default_rng(319).normal(0,1e-2,out.shape).astype(F32)
    g=model.backward(cache,d)["bus.weight"]
    key=np.unravel_index(np.argmax(np.abs(g)),g.shape)
    coeff=model.p["bus.weight"]
    init=coeff[key]
    eps=F32(.002)
    vals=[]
    for sign in (-1,1):
        coeff[key]=init+sign*eps
        vals.append(float(np.sum(model.forward(sample,bus)[0]*d,dtype=np.float64)))
    coeff[key]=init
    error=abs((vals[1]-vals[0])/(2*eps)-g[key])
    assert error<3e-5,error
    a=build(root,"Window32Full")
    b=build(root,"Window32Full")
    for i in range(132):
        x=make(f,root,"train",i,8)
        if i%5:
            _=a.predict(make(f,root,"heldout",i,8))
        a.step(x,lambda:make(f,root,"selection",i,8),lambda:make(f,root,"validation",i,12))
        b.step(x,lambda:make(f,root,"selection",i,8),lambda:make(f,root,"validation",i,12))
    assert a.events==b.events and weights_hash(a.base)==weights_hash(b.base) and a.base_opt.hash()==b.base_opt.hash()
    c=Candidate(model,opt,model.copy(),None,0)
    clone=duplicate(c)
    assert c.model is not clone.model and clone.optimizer.model is clone.model
    assert clone.optimizer.hash()==opt.hash()
    assert not np.shares_memory(c.optimizer.m["bus.weight"],clone.optimizer.m["bus.weight"])
    before=weights_hash(model),opt.hash()
    train(clone.model,clone.optimizer,sample,0.,bus,2)
    assert before==(weights_hash(model),opt.hash())
    q=np.full(5,.2)
    p=.4*q+np.array([.6,0,0,0,0])
    h0=np.array([.4, -.7,.8,-.3,0.])
    h1=np.array([-.3,.6,.2,.6,-.7])
    y=np.array([.2, .8,-1.,.3,-.4])
    d=risk(y,h0)-risk(y,h1)
    baseline=(h0*h0-h1*h1)/4
    weighted=q@baseline+(q/p)*(d-baseline)
    assert abs(p@weighted-q@d)<1e-12 and max(abs(weighted))<=2.75
    for k in ("calibration","exploration","replication","null","inquiry","principle"):
        values=list(roots(k))
        assert all(not any(a<=r<=b for a,b in SPEC["roots"]["sealed"]) for r in values)
    return {"window_bus_gradient_abs_error":float(error),"exact_full_lifecycle_invariance_132":True,
            "adam_clones_disjoint":True,"importance_target_exact":True,"sealed_scopes_disjoint":True}


def npz_readback():
    n=0
    witnesses=0
    spent=0
    for run in ("bkuExplore001","bkuRep001","bkuNull001"):
        for p in sorted((RUNS/run).glob("*__*.json")):
            j=json.loads(p.read_bytes())
            local=p.with_suffix(".npz")
            assert sha(local.read_bytes())==j["notes"]["checkpoint"]["sha256"]
            with np.load(local,allow_pickle=False) as z:
                for arm,detail in j["arms"].items():
                    bank={}
                    assert int(z[f"{arm}/adam_step"])>=132*3
                    for i,r in enumerate(detail["revisions"]):
                        mbase=f"{arm}/rev{i}"
                        def params(root):
                            prefix=f"{mbase}/{root}/"
                            return {k.removeprefix(prefix):z[k] for k in z.files if k.startswith(prefix)}
                        model=Child(r["kind"],r["seed"],params("model"))
                        anchor=Child(r["anchor_kind"],0,params("anchor"))
                        witness=tuple(z[f"{mbase}/witness/{k}"] for k in range(3))
                        bank[r["key"]]=Revision(r["key"],r["parent"],r["depth"],r["birth"],r["certified"],
                                                model,anchor,witness,r["witness"],r["meta"])
                        graph=BatchGraph(bank,witness)
                        output=graph.run(r["key"])[0]
                        parent=graph.bus(r["parent"])
                        assert byte_hash([output,parent] if parent is not None else [output])==r["witness"]
                        witnesses+=1
                    c=detail.get("learning_certificate")
                    if c is not None:
                        bets=[Bet(),Bet()]
                        for event in c["curve"]:
                            for i,(tracker,d) in enumerate(zip(bets,event["delta"])):
                                value=tracker.update(d/4)[0]
                                assert abs(float(value)-event["wealth"][i])<=1e-12
                        spent+=1
            n+=1
    return {"checkpoint_files":n,"certified_witnesses":witnesses,"prequential_licence_replays":spent}


def verify_provenance():
    out={}
    for f in sorted(RUNS.glob("*/provenance.json")):
        j=json.loads(f.read_bytes())
        from common_bku import REPO
        assert all(sha((REPO/k).read_bytes())==v for k,v in j["inputs"].items()),f
        out[f.parent.name]=len(j["inputs"])
    return out


if __name__=="__main__":
    out={"mechanical":diagnostics(),"readback":npz_readback(),"provenance":verify_provenance()}
    dump(STUDY/"reports/verification.json",out)
    print(out)
