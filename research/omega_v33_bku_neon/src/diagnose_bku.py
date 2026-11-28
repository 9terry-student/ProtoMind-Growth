"""Read-only historical harmful-state replay and first-opportunity selection regret."""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from zipfile import ZipFile

from common_bku import LUK, RSL, SPEC, STUDY, check, dump, provenance
import numpy as np

from core_bku import Snapshot, build
from core_luk import BatchGraph, load_core_from_checkpoint
from dual_luk import permute, task_make
from nn_np import Adam, Child, F32, gain, predict, scores, seed, train, weights_hash
from oracle_luk import probe_features, resid, ridge_r2
from utility_bku import raw_history, transform
from world_luk import EPISODES, LIFE, make

DIR=STUDY/"runs/diagnostic003"
SETUP=STUDY/"DIAGNOSTIC_CONTRACT.json"


def checkpoint(fam,root,run):
    import torch
    name=f"runs/{run}/{fam}__{root}.pt"
    for k in sorted(RSL.glob("RSL_CHECKPOINTS_part*.zip")):
        with ZipFile(k) as z:
            if name in z.namelist():
                return torch.load(BytesIO(z.read(name)),map_location="cpu",weights_only=True)
    raise FileNotFoundError(name)


def harmful():
    family="SFK_integrator_dev"
    out=[]
    for root in (102701,102702,102706,102707,102301):
        run,arm=("rslRep001","RSL") if root==102301 else ("rslRank004","LateRank")
        saved=checkpoint(family,root,run)
        core=load_core_from_checkpoint(saved["arms"][arm],root)
        revision=next(v for v in core.bank.values() if v.birth<22 and v.model.kind=="state")
        snap=Snapshot(revision.model,revision.parent,core.bank,revision.anchor,revision.birth,revision.certified)
        deeper=next((v for v in core.bank.values() if v.parent==revision.key),None)
        mapped={}
        if deeper is not None:
            mapped["Descendant"]=Snapshot(deeper.model,deeper.parent,core.bank,deeper.anchor,deeper.birth,deeper.certified)
        for task in ("Q2_related_new","Q4_changed"):
            tr=[task_make(family,root,task,revision,0,i,8) for i in range(8)]
            he=task_make(family,root,task,revision,2,0,24)
            parameters=transform(snap,tr[0])
            init=seed("luk-learner",root,revision.key,task,0)
            rand=Child(revision.model.kind,seed("luk-random-reservoir",root,revision.key))
            rows={}
            for view in ("anchored","scratch"):
                keys=["Real","Blocked","Random","Permuted","Standardized","Residualized"]+list(mapped)
                m={a:Child("state",init) for a in keys}
                opts={a:Adam(v,.009) for a,v in m.items()}
                assert len({id(v.model) for v in opts.values()})==len(keys)
                history={a:[] for a in keys}
                def b(a,it,k):
                    s=snap.call(it)
                    if a=="Blocked":
                        return None
                    if a=="Random":
                        return rand.forward(it)[1]
                    if a=="Permuted":
                        return permute(s,(root,revision.key,k))
                    if a=="Standardized":
                        return (s-parameters[1])/parameters[2]*.25
                    if a=="Residualized":
                        return s-raw_history(it)@parameters[0]
                    if a in mapped:
                        return mapped[a].call(it)
                    return s
                for i,train_batch in enumerate(tr):
                    bg=predict(revision.anchor,train_batch) if view=="anchored" else F32(0)
                    bgtest=predict(revision.anchor,he) if view=="anchored" else F32(0)
                    rbus=snap.call(he)
                    for a in keys:
                        model=m[a]
                        train(model,opts[a],train_batch,bg,b(a,train_batch,f"d{i}"),9)
                        history[a].append({"native":scores(bgtest+predict(model,he,b(a,he,"held")),he[0])["nll"],
                                     "common_real":scores(bgtest+predict(model,he,rbus),he[0])["nll"],
                                     "common_blocked":scores(bgtest+predict(model,he),he[0])["nll"]})
                rows[view]=history
            out.append({"family":family,"root":root,"id":revision.key,"task":task,"birth":revision.birth,
                        "descendant":None if deeper is None else deeper.key,"native":rows,
                        "direct_anchor_gain":gain(predict(revision.anchor,he),snap.prediction(he),he),
                        "direct_late_gain":gain(predict(core.base,he),snap.prediction(he),he)})
    return out


def regret(path):
    recorded=json.loads(path.read_bytes())
    f,r=recorded["family"],recorded["root"]
    check("replication",r,f)
    events=recorded["arms"]["Window32Full"]["events"]
    ev=next((e for e in events if e["event"]=="proposal" and any(t["parent"] for t in e["trials"])),None)
    row={"family":f,"root":r,"eligible":ev is not None}
    if ev is None:
        return row
    c=build(r,"Window32Full")
    i=ev["block"]
    a=None
    for b in range(i+1):
        previous=a
        a=make(f,r,"train",b,EPISODES["train"])
        c.step(a,lambda:make(f,r,"selection",b,EPISODES["selection"]),
                 lambda:make(f,r,"validation",b,EPISODES["certification"]))
    ours=next(e for e in c.events if e["event"]=="proposal" and e["block"]==i)
    if ours!=ev:
        raise RuntimeError("Deterministic natural proposal replay failed")
    receipt=(weights_hash(c.base),json.dumps(c.events),[(k,weights_hash(v.model)) for k,v in c.bank.items()])
    se=make(f,r,"selection",i,EPISODES["selection"])
    test=make(f,r,"heldout",i,48,sid=4409)
    follow=[make(f,r,"train",min(LIFE-1,i+n+1),EPISODES["train"],sid=4421+n) for n in range(8)]
    anchor=c.base_anchor()
    y,w=resid(a,predict(anchor,a))
    yv,wv=resid(se,predict(anchor,se))
    base=ridge_r2(probe_features(a,None),y,w,probe_features(se,None),yv,wv)
    fits=[]
    for item in ev["trials"]:
        k=item["parent"]
        m,opt=c.new_trial(item["kind"],i)
        assert opt.model is m and opt is not c.base_opt
        ba,bp,bv=(BatchGraph(c.bank,x).bus(k) for x in (a,previous,se))
        probe=None if k is None else ridge_r2(probe_features(a,ba),y,w,probe_features(se,bv),yv,wv)-base
        for x,bus in ((a,ba),(previous,bp),(a,ba)):
            train(m,opt,x,predict(anchor,x),bus,4)
        s=[]
        th=BatchGraph(c.bank,test).bus(k)
        for x in follow:
            bx=BatchGraph(c.bank,x).bus(k)
            train(m,opt,x,predict(anchor,x),bx,9)
            s.append(scores(predict(anchor,test)+predict(m,test,th),test[0])["nll"])
        fits.append({"kind":item["kind"],"parent":k,"early_gain":item["gain"],"probe":probe,"long_nll":float(np.mean(s))})
    if receipt!=(weights_hash(c.base),json.dumps(c.events),[(k,weights_hash(v.model)) for k,v in c.bank.items()]):
        raise AssertionError("Audit modified the natural evolution")
    chosen=max((j for j,x in enumerate(fits) if x["probe"] is not None and x["probe"]>0),
               key=lambda j:fits[j]["probe"],default=next(j for j,x in enumerate(fits) if x["kind"]=="state" and x["parent"] is None))
    return row|{"block":i,"programs":fits,"probe_choice":chosen,"full_choice":ev["winner"],
                "independent_best":min(range(len(fits)),key=lambda j:fits[j]["long_nll"])}


if __name__=="__main__":
    base=STUDY/"runs/bkuRep001"
    completion=json.loads((base/"completion.json").read_bytes())
    assert not completion["errors"]
    inputs=[SETUP,*[STUDY/"src"/(x+".py") for x in ("common_bku","core_bku","utility_bku","diagnose_bku")],
            *[LUK/"src"/(x+".py") for x in ("core_luk","nn_np","oracle_luk","dual_luk","world_luk","policies_luk","cost_luk")]]
    dump(DIR/"provenance.json",provenance("diagnostic003","historical/replayed",inputs))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(regret,sorted(base.glob("*__*.json"))))
    dump(DIR/"oracle.json",results)
    dump(DIR/"harm.json",harmful())
    print("diagnostic",len(results),sum(r["eligible"] for r in results))
