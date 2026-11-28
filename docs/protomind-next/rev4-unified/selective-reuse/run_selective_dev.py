"""Frozen SR-DEV-1. Fit and assess on disjoint roots from archived arrays."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import scipy
from stage0a.common import probe_node_grid
from r006lvl.common import ROOTS, FAMILIES, W_AUC
from audit_level import arrays, jdump, sha
from selector import fit, apply, POOL

CANDS=("mix","k1","k2")
SPLITS={"All":slice(None),"In-Support":slice(None,None,2),"OOD":slice(1,None,2)}
REG_SHA="9bdbe93a3e71dbe90ea8e6afeb168127a4d40cb366709920d78ae08dfb35f6fd"
TIES=1e-12


def E(x,w):
    return np.einsum("...pk,pk->...p",x,w)


def collect(z):
    values={}
    _,w=probe_node_grid(32)
    for r in ROOTS:
        for f in FAMILIES:
            lev=arrays(z,f"levels/lev_{f}_{r}.npz")
            ev=arrays(z,f"analysis/eval_{f}_{r}.npz")
            Y=lev["y_fact"][:,None]
            ns=np.stack([lev[f"lev_{c}_nodes"] for c in CANDS])
            facts=np.stack([lev[f"lev_{c}_fact"] for c in CANDS])
            own=E(ns,w)
            x=np.stack((np.broadcast_to(lev["o_last"][:,None],own[0].shape),np.zeros_like(own[0]),
                        np.broadcast_to(ev["b_BL1"][:,None],own[0].shape),own[1],own[2],own[0]),axis=-1)
            g=facts-own
            W=E((ns-own[...,None])**2,w)
            m=E(ev["mu_nodes"],w)[:,None]
            delta=ev["mu_fact"][...,None]-ev["mu_nodes"]
            e2=E(((facts[...,None]-ns)-delta[:,None])**2,w)
            z2=E(delta**2,w)[:,None]
            values[r,f]=dict(x=x,y=np.broadcast_to(Y,x.shape[:-1]),W=W,g=g,m=np.broadcast_to(m,x.shape[:-1]),
                              e2=e2,z2=z2,own=own)
    return {k:np.stack([np.stack([values[r,f][k] for f in FAMILIES]) for r in ROOTS])
            for k in next(iter(values.values()))}


def auc(x):
    return np.einsum("t,...tlp->...lp",W_AUC,x)


def cells(x,sl=slice(None)):
    return auc(x)[...,sl].mean((-2,-1))


def fit_all(x,y,w):
    start=time.perf_counter()
    states, group, accepted = [], [], []
    predictions={}
    tweight=W_AUC[None,None,None,:,None,None]
    for j,r in enumerate(ROOTS):
        n=np.arange(len(ROOTS))!=j
        state=fit(x[n],y[n],(w*tweight)[n])
        pred,b,ap=apply(x[j],state)
        for name,value in pred.items(): predictions.setdefault(name,[]).append(value)
        states.append(dict(root=r,training_roots=list(np.array(ROOTS)[n].astype(int).tolist()),**state))
        group.append(b)
        accepted.append(ap)
    return {k:np.stack(v) for k,v in predictions.items()}, np.stack(group), np.stack(accepted), states, time.perf_counter()-start


def safe_ratio(a,b):
    return float(a/b) if b>0 else None


def h1(x,y,m,W):
    results=[]
    overall=[]
    for f,fam in enumerate(FAMILIES):
        nw=0
        nd=0
        for i,c in enumerate(CANDS):
            w=W[:,f,i]
            for j,b in enumerate(POOL[3:],3):
                d=cells(w*((y[:,f]-x[:,f,...,j])**2-(y[:,f]-x[:,f,...,2])**2))
                e=cells(w*((m[:,f]-x[:,f,...,j])**2-(m[:,f]-x[:,f,...,2])**2))
                valid=(abs(d)>TIES)&(abs(e)>TIES)
                match=valid&(np.sign(d)==np.sign(e))
                nw+=int(match.sum())
                nd+=int(valid.sum())
                results.append(dict(family=fam,candidate=c,baseline=b,factual=d.tolist(),truth=e.tolist(),
                                    eligible=int(valid.sum()),agreements=int(match.sum())))
        overall.append(dict(family=fam,eligible=nd,agreements=nw,rate=safe_ratio(nw,nd)))
    passed=all(v["rate"] is not None and v["rate"]>=.60 for v in overall)
    return dict(passed=passed,families=overall,all_pairs=results)


def approval(values,x,m,w,group,accepted):
    results=[]
    w=w*W_AUC[None,None,None,:,None,None]
    for i,r in enumerate(ROOTS):
        for j in range(2):
            mask=group[i]==j
            if not mask.any(): continue
            W=w[i][mask]
            if W.sum()<=0: continue
            flag=bool(accepted[i][mask][0])
            assert np.all(accepted[i][mask]==flag)
            m_i=m[i][mask]
            base=(m_i-x[i,...,2][mask])**2
            deltas=[float(W@((m_i-x[i,...,q][mask])**2-base)/W.sum()) for q in (3,4,5)]
            fd=float(W@((m_i-values["forced_internal"][i][mask])**2-base)/W.sum())
            results.append(dict(root=r,bin=j,accepted=flag,forced_excess=fd,internal_excess=deltas,
                                all_bad=all(v>0 for v in deltas),forced_harm=fd>0,approved_harm=bool(flag and fd>0)))
    n=len(results)
    forced=np.mean([v["forced_harm"] for v in results])
    ap=np.mean([v["approved_harm"] for v in results])
    coverage=np.mean([v["accepted"] for v in results])
    all_bad=[v for v in results if v["all_bad"]]
    bad_prot=safe_ratio(sum(not v["accepted"] for v in all_bad),len(all_bad))
    return dict(passed=bool(n>0 and forced-ap>=.10 and coverage>=.125 and (1-coverage)>=.25),
                opportunities=n,approval_coverage=float(coverage),defer_rate=float(1-coverage),
                forced_harm=float(forced),approved_harm=float(ap),all_bad_count=len(all_bad),
                all_bad_protection=bad_prot,rows=results)


def ranking(S,E2):
    rp=np.arange(32)//2%2
    S,E2=auc(S),auc(E2)
    choices,regrets,correct,truths = [],[],[],[]
    match_pairs=np.zeros((len(ROOTS),2,2,3,16,3),bool)
    eligible_pairs=np.zeros_like(match_pairs)
    for d in (0,1):
        evid=S[...,rp==d].mean(-1)
        test=E2[...,rp!=d].mean(-1)
        choice=np.argmin(evid,axis=2)
        actual=np.argmin(test,axis=2)
        picked=np.take_along_axis(test,choice[:,:,None],axis=2)[:,:,0]
        choices.append(choice)
        regrets.append(picked-test.min(axis=2))
        correct.append(choice==actual)
        truths.append(actual)
        for pair,(p,q) in enumerate(((0,1),(0,2),(1,2))):
            u,v=evid[:,:,p]-evid[:,:,q],test[:,:,p]-test[:,:,q]
            eligible=(abs(u)>TIES)&(abs(v)>TIES)
            eligible_pairs[:,:,d,:,:,pair]=eligible
            match_pairs[:,:,d,:,:,pair]=eligible&(np.sign(u)==np.sign(v))
    return dict(choices=np.stack(choices,axis=2),regrets=np.stack(regrets,axis=2),
                correct=np.stack(correct,axis=2),truth=np.stack(truths,axis=2),
                pair_match=match_pairs,pair_eligible=eligible_pairs)


def eval_all(data,values):
    x,y,m,W,g=data["x"],data["y"],data["m"],data["W"],data["g"]
    E2,Z2=data["e2"],data["z2"]
    w=W.mean(2)
    vals={k:np.broadcast_to(v[:,:,None],g.shape) for k,v in values.items()}
    vals["own"]=data["own"]
    d_level = np.take_along_axis(x,np.argmin((x-m[...,None])**2,axis=-1)[...,None],-1)[...,0]
    vals["oracle_pool"]=np.broadcast_to(d_level[:,:,None],g.shape)
    vals["oracle_m"]=np.broadcast_to(m[:,:,None],g.shape)
    tab, audit = {},{}
    for n,b in vals.items():
        S=2*g*g-4*g*(y[:,:,None]-b)
        residual=S-(E2-Z2[:,:,None])
        rank=ranking(S,E2)
        tab[n] = dict(level={},score={},rank={})
        for sn,sl in SPLITS.items():
            L=(m[:,:,None]-b)**2
            F=(y[:,:,None]-b)**2
            tab[n]["level"][sn]=dict(weighted=cells(W*L,sl).tolist(),factual_weighted=cells(W*F,sl).tolist(),
                                     unweighted=cells(L,sl).tolist(),factual_unweighted=cells(F,sl).tolist())
            res_avg=cells(residual,sl)
            tab[n]["score"][sn]=dict(root_cell_residual=res_avg.tolist(),root_cell_mse=(res_avg**2).tolist(),
                                     probe_mse=cells(residual**2,sl).tolist())
        tab[n]["rank"] = dict(regret=float(rank["regrets"].mean()), accuracy=float(rank["correct"].mean()),
                              regret_by_root=rank["regrets"].mean((1,2,3,4)).tolist(),
                              accuracy_by_root=rank["correct"].mean((1,2,3,4)).tolist(),
                              regret_by_family=rank["regrets"].mean((0,2,3,4)).tolist(),
                              pair_accuracy=safe_ratio(rank["pair_match"].sum(),rank["pair_eligible"].sum()))
        audit[n] = dict(prediction=b, score=S, residual=residual, **rank)
    return tab,audit


def run(data):
    x,y,m,W=data["x"],data["y"],data["m"],data["W"]
    w=W.mean(2)
    values,groups,accepted,states,fit_seconds=fit_all(x,y,w)
    report, dev_arrays=eval_all(data,values)
    primary=h1(x,y,m,W)
    E=report["contextual"]["level"]["All"]
    candidates=["BL1","uniform"]
    risk=np.array(E["weighted"]).mean((2,3))
    checks=[]
    for name in candidates:
        denom=np.array(report[name]["level"]["All"]["weighted"]).mean((2,3))
        ratio=safe_ratio(risk.mean(),denom.mean())
        win=int((risk.mean(1)<denom.mean(1)).sum())
        fr=[safe_ratio(a,b) for a,b in zip(risk.mean(0),denom.mean(0))]
        checks.append(dict(control=name,ratio=ratio,root_wins=win,family_ratio=fr,
                           passed=bool(ratio is not None and ratio<=.95 and win>=6
                                       and (name!="BL1" or all(z is not None and z<=1.05 for z in fr)))))
    h2=dict(passed=all(c["passed"] for c in checks),comparisons=checks)
    h3=approval(values,x,m,w,groups,accepted)
    p,ref=report["contextual"],report["BL1"]
    m1=np.array(p["score"]["All"]["root_cell_mse"]).mean((1,2,3))
    m0=np.array(ref["score"]["All"]["root_cell_mse"]).mean((1,2,3))
    score_ratio=safe_ratio(m1.mean(),m0.mean())
    wins=int((m1<m0).sum())
    rr=safe_ratio(p["rank"]["regret"],ref["rank"]["regret"])
    acc=p["rank"]["accuracy"]-ref["rank"]["accuracy"]
    B=bool(score_ratio is not None and score_ratio<=.95 and wins>=6)
    C=bool(rr is not None and rr<=.95 and acc>=-.02)
    h4=dict(passed=B and C,B_passed=B,C_passed=C,score_mse_ratio=score_ratio,root_wins=wins,regret_ratio=rr,
            winner_accuracy_difference=acc,score_root_values=m1.tolist(),BL1_score_root_values=m0.tolist())
    def fixed_control(internals, response):
        X=np.broadcast_to(np.array([0.,0.,0.,*internals]),(7,10,6))
        z=fit(X,np.full((7,10),response),np.ones((7,10)))
        return z["cells"][0]["accepted"]
    controls=dict(all_wrong_deferred=not fixed_control((1,2,3),0),clear_winner_accepted=fixed_control((1,2,3),1))
    assert all(controls.values())
    return (dict(SR_H1=primary,SR_H2=h2,SR_H3=h3,SR_H4=h4,report=report,fit_states=states,analytic_fit_seconds=fit_seconds,
                factual_probe_outcomes_per_fit=7*2*3*16*32,T_views_per_fit=7*2*3*16*32*5,
                numeric_controls=controls,optimizer_steps=0,new_environment_seeds=0,
                runtime=dict(numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform())),
                (dev_arrays,groups,accepted))


def main():
    pa=argparse.ArgumentParser()
    for n in ("archive","audit","out"): pa.add_argument(n,type=Path)
    args=pa.parse_args()
    ar=json.loads(args.audit.read_bytes())
    assert ar["level"]["sha256"]==sha(args.archive) and ar["job_gate_count"]==42
    assert sha(Path(__file__).with_name("SR_DEV_1_PREREGISTRATION_KO.md"))==REG_SHA
    with ZipFile(args.archive) as z:
        data=collect(z)
    result,raw=run(data)
    args.out.mkdir()
    result.update(level_sha256=ar["level"]["sha256"],cross_A3_pass=ar["cross_jobs_pass"],
                  prereg_sha256=REG_SHA,status="POSTHOC_DEV_ONLY")
    jdump(args.out/"SR_DEV_RESULTS.json",result)
    cells,group,accepted=raw
    np.savez_compressed(args.out/"SR_DEV_ARRAYS.npz",
                        selector_group=group,selector_accepted=accepted,e2=data["e2"],weights=data["W"],
                        **{n+"__"+k:v for n,row in cells.items() for k,v in row.items()})


if __name__=="__main__":
    main()
