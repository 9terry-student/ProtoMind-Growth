"""Prospective DEV tests for observed-distribution evidence and live group revision."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from time import process_time_ns

from scipy.special import expit

from analyze_mdi import paired, upper
from common_mdi import DEV, SPEC, STUDY, np, sha, write_json
from core_mdi import (Mechanism, WindowDirect, by_cell, choose_patch, coefficients, features,
                      frozen, moment, pred, ridge)
from world_mdi import CELLS, PANEL, World

CONTRACT = STUDY/"FOLLOWUP_DEV_CONTRACT.json"
GROUPS=("partial","partialReturn","dense","gradual","noSupport","actionAlias","clipped","misspecified","relapse")
MODES=("parent","window","allGroup","adaptive","frozen")
PACKET=DEV["packet"]


def homogeneity(ref, cur, generator):
    size, other = int(ref.sum()),int(cur.sum())
    combo = ref+cur
    tv = .5*float(np.abs(ref/size-cur/other).sum())
    shuffled = generator.multivariate_hypergeometric(combo, size, size=511)
    null_tv = .5*np.abs(shuffled/size - (combo-shuffled)/other).sum(axis=1)
    return tv, (1+int(np.count_nonzero(null_tv>=tv-1e-12)))/512


def observed_distribution(family, root):
    world=World(family,root)
    rows,y=map(np.asarray,world.transcript())
    origin=DEV["monitor_start"]
    ref=rows[272:origin]
    n0=np.bincount(by_cell(ref),minlength=20)
    sampler=np.random.default_rng(373100)
    comparator=Mechanism(ref,y[272:origin])
    decisions=[]
    tick=process_time_ns()
    for t in range(origin+32,len(y)+1,32):
        current=slice(max(origin,t-96),t)
        n1=np.bincount(by_cell(rows[current]),minlength=20)
        distance,p=homogeneity(n0,n1,sampler)
        result=comparator.measure(rows[t-96:t],y[t-96:t]).decision()
        decisions.append({"t":t,"tv":distance,"p":p,"permutation":p<=.005,"registered_tv":result["X"],
                          "unsupported":result["unsupported"],"ref_counts":n0.tolist(),"current_counts":n1.tolist()})
    return {"family":family,"root":root,"detector_cpu_ns":process_time_ns()-tick,
            "records":decisions,
            "life_original":any(comparator.measure(rows[t-96:t],y[t-96:t]).decision()["X"]
                                for t in range(origin,len(y),8)),
            "life_permutation":any(d["permutation"] for d in decisions)}


def shrink(x, y, rows, prior):
    e=y-x@prior
    n,_,rv=moment(rows,e)
    variance=max(.0025, float(((np.maximum(n-1,0)*rv).sum()+.06)/
                             (np.maximum(n-1,0).sum()+12)))
    action=rows[:,0].astype(int)
    out=prior.copy()
    inclusion=[]
    penalty=.65
    for a in range(5):
        span=slice(3*a,3*a+3)
        z=x[action==a,span]
        residual=e[action==a]
        gram=z.T@z+penalty*np.eye(3)
        score=z.T@residual
        delta=np.linalg.solve(gram,score)
        log_bf=.5*(3*np.log(penalty)-np.linalg.slogdet(gram)[1]+score@delta/variance)
        inclusion.append(float(expit(log_bf-np.log(3.))))
        out[span]+=inclusion[-1]*delta
    return out,inclusion,variance


def revision(family, root):
    w=World(family,root)
    w.check()
    rows,y=map(np.asarray,w.transcript())
    xx=features(rows)
    panel=features(PANEL)
    start=w.change
    b=slice(0,96) if family=="partialReturn" else slice(192,272)
    anchor=frozen(ridge(xx[b],y[b]))
    witness=pred(panel,anchor)
    prior_truth=w.expected(95 if family=="partialReturn" else start-1,PANEL)
    changed=abs(w.expected(start+32,PANEL)-prior_truth)>1e-8
    direct=WindowDirect(xx.shape[1])
    direct_cpu=all_cpu=adaptive_cpu=0
    series=[]
    width=DEV["fit_revision"]
    hold=frozen(choose_patch(xx[start:start+width],y[start:start+width],anchor,rows[start:start+width,0].astype(int))[0])
    for t in range(0,len(y),PACKET):
        new=slice(t,t+PACKET)
        tick=process_time_ns()
        direct_panel=direct.predict(panel)
        direct_actual=direct.predict(xx[new])
        direct.observe(xx[new],y[new],xx[:t+PACKET],y[:t+PACKET])
        direct_cpu+=process_time_ns()-tick
        if t<start+width:
            continue
        train=slice(max(start,t-96),t)
        tick=process_time_ns()
        allgroup=coefficients(xx[train],y[train],anchor,.65)
        ag_p,ag_a=pred(panel,allgroup),pred(xx[new],allgroup)
        all_cpu+=process_time_ns()-tick
        tick=process_time_ns()
        live,inclusion,var=shrink(xx[train],y[train],rows[train],anchor)
        al_p,al_a=pred(panel,live),pred(xx[new],live)
        adaptive_cpu+=process_time_ns()-tick
        truth=w.expected(t,PANEL)
        p=np.stack([witness,direct_panel,ag_p,al_p,pred(panel,hold)])
        vals=np.stack([pred(xx[new],anchor),direct_actual,ag_a,al_a,pred(xx[new],hold)])
        mse=(p-truth)**2
        series.append({"at":t,"inclusion":inclusion,"variance":var,"panel":p.tolist(),"actual":vals.tolist(),
                       "truth":truth.tolist(),"y":y[new].tolist(),"actions":rows[new,0].astype(int).tolist(),
                       "risk":{"panel":mse.mean(axis=1).tolist(),
                               "changed":mse[:,changed].mean(axis=1).tolist() if changed.any() else None,
                               "unchanged":mse[:,~changed].mean(axis=1).tolist() if (~changed).any() else None,
                               "old":((p-prior_truth)**2).mean(axis=1).tolist(),
                               "actual":((vals-y[new])**2).mean(axis=1).tolist()}})
    assert np.array_equal(witness,pred(panel,anchor)) and not anchor.flags.writeable
    return {"family":family,"root":root,"change":start,"order":MODES,"training_observations":len(y),
            "shared_checkpoint":start,"parent":anchor.tolist(),"parent_witness":witness.tolist(),
            "parent_exact":True,"changed_cells":changed.tolist(),"cpu_ns":[direct_cpu,all_cpu,adaptive_cpu],
            "records":series}


def task(root,folder):
    x=[observed_distribution(f,root) for f in (*CELLS,"noSupport","actionAlias")]
    r=[revision(f,root) for f in GROUPS]
    write_json(folder/f"root_{root}.json",{"root":root,"distribution":x,"revision":r})
    return root


def summarize(data):
    root_x=[]
    counts={}
    distribution={k:defaultdict(list) for k in ("registered_tv","permutation")}
    group=defaultdict(list)
    gain_direct,gain_pool,harm=[],[],[]
    start=DEV["change"]
    for row in data:
        correct={k:[] for k in distribution}
        for r in row["distribution"]:
            record=next(x for x in r["records"] if x["t"]==start+96)
            f=r["family"]
            if f=="000":
                for method in ("life_original","life_permutation"):
                    counts[method]=counts.get(method,0)+int(r[method])
            for method in distribution:
                discovered=record[method]
                distribution[method][f].append(discovered)
                if f in CELLS:
                    correct[method].append(discovered==bool(int(f[2])))
        root_x.append(np.mean(correct["permutation"])-np.mean(correct["registered_tv"]))
        root_direct,root_pool,root_harm=[],[],[]
        for r in row["revision"]:
            p=[d["risk"] for d in r["records"] if start+32<=d["at"]<start+96]
            metrics={k:np.mean([d[k] for d in p],axis=0).tolist() if p[0][k] is not None else None for k in p[0]}
            group[r["family"]].append((metrics,r["cpu_ns"]))
            if r["family"] in ("partial","partialReturn"):
                root_direct.append(metrics["changed"][1]-metrics["changed"][3])
                root_pool.append(metrics["changed"][2]-metrics["changed"][3])
                root_harm.append(metrics["unchanged"][3]-metrics["unchanged"][0])
        gain_direct.append(np.mean(root_direct)); gain_pool.append(np.mean(root_pool)); harm.append(np.mean(root_harm))
    table={m:{f:float(np.mean(ls)) for f,ls in d.items()} for m,d in distribution.items()}
    xstats={m:{"sensitivity":float(np.mean([v for f,v in d.items() if f in CELLS and f[2]=="1"])),
               "specificity":float(np.mean([1-v for f,v in d.items() if f in CELLS and f[2]=="0"]))} for m,d in table.items()}
    tests=[paired(v) for v in (root_x,gain_direct,gain_pool)]
    running=0.
    for i,test in enumerate(sorted(tests,key=lambda d:d["p"])):
        running=max(running,min(1.,(len(tests)-i)*test["p"]))
        test["p_holm"]=running
    metrics={f:{k:np.mean([m[k] for m,cpu in d],axis=0).tolist() if d[0][0][k] is not None else None
                for k in d[0][0]} for f,d in group.items()}
    costs={f:np.mean([cpu for _,cpu in d],axis=0).tolist() for f,d in group.items()}
    h=paired(harm)
    n=len(data)
    limit=upper(counts["life_permutation"],n)
    return {"id":"mdiFollow001","roots":n,
            "X":{"test":tests[0],"counts":counts,"upper95":limit,"table":table,"rates":xstats,
                 "gate": min(xstats["permutation"].values())>=.8 and limit<.20 and tests[0]["mean"]>=.10 and tests[0]["p_holm"]<=.05},
            "Revision":{"vs_direct":tests[1],"vs_pool":tests[2],"harm_unchanged":h,"table":metrics,"order":MODES,
                        "cpu_ns":costs,"timed_order":["window","allGroup","adaptive"],
                        "gate":min(d["mean"] for d in tests[1:])>=.003 and max(d["p_holm"] for d in tests[1:])<=.05 and h["mean"]<=.002}}


def main():
    c=json.loads(CONTRACT.read_bytes())
    lo,hi=c["root_range"]
    forbidden=[*SPEC["inherited_sealed"],*SPEC["roots"].values()]
    assert all(hi<a or lo>b for a,b in forbidden)
    rr=range(lo,hi+1)
    folder=STUDY/"runs"/c["id"]
    folder.mkdir(exist_ok=False)
    write_json(folder/"provenance.json",{"id":c["id"],"device":"CPU","roots":list(rr),
          "sha256":{p.name:sha(p) for p in (CONTRACT,*sorted((STUDY/"src").glob("*.py")))}})
    try:
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(task,rr,[folder]*len(rr)))
        data=[json.loads((folder/f"root_{r}.json").read_bytes()) for r in rr]
        summary=summarize(data)
        write_json(STUDY/"reports"/"mdiFollow001_summary.json",summary)
        write_json(folder/"completion.json",{"status":"complete","lives":len(rr),"record_hashes":
                   {p.name:sha(p) for p in sorted(folder.glob("root_*.json"))}})
    except BaseException as exc:
        write_json(folder/"failure.json",{"status":"invalid","error":repr(exc)})
        raise


if __name__=="__main__":
    main()
