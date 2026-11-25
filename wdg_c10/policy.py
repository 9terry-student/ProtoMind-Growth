"""Matched selection with legacy utility features and a scope-limited F5 variant."""
import numpy as np
from wdg01a.common import check
from wdg_c9.model import Learner,OPTIONS,rules_loss,weighted_fit


def parts(rows):
    x,y=zip(*rows,strict=True)
    return x,np.asarray(y)


def utilities(learner,rows):
    x,y=parts(rows)
    p=learner.before_selection(x)
    return {a:rules_loss(np.asarray(p[a]),y) for a in OPTIONS},{
        a:np.mean((np.asarray(p[a])-y)**2,axis=1) for a in OPTIONS}


def feature_panel(learner,rows):
    value,mse=utilities(learner,rows)
    feat={a:[1.,float(value[a].mean()),float(value[a].std()),learner.active["fit_risks"][a],
             learner.active["cue_distance"],float(a=="reuse"),float(a=="repair")] for a in OPTIONS}
    return feat,mse


def new_candidate(anchor,fit,seed):
    core=Learner(seed)
    core.init(anchor)
    core.start(fit)
    return core


def action(scores):
    return min(OPTIONS,key=lambda a:(scores[a],OPTIONS.index(a)))


def predict(packet,baseline_seed):
    anchor=packet["anchor"]
    rng=np.random.default_rng(baseline_seed)
    data={}
    for i,series in enumerate(packet["past"]):
        check(len(series)==5,"history budget")
        store=[]
        for item in series:
            c=new_candidate(anchor,item["fit"],baseline_seed)
            stats,probe_mse=feature_panel(c,item["probe"][:8])
            value,mse=utilities(c,item["feedback"])
            store.append((stats,probe_mse,value,mse))
        data[i]=store
    current=packet["current"]
    core=new_candidate(anchor,current["fit"],baseline_seed)
    y={}
    trace={}
    all_losses,_=utilities(core,current["probe"]+current["guard"])
    fixed_all=action({a:v.mean() for a,v in all_losses.items()})
    guard,_=utilities(core,current["guard"])
    outcomes=core.before_selection(packet["evaluation"])
    for probe_n in (8,16):
        now,_=feature_panel(core,current["probe"][:probe_n])
        fixed=action({a:now[a][1] for a in OPTIONS})
        native=core.before_selection([x for x,_ in current["probe"][:probe_n]])
        check(set(native)==set(OPTIONS),"legacy candidate set")
        for stream,store in data.items():
            for size in (6,24):
                for utility in ("goal","mse"):
                    name=f"{stream}-{size}-{utility}-{probe_n}"
                    X=[]
                    z=[]
                    for stats,probe_mse,value,mse in store:
                        for a in OPTIONS:
                            X.append(stats[a])
                            if utility=="goal":
                                z.append(float(value[a][:size].mean()-stats[a][1]))
                            else:
                                z.append(float(mse[a][:size].mean()-probe_mse[a].mean()))
                    design=np.asarray(X)
                    y=np.asarray(z)
                    coef=weighted_fit(design,y,1.4)
                    permuted=weighted_fit(design,rng.permutation(y),1.4)
                    with_scope={a:max(0.,float(now[a][1]+np.asarray(now[a])@coef)) for a in OPTIONS}
                    correction=action(with_scope)
                    shrink=action({a:max(0.,float(now[a][1]+.25*(np.asarray(now[a])@coef))) for a in OPTIONS})
                    scramble=action({a:max(0.,float(now[a][1]+np.asarray(now[a])@permuted)) for a in OPTIONS})
                    margins=guard[fixed_all]-guard[correction]
                    mean=float(margins.mean())
                    bound=mean-float(margins.std(ddof=1)/np.sqrt(len(margins)))
                    accepted=correction!=fixed_all and mean>=.02 and bound>0
                    gated=correction if accepted else fixed_all
                    trace[name]={"fixed":fixed,"equal_budget_current_only":fixed_all,"f4":correction,
                                 "f5":gated,"shrink":shrink,"shuffled":scramble,"gate":accepted,
                                 "validation_gain":mean,"validation_bound_descriptive":bound,"coef":coef,
                                 "permuted_coef":permuted,"estimate":with_scope}
    return {"trace":trace,"outcomes":outcomes,"current_version":core.state(),
            "rng":rng.bit_generator.state,"capture_sha_input":packet["parts_sha"]}
