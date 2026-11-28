"""Root-paired ACI endpoints and opt-in checkpoint readback."""
from collections import defaultdict
import json
import sys

from scipy.stats import beta as beta_dist
from common_aci import STUDY, dump, np, paired, holm, sha
from world_aci import NEGATIVE


def endpoints(row, data, arm):
    n = row["n"]
    mm = row["arms"][arm]
    loss = data[f"{arm}/loss"]
    marks = [event["detected_at"] for event in mm["events"]]
    changes = row["changes"]
    hit, return_hit, incorrect, post = [], [], [], []
    hit_times, recover_times = [], []
    allowed = set(marks)
    for start, stop in zip(changes, [*changes[1:],n]):
        width = min(40,stop-start)
        post.append(float(np.mean(loss[start:start+width])))
        event = min((t for t in allowed if start<=t<start+width),default=None)
        hit.append(event is not None)
        hit_times.append({"event":event is not None,"elapsed":event-start if event is not None else width})
        if arm=="Reinvest":
            continue
        labels = data["label_evaluator_only"]
        wanted=int(labels[start])
        if wanted not in labels[:start]:
            continue
        valid, wrong = [], []
        for t in range(((start+7)//8)*8,start+width,8):
            observed = mm["evaluator_used_label"][t//8]
            value = mm["assigned_and_direct_intervention_mse"][t//8]
            if observed>=0:
                valid.append((t, observed==wanted and value[0]<=value[1]+.005))
                wrong.append(observed!=wanted)
        recovered=next((t for t,ok in valid if ok),None)
        return_hit.append(recovered is not None)
        incorrect.append(any(wrong))
        recover_times.append({"event":recovered is not None,"elapsed":recovered-start if recovered is not None else width})
    for start, stop in zip(changes,[*changes[1:],n]):
        candidate=min((t for t in allowed if start<=t<min(start+40,stop)),default=None)
        if candidate is not None:
            allowed.remove(candidate)
    return {"post":float(np.mean(post)) if post else None,
            "events_at_40":float(np.mean(hit)) if hit else None,
            "recovery_at_40":float(np.mean(return_hit)) if return_hit else None,
            "incorrect_return":float(np.mean(incorrect)) if incorrect else None,
            "false_per_k":len(allowed)*1000/n,"false_alarm_life":bool(allowed),
            "held":float(np.mean(data[f"{arm}/held"])),"loss":float(np.mean(loss)),
            "nll":float(np.mean(data[f"{arm}/nll"])) if f"{arm}/nll" in data else None,
            "cpu":mm["accounting"]["operational_cpu"],"memory":mm["accounting"]["stored_weights_bytes"],
            "rows":n,"opportunities":mm["accounting"].get("decision_opportunities"),
            "hit_times":hit_times,"recover_times":recover_times}


def analyze(run, verify):
    data=defaultdict(dict)
    path=STUDY/"runs"/run
    for path_item in sorted(path.glob("*__*.json")):
        row=json.loads(path_item.read_bytes())
        ck=path_item.with_suffix(".npz")
        if verify and sha(ck)!=row["checkpoint_sha256"]:
            raise RuntimeError(ck)
        with np.load(ck,allow_pickle=False) as v:
            data[row["family"]][row["root"]]={arm:endpoints(row,v,arm) for arm in row["arms"]}
    metrics=("held","loss","post","nll","cpu","memory","events_at_40","recovery_at_40",
             "incorrect_return","false_per_k","opportunities")
    means={}
    for family, lives in data.items():
        means[family]={}
        for arm in next(iter(lives.values())):
            result=means[family][arm]={}
            for m in metrics:
                values=[x[arm][m] for x in lives.values() if x[arm][m] is not None]
                result[m]=float(np.mean(values)) if values else None
            if family in NEGATIVE:
                n=len(lives)
                k=sum(r[arm]["false_alarm_life"] for r in lives.values())
                result["false_boundary_lives"]=[k,n,1. if k==n else float(beta_dist.ppf(.95,k+1,n-k))]
    def calc(metric, amounts, families=None):
        deltas=defaultdict(list)
        for f,lives in data.items():
            if families is not None and f not in families:
                continue
            for root, arms in lives.items():
                values=[(arms[k][metric], sign) for k,sign in amounts]
                if all(v is not None for v,_ in values):
                    deltas[root].append(sum(v*sign for v,sign in values))
        return paired({k:float(np.mean(v)) for k,v in sorted(deltas.items())})
    registered={
        "boundary_factor":calc("post",[("Hard",.5),("HardIdentityOracle",.5),("HardBoundaryOracle",-.5),("BothOracle",-.5)]),
        "identity_factor":calc("post",[("Hard",.5),("HardBoundaryOracle",.5),("HardIdentityOracle",-.5),("BothOracle",-.5)]),
        "latent_post":calc("post",[("Hard",1),("SoftMemory",-1)]),
        "recovery":calc("recovery_at_40",[("SoftMemory",1),("Hard",-1)]),
        "detector":calc("events_at_40",[("AwareHard",1),("Hard",-1)],{"activeNoisy","actionAlias"}),
        "cumulative":calc("held",[("Reinvest",1),("SoftMemory",-1)])}
    holm(list(registered.values()))
    secondary={
        "interaction":calc("post",[("Hard",-1),("HardBoundaryOracle",1),("HardIdentityOracle",1),("BothOracle",-1)]),
        "joint":calc("post",[("Hard",1),("BothOracle",-1)]),
        "latent_stationary":calc("held",[("Hard",1),("SoftMemory",-1)],{"stationary"}),
        "detector_false":calc("false_per_k",[("AwareHard",1),("Hard",-1)],NEGATIVE),
        "wrong_assign":calc("incorrect_return",[("SoftMemory",1),("Hard",-1)]),
        "cpu":calc("cpu",[("Reinvest",1),("SoftMemory",-1)]),
        "soft_vs_direct":calc("held",[("Direct",1),("SoftMemory",-1)]),
        "latent_no_memory":calc("post",[("Direct",1),("SoftNoMemory",-1)]),
        "memory_only":calc("post",[("Direct",1),("MemoryOnly",-1)]),
        "direct_softmemory_post":calc("post",[("Direct",1),("SoftMemory",-1)]),
        "memory_at_fixed_inference":calc("post",[("SoftNoMemory",1),("SoftMemory",-1)])}
    return {"run":run,"life_roots":{k:len(v) for k,v in data.items()},"summary":means,
            "registered":registered,"secondary":secondary,"root_endpoints":dict(data)}


if __name__=="__main__":
    run=sys.argv[1]
    out=STUDY/"reports"
    out.mkdir(exist_ok=True)
    result=analyze(run,"--verify" in sys.argv)
    destination = out/f"{run}_summary.json"
    if destination.exists():
        raise FileExistsError(destination)
    dump(destination,result)
    for k,v in result["registered"].items():
        print(k,{a:b for a,b in v.items() if a!="effects"})
