"""Root-paired effects, finite cumulative curves and scoped inquiry outcomes."""
from collections import Counter
import itertools
import json
from statistics import mean

from common_csi import SPEC, STUDY, dump
import numpy as np

RUNS=STUDY/"runs"


def read(p):
    return json.loads(p.read_bytes())


def data(name):
    return [read(f) for f in sorted((RUNS/name).glob("*__*.json"))]


def pair(rows):
    if not rows:
        return {"n":0,"effects":{}}
    a=np.array(list(rows.values()))
    n=len(a); mu=float(a.mean())
    rng=np.random.default_rng(104341)
    d=rng.choice(a,(10000,n),replace=True).mean(1)
    signs=np.array(list(itertools.product((-1.,1.),repeat=n)))
    p=float(np.mean(np.abs(signs@a/n)>=abs(mu)-1e-12))
    return {"n":n,"mean":mu,"ci95":np.quantile(d,[.025,.975]).tolist(),"sign_p":p,
            "positive":int((a>1e-10).sum()),"negative":int((a<-1e-10).sum()),"effects":rows}


def holm(tests):
    trial=sorted([x for x in tests if x["n"]],key=lambda z:z["sign_p"])
    largest=0.
    for i,x in enumerate(trial):
        largest=max(largest,min(1.,(len(trial)-i)*x["sign_p"]))
        x["holm"]=largest


def linear_summary(raw,timing):
    t={(r["root"],r["shared"]):r["profiles"] for r in timing}
    out={}
    for switch in (False,True):
        group=[r for r in raw if r["shared"]==switch]
        res={"n":len(group),"arms":{}}
        for arm in group[0]["arms"]:
            records=[r["arms"][arm] for r in group]
            bill=[t[r["root"],r["shared"]][arm] for r in group]
            points=[]
            for j in range(48):
                points.append(mean(z["source_observations"]+sum(x["observations"] for x in z["tasks"][:j+1]) for z in records))
            res["arms"][arm]={"fixed_mse":{k:mean(mean(x["fixed"][k] for x in z["tasks"]) for z in records)
                                             for k in ("4","8","16")},
                "cumulative_exposure":points,"target_reach":mean(sum(not x["censored"] for x in z["tasks"]) for z in records),
                "frozen_mse_at_stop":mean(mean(x["intervention_stop_mse"] for x in z["tasks"]) for z in records),
                "source_cpu_per_life":mean(z["source_cpu_per_life"] for z in bill),
                "target_cpu_per_life":mean(z["target_cpu_per_life"] for z in bill),"memory":mean(z["retained_bytes"] for z in records)}
        res["mse_contrasts"]={a:pair({r["root"]:mean(x["fixed"]["8"]-y["fixed"]["8"] for x,y in
             zip(r["arms"][a]["tasks"],r["arms"]["BKU_SVD"]["tasks"])) for r in group})
                 for a in ("Direct","Random","PooledReplay","CovEB","MultiTask")}
        holm(res["mse_contrasts"].values())
        a=res["arms"]["BKU_SVD"]["cumulative_exposure"]
        b=res["arms"]["Direct"]["cumulative_exposure"]
        res["sustained_observation_crossing_vs_direct"]=next((j+1 for j,y in enumerate(a)
                                       if all(x<z for x,z in zip(a[j:],b[j:]))),None)
        res["rank_selection"]=[r["selection"] for r in group]
        out[str(switch)]=res
    return out


def life_summary(rows,comp):
    out={}
    res_lookup={(r["family"],r["root"]):r for r in comp}
    for f in SPEC["continuous"]["hidden_families"]:
        g=[r for r in rows if r["family"]==f]
        a={"n":len(g),"arms":{}}
        for arm in g[0]["arms"]:
            l=[r["arms"][arm] for r in g]
            b=lambda x:sum(x["cpu_categories"].values())
            ar={"lives_with_structure":sum(bool(q["witnesses"]) for q in l),
                "structure_count":sum(len(q["witnesses"]) for q in l),
                "recurrence_roots":sum(any(w["parent"] is not None for w in q["witnesses"]) for q in l),
                "kinds":dict(Counter(w["kind"] for q in l for w in q["witnesses"])),
                "prequential":mean(mean(y["mse"] for y in q["curve"]) for q in l),
                "intervention":mean(mean(y["mse"] for y in q["held"]) for q in l),
                "held_ordinary":mean(mean(y["ordinary"] for y in q["held"]) for q in l),
                "cpu":mean(b(q) for q in l),"memory_peak":mean(q["bytes"] for q in l),
                "precision":mean(q["boundaries"]["precision"] for q in l),
                "recall":mean(q["boundaries"]["recall"] for q in l),
                "retrospective_goal":mean(mean(t["transitions"] for t in q["censored_targets"]) for q in l),
                "retrospective_censored":sum(sum(v["censored"] for v in q["censored_targets"]) for q in l)}
            a["arms"][arm]=ar
        early=lambda row,arm:mean(q["mse"] for q in row["arms"][arm]["held"])
        effects={x:pair({r["root"]:early(r,x)-early(r,"Recursive") for r in g})
                 for x in ("First","Flat","Direct","CovReplay","Pooled","OracleBoundary","NoSeg")}
        holm(effects.values())
        entry=lambda r:res_lookup.get((f,r["root"]))
        q=[r for r in g if entry(r)]
        if q:
            rvs=[entry(r) for r in q]
            a["direct_resource"]={"n":len(q),"mean_cpu":mean(sum(z["cpu_categories"].values()) for z in rvs),
                                  "mean_intervention":mean(mean(x["mse"] for x in v["held"]) for v in rvs),
                                  "cpu_match":sum(abs(sum(z["cpu_categories"].values())/max(z["cpu_target"],1e-12)-1)<=.1 for z in rvs),
                                  "contrast":pair({r["root"]:mean(x["mse"] for x in entry(r)["held"])-early(r,"Recursive") for r in q})}
        a["held_effects"]=effects
        def score(r,arm,mode,view):
            return mean(x[mode]["8"][view] for x in r["causal"][arm].values())
        eligible=[r for r in g if r["arms"]["Recursive"]["witnesses"]]
        vals={}
        for control in ("Removal","Random","Destroyed","Unrelated","First"):
            for view in ("ordinary","intervention"):
                v={r["root"]:score(r,"Recursive",control,view)-score(r,"Recursive","Final",view) for r in eligible}
                vals[control+"_"+view]={"conditional":pair(v),"itt_zero":pair({r["root"]:v.get(r["root"],0.) for r in g})}
        a["final_frame_assay"]=vals
        a["final_vs_other_policy"]={arm:pair({r["root"]:score(r,arm,"Final","intervention")-score(r,"Recursive","Final","intervention")
                                               for r in g}) for arm in ("First","Flat")}
        if f=="alias":
            a["alias_evidence"]={"all_exact":all(x["alias"]["same_ordinary_history"] for x in g),
                                 "mean_held_law_mse":mean(x["alias"]["held_out_law_mse"] for x in g)}
        out[f]=a
    return out


def guard_summary(rows,birth):
    out={}
    for f in SPEC["continuous"]["hidden_families"]:
        g=[r for r in rows if r["family"]==f]
        found=[r for r in birth if r["family"]==f and r["first"]]
        cell={"n":len(g),"arms":{},"first_original":{"eligible":len(found)}}
        for arm in g[0]["arms"]:
            z=[r["arms"][arm] for r in g]
            v={r["root"]:mean(x["8"]["iso"]-x["8"]["learned"] for x in r["arms"][arm]["assay"])
                    for r in g if r["arms"][arm]["assay"]}
            cell["arms"][arm]={"accepted":sum(bool(r["commits"]) for r in z),
                 "held_intervention":mean(mean(r["held"]) for r in z),
                 "cpu":mean(sum(r["cpu"].values()) for r in z),
                 "first_conditional_vs_iso":pair(v),
                 "first_itt_vs_iso":pair({r["root"]:v.get(r["root"],0.) for r in g})}
        for opt in ("raw","iso","random"):
            v={r["root"]:mean(x["8"][opt]-x["8"]["learned"] for x in r["results"]) for r in found}
            cell["first_original"][opt]={"conditional":pair(v),"itt":pair({r["root"]:v.get(r["root"],0.)
                          for r in birth if r["family"]==f})}
        out[f]=cell
    return out


def inquiry_summary(rows):
    out={}
    for mode in sorted({r["mode"] for r in rows}):
        result={}
        for arm in sorted({r["policy"] for r in rows}):
            z=[x for x in rows if (x["mode"],x["policy"])==(mode,arm)]
            visited=[r for r in z if r.get("first_question")]
            judged=[r for r in visited if r["first_question"]["decision"]!=0]
            good=[r for r in judged if mode!="NoDifference" and r["first_question"]["decision"]*r["true_relative"]>0]
            installed=[r for r in z if r["installed"]]
            result[arm]={"n":len(z),"eligible":sum(r["eligible"] for r in z),"queried":len(visited),
                 "first_decision":len(judged),"correct_direction":len(good),"installed":len(installed),
                 "reverted_after_recurrence":sum(r["reverted"] for r in installed),
                 "first_query":mean(r["queries"] for r in z),"adequacy":mean(r["adequacy"] for r in z),
                 "total_post_source":mean(r["queries"]+r["adequacy"]+(r["revisit"]["observations"] if "revisit" in r else 0) for r in z),
                 "cpu":mean(r["cpu"] for r in z),"source":mean(r["source"] for r in z),
                 "changed_gain":mean(r["heldout_gain"] for r in installed) if installed else None,
                 "prior_regime_gain":mean(r["heldout_old_law_gain"] for r in installed) if installed else None,
                 "intervention_gain":mean(r["paired_effect_gain"] for r in installed) if installed else None,
                 "outside":max(r["outside_max_change"] for r in installed) if installed else None}
        out[mode]=result
    return out


if __name__=="__main__":
    raw=data("csiRep001")
    out={"linear":linear_summary(read(RUNS/"csiLinearRep001/raw.json"),read(RUNS/"csiTiming004/raw.json")),
         "lives":life_summary(raw,read(RUNS/"csiResource005/raw.json")),
         "guard":guard_summary(data("csiGuard003"),read(RUNS/"csiGuard003/birth_replay.json")),
         "inquiry":inquiry_summary(read(RUNS/"csiInquiry002R/raw.json")),
         "counts":{"calibration":len(data("csiCal001")),"exploration":len(data("csiExplore001")),
                   "independent_operational":len(raw),"guard":len(data("csiGuard003"))}}
    dump(STUDY/"reports/summary_csi.json",out)
