"""Root-paired comparisons and evidence/report aggregation."""
import itertools
import json
from statistics import mean
from common_bku import STUDY, SPEC, dump
import numpy as np

RUNS=STUDY/"runs"


def get(file):
    return json.loads(file.read_bytes())


def records(name):
    return [get(x) for x in sorted((RUNS/name).glob("*__*.json"))]


def pair(d):
    if not d:
        return {"n":0,"roots":{}}
    z=np.asarray(list(d.values()),dtype=float)
    n=len(z)
    m=float(z.mean())
    a=np.random.default_rng(130033).choice(z,(10000,n),replace=True).mean(1)
    signs=np.array(list(itertools.product((-1,1),repeat=n)))
    return {"n":n,"mean":m,"median":float(np.median(z)),
            "sign_p":float(np.mean(np.abs(signs@z/n)>=abs(m)-1e-12)),
            "win":int((z>1e-10).sum()),"loss":int((z< -1e-10).sum()),
            "ci95":np.quantile(a,[.025,.975]).tolist(),"roots":d}


def holm(rows):
    ordered=sorted([r for r in rows if r["n"]],key=lambda r:r["sign_p"])
    p=0.
    for i,x in enumerate(ordered):
        p=max(p,min(1.,(len(ordered)-i)*x["sign_p"]))
        x["holm"]=p


def avg(z,view):
    return mean(r[view]["nll"] for r in z["curve"][1:9])


def loss(r):
    return mean(x["heldout"]["nll"] for x in r["curve"])


def mean_fields(rows):
    return {k:mean(row.get(k,0.) for row in rows) for k in sorted(set().union(*rows))}


def family_life(rs):
    arms={}
    for arm in rs[0]["arms"]:
        rec=[r["arms"][arm] for r in rs]
        scores=[z["learning_certificate"] for z in rec if z["learning_certificate"] is not None]
        life={"nll":mean(loss(z) for z in rec),"cpu":mean(z["resources"]["cpu"] for z in rec),
            "exposure":mean(z["curve"][-1]["exposure"] for z in rec),
            "trials":mean(z["resources"]["trial_updates"] for z in rec),
            "cert_roots":sum(any(not x["meta"].get("learning_only") for x in z["revisions"]) for z in rec),
            "certifications":sum(len(z["revisions"]) for z in rec),
            "naturally_parented":sum(sum(x["parent"] is not None for x in z["revisions"]) for z in rec),
            "learning_pass":sum(c["passed"] for c in scores),
            "eligible_learning_attempt":len(scores)+sum(z["learning_censored"] for z in rec),
            "learning_completed":len(scores),
            "learning_max_wealth":max([max(max(t["wealth"]) for t in c["curve"]) for c in scores],default=None),
            "costs":mean_fields([z["costs"] for z in rec]),
            "fates":mean_fields([z["candidate_fates"] for z in rec]),
            "resources":mean_fields([z["resources"] for z in rec]),
            "action_effect_mse":[mean(z["action_effect_mse"][j] for z in rec)
                                 for j in range(len(rec[0]["action_effect_mse"]))],
            "budget_trajectory":[{"nll":mean(z["curve"][j]["heldout"]["nll"] for z in rec),
                      "exposure":mean(z["curve"][j]["exposure"] for z in rec),"cpu":mean(z["curve"][j]["cpu"] for z in rec)}
                      for j in range(len(rec[0]["curve"]))]}
        if rec[0]["restricted"]:
            life["restricted"]=[]
            for i in range(6):
                x=[z["restricted"][i] for z in rec if z["restricted"][i]["available"]]
                life["restricted"].append({"blocks":mean(v["blocks"] for v in x),"reached":sum(not v["censored"] for v in x),
                   "exposure":mean(v["exposure"] for v in x),"cpu":mean(v["cpu"] for v in x)} if x else None)
        arms[arm]=life
    if "Window32Exp" not in arms:
        return {"n":len(rs),"arms":arms}
    def eff(x,y):
        return pair({r["root"]:loss(r["arms"][x])-loss(r["arms"][y]) for r in rs})
    e={k:eff(x,y) for k,x,y in (("backbone","GRU20","Window32"),("gru_knowledge","GRU20","GRU20Full"),
                    ("window_knowledge","Window32","Window32Full"),("BKU_vs_Exp","Window32Exp","Window32BKU"),
                    ("BKU_vs_CPU","Window32CPU","Window32BKU"))}
    e["interaction"]=pair({r["root"]:e["window_knowledge"]["roots"][r["root"]]-e["gru_knowledge"]["roots"][r["root"]] for r in rs})
    holm(list(e.values()))
    find={}
    for arm in ("Window32Probe","Window32Keep","Window32None","Window32Random","Window32BKU"):
        k=arms["Window32Full"]
        v=arms[arm]
        find[arm]={"trial_reduction":1-v["trials"]/k["trials"] if k["trials"] else None,
                   "cpu_reduction":1-v["cpu"]/k["cpu"],"full_minus_nll":eff("Window32Full",arm)}
    nmatch=sum(abs(r["arms"]["Window32CPU"]["resources"]["cpu"]/max(r["arms"]["Window32BKU"]["resources"]["cpu"],1e-12)-1)<=.1 for r in rs)
    exact=all(all(x["exposure"]==y["exposure"] for x,y in zip(r["arms"]["Window32Exp"]["curve"],r["arms"]["Window32BKU"]["curve"])) for r in rs)
    strong=arms["Window32Exp"]["budget_trajectory"]
    bku=arms["Window32BKU"]["budget_trajectory"]
    crossings=[j for j in range(21,132,22) if bku[j]["cpu"]<=strong[j]["cpu"] and
               bku[j]["nll"]<=strong[j]["nll"]-.025]
    elig=[r for r in rs if r["notes"].get("expired")]
    c={"eligible":len(elig),"n":len(rs)}
    if elig:
        def benefit(r,other,view):
            a=r["notes"]["expired"]["fresh_child"]["arms"]
            return avg(a[other],view)-avg(a["Real"],view)
        c["useful_roots"]=[r["root"] for r in elig if all(benefit(r,x,"common_real")>=.025 for x in ("Blocked","Random","Permuted"))]
        for label in ("birth_prediction_gain","late_prediction_gain"):
            c[label]=mean(r["notes"]["expired"][label] for r in elig)
        c["contrasts"]={x:{v:pair({r["root"]:benefit(r,x,v) for r in elig}) for v in ("native","common_real","common_blocked")}
                        for x in ("Blocked","Random","Permuted")}
    return {"n":len(rs),"arms":arms,"effects":e,"selection_comparison":find,"yoked_experience_exact":exact,
            "cpu_tolerance_n":nmatch,"observed_payback_phases":crossings,"expired":c}


def utility(rows):
    out={}
    for f in SPEC["families"]:
        rr=[r for r in rows if r["family"]==f]
        out[f]={}
        for context in ("source","related2","changed"):
            d={}
            for kind in ("state","window"):
                br=lambda r:r["assays"][context][kind]["arms"]
                d[kind]={a:{v:pair({r["root"]:avg(br(r)[a],v)-avg(br(r)["Real"],v) for r in rr})
                             for v in ("common_real","native","common_blocked")}
                         for a in ("Blocked","Random","Permuted","Standardized","Residualized","Unrelated","WarmExposure","Restored")}
                holm([d[kind][a]["common_real"] for a in ("Blocked","Random","Permuted")])
            out[f][context]=d
    return out


def summarize_inquiry(rows,regional=False):
    o={}
    for mode in sorted({r["mode"] for r in rows}):
        o[mode]={}
        for arm in sorted({r["policy"] for r in rows}):
            z=[r for r in rows if r["mode"]==mode and r["policy"]==arm]
            if regional:
                stats={"relative_yes":sum(x["relative_decision"]==1 for x in z),"installed":sum(x["installed"] for x in z),
                  "useful_installed":sum(x["installed"] and x["independent_new_gain"]>=.01 and x["outside_gain"]>=-.005 for x in z),
                  "restricted_stop":mean(x["stop"] or 512 for x in z)}
                for k in ("independent_new_gain","independent_old_gain","outside_gain","effect_gain","absolute_upper","cpu"):
                    stats[k]=mean(x[k] for x in z)
            else:
                q=[x["questions"][0] for x in z]
                adj=[x["regional_proposal"] for r in z for x in r["questions"] if "regional_proposal" in x]
                stats={"first_decisions":sum(x["decision"]!=0 for x in q),
                  "correct_relative":sum(x["decision"]!=0 and x["decision"]*x["truth"]>0 for x in q),
                  "restricted_stop":mean(x["stop"] or 384 for x in q),
                  "cpu":mean(x["process_cpu"] for x in z),"followup":len(adj),"installed":sum(x["installed"] for x in adj)}
            o[mode][arm]=stats|{"n":len(z)}
    return o


def principles(rows):
    out={}
    for b in (True,False):
        z=[x for x in rows if x["shared"]==b]
        ds={"ranks":[x["chosen_rank"] for x in z],"curves":{}}
        for budget in ("4","8","16"):
            ds["curves"][budget]={}
            for y in ("intervention","new"):
                ds["curves"][budget][y]={a:pair({x["root"]:mean(t[a][y]-t["Shared"][y] for t in x["target_curves"][budget])
                          for x in z}) for a in ("Raw","Random","Prior")}
        out[str(b)]=ds
    return out


def historical(rows):
    out={}
    for task in sorted({r["task"] for r in rows}):
        group=[r for r in rows if r["task"]==task]
        out[task]={v:{a:pair({r["root"]:mean(y["native"]-x["native"] for x,y in zip(r["native"][v]["Real"],r["native"][v][a]))
                     for r in group if a in r["native"][v]}) for a in
                     ("Blocked","Random","Permuted","Standardized","Residualized","Descendant")} for v in ("anchored","scratch")}
    return out


if __name__=="__main__":
    raw={s:records(s) for s in ("bkuCal001","bkuExplore001","bkuRep001","bkuNull001","utility001")}
    summary={"run_rows":{k:len(v) for k,v in raw.items()},"replication":{}}
    for f in SPEC["families"]:
        summary["replication"][f]=family_life([r for r in raw["bkuRep001"] if r["family"]==f])
    summary["negative"]={f:family_life([r for r in raw["bkuNull001"] if r["family"]==f]) for f in
                         sorted({r["family"] for r in raw["bkuNull001"]})}
    summary["utility"]=utility(raw["utility001"])
    summary["stress"]=get(RUNS/"inquiry001/stress.json")
    summary["inquiry"]=summarize_inquiry(get(RUNS/"inquiry001/raw.json"))
    summary["regional"]=summarize_inquiry(get(RUNS/"inquiryRegional002/raw.json"),True)
    summary["principle"]=principles(get(RUNS/"principle001/raw.json"))
    summary["archived_harm"]=historical(get(RUNS/"diagnostic003/harm.json"))
    summary["selector"]=get(RUNS/"diagnostic003/oracle.json")
    dump(STUDY/"reports/summary_bku.json",summary)
