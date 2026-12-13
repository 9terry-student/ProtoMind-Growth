"""Produce nonvoting, checked reporting tables from the five locked reports."""
from collections import Counter, defaultdict
from resource import setrlimit,RLIMIT_AS,RLIMIT_CPU,getrusage,RUSAGE_SELF
from time import process_time,perf_counter
from ..source import ROOT,ARMS,schedule
import json
from ..pack import canon
import sys

def forecast(rows):
    score={}
    for model in ("E","B","base"):
        t=Counter((x[model],x["actual"]) for x in rows)
        score[model]={"correct":t[0,0]+t[1,1],"wrong":t[0,1]+t[1,0],"true_positive":t[1,1],
            "true_negative":t[0,0],"false_positive":t[1,0],"false_negative":t[0,1]}
    return dict(n=len(rows),actual_positive=sum(x["actual"] for x in rows),model=score)

def main():
    setrlimit(RLIMIT_AS,(1000*1024**2,)*2)
    setrlimit(RLIMIT_CPU,(180,182))
    tic=process_time();w=perf_counter()
    c="confirmatory";p=schedule(c);b=p["boundary"]
    folder=ROOT/"results"
    def doc(name):return json.loads((folder/(c+"_"+name+".json")).read_bytes())
    j=doc("verification");resources=doc("resource_and_scope");costs=doc("observed_cost")
    assert j["complete"] and j["status"]=="PASSED" and len(j["lineages"])==5
    histories=[];allrows=defaultdict(list)
    vote=defaultdict(list)
    extras=Counter()
    for h in j["lineages"]:
        s=h["seed"];o=h["outcome"];d=o["details"];e=d["E"]
        for name,cast in o["votes"].items():
            if cast:vote[name].append(s)
        by={m:v["observed"] for m,v in d.items()}
        shared=[v for v in by["E"] if v["cut"]==b]
        assert [v for v in by["B"] if v["cut"]==b]==shared
        strict=[v for v in shared if v["strict"]]
        allrows["common"].extend(strict);allrows["common_all"].extend(shared)
        exact=forecast(strict)
        assert e["common"]["n"]==exact["n"] and e["common"]["correct"]=={i:k["correct"]for i,k in exact["model"].items()}
        for m in ("E","B"):
            tests=[v for v in by[m] if v["cut"]!=b and v["strict"]]
            allrows[m+"_post"].extend(tests)
        flags=Counter()
        for result in e["review"]:
            if result["strict"]:
                flags["strict_miss"]+=1
                for k in ("trained","corrected","pivotal"):flags[k]+=int(result[k])
                if result["pivotal"]:flags["pivot_uniform"]+=int(len(set(result["post_condition"][3]))==1)
        linked=[x for x in e["physical_roles"] if x["marginal"]]
        flags["marginal"]=len(linked)
        flags["marginal_later"]=sum(bool(x["online"] or x["later"]) for x in linked)
        flags["marginal_held_at_end"]=sum(p["periods"] in x["active"] for x in linked)
        flags["different_sign_literals"]=sum(0<x["count_match"]<x["n"] for x in e["common"]["questions"])
        flags["signed_successes"]=sum(x["discriminates"] for x in e["common"]["questions"])
        flags["literals"]=len(e["common"]["questions"])
        for k in ("directed_win","directed_loss","count_disagreement","reverse_advantage"):
            flags[k]=int(e["common"][k])
        assert bool(flags["pivotal"])==o["votes"]["review"] and bool(flags["signed_successes"])==o["votes"]["prediction"]
        fork=o["first_fork"]
        if fork:
            flags["first_fork"]+=1
            flags["set_change"]+=int(fork["different_set"])
            for m in ("E","B"):
                u=[x for x in fork["measured"][m] if x["strict"]and x["forecast"]!=x["alternative"]and x["forecast"]!=x["baseline"]]
                flags[m+"_steering"]+=len(u)
                flags[m+"_steering_correct"]+=sum(x["forecast"]==x["actual"]for x in u)
        assert bool(flags["E_steering"])==o["votes"]["steering"]
        extras.update(flags)
        histories.append(dict(seed=s,shared_all=forecast(shared),strict=exact,details=dict(flags),
             common_versus_other=[dict(question=z["key"],n=z["n"],yes=z["count_match"],score=z["correct"],
                                        rows=z["rows"]) for z in e["common"]["questions"]],
             votes=o["votes"],fork=None if not fork else fork["t"]))
    assert [x["seed"]for x in histories]==p["seeds"]
    for k,n in j["thresholds"].items():
        assert n==2 and j["votes"][k]==vote[k] and j["decisions"][k]==("SUPPORTED"if len(vote[k])>=n else "NOT_SUPPORTED")
    for m in ARMS:assert resources["arm_totals"][m]["restores"]==20
    result=dict(phase=103,scope="Descriptive counts and confusion tables, not new votes or independent trials.",
                histories=histories,all_rows={n:forecast(r)for n,r in allrows.items()},additional=dict(extras),
                measurements=j["counts"],labels=j["selected"],verdicts=j["decisions"],votes=j["votes"],
                diagnostic_cost=dict(cpu_s=process_time()-tic,wall_s=perf_counter()-w,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss),
                arm_costs=resources["arm_totals"],observed_units=costs["summary"])
    with (ROOT/"retrospective/overview.json").open("xb")as f:f.write(canon(result))
    print(json.dumps({k:v for k,v in result.items()if k in ("all_rows","additional","verdicts","votes")},sort_keys=True))
if __name__=="__main__":main()
