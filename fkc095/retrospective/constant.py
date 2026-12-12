"""Describe already proven choices without changing any vote.
Dates of earlier equal values are properties of the cache, not model explanations.
"""
from collections import Counter
import gzip,json,sys
from hashlib import sha256
from zipfile import ZipFile
from resource import getrusage,RUSAGE_SELF
from time import process_time,perf_counter
from fkc046.run import blob
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc070.bank import closed_values
from fkc076.retrospective.bounded_beta import Referee
from ..source import ROOT
from ..archive import put_atomic

def describe(x):
    s=x["seed"];r=ROOT/"results"/x["binding"]["name"]
    need(sha256(r.read_bytes()).hexdigest()==x["binding"]["sha256"],"raw")
    def load(m):
        file=f"{s}/{m}.json.gz"
        data=z.read(file)
        need(sha256(data).hexdigest()==x["binding"]["members"][file],"arm")
        return json.loads(gzip.decompress(data))
    with ZipFile(r)as z:u=load("U");c=load("C")
    same={k:u[k]==c[k]for k in ("periods","feedback","pairing")}
    keys=("app_cache","id_pair","actions","online_law_snapshot","online_theory","online_endo_state")
    same.update({k:u["state"][k]==c["state"][k]for k in keys})
    active=u["state"]["inquiry"]["pages"];single=c["state"]["inquiry"]["pages"]
    same["selected"]=all(a["plans"]==b["plans"] and a["trials"]==b["trials"]for a,b in zip(active,single,strict=True))
    closed=closed_values(u["state"])
    pairs={(f,a):(out,i)for i,(f,a,out)in enumerate(u["state"]["app_cache"])}
    times={r["period"]:r["rows_before"]for r in active}
    out=x["outcome"]["details"];rows=[];ever=set();count=Counter()
    count["no_directed_trial"]=sum(not p["plans"]for p in active)
    count["one_directed_trial"]=sum(len(p["plans"])==1 for p in active)
    for h in out["U"]["changes"]:
        f,a=h["pair"];y=h["answer"]
        rule=pairs.get((0,y));prior=None
        if rule and rule[1]<times[h["period"]] and rule[0]==f:
            term=("A",closed(0),closed(y))
            need(L.norm(term)==closed(f)==Referee(5000000).run(term),"wrong prior constant")
            prior=rule[1]
        k=h["key"],tuple(h["pair"])
        fresh=bool(h.get("reuse")and k not in ever)
        if h.get("reuse"):ever.add(k)
        count["lookup_or_proof"]+=1;count["prior_constant"]+=int(prior is not None)
        count["distinct_eligible_tuple"]+=int(fresh)
        rows.append({"period":h["period"],"key":h["key"],"index":h["index"],"kind":h["kind"],
                     "pair":[f,a],"answer":y,"earlier_constant_row":prior,"first_eligible":fresh})
    return {"seed":s,"comparison":same,"counts":dict(count),"events":rows}

def run(c):
    start=process_time();wall=perf_counter()
    body=json.loads((ROOT/"results"/(c+"_verification.json")).read_bytes())
    need(body["complete"] and body["status"]=="PASSED","unfinished")
    groups=[describe(x)for x in body["lineages"]]
    totals=sum((Counter(g["counts"]) for g in groups),Counter())
    matched=[g["seed"]for g in groups if all(g["comparison"].values())]
    report={"cohort":c,"purpose":"EXPLORATORY. ID identity in already recorded rows, not attributed to the model.",
            "counts":dict(totals),"matched":matched,"histories":groups,
            "cpu_s":process_time()-start,"wall_s":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    put_atomic(ROOT/"retrospective"/(c+"_constant.json"),blob(report)+b"\n")
    print(c,dict(totals),matched,report["cpu_s"])
if __name__=="__main__":run(sys.argv[1])
