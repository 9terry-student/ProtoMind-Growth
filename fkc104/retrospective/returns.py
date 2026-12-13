"""Non-voting continuation of A's new return IDs and of the strict target questions.
Read only: no fit, application, counterfactual, or learning is run here.
"""
from hashlib import sha256
from time import perf_counter,process_time
from collections import Counter
from pathlib import Path
import resource,json,sys
from .switches import inspect
from ..source import ROOT
from ..archive import put_atomic

def lineage(home,z):
    s=z["seed"];src=f"{s}/A.json.gz"
    a=inspect(home/"confirmatory"/src,z["binding"]["members"][src])
    cp=a["state"];tape=cp["app_cache"]
    assert a["latest"]==z["terminal"]["A"]["state_digest"]
    o=z["outcome"];daily=a["periods"]
    when={r:int(t)for t,(left,right,_,_) in daily.items()for r in range(left,right)}
    issued=[x for x in o["overlap"]if x["new_id"]]
    rows=[]
    for event in issued:
        n=event["row"];y=event["value"];t=event["t"]
        assert tape[n][-1]==y and when[n]==t and y>=daily[str(t)][2]
        first=next(i for i,(_,_,w)in enumerate(tape)if w==y)
        later=[[when[i],i,f,x,v]for i,(f,x,v)in enumerate(tape)if i>n and y in (f,x)]
        rows.append(dict(period=t,row=n,reply=y,first=first,strict_group=event["joint"],later_input=later,
                         position=event["position"],absent_E=not event["E"]["value_present"]))
    pairs=[]
    fits={p["period"]-1:p["search"]["instrument"]["review"]
          for p in cp["inquiry"]["pages"]if p["period"]%4==1}
    for g in o["details"]["A"]["groups"]:
        if not g["joint"]:continue
        for h in g["targets"]:
            q=h["key"]
            models=[]
            for b,fit in fits.items():
                eligible=[e for e in fit["cases"]if e["key"]==q]
                if not eligible:continue
                m=eligible[0]["models"][0]
                op,value,_,tags,gain=m["E"]
                models.append(dict(cut=b,address=op,cell=value,labels=tags,base=m["baseline"],
                                   support=m["support"],gain=gain))
            pairs.append(dict(period=g["t"],j=g["j"],question=q,row=h["test"]["row"],models=models))
    raw=[r["test"]for g in o["details"]["A"]["groups"]for r in g["targets"]if r["test"]]
    tally=dict(successful=len(raw),strict_targets=sum(r["strict"]for r in raw),
               correct=sum(r["actual"]==r["sign"]for r in raw),
               majority=sum(r["actual"]==r["baseline"]for r in raw),blanket=sum(not r["actual"]for r in raw))
    return dict(seed=s,new_replies=rows,strict_observed_questions=pairs,all_followups=tally)

def main(home):
    resource.setrlimit(resource.RLIMIT_AS,(1000*1024**2,)*2)
    resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    start=perf_counter();tick=process_time()
    raw=(ROOT/"results/confirmatory_verification.json").read_bytes()
    doc=json.loads(raw);assert doc["complete"]and doc["status"]=="PASSED"
    audits=[lineage(home,z)for z in doc["lineages"]]
    x=Counter()
    for a in audits:
        x.update(a["all_followups"])
    stats=dict(nonvoting=True,verification=sha256(raw).hexdigest(),source="A only; subsequent input means a new distinct cache row, not re-access",
               lineages=audits,all_followups=dict(x))
    stats["cost"]=dict(cpu_s=process_time()-tick,wall_s=perf_counter()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    put_atomic(ROOT/"results/confirmatory_posthoc_returns.json",(json.dumps(stats,sort_keys=True)+"\n").encode())
    print(x,stats["cost"])
    for z in audits:
        print(z["seed"],z["new_replies"][:8])
if __name__=="__main__":main(Path(sys.argv[1]))
