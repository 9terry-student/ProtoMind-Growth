"""Exploratory only. Inspect how a fixed-answer hypothesis became an input-sensitive law.
Identification of this case was post hoc. Raw observations and primary votes stay separate.
"""
from collections import Counter
from hashlib import sha256
from time import perf_counter,process_time
from resource import getrusage,RUSAGE_SELF
from pathlib import Path
from zipfile import ZipFile
import gzip,json,sys
from fkc045 import verify as V
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need,raw,kpair
from fkc053 import lambda_check as L
from fkc076.retrospective.bounded_beta import Referee
from fkc083.reach import Closure,decide,full_check
from fkc096.source import ROOT
from fkc096.archive import put_atomic

def inspect():
    seed=92123;c="confirmatory";s=str(seed)
    first="((0,(22,21)),v0)==(27,(22,21))";lift="((0,(22,v0)),v1)==(27,(22,v0))"
    original=next(b for b in json.loads((ROOT/"results"/"confirmatory_archive_receipts.json").read_bytes())
                  if b["seeds"]==[seed])
    a,b=[ROOT/"results"/original[n]for n in ("name","proof")]
    need(sha256(a.read_bytes()).hexdigest()==original["sha256"] and
         sha256(b.read_bytes()).hexdigest()==original["proof_sha256"],"provenance")
    found={};status={}
    with ZipFile(b)as proof,ZipFile(a)as rawzip:
        report=json.loads(proof.read(f"{c}-reports/{s}.json"))
        for m in "NTU":
            u=rawzip.read(f"{seed}/{m}.json.gz");z=proof.read(f"{c}-replay/{s}/{m}.json")
            need(sha256(u).hexdigest()==original["members"][f"{seed}/{m}.json.gz"] and
                 sha256(z).hexdigest()==report["replay_binding"][m]["summary"],"stale member")
            d=json.loads(gzip.decompress(u));y=d["state"];summary=json.loads(z)
            found[m]=[[h["period"],j,x["child"]]for h in y["joint_review"]["pages"]
                      for j,x in enumerate(h["receipts"]) if x["child"]in (first,lift)]
            if m=="T":doc=d;cp=y;replay=summary
            status[m]={}
            for t in (96,108):
                snap=summary["snapshots"][str(t//4-1)]
                machine=Closure([raw(r)for r in snap["laws"]],4096,80)
                u=decide(machine,lift);full_check(u,lift,machine.other)
                status[m][str(t)]=u
    need(found=={"N":[],"U":[],"T":[[112,1,first],[112,32,lift]]},"different history")
    rev=cp["joint_review"]["pages"][-1];evt=rev["receipts"]
    need(evt[32]["source"]=="iter_lift" and evt[32]["parents"]==[first] and lift in rev["held"][0],
         "not retained generalization")
    children=[];prev=set()
    for g in cp["joint_review"]["pages"]:
        for i,q in enumerate(g["receipts"]):
            if g["period"]==112 and i>32 and lift in q["parents"]and q["child"]not in prev:
                children.append({"ordinal":i,"receipt":q,"active":q["child"]in rev["held"][0]})
            prev.add(q["child"])
    need(len(children)==10 and all(x["active"] for x in children),"lost joint history")
    rows=[]
    trace={x["row"]:x for x in report["outcome"]["details"]["T"]["trials"]}
    roles=evt[1]["typed"]["threshold_roles"];reduced=set()
    for x in replay["selection"]["execution"]:
        q=x["plan"]
        if q["proposal"]!=first:continue
        r=x["row"];item=replay["query_ground"]["112"][str(r)]
        need(item["count"]==1 and item["first"] and x["status"]==x["independent"]=="AGREEMENT" and
             x["changed"] and q["source"]==evt[1]["source"] and q["threshold"]==3,"question identity")
        hit=[j for j,(_,terms)in enumerate(roles)if item["key"]in terms]
        need(len(hit)==1 and item["key"]==kpair(q["ground"]),"support mismatch")
        reduced.update(hit)
        rows.append(dict(period=x["period"],row=r,assignment=q["assignment"],return_eid=x["application"][2],
                         ground=item["key"],position=hit[0],strict=trace[r].get("strict_new_test",False)))
    need(len(rows)==len(reduced)==4 and len(roles)==6 and len(roles)-len(reduced)<3,"joint threshold")
    ids=cp["online_theory"]["teids"];tools=L.tool_terms(cp,ids)
    def normal(t):
        a=L.lower(t,tools);u=L.norm(a);v=Referee(5000000).full(a)
        need(u==v,"two interpretations")
        return u
    table={(x,y):(i,z)for i,(x,y,z)in enumerate(cp["app_cache"])}
    cut=doc["periods"]["97"][0]
    def stored(t):
        if isinstance(t,int):return ids[t],[]
        u,a=stored(t[0]);v,b=stored(t[1])
        i,out=table[u,v];need(i<cut and out is not None,"not previously observed")
        need(L.tool_terms(cp,[out])[0]==normal(t),"incorrect stored answer")
        return out,a+b+[i]
    counter=list(map(stored,[((0,0),1),(27,0)]))
    different=list(map(stored,[(27,(22,4)),(27,(22,5))]))
    need(counter[0][0]!=counter[1][0] and different[0][0]!=different[1][0],"uninformative witness")
    x=("V",0);y=("V",1)
    nf=normal(((0,(22,x)),y))
    need(nf==normal((27,(22,x)))==normal((x,(22,x))),"unexpected denotation")
    # A failed attempt to normalize this particular closed instance was not evidence against open equality.
    bad=False
    try:L.norm(L.lower(((0,(22,0)),1),tools))
    except (RecursionError,AssertionError):bad=True
    return {"seed":seed,"scope":"post hoc; no vote, no deletion, no claim of a universal absence or termination",
            "history":found,"active_prior_controls":status,"records":rows,"support":roles,
            "joint_marginal":True,"formation":evt[32],"children":children,
            "definitions":{str(t):normal(t)for t in (0,22,27)},"open_normal_form":nf,
            "broader_counterexample":counter,"two_values":different,"unresolved_extra_closed_attempt":bad}

def run(dest):
    cpu=process_time();wall=perf_counter();d=inspect()
    d.update(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    put_atomic(dest/"contrast_case.json",blob(d)+b"\n")
    print(d["records"],d["two_values"],{k:[(t,v["status"])for t,v in m.items()]for k,m in d["active_prior_controls"].items()})
if __name__=="__main__":run(Path(sys.argv[1]))
