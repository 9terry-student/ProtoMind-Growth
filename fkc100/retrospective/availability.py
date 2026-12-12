"""Optional availability audit for the actor's own menus; no new input or trial.

For every already stored choice, ask a finite oracle question: was any legal
one-head hypothesis true? This is not a policy score, and it cannot retroactively
qualify a primary case. Failure to normalize leaves an interval.
"""
from functools import lru_cache
from pathlib import Path
import gzip,json,sys
from zipfile import ZipFile
from time import perf_counter,process_time
from hashlib import sha256
from resource import getrusage,RUSAGE_SELF
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc076.retrospective.bounded_beta import Censored,Referee
from ..source import ROOT

def free(t):
    if t[0]=="F":return True
    if t[0]=="A":return free(t[1])or free(t[2])
    return t[0]=="L"and free(t[1])

def cases(record,arm):
    s=record["seed"];seal=record["binding"];key=f"{s}/{arm}.json.gz"
    path=ROOT/"results"/seal["name"]
    with ZipFile(path)as z:data=z.read(key)
    need(sha256(data).hexdigest()==seal["members"][key],"capsule mismatch")
    doc=json.loads(gzip.decompress(data));cp=doc["state"]
    need(doc["latest"]==record["terminal"][arm]["state_digest"],"endpoint disagreement")
    tools=L.tool_terms(cp,cp["online_theory"]["teids"])
    def normalize(x):
        ref=Referee(150000)
        term=L.lower(V.J(x),tools)
        z=ref.full(term)
        need(z==L.norm(term),"independent mismatch")
        return z
    @lru_cache(None)
    def test(k,h):
        lhs,rhs=V.parse_key(k)
        expr=[V.subst(t,{0:(h,("V",0))})for t in (lhs,rhs)]
        rep=V.orient(*expr)
        if not rep:return {"result":"NOT_ORIENTED"}
        a,b,n=rep
        need(n==1 and max(map(V.size,[a,b]))<=11,"unexpected expression")
        try:
            x,y=normalize(a),normalize(b)
            return dict(result="FALSE"if x!=y else "TRUE",key=V.key(a,b),
                        free=free(x)if x==y else None)
        except (Censored,AssertionError,RecursionError)as er:
            if isinstance(er,AssertionError)and str(er)!="independent lambda bound reached":raise
            return dict(result="UNKNOWN",key=V.key(a,b),why=type(er).__name__)
    lookup={w["parent"]:w for w in record["outcome"]["details"][arm]["offers"]}
    output=[]
    for page in cp["inquiry"]["pages"]:
        t=page["period"]
        if t%4:continue
        for slot,x in enumerate(page["search"]["ranges"]["menu"]):
            k=x["parent"];o=lookup[k]
            need(o["t"]==t and o["outcome"]["receipt"]==digest(x),"detached proposal")
            resp={a:b for a,b,c,l,r in x["positives"] if b==c}
            table=[]
            for h in x["menu"]:
                i=h["head"];ordered=test(k,i)
                if i==o["head"] and o["outcome"]["status"]in ("PROVED","REFUTED"):
                    need(ordered["key"]==o["child"] and (ordered["result"]=="UNKNOWN"or
                         (ordered["result"]=="TRUE")== (o["outcome"]["status"]=="PROVED")),
                         "conflicting verdict")
                table.append(dict(head=i,covered=len(h["joint"]),observed_outputs=h["distinct_outputs"],
                                  answers=len({resp[q]for q,idx in h["joint"]}),**ordered))
            output.append(dict(seed=s,arm=arm,t=t,slot=slot,parent=k,selected=o["head"],
                R=x["choices"]["R"],B=x["choices"]["B"],outcome=o["outcome"]["status"],
                first=o["first"],docket=o["outcome"]["receipt"],alternatives=table))
    need(len(output)==len(lookup),"missing menu")
    return output

if __name__=="__main__":
    start=process_time();wall=perf_counter()
    section=json.loads((ROOT/"results/confirmatory_verification.json").read_bytes())
    need(section["status"]=="PASSED"and section["complete"],"not a complete primary verdict")
    results=[u for r in section["lineages"]for a in ("R","B")for u in cases(r,a)]
    print(json.dumps(dict(policy="NONVOTING_ACTOR_MENU_ONLY",max_visits=150000,records=results,
             cpu_s=process_time()-start,wall_s=perf_counter()-wall,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss),
             sort_keys=True,separators=(",",":")))
