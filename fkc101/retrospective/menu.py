"""Optional read-only diagnosis of language versus selection inside existing J menus.
Only original two-step choices generated and recorded by this actor are eligible.
An evaluator's possible proof is not a native proof or input, and is never scored.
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
    def check(parent,item):
        if process_time()-start>=150:return "CLOCK"
        variable=("V",0);f=item["outer"];g=item["inner"]
        both=(f,(g,variable))
        a,b=[V.subst(x,{0:both})for x in V.parse_key(parent)]
        if not V.orient(a,b):return "NOT_ORIENTED"
        need(max(V.size(a),V.size(b))<=11,"changed scope language")
        try:
            l,r=normalize(a),normalize(b)
            return "FALSE" if l!=r else "TRUE_FREE" if free(l) else "TRUE_CLOSED"
        except (Censored,AssertionError,RecursionError)as err:
            if isinstance(err,AssertionError)and str(err)!="independent lambda bound reached":raise
            return "UNKNOWN"
    lookup={w["root"]:w for w in record["outcome"]["details"][arm]["offers"]}
    output=[]
    for page in cp["inquiry"]["pages"]:
        t=page["period"]
        if t%4:continue
        for slot,x in enumerate(page["search"]["nested"]["menu"]):
            k=x["parent"];o=lookup[k]
            need(o["t"]==t and o["slot"]==slot and o["outcome"]["receipt"]==digest(x),"detached proposal")
            resp={a:b for a,b,c,l,r in x["positives"] if b==c}
            cells=[]
            for pos,h in enumerate(x["J"]):
                result=check(k,h)
                if not pos:
                    need(o["outer"]==h["outer"]and o["head"]==h["inner"],"changed selection")
                    if o["outcome"]["status"] in ("PROVED","REFUTED") and result not in ("CLOCK","UNKNOWN"):
                        need(result!="NOT_ORIENTED"and
                            result.startswith("TRUE")== (o["outcome"]["status"]=="PROVED"),"wrong verdict")
                cells.append([h["outer"],h["inner"],len(h["hits"]),h["count"],
                             len({resp[z]for z,i,j in h["hits"]}),h["inner_objection"]is not None,result])
            output.append(dict(seed=s,t=t,slot=slot,parent=k,selected=o["outcome"]["status"],
                               first=o["first"],docket=o["outcome"]["receipt"],cells=cells))
    need(len(output)==len(lookup),"missing menu")
    return output

if __name__=="__main__":
    start=process_time();wall=perf_counter()
    section=json.loads((ROOT/"results/confirmatory_verification.json").read_bytes())
    need(section["status"]=="PASSED"and section["complete"],"not a complete primary verdict")
    results=[u for r in section["lineages"]for u in cases(r,"J")]
    print(json.dumps(dict(policy="NONVOTING_J_MENU_ONLY",max_visits=150000,clock_cpu_s=150,records=results,
             fields=["outer","inner","positive_y","known_y","observed_answers","inner_disagrees","cell"],
             cpu_s=process_time()-start,wall_s=perf_counter()-wall,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss),
             sort_keys=True,separators=(",",":")))
