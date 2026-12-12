"""Nonvoting follow-up: did the selected two-law ambiguity also hold under other actual knowledge?"""
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc075.retrospective.lazy_sk import Machine,Bound
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc088.sampling import symbols
from fkc089.decoder import decode,compact
from fkc089.cross import proof
from fkc089.retrospective.self_application import compare
from fkc090.run import plan_for
from fkc090.source import ROOT,operational
from fkc090.index import read
from fkc090.future import sealed_bank
from fkc090.independent import pure
from fkc090.self_theory import I,TT

# The one shape actually present in all positive historical cases.
TARGET=("L",("A",("B",0),I))
MODELS=[TARGET,L.norm(("A",L.K,I)),("L",("A",("B",0),TT))]


def investigate(p,r):
    seed=r["seed"];cp=operational(p,seed)[0]["final_checkpoint"]
    ids=r["tool_eids"];hidden=L.tool_terms(cp,ids);oracle=Machine(cp,ids)
    old=read(p,seed)["proofs"];n=len(ids);active=set(r["active_red"]+r["balanced"])
    tests=r["self"]["tests"];need(all(t["status"]=="IDENTIFIED" and list(map(pure,t["values"]))==MODELS for t in tests),"unanticipated type")
    names=[j for j,x in enumerate(hidden) if x==TARGET];data=[]
    for f in names:
        need(oracle.normal(f,budget=25000)==TARGET,"wrong actual name")
        rows=[t for t in tests if t["f"]==f];a,b=rows[0]["pair"] if rows else (None,None)
        excluded={k[1] for k in [a,b] if k}
        end=max(a[0],b[0]) if rows else None
        earlier={k for k,v in old.items() if end is not None and v[0]<end}
        def corroborate(k):
            terms=V.parse_key(k)
            v=[oracle.normal(t,budget=25000) for t in terms]
            need(v[0]==v[1] and v==[L.norm(L.lower(t,hidden)) for t in terms],"false earlier key")
        def other(source):
            keys=source-excluded
            values,d=decode(keys,n,100000)
            need(values==proof(keys,n,d)[0],"different blind reconstruction")
            if f not in values:return None
            need(values[f]==TARGET,"different inferred name")
            steps={t[0]:t for t in d["warrants"]}
            todo=[str(f)];used={}
            while todo:
                h=todo.pop()
                if h in used:continue
                z=steps[h];k=z[2];todo.extend(z[5])
                if k=="COMPOSE":time=0
                else:
                    need(k in keys,"missing reconstruction warrant");time=old[k][0];corroborate(k)
                used[h]=[time,z]
            return {"by":max(t[0] for t in used.values()),"warrants":sorted(used.values(),key=lambda t:t[1][1])}
        earliest=[]
        for w in MODELS[1:]:
            example=None
            for k in sorted(earlier-excluded,key=lambda k:(old[k][0],len(k),k)):
                if f not in symbols(V.parse_key(k)):continue
                if compare(k,f,w,hidden)!="FALSE":continue
                corroborate(k);example=[old[k][0],k];break
            earliest.append(example)
        data.append({"name":f,"self_pair_complete":end,"separate_laws_before_completion":earliest,
                     "active_without_selected":other(active),"earlier_without_selected":other(earlier) if end else None,
                     "all_earlier_count":len(earlier-excluded)})
    return {"seed":seed,"target":compact(TARGET),"selected":[t["f"] for t in tests],"data":data}


if __name__=="__main__":
    p=plan_for("confirmatory");records=[]
    for rec in sealed_bank(p)["results"]:
        row=investigate(p,rec);records.append(row)
        print(row["seed"],[(r["name"],r["self_pair_complete"],r["separate_laws_before_completion"],
              (r["active_without_selected"] or {}).get("by"),(r["earlier_without_selected"] or {}).get("by")) for r in row["data"]],flush=True)
    write(ROOT/"results"/"posthoc_alternative_accounts.json",records)
