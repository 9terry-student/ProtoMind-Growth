"""Test the localized scope fix, code-meaning transport, and inadmissible supplies."""
from copy import deepcopy
import argparse
from pathlib import Path

from fkc046.run import blob
from fkc053 import lambda_check as L
from fkc053.verify import need,kpair
from .review import component
from .run import plan_for
from .source import operational
from .transfer import augment,mapped_pair,structural_map


def controls():
    o={}
    def reject(k,f,text):
        try:f()
        except ValueError as e:need(text in str(e),"wrong validation cause "+str(e))
        else:raise ValueError("incorrectly accepted "+k)
        o[k]="REJECTED"
    need(component(set(),["old"],{"old"},{"old"})==[],"isolated root still queued")
    truth={("new",("old",))}
    need(component(truth,["old"],{"old","new"},{"old","new"})==["new","old"],"actual relation lost")
    o["isolated_root_only_repair"]="PASSED"
    need(mapped_pair([7,["V",0]],["V",0],{})[0] is None, "used identical numeric index without exact meaning")
    o["absent_tool_not_fabricated"]="PASSED"
    p=plan_for("pilot");d,_=operational(p,p["seeds"][0]);r,_=operational(p,p["seeds"][1])
    d,r=d["final_checkpoint"],r["final_checkpoint"]
    ds,rs=d["online_theory"]["teids"],r["online_theory"]["teids"]
    Ld,Lr=L.tool_terms(d,ds),L.tool_terms(r,rs)
    i,j=next((i,j) for i,a in enumerate(Ld) for j,b in enumerate(Lr) if a!=b)
    bad=deepcopy(d)
    bad["id_key"][ds[i]]=r["id_key"][rs[j]]
    # Equal keys inside a recipient are equivalent and earliest matching is deterministic;
    # choose a differently-meaning key while leaving the independently decoded donor DAG unchanged.
    reject("fake_key_correspondence",lambda:structural_map(bad,ds,r,rs),"not extensional")
    row={"lhs":[0,["V",0]],"rhs":["V",0]}
    k=kpair([row["lhs"],row["rhs"]])
    obs={"red":[row],"bal":[],"kw":{"delta_processed_keys":[]},"tools":[0]}
    reject("duplicate_current_supply",lambda:augment(obs,{k:row}),"duplicates actual")
    return o


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    out=controls()
    with a.output.open("xb") as f:f.write(blob(out)+b"\n")
    print(out,flush=True)
