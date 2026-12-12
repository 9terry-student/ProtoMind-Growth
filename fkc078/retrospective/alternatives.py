"""Post-registration diagnostic: did another complete proof survive or appear only after omission?"""
from collections import Counter
import argparse,gzip,json
from pathlib import Path
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import kpair,need
from fkc054.run import checksum
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc078 import index
from fkc078.choice import get
from fkc078.run import plan_for
from fkc078.source import ROOT,operational


def evidence(p,s,folder):
    c=p["cohort"];cfg=get(p,s);f=ROOT/"results"/f"{c}_{s}_contrasts.json"
    report=json.loads(f.read_bytes());zipfile=folder/report["archive"]["name"]
    need(checksum(zipfile)==report["archive"]["sha256"],"different controlled responses")
    proofs=index.read(p,s)["proofs"];q,h=operational(p,s);cp=q["final_checkpoint"]
    a=Algebra(p,cp,cp);baselines={};rows=[];aliases=[]
    with ZipFile(zipfile) as pack:
        for arm in cfg["conditions"]:
            label=arm["label"]
            if not label.startswith("minus_") and label!="baseline":continue
            ev=json.loads(gzip.decompress(pack.read(str(s)+"/"+label+".json.gz")))
            stored=report["runs"][label]
            need(ev["binding"]["omitted"]==arm["omitted"] and digest(ev["output"])==stored["output_digest"],"wrong condition")
            events={x["key"]:x for x in ev["output"]["events"]}
            for target,grade in zip(cfg["ordered_targets"],stored["targets"],strict=True):
                t=target["key"];need(t==grade["key"],"incorrect target")
                if label!="baseline" and arm["omitted"] not in (target["old_key"],target["new_key"]):continue
                direct=[]
                for key in grade["equivalent_unary_keys"]:
                    actual=events[key];parents=[kpair(x) for x in actual["evidence"].get("parent_laws",[])]
                    need(arm["omitted"] not in parents,"deleted premise used")
                    rec={"key":key,"source":actual["source"],"ordinal":actual["ordinal"],"roles":parents,
                         "origins":[proofs.get(u) for u in parents]}
                    if label!="baseline":
                        rec.update(already_returned=key in baselines[t],
                                   same_parents_as_baseline=baselines[t].get(key)==parents)
                    direct.append(rec)
                if label=="baseline":baselines[t]={z["key"]:z["roles"] for z in direct}
                rows.append({"target_ordinal":target["ordinal"],"key":t,"condition":label,"status":grade["status"],"direct":direct})
                if label=="baseline" or not direct:continue
                for z in direct:
                    y=("V",1)
                    for parent in z["roles"]:
                        l,r=V.parse_key(parent)
                        for m,n in ((l,r),(r,l)):
                            if m!=((X,y),y) or not V.is_app(n) or n[1]!=y or not V.is_app(n[0]) or n[0][1]!=X:continue
                            w=n[0][0]
                            if type(w) is not int:continue
                            left,right=V.parse_key(target["old_key"])
                            if not V.is_app(left) or left[1]!=X or not V.is_app(left[0]) or left[0][1]!=X:continue
                            d=left[0][0]
                            if type(d) is not int:continue
                            v=a.symbol(((w,d),X));u=a.symbol(right)
                            if v is not None and u==v:
                                aliases.append({"target":target["ordinal"],"condition":label,"survivor":z["key"],
                                                "alternative_parent":parent,"earliest":proofs[parent],"W":w,"D":d,
                                                "old_rhs":V.J(right),"same_form":u})
    return {"seed":s,"status":"POST_HOC_SURVIVORS","source":h,"intervention_sha256":checksum(f),"direct_paths":rows,"duplication_alias":aliases}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("folder",type=Path)
    z=a.parse_args();p=plan_for(z.cohort);data=[evidence(p,int(s),z.folder) for s in p["target_counts"]]
    write(ROOT/"retrospective"/(z.cohort+"_alternatives.json"),data)
    for r in data:print(r["seed"],r["duplication_alias"],flush=True)
