"""Assess a concrete model access limitation on the P324 pilots, not a new mature test."""
from collections import Counter
import json
from zipfile import ZipFile

from fkc053.verify import need
from fkc058.run import write
from fkc091.source import ROOT,member
from fkc091.witness import threshold
from fkc091.access import Closure
from fkc089.judge import meaning


def diagnose(cp):
    names=cp["actions"];rows=cp["app_cache"];c=Closure(names);at=threshold(rows,names)
    need(names[:2]==[0,1] and len(set(names))==38 and cp["config"]["horizon"]==9 and
         cp["config"]["tool_add_schedule"]==[4]*9 and max(z["period_added"] for z in cp["promoted_meta"])==9,
         "different access setting")
    for i,row in enumerate(rows):c.add(i,*row)
    ids=sorted([i for i in cp["discovered"] if i not in names and cp["id_rel"][i]],key=lambda i:(cp["id_dl"][i],i))
    late=[i for i in ids if cp["id_period"][i]>9]
    uses=Counter(i for a,b,y in rows for i in {a,b})
    need(all(c.size(x)==at(len(rows),x) for x in late),"cost mismatch")
    five=[i for i in late if c.size(i)==5]
    need(len(five)==len({meaning(cp["id_key"][i]) for i in five}),"duplicated closed meanings")
    data={"late":len(late),"active_commands":len(names),"first_eligible_by_native_rank":ids[0],
          "first_native_cost":c.size(ids[0]),"first_native_period":cp["id_period"][ids[0]],
          "five":five,"costs":dict(Counter(c.size(i) for i in late)),
          "used_five":[i for i in five if uses[i]],"unused_others":sum(not uses[i] and c.size(i)!=5 for i in late),
          "first_five":five[0],"first_five_date":cp["id_period"][five[0]]}
    return data


def main():
    d=ROOT/"results";evidence=[]
    for q in json.loads((d/"pilot_archive_receipts.json").read_bytes()):
        s,=q["seeds"];need(s in (54001,54007),"pilot only")
        with ZipFile(d/q["name"]) as z:cp=member(z,q,f"{s}/shared-P324.checkpoint.json.gz")[0]["final_checkpoint"]
        z=diagnose(cp);print(s,len(z["five"]),len(z["used_five"]),{k:v for k,v in z.items() if k not in ["five","used_five"]})
        evidence.append({"seed":s,**z})
    write(d/"posthoc_pilot_bottleneck.json",evidence)


if __name__=="__main__":main()
