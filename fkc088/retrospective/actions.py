"""Post hoc limitation: are confirmed new equations about an already expressed action?"""
import json
from collections import defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import Algebra
from fkc087.retrospective.basis import normal
from fkc088.source import ROOT,operational
from fkc088.run import plan_for
from fkc088.index import read


def inspect(p,r):
    s=r["seed"];f=r["future"];cases=defaultdict(list);forms={}
    for x in f["trial"]["tests"]:
        if x["status"]=="VERIFIED":
            v=x["meaning"];h=digest(v);cases[h].append(x["ordinal"])
            need(forms.setdefault(h,v)==v,"hash collision")
    if not cases:return {"seed":s,"cases":[]}
    cp=operational(p,s)[0]["final_checkpoint"];alg=Algebra(p,cp,cp)
    old=read(p,s)["proofs"];matches={};seen={};miss=0;tested=0
    for k in sorted(old,key=lambda z:(old[z][0],z)):
        if len(matches)==len(cases) or tested>=5000:break
        a,b=V.parse_key(k)
        if not (V.tvars(a) or V.tvars(b)):continue
        tested+=1
        if a not in seen:seen[a]=normal(alg,a)
        y=seen[a]
        if y is None:miss+=1;continue
        h=digest(y)
        if h in cases and h not in matches:
            need(json.loads(json.dumps(y))==forms[h] and normal(alg,b)==y,"invalid earlier open equality")
            matches[h]=[old[k],k]
    return {"seed":s,"searched":tested,"censored":miss,"cases":[{"norm":forms[h],"ordinals":v,
            "earlier":matches.get(h)} for h,v in cases.items()]}


if __name__=="__main__":
    p=plan_for("confirmatory");d=ROOT/"results"
    z=json.loads((d/"confirmatory_verification.json").read_bytes())
    need(z["status"]=="PASSED" and z["complete"],"no verified future")
    out=[inspect(p,r) for r in z["lineages"]]
    with (d/"posthoc_actions.json").open("x") as f:json.dump(out,f,sort_keys=True,separators=(",",":"))
    print(out,flush=True)
