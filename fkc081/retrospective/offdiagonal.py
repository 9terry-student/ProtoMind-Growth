"""Explore the three failures of the registered common-input test, not a new vote."""
import json
from collections import Counter
from itertools import permutations
from zipfile import ZipFile
from fkc045 import verify as V
from fkc053.verify import need,raw
from fkc058.run import write
from fkc081.access import System,exact
from fkc081.checks import Search
from fkc081.future import sealed_bank
from fkc081.run import plan_for
from fkc081.source import ROOT,member


def inspect():
    p=plan_for("confirmatory");s=54113;base=ROOT/"results"
    r,=(x for x in sealed_bank(p)["results"] if x["seed"]==s)
    q,=(x for x in json.loads((base/"confirmatory_verification.json").read_bytes())["lineages"] if x["seed"]==s)
    ar,=(z for z in json.loads((base/"confirmatory_archive_receipts.json").read_bytes()) if z["seeds"]==[s])
    with ZipFile(base/ar["name"]) as z:cp,_=member(z,ar,f"{s}/shared-P324.checkpoint.json.gz")
    need(cp["state_digest"]==q["end_state_digest"],"different terminal record")
    before=r["online"];after=list(map(raw,cp["final_checkpoint"]["online_law_snapshot"]["laws"]))
    pre=System(before);post=System(after);ind=Search(before);later=Search(after)
    f=q["future"];failed=set(f["scores"]["open_keys"])-set(f["scores"]["ground_keys"]);out=[]
    need(len(failed)==3,"wrong failures")
    for row in f["cases"]:
        k=row["key"]
        if k not in failed:continue
        left,right=V.parse_key(k)
        need(V.tvars(left)=={0,1} and right==("V",0) and len(row["trials"])==len(r["input_order"]),"unexpected inputs")
        diag=Counter(t["before"]["key"] for t in row["trials"])
        need(all(exact(t["after"],k,t["input"]) and not t["success"] for t in row["trials"]),"different diagonal")
        counts=Counter();trials=[]
        for x,y in permutations(r["input_order"],2):
            a=V.subst(left,{0:x,1:y});b=x;z=pre.step(a);h=post.step(a)
            need((not ind.reductions(a))==(z is None),"missing prior action")
            if z is not None:need((z["key"],0,tuple(z["position"]),V.T(z["result"])) in ind.reductions(a),"old priority")
            if h is not None:need((h["key"],0,tuple(h["position"]),V.T(h["result"])) in later.reductions(a),"new priority")
            won=z is None and a!=b and exact(h,k,b)
            counts["pairs"]+=1;counts["old_no_move"]+=int(z is None);counts["new_uses_rule"]+=int(exact(h,k,b));counts["gain"]+=int(won)
            trials.append([x,y,z,h,won])
        need(len(trials)==len(r["input_order"])*(len(r["input_order"])-1),"coverage")
        out.append({"key":k,"prior_diagonal":dict(diag),"counts":dict(counts),"offdiagonal":trials})
    return {"seed":s,"cases":out}


if __name__=="__main__":
    out=inspect();write(ROOT/"retrospective/offdiagonal.json",out)
    for r in out["cases"]:print(r["key"],r["counts"],next((x[:2] for x in r["offdiagonal"] if x[-1]),None))
