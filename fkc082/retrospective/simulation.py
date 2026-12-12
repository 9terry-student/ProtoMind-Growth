"""Exploratory only: when old rules vanish, are the very same old transitions preserved?"""
from collections import Counter
from functools import lru_cache
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc081.access import System
from fkc081.checks import Search
from fkc082.evidence import paths
from fkc082.run import plan_for
from fkc082.future import sealed_bank
from fkc082.source import ROOT


def study(r,f):
    now=set(f["terminal"]);prior=set(r["online"]);new=set(f["fresh"])
    need(r["seed"]==f["seed"] and digest(f["terminal"])==f["terminal_snapshot_digest"],"wrong pool")
    body=System(f["terminal"]);blind=Search(f["terminal"])
    @lru_cache(maxsize=50000)
    def sim(a,b):
        moves=set(body.moves(a))
        need(moves==blind.reductions(a),"transition inventory disagrees")
        hits=[]
        for k,d,site,dst in sorted(moves,key=lambda q:(q[0],q[2])):
            if dst!=b:continue
            p,q=V.parse_key(k);v=V.get_at(a,site);mp={}
            need(d==0 and V.match(p,v,mp) and V.subst(p,mp)==v and V.put_at(a,site,V.subst(q,mp))==b,"not a context expansion")
            hits.append([k,list(site),k in prior,k in new])
        return hits
    data=[];coverage={};counts=Counter();lost=Counter()
    for w,x in zip(r["inventory"]["forks"],f["cases"],strict=True):
        if not x["lost"]:continue
        need(set(x["lost"])<=prior-now,"unrecorded loss")
        for k in x["lost"]:
            lost[k]+=1
            if k not in coverage:
                l,t=V.parse_key(k);z=sim(l,t);q=body.step(l)
                coverage[k]={"exact_replacements":z,"priority":q,
                             "priority_kept":bool(q and V.T(q["result"])==t)}
        missing=[]
        for src,k,site,dst in paths(w):
            if k not in x["lost"]:continue
            missing.append([V.J(src),k,list(site),V.J(dst),sim(src,dst)])
        need(missing and set(d[1] for d in missing)==set(x["lost"]),"different path")
        universal=all(coverage[k]["exact_replacements"] for k in x["lost"])
        local=all(d[-1] for d in missing)
        need(not universal or local,"wrong substitution-lifting consequence")
        label="RULES_SIMULATED" if universal else "SOURCE_PATH_ONLY" if local else "STEP_UNAVAILABLE"
        counts[label]+=1
        if x["same"]:counts[label+"_common_end"]+=1
        if x["bridge"]:counts[label+"_direct"]+=1
        if x["bridge"] and x["bridge"]["first"]:counts[label+"_direct_fresh"]+=1
        data.append({"index":x["index"],"identity":x["identity"],"status":label,"arrows":missing})
    rules=Counter(rules_lost=len(coverage))
    for k,h in coverage.items():
        z=h["exact_replacements"]
        if not z:continue
        rules["covered"]+=1;rules["priority_kept"]+=int(h["priority_kept"])
        rules["incl_inner"]+=int(any(t[1] for t in z));rules["incl_new"]+=int(any(t[3] for t in z))
        rules["only_first_keys"]+=int(all(t[3] for t in z))
        rules["incl_previous"]+=int(any(t[2] for t in z))
    return {"seed":f["seed"],"coverage":coverage,"frequency":dict(lost),"removals":dict(rules),"counts":dict(counts),"cases":data}


if __name__=="__main__":
    for c in ("pilot","confirmatory"):
        p=plan_for(c);bank=sealed_bank(p)
        doc=json.loads((ROOT/f"results/{c}_verification.json").read_bytes())
        need(doc["earlier_table"]==bank["result_digest"] and doc["complete"],"unsealed results")
        rows=[study(r,x["future"]) for r,x in zip(bank["results"],doc["lineages"],strict=True)]
        write(ROOT/f"retrospective/{c}_simulation.json",rows)
        for z in rows:print(z["seed"],z["removals"],z["counts"])
