"""Post-hoc provenance of open newly executable keys; no credit toward either vote."""
import json
from collections import Counter
from zipfile import ZipFile

from fkc053.verify import need
from fkc058.run import write
from fkc081.source import ROOT,member
from fkc081.index import read
from fkc081.future import sealed_bank
from fkc081.run import plan_for


def describe(p,x,r):
    s=x["seed"];t=p["periods"];c=p["cohort"];base=ROOT/"results";q=x["future"]
    idx=read(p,s);active=set(r["active_red"]+r["balanced"]);old=set(r["online"])
    archive,=(a for a in json.loads((base/f"{c}_archive_receipts.json").read_bytes()) if a["seeds"]==[s])
    with ZipFile(base/archive["name"]) as z:tr,_=member(z,archive,f"{s}/shared-P{t}.trace.json.gz")
    need(tr["state_digest"]==x["end_state_digest"] and s==r["seed"]==tr["seed"],"bad seal")
    evs=tr["relations"][str(t)]["events"];seen={}
    for i,e in enumerate(evs,1):seen.setdefault(e["child"],i)
    def classify(k,i):
        if k in old:return ["online",r["origins"][k]]
        if k in active:return ["other_active",r["origins"][k]]
        if k in idx["proofs"]:return ["old_proof",idx["proofs"][k]]
        if k in idx["extra_observations"]:return ["old_observed",idx["extra_observations"][k]]
        j=seen.get(k,0)
        if 0<j<i:
            e=evs[j-1];return ["current",[t,e["lane"],e["source"],j]]
        return ["no_prior_record",None]
    def check(w):
        e=evs[w["event"]-1]
        need(e["child"]==w["key"] and e["lane"]==w["lane"] and e["source"]==w["source"] and
             e["parents"]==w["parents"] and seen[w["key"]]==w["event"],"different first proof")
    rows=[];counts=Counter();common=Counter()
    for a in q["cases"]:
        if not (a.get("self_selected") and a["before"] is None):continue
        w=a["receipt"];check(w);e=w if w["lane"]=="expand" else w["applied_to"]
        out={"key":a["key"],"event":w["event"],"first":w["lane"]+":"+w["source"],"status":a["status"]}
        rows.append(out);counts["total"]+=1
        if e is None:counts["no_linked_expansion"]+=1;continue
        check(e);out["expansion"]=[e["event"],e["source"]]
        counts["expansion:"+e["source"]]+=1
        if e["source"]!="crit_pair":continue
        need(len(e["parents"])==2,"bad overlap arity")
        pair=[classify(k,e["event"]) for k in e["parents"]]
        out["pair"]=pair;out["pair_keys"]=e["parents"];out["explicit"]=e["explicit"]
        counts["both_explicit"]+=int(e["explicit"]==[0,1])
        counts["cp_via_revision" if w!=e else "cp_direct"]+=1
        counts["cp_has_current"]+=int(any(z[0]=="current" for z in pair))
        counts["cp_both_active"]+=int(all(k in active for k in e["parents"]))
        if all(k in old for k in e["parents"]):
            counts["cp_both_online"]+=1
            counts["cp_both_online_at_least_one_latest"]+=int(any(h[1][0]==p["boundary"] for h in pair))
            counts["cp_both_online_mixed_latest"]+=int(sum(h[1][0]==p["boundary"] for h in pair)==1)
        common.update(set(e["parents"]))
    need(len(rows)==q["scores"]["counts"].get("blocked_self_selected",0),"missing blocked first key")
    return {"seed":s,"counts":dict(counts),"common_parents":common.most_common(5),"rows":rows}


if __name__=="__main__":
    p=plan_for("confirmatory");bank=sealed_bank(p)
    doc=json.loads((ROOT/"results/confirmatory_verification.json").read_bytes())
    out=[describe(p,x,r) for x,r in zip(doc["lineages"],bank["results"],strict=True)]
    write(ROOT/"retrospective/origins.json",out)
    for x in out:print(x["seed"],x["counts"],x["common_parents"][:1])
