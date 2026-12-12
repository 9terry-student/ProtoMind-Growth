"""Recover the entire qualifying parent frame; no future trajectory is loaded here."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need,raw
from fkc054.run import validate_checkpoint
from fkc057.transfer import meaning,tools
from fkc058.run import write
from fkc073 import source as earlier_source
from fkc073.ancestry_input import before
from fkc073.assay import assess as prior_assay
from .source import BASE,ROOT,member,previous


def historical_plan(c):
    n={"pilot":"PILOT","confirmatory":"CONFIRMATORY-DRAFT"}[c]
    return json.loads((ROOT/"registry"/(n+".json")).read_bytes())


def inventory(cp):
    box=cp["online_theory"]
    def group(n):return {raw(q) for kind in ("red","bal") for q in box[n+"_"+kind]}
    return group("active"),group("dormant"),{kpair(q[:2]) for q in cp["online_endo_state"]["proved"]}


def rebuild(p,s):
    need(s in p["seeds"] and p["parent"]==BASE,"outside exact prior scope")
    c=p["cohort"];old,f,r,state=previous(p,s);b=old["boundary"]
    data=(ROOT.parent/f"fkc073/results/{c}_verification.json").read_bytes()
    a=json.loads(data)
    need(a["status"]=="PASSED" and a["complete"] and [x["seed"] for x in a["lineages"]]==p["seeds"],"incomplete historical report")
    row,=(x for x in a["lineages"] if x["seed"]==s)
    _,z0,r0,state0=earlier_source.previous(old,s)
    with ZipFile(z0) as z:orig,h0=earlier_source.member(z,r0,f"{s}/shared-P{b:02d}.checkpoint.json.gz")
    need(h0==row["initial_checkpoint_sha256"] and state0==orig["state_digest"],"earlier entry mismatch")
    snap={b:orig["final_checkpoint"]}; logs=[]
    ident={"cohort":c,"seed":s,"plan_digest":digest(old),"fkc072_checkpoint_sha256":h0}
    prev=b
    with ZipFile(f) as z:
        for t in old["blocks"]:
            cp,h=member(z,r,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
            tr,_=member(z,r,f"{s}/shared-P{t:02d}.trace.json.gz")
            validate_checkpoint(cp,ident,"shared",prev,t)
            need(cp["state_digest"]==tr["state_digest"],"prior proof/checkpoint mismatch")
            logs.append(tr);snap[t]=cp["final_checkpoint"];prev=t
    need(cp["state_digest"]==state==row["end_state_digest"] and t==row["verified_end"]==p["boundary"],"earlier terminal mismatch")
    q=json.loads(json.dumps(prior_assay(old,before(old,s),logs,snap)))
    need(q==row["detached"],"the complete prior detached score ledger was not recovered")
    anchors=[]; A,D,E=inventory(snap[t])
    env=L.tool_terms(snap[t],snap[t]["online_theory"]["teids"])
    keys=tools(snap[t],snap[t]["online_theory"]["teids"])
    unique=set();seen=set()
    for x in q["primary_verified_chains"]:
        k=x["child"];birth=x["period"];n=x["actual_native_relation_event_ordinal"]
        sig=meaning(k,keys)
        need(sig not in unique and k not in seen and x["first_seen"] and x["open"]
             and x["group_marginal"] and x["qualifying_marginal_novel_abstraction"]
             and x["after_omitting_attributed_exact_roles"]<x["threshold"]<=x["roles_at_birth"]
             and x["actual_source_rules"] and not x["child_is_literal_instance_of"],"invalid or duplicate prior anchor")
        unique.add(sig);seen.add(k)
        for form in [k,*x["actual_source_rules"]]:
            need(L.opens(equation(form),env),"independent S/K identity failure in the prior anchor proof")
        pool="active" if k in A else "dormant" if k in D else "neither"
        need(not(k in A and k in D) and x["actual_post_birth_pool_by_review"][-1]==[t,pool],"terminal exact key differs from historic normalized class")
        uses=[];found=False
        for u,log in zip(old["blocks"],logs,strict=True):
            for j,e in enumerate(log["relations"][str(u)]["events"],1):
                if (u,j)==(birth,n):
                    need(e==x["native_event"] and e["child"]==k and e["lane"]=="extract","earlier extraction ordinal mismatch")
                    found=True
                if (u,j)>(birth,n) and k in e["parents"]:
                    uses.append({"period":u,"ordinal":j,"lane":e["lane"],"source":e["source"],"child":e["child"],
                                 "indices":[i for i,g in enumerate(e["parents"]) if g==k],"same_review":u==birth})
        need(found,"missing earlier proof")
        anchors.append({"child":k,"birth_review":birth,"birth_relation_ordinal":n,"source":x["source"],
                        "score":x["roles_at_birth"],"without_attributed":x["after_omitting_attributed_exact_roles"],
                        "threshold":x["threshold"],"producers":x["actual_source_rules"],"chain_sha256":digest(x),
                        "active_at_birth":x["active_at_birth"],"terminal_pool":pool,"terminal_stored_in_extractor":k in E,
                        "prior_explicit_uses":uses})
    return {"seed":s,"entry_checkpoint_sha256":h,"entry_state":state,"prior_report_sha256":sha256(data).hexdigest(),
            "prior_detached_sha256":digest(q),"prior_archive_sha256":r["sha256"],"anchors":anchors}


def aggregate(p,rows):
    need([x["seed"] for x in rows]==p["seeds"] and len({x["prior_report_sha256"] for x in rows})==1,"prior frame coverage")
    anchors=[a for x in rows for a in x["anchors"]]
    counts=Counter(x["terminal_pool"] for x in anchors)
    need(len(anchors)==p["required_previous_abstractions"] and counts["active"]==p["terminal_active_frame"],"prior registered eligible total")
    uses={}
    for same,label in ((True,"birth_review"),(False,"later_prior_reviews")):
        incidences=[(r["seed"],a["child"],x) for r in rows for a in r["anchors"] for x in a["prior_explicit_uses"] if x["same_review"]==same]
        uses[label]={"distinct_anchors":len({(s,k) for s,k,x in incidences}),
                     "distinct_proofs":len({(s,x["period"],x["ordinal"]) for s,k,x in incidences}),
                     "anchor_proof_incidences":len(incidences),"lanes":dict(Counter(x["lane"] for s,k,x in incidences))}
    return {"cohort":p["cohort"],"parent":BASE,"boundary":p["boundary"],"total":len(anchors),"exact_terminal_pool":dict(counts),
            "stored_in_extractor":sum(x["terminal_stored_in_extractor"] for x in anchors),"previous_uses":uses,"lineages":rows}


def checked_frame(p,s):
    f=ROOT/"results"/(p["cohort"]+"_prior_frame.json")
    q=json.loads(f.read_bytes())
    need(q==aggregate(p,q["lineages"]),"invalid locked frame")
    r,=(x for x in q["lineages"] if x["seed"]==s)
    return r


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"])
    a.add_argument("scratch",type=Path);a.add_argument("seed",type=int,nargs="?");n=a.parse_args()
    p=historical_plan(n.cohort)
    name=lambda s:n.scratch/f"{n.cohort}-{s}.json"
    if n.seed is not None:
        path=name(n.seed)
        if path.exists():raise ValueError("preserve earlier checked row")
        q=rebuild(p,n.seed);write(path,q);print("verified historical record",n.seed,len(q["anchors"]),flush=True)
    else:
        q=aggregate(p,[json.loads(name(s).read_bytes()) for s in p["seeds"]])
        path=ROOT/"results"/(n.cohort+"_prior_frame.json")
        if path.exists():raise ValueError("preserve original pre-registered frame")
        write(path,q);print({k:v for k,v in q.items() if k!="lineages"},flush=True)
