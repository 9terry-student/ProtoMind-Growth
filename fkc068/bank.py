"""Exhaustively reconstruct FKC-067 eligible deductions from immutable already-verified tapes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need
from fkc054.run import checksum
from fkc056.counterfactual import row_key
from fkc057.transfer import tools
from fkc058.run import write
from fkc063.ancestry import reviews
from fkc064.algebra import foundational,independent_has,match
from fkc064.assay import verify_receipt
from fkc064.census import track
from fkc065.assay import prepared
from fkc065.ground import Ledger,unary
from fkc067.assay import first_earlier_joint,independent_earlier_absence
from fkc067.source import histories as initial_histories,operational as initial_state
from .source import BASE,ROOT,member,previous


def reconstruct(p,s,prior_report):
    old,f,rec,expected=previous(p,s)
    q,=(z for z in prior_report["lineages"] if z["seed"]==s)
    need(q["verified_end"]==p["boundary"] and q["end_state_digest"]==expected,"incorrect original ground-state boundary")
    start,_=initial_state(old,s);origin=start["final_checkpoint"]
    past=initial_histories(old,s); logs=[]; snaps={old["boundary"]:origin}
    with ZipFile(f) as z:
        for t in old["blocks"]:
            stem=f"{s}/shared-P{t:02d}"
            cp,_=member(z,rec,stem+".checkpoint.json.gz")
            trace,_=member(z,rec,stem+".trace.json.gz")
            need(trace["state_digest"]==cp["state_digest"] and (t!=p["boundary"] or cp["state_digest"]==expected),
                 "prior verified native report lacks exact paired terminal replay")
            logs.append(trace);snaps[t]=cp["final_checkpoint"]
    led=Ledger(snaps,[old["boundary"],*old["blocks"]])
    keys=tools(led.core,led.tools)
    book,aliases,tag,term=track(past,logs,origin,keys,old)
    env=L.tool_terms(led.core,led.tools)
    base=tuple(x["term"] for x in foundational(env,aliases))
    current=snaps[p["boundary"]]["online_theory"]
    live={tag(row_key(r)) for box in ("active_red","active_bal") for r in current[box]}
    raw={t:(rel,call,cy) for t,rel,call,cy in reviews(logs)}
    scope=Counter()
    eligible=[]
    for key,g in book["generalizers"].items():
        if g["lane"]!="expand":
            continue
        shape=unary(g["key"])
        if shape is None:
            continue
        t=g["period"]
        _,call,cy=raw[t]
        e,=(z for z in call["events"] if z["ordinal"]==g["ordinal"] and z["key"]==g["key"])
        pps=[kpair(x) for x in e["evidence"].get("parent_laws",[])]
        older={tag(x["key"]):x for x in book["old_bank"][t]}
        usable=set(cy["carried_in_keys"])&{kpair(x) for box in ("red","bal") for x in call["context"][box]}
        pps=[{"key":x,"role":i,"old_proof":older[tag(x)]} for i,x in enumerate(pps) if tag(x) in older and x in usable]
        if not pps:
            continue
        scope["earlier_eligible_actual_proved_premise"]+=1
        formula=term(g["key"]); prior_terms=tuple(term(z["key"]) for z in older.values())
        if any(match(z,formula) is not None for z in (*base,*prior_terms)):
            continue
        scope["outside_earlier_one_law_scope"]+=1
        n=len(snaps[t]["id_key"])
        if first_earlier_joint(led,shape,n,led.cuts[t]) is not None:
            continue
        scope["deductions_without_earlier_joint_ground_experience"]+=1
        if key not in live:
            scope["old_deductions_no_longer_active_at_entry"]+=1
            continue
        scope["old_deductions_still_active_at_entry"]+=1
        m=len(led.core["id_key"])
        if first_earlier_joint(led,shape,m,ldcut:=led.cuts[p["boundary"]]) is not None:
            scope["old_deductions_now_have_joint_ground_case"]+=1
            continue
        check=prepared(led,g,scope)
        if check is not True:
            continue
        need(independent_earlier_absence(led,shape,snaps[t]) and independent_earlier_absence(led,shape,led.core),
             "independent anchor scan found an existing joint ground instance")
        need(all(not independent_has(z,formula) for z in (*base,*prior_terms)),"independent anchor bank found earlier one-law coverage")
        verify_receipt(g,tag,past,logs,origin)
        eligible.append({"law":g,"earlier_actual_premises":pps,"birth_expression_ids":n,"entry_expression_ids":m,
                         "birth_cache_cutoff":led.cuts[t],"entry_cache_cutoff":ldcut,
                         "before_birth_direct_schema_count":len(prior_terms)+len(base)})
    old_scope=q["detached"]["scope"]
    want=["outside_earlier_one_law_scope","deductions_without_earlier_joint_ground_experience"]
    for field in want:
        need(scope[field]==old_scope.get(field,0),"complete old candidate census differs from preserved FKC-067 verdict")
    scope["verified_still_ungrounded_active_anchors"]=len(eligible)
    return {"seed":s,"verified_boundary":p["boundary"],"native_state_digest":expected,
            "scope":dict(scope),"anchors":eligible,"source_verified_entry":digest(q)}


def load_input(cohort):
    path=ROOT/"registry"/("PILOT.json" if cohort=="pilot" else "CONFIRMATORY-DRAFT.json")
    p=json.loads(path.read_bytes())
    f=ROOT.parent/"fkc067/results"/f"{cohort}_verification.json"
    z=json.loads(f.read_bytes())
    need(z["status"]=="PASSED" and z["cohort"]==cohort and z["complete"] and {q["seed"] for q in z["lineages"]}==set(p["seeds"]),
         "incomplete or changed previous FKC-067 result")
    return p,z,checksum(f)


def build(cohort,dest):
    p,z,sha=load_input(cohort)
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for seed in p["seeds"]:
        f=dest/f"{cohort}-{seed}.json"
        if f.exists():
            r=json.loads(f.read_bytes())
            need(r["source_report_sha256"]==sha and r["row"]["seed"]==seed,"misbound private anchor checkpoint")
            row=r["row"]
        else:
            row=reconstruct(p,seed,z)
            write(f,{"source_report_sha256":sha,"row":row})
        rows.append(row)
        print("authentic ungrounded anchor census",seed,row["scope"],flush=True)
    d={"cohort":cohort,"source_exact_commit":BASE,"source_report_sha256":sha,"lineages":rows,
       "old_period":p["boundary"],"admitted_anchors":sum(len(x["anchors"]) for x in rows)}
    out=ROOT/"results"/f"{cohort}_preceding_ungrounded_bank.json"
    need(not out.exists(),"exact completed bank already exists")
    write(out,d)
    print("FROZEN-INPUT-SIDE-BANK",cohort,d["admitted_anchors"],checksum(out),flush=True)


def verified_bank(p,s,origin):
    f=ROOT/"results"/f"{p['cohort']}_preceding_ungrounded_bank.json"
    sha=checksum(f)
    z=json.loads(f.read_bytes());q,=(r for r in z["lineages"] if r["seed"]==s)
    need(p.get("strict_ungrounded_anchor_bank_sha256",sha)==sha and z["cohort"]==p["cohort"]
         and z["source_exact_commit"]==BASE and q["verified_boundary"]==origin["end_period"]
         and q["native_state_digest"]==origin["state_digest"] and {r["seed"] for r in z["lineages"]}==set(p["seeds"]),
         "wrong exact original ungrounded theory bank")
    need(q["scope"]["verified_still_ungrounded_active_anchors"]==len(q["anchors"]),"truncated original anchors")
    return q,sha


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=("pilot","confirmatory"));a.add_argument("workspace",type=Path)
    n=a.parse_args();build(n.cohort,n.workspace)
