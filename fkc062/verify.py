"""Independent proof that actual new closed compositions reuse older failure points."""
import argparse,json
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from time import process_time,perf_counter

from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import kpair,need
from fkc055.source import extend
from fkc055.verify import check,source_roles
from fkc056.counterfactual import show
from fkc057.transfer import history,meaning,tools
from fkc059.verify import VAR,check_ground,fill,lives,native_dialect,norm,test
from .construct import construct,evidence
from .run import plan_for
from .source import histories,learned,operational


def independent_bank(archives,v,p):
    raw,old=evidence(archives);eligible=[];seen=set();c=Counter()
    for w in sorted(raw,key=lambda a:(0 if a["registry"]=="fkc061" else 1,kpair(a["schema"]),
                       blob(a["previous_scope_action"]),a["previous_counterexample"]["tool"],a["slot"])):
        schema=w["schema"];k=kpair(schema)
        if c[k]>=p["per_schema_limit"]:continue
        h=w["previous_scope_action"];r=w["previous_counterexample"]
        eq=fill(schema,h);need(eq==w["previous_failure_equation"],"invalid old guarded negative")
        check_ground(eq,r,v)
        y=norm(fill([h],r["tool"])[0],v)
        need(y is not None,"invalid closed failure point")
        z=digest(native_dialect(y))
        if (k,z) in seen:continue
        c[k]+=1;seen.add((k,z))
        entry={**w,"failed_point_digest":z,"bank_id":digest([w,(k,z)])}
        eligible.append(entry)
        if len(eligible)>=p["bank_limit"]:break
    return eligible,old,len(raw)


def decode(core):
    @lru_cache(maxsize=14000)
    def get(i):
        if i==0:return L.K
        if i==1:return L.S
        u=core["id_pair"][i]
        need(u is not None and len(u)==2 and 0<=u[0]<i and 0<=u[1]<i,"proposed point has no authentic closed S/K identity")
        return L.norm(("A",get(u[0]),get(u[1])))
    return get


def path_facts(origin,core,ids,c,direct,known_unary,p):
    a=c["outer"];b=c["inner"];first,last=b["ordinal"],a["ordinal"];exp=core["app_cache"]
    u,f=ids[b["tool"]],ids[a["tool"]]
    need(u!=f and 0<=first<last and last>=len(origin["app_cache"]) and last<len(exp)
         and b["row"]==exp[first] and a["row"]==exp[last] and b["row"][0]==u and a["row"][0]==f
         and b["row"][2] is not None and a["row"][2] is not None and b["row"][2]==a["row"][1],
         "real chronologically composed application was not observed")
    h=[a["tool"],[b["tool"],VAR]]
    m=norm(h,direct)
    need(m is not None and lives(m) and m not in known_unary|{("F",0)} and c["new_action"]==h,
         "candidate learned action is an old single, identity or constant")
    get=decode(core)
    val=get(b["row"][1]);y=L.norm(("A",direct[b["tool"]],val))
    need(y==get(b["row"][2]),"inner semantic result not actually stored")
    z=L.norm(("A",direct[a["tool"]],y))
    need(z==get(a["row"][2]),"outer semantic result not actually stored")
    return h,m,z


def audit(origin,core,ids,archives,seen,r,p):
    al=tools(core,ids);vs=L.tool_terms(core,ids)
    known={norm([i,VAR],vs) for i in range(len(vs))}
    d,old,n=independent_bank(archives,vs,p)
    past=set(seen)|{meaning(k,al) for k in old}
    need(d==r["bank"] and n==r["earlier_closed_negative_receipts"]
         and r["direct_evaluation_of_new_candidate_sides"]==0,"different prior negative knowledge")
    bank={q["bank_id"]:q for q in d};prev={q["failed_point_digest"] for q in d}
    first_new=len(origin["app_cache"])
    selected=[i for i,row in enumerate(core["app_cache"]) if i>=first_new and row[0] in set(ids) and row[2] is not None][:p["fresh_outer_limit"]]
    need(len(selected)==r["detached_counts"].get("actual_new_outer_applications",0),"bad new outer denominator")
    found=set();acts=set();provenance=Counter()
    for x in r["exact_witness_transfers"]:
        need(None not in known and x["outer"]["ordinal"] in selected,"unresolved or out-of-window action scope")
        b=bank[x["prior_counterexample"]];outer=x["outer"];inner=x["inner"]
        preceded={}
        for i in range(outer["ordinal"]):
            f,z,u=core["app_cache"][i]
            if u==outer["row"][1] and f in set(ids):
                preceded.setdefault(ids.index(f),i)
        permitted=list(preceded.items())[:p["inner_head_limit"]]
        need((inner["tool"],inner["ordinal"]) in permitted,"not the registered first inner head path")
        h,m,z=path_facts(origin,core,ids,x,vs,known,p)
        zh=digest(native_dialect(z));earlier=norm(b["previous_scope_action"],vs)
        need(zh==b["failed_point_digest"]==x["failed_point_semantic_sha256"] and earlier!=m
             and x["new_action_meaning_sha256"]==digest(native_dialect(m))
             and x["actual_new_closed_argument_eid"]==inner["row"][1]
             and x["rule"]=="KNOWN_CLOSED_DISEQUALITY_SUBSTITUTED_ALONG_OBSERVED_COMPOSITION",
             "incorrect or already known closed failure transport")
        q=fill(b["schema"],h);k=kpair(q);ek=meaning(k,al)
        need(q==x["new_scope_equation"] and x["new_scope_key"]==k and ek not in past|found,
             "copied a previous exact refutation or generated the wrong equation")
        combined=[*vs,z];eq=fill(b["schema"],len(vs))
        need(test(eq,combined)[0]=="REFUTED","transferred closed failure is not genuine")
        found.add(ek);acts.add(x["new_action_meaning_sha256"]);provenance[b["registry"]]+=1
    controls=[];marks=Counter();used=set()
    for q in r["controls"]:
        k=bank[q["prior_schema_bank_id"]]
        need(q["outer"]["ordinal"] in selected and q["prior_schema_bank_id"] not in used and None not in known,
             "out-of-scope or reused comparison")
        used.add(q["prior_schema_bank_id"])
        h,m,z=path_facts(origin,core,ids,q,vs,known,p)
        cand=fill(k["schema"],h);w=kpair(cand)
        digest_z=digest(native_dialect(z))
        need(digest_z==q["other_closed_point_sha256"] and digest_z not in prev
             and cand==q["new_scope_equation"] and w==q["new_scope_key"] and meaning(w,al) not in past|found,
             "nonwitness control is not new or transports a selected point")
        label,_=test(cand,vs);marks[label]+=1
        controls.append({**q,"independent_verdict":label})
    need(len(found)==r["detached_counts"]["new_proposed_negative_forms"]
         and len(controls)==r["detached_counts"]["fresh_nonmatching_controls"],
         "result interface or totals changed")
    return {"counts":{"exact_novel_reused_refutations":len(found),"distinct_new_proved_false_scopes_used":len(acts),
                      "from_fkc061_negative_control":provenance["fkc061"],"from_fkc059_reverse_failure":provenance["fkc059"],
                      "matched_nonwitness_true":marks["PROVED"],"matched_nonwitness_refuted":marks["REFUTED"],
                      "matched_nonwitness_unresolved":marks["UNRESOLVED"]},
            "verified_nonwitness_controls":controls}


def assess(root,p,s):
    source,h=operational(p,s);before=source["final_checkpoint"];end=p["periods"];t=str(end)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc061_checkpoint_sha256":h}
    cp,trace,_,n,_=check(root/str(s),ident,p,"shared",end,extend(source,p),source_roles(source))
    after=cp["final_checkpoint"];obs=trace["constructor_inputs_exact"][t];call=trace["calls"][t];show(obs,call)
    ids=obs["tools"];k=tools(after,ids);old=before["online_theory"]["teids"]
    need(ids[:len(old)]==old and tools(before,old)==tools(after,old),"known scope vocabulary was changed")
    cy=trace["audit"][t]["cycle"];all_traces=[*histories(p,s),trace]
    known=history(all_traces,k)|{meaning(q,k) for q in [*call["raw"],*cy["active_out_keys"],*cy["dormant_out_keys"],*cy["expansion_input_keys"]]}
    for log in all_traces:
        for stage in log.get("constructor_inputs_exact",{}).values():
            known|={meaning(kpair([q["lhs"],q["rhs"]]),k) for q in stage["kw"].get("refuted_cands",[])}
    b,shas=learned(p,s)
    proposal=construct(before,after,ids,b,known,p);v=audit(before,after,ids,b,known,proposal,p)
    return {"seed":s,"verified_end":end,"end_state_digest":cp["state_digest"],"initial_checkpoint_sha256":h,
            "verified_sources_sha256":shas,"detached":{"scope":proposal["detached_counts"],"result":proposal},
            "checked":v["counts"],"verified_nonwitness_controls":v["verified_nonwitness_controls"],
            "native_scope":n[t]["counts"],"acquisition":trace["acquisition"],"maxrss_process_kib":trace["maxrss_process_kib"]}


def summary(p,rows):
    full={x["seed"] for x in rows}==set(p["seeds"])
    pos=[x["seed"] for x in rows if x["checked"]["exact_novel_reused_refutations"]]
    c=Counter()
    for x in rows:c.update(x["checked"])
    return {"status":"PASSED","cohort":p["cohort"],"complete":full,"positive_lineages":pos,"verified":c,"lineages":rows,
            "H1_status":"PILOT_ONLY" if p["cohort"]=="pilot" else "PARTIAL" if not full else
                 "SUPPORTED" if len(pos)>=p["positive_seed_min"] else "NOT_SUPPORTED"}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort")
    a.add_argument("source",type=Path);a.add_argument("output",type=Path);a.add_argument("seeds",nargs="*",type=int);n=a.parse_args()
    p=plan_for(n.cohort);c,w=process_time(),perf_counter()
    need(set(n.seeds)<=set(p["seeds"]) and len(set(n.seeds))==len(n.seeds),"unregistered same-seed scope")
    rows=[]
    for s in n.seeds or p["seeds"]:
        rows.append(assess(n.source,p,s));print("independently verified",s,flush=True)
    z=summary(p,rows);z.update(verifier_cpu_s=process_time()-c,verifier_wall_s=perf_counter()-w)
    with n.output.open("xb") as f:f.write(blob(z)+b"\n")
    print({k:v for k,v in z.items() if k!="lineages"},flush=True)
