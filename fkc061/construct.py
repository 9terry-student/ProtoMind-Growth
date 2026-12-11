"""Construct proof substitutions and image factors, never solve the new target formula."""
from collections import Counter

from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import kpair,need
from fkc057.transfer import meaning,tools
from fkc059.construct import Arena,X,body,j,open_x,size,subst,tup
from fkc060.construct import fresh_contexts


def known_scopes(world,data):
    lib={};known=[]
    for src in data:
        for proof in src["cases"]:
            known.append(proof["result"])
            if proof["already_observed_exact_result"]:continue
            key=proof["domain_normal_form_sha256"]
            action=tup(proof["domain_action"]);nf=world.nf(action)
            need(nf is not None and digest(nf)==key and open_x(nf),"invalid previous learned action")
            row=lib.setdefault(key,{"action":action,"sources":set()})
            row["sources"].add(src["key"])
            row["action"]=min(row["action"],action,key=lambda a:(len(blob(a)),blob(a)))
    return lib,known


def sources(world,targets,data,p):
    out={};old=[]
    for g in data:
        origins={};h=g["scope_sha256"]
        for a in sorted(g["outputs"],key=lambda x:(len(x["result"]),x["result"],kpair(x["unguarded_equation"]))):
            old.append(a["result"])
            if a["already_observed_exact_result"]:continue
            eq=tup(a["unguarded_equation"]);sc=tup(g["canonical_guard"])
            need(h in targets and world.nf(sc)==world.nf(targets[h]["action"])
                 and world.verdict(tup(a["target_equation"]))=="PROVED"
                 and world.verdict(eq)=="REFUTED" and tup(a["target_equation"])==body(eq,sc),
                 "invalid earlier exact local theorem")
            key=kpair(j(eq))
            origins.setdefault(key,{"raw":eq,"source_theorem":a["result"],"closed_counterexample":a["global_counterexample"],
                                     "old_guard":sc,"source_roles":a["source_roles"]})
        if origins:
            out[h]=list(origins.values())[:p["source_law_limit"]]
    return out,old


def construct(origin,cp,ids,data60,data59,seen,p):
    world=Arena(cp,ids,p);ks=tools(cp,ids)
    available=fresh_contexts(origin,cp,ids,p["context_limit"])
    candidates,ref_59=known_scopes(world,data59)
    olds,ref_60=sources(world,candidates,data60,p)
    old_forms=set(seen)|{meaning(x,ks) for x in [*ref_59,*ref_60]}
    good=[];unresolved=0;const=0;identity=0
    for r in available:
        n=world.nf((r["tool"],X))
        if n is None:unresolved+=1
        elif not open_x(n):const+=1
        elif n==("v",0):identity+=1
        else:good.append(r)
    counts=Counter();output=[]
    for h,src in sorted(olds.items()):
        original=candidates[h]["action"]
        proof={};miss=[]
        for r in good:
            rep=subst(original,(r["tool"],X))
            n=world.nf(rep)
            counts["factor_hypotheses_tested"]+=1
            if n is None:
                miss.append(r["tool"]);continue
            match=digest(n)
            if match!=h and match in candidates:
                need(n==world.nf(candidates[match]["action"]),"incorrect exact factor match")
                counts["found_distinct_factors_with_role_multiplicity"]+=1
                proof.setdefault(match,[]).append(r)
        counts["distinct_source_target_factors"]+=len(proof)
        choice_count=len(candidates[h]["sources"])
        for q in src:
            passed=0;out=[];eq=q["raw"]
            for g,roles in sorted(proof.items()):
                t=candidates[g]["action"]
                want=body(eq,t);k=kpair(j(want))
                if meaning(k,ks) in old_forms:
                    counts["known_target_law_excluded"]+=1
                    continue
                rr=roles[0];stage=subst(original,(rr["tool"],X))
                out.append({"target_scope":g,"target_action":j(t),"target_equation":j(want),"target_key":k,
                            "factor_bridge":rr,"other_verified_bridges":[x["tool"] for x in roles[1:]],
                            "factor_equation":j((t,stage)),"old_substituted_equation":j(body(eq,stage)),
                            "rule":"UNIFORM_SUBSTITUTION_THEN_GUARD_FACTOR"})
                passed+=1
            comparator=None
            if not miss and not unresolved and good:
                for g in sorted(candidates,key=lambda t:(abs(size(candidates[t]["action"])-size(original)),
                            abs(len(candidates[t]["sources"])-choice_count),t)):
                    if g==h or g in proof:continue
                    w=body(eq,candidates[g]["action"]);k=kpair(j(w))
                    if meaning(k,ks) not in old_forms:
                        comparator={"scope":g,"target_action":j(candidates[g]["action"]),"target_equation":j(w),"target_key":k}
                        break
            counts["transfers_proposed"]+=passed
            counts["matched_comparators_proposed"]+=int(comparator is not None)
            output.append({"source_scope":h,"source_action":j(original),"source_law":j(eq),"old_proof":q["source_theorem"],
                           "old_global_counterexample":q["closed_counterexample"],"source_roles":q["source_roles"],"prior_proof_guard":j(q["old_guard"]),
                           "transfers":out,"nonfactoring_comparator":comparator,"unresolved_factor_bridges":miss,
                           "all_factored_scope_keys":sorted(proof)})
    return {"prior_scope_count":len(candidates),"prior_source_scope_count":len(olds),
            "bridge_contexts":available,"unresolved_bridge_actions":unresolved,"constant_bridge_actions":const,
            "identity_bridge_actions":identity,"eligible_bridge_contexts":good,"scope":dict(counts),
            "prospective_law_attempts":output,"target_direct_evaluations_by_constructor":0,
            "normalizer_usage":world.normal_stats}
