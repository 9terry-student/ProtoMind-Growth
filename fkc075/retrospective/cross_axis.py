"""After-lock case study, not a replacement H1. Inspect an actual two-variable generalization."""
from collections import Counter
import gzip,json
from pathlib import Path
from zipfile import ZipFile
from fkc045 import verify as V
from fkc046.verify import canonical
from fkc047.provenance import node_pairs,lgg
from fkc053 import lambda_check as L
from fkc053.verify import need,equation
from fkc058.run import write
from fkc064 import algebra as A
from fkc075 import atlas
from fkc075.run import plan_for
from fkc075.source import ROOT,member
from .lazy_sk import Machine,Bound,check


def derive(start,rules):
    """One use of each distinct recorded witness in order, not a full historical rewrite trace."""
    if not rules:
        yield start,[]
        return
    k=rules[0];l,r=V.parse_key(k)
    for i,side in enumerate(start):
        for path,term in node_pairs(side):
            e={}
            if V.match(l,term,e):
                new=list(start);new[i]=V.put_at(side,path,V.subst(r,e))
                for pair,rest in derive(tuple(new),rules[1:]):
                    yield pair,[{"key":k,"side":i,"path":path,"bindings":{str(a):V.J(b) for a,b in e.items()}}]+rest


def variants(t,two,db,values):
    # A post-hoc separation test, detached and never presented to a learner.
    pending=0
    for i in range(len(values)):
        if values[i]==values[0]:continue
        tau=V.subst(t,{0:i});target=V.subst(two[1],{0:i,1:tau})
        choices=[tau,target,V.subst(two[1],{0:0,1:tau}),V.subst(two[1],{0:i,1:16})]
        try:v=[db.normal(q,budget=10000) for q in choices]
        except Bound:
            pending+=1;continue
        if v[0]==values[16] or v[1] in (v[2],v[3]):continue
        need([L.norm(L.lower(q,values)) for q in choices]==v,"independent ground separation mismatch")
        return {"x":i,"y":V.J(tau),"normal_forms_y_Gxy_G0y_Gx16":v,"earlier_censored":pending}
    return {"x":None,"earlier_censored":pending}


def study():
    p=plan_for("confirmatory");s=54113;c=p["cohort"];t=p["periods"];j=str(t)
    receipt,=(x for x in json.loads((ROOT/"results"/f"{c}_archive_receipts.json").read_bytes()) if x["seeds"]==[s])
    with ZipFile(ROOT/"results"/receipt["name"]) as z:
        state,h=member(z,receipt,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
        tr,w=member(z,receipt,f"{s}/shared-P{t:02d}.trace.json.gz")
    cp=state["final_checkpoint"];obs=tr["constructor_inputs_exact"][j];cycle=tr["audit"][j]["cycle"]
    ids=obs["tools"];values=L.tool_terms(cp,ids);m=Machine(cp,ids);controls=check()
    keys=A.alias_map(values);need(tuple(keys)==tuple(range(len(ids))),"tool alias")
    def true(k):
        u,v=V.parse_key(k);out=m.normal(u)
        need(out==m.normal(v)==L.norm(L.lower(u,values))==L.norm(L.lower(v,values)),"two mathematical referees disagree")
        return out
    prev=atlas.read(p,s);prior=prev["proofs"];need(not prev["extra_observations"],"observations")
    occurrences=tr["relations"][j]["events"];serial,e=next((i,r) for i,r in enumerate(occurrences,1) if r["source"]=="law_lgg")
    need(sum(v["source"]=="law_lgg" for v in occurrences)==1,"wrong case")
    g=e["child"];ak,bk=e["parents"];a,b,two=[V.parse_key(k) for k in (ak,bk,g)]
    need(set(e["parents"])<=set(cycle["carried_in_keys"]) and g in cycle["active_out_keys"]
         and ak in prior and bk in prior and g not in prior and max(prior[ak][0],prior[bk][0])<t
         and canonical(*lgg(a,b))==canonical(*two),"not the actual carried generalization")
    aw,bw=A.match(two,a),A.match(two,b)
    need(A.checked_application(two,a,aw) and A.checked_application(two,b,bw) and A.independent_has(two,a)
         and A.independent_has(two,b) and all(not A.independent_has(x,y) and A.match(x,y) is None
                                           for x,y in ((a,two),(b,two),(a,b),(b,a))),"non-strict or comparable inputs")
    need(dict(aw[1])=={0:0,1:("V",0)} and dict(bw[1])=={0:("V",0),1:16},"case identity changed")
    old=set(prior);old.update(x["child"] for x in occurrences[:serial-1])
    bank=[(k,V.parse_key(k)) for k in sorted(old)]+[(r["key"],r["term"]) for r in A.foundational(values,keys)]
    first=[k for k,pair in bank if A.match(pair,a) is not None and A.match(pair,b) is not None]
    second=[k for k,pair in bank if A.independent_has(pair,a) and A.independent_has(pair,b)]
    need(first==second,"earlier covering schema disagreement")
    general=true(g);parents=[{"key":k,"value":true(k),"first_proof":prior[k],"specialization":A.encode(y)}
                            for k,y in ((ak,aw),(bk,bw))]
    count=Counter();stored=[];seen={canonical(*x) for k,x in bank};seen.add(canonical(*two))
    for i,r in enumerate(occurrences[serial:],serial+1):
        key=r["child"];target=canonical(*V.parse_key(key));novel=target not in seen;seen.add(target)
        if g not in r["parents"]:continue
        count["same_review_children"]+=1;count["first_exact_spelling"]+=novel;count["active_at_exit"]+=key in cycle["active_out_keys"]
        ps=r["parents"];origin=ps[0];term=V.parse_key(origin)
        need(r["lane"]=="revision" and g in ps[1:],"unexpected lane")
        fits=[steps for q,steps in derive(term,ps[1:]) if canonical(*q)==target]
        need(fits,"no independently reconstructable parent chain")
        steps=fits[0];y,=(V.T(q["bindings"]["1"]) for q in steps if q["key"]==g)
        count["independent_chain"]+=1
        for z in ps:true(z)
        true(key);literal=y!=16;count["second_argument_not_literal_column_16"]+=literal
        count["second_argument_contains_open_input"]+=bool(V.tvars(y))
        sep=variants(y,two,m,values);count["detached_output_separated_from_both_slices"]+=sep["x"] is not None
        stored.append({"event":i,"child":key,"first_spelling":novel,"active":key in cycle["active_out_keys"],
                       "ordered_revision_parents":ps,"witnesses_with_one_use_per_listed_rule":len(fits),
                       "one_reconstruction":steps,"second_argument":V.J(y),"separation":sep})
    return {"scope":"Postselected same-review case only. Reconstructed witness, not an exhaustive rewrite trace or a causal revision deletion.",
           "seed":s,"period":t,"trace_sha256":w,"checkpoint_sha256":h,"actual_relation_ordinal":serial,
           "generalization":g,"normalized_meaning":general,"earlier_actual_parents":parents,
           "known_form_count_including_SK":len(bank),"earlier_direct_schemas_of_both":first,
           "new_machine_controls":controls,"counts":dict(count),"same_review":stored}


if __name__=="__main__":
    q=study();write(ROOT/"retrospective"/"cross_axis.json",q);print(q["counts"],q["earlier_direct_schemas_of_both"],flush=True)
