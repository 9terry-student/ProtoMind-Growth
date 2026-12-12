"""Detached proof of earlier-law -> exact ground -> true novel threshold qualification."""
from collections import Counter,defaultdict
from functools import lru_cache

from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need
from fkc057.transfer import meaning,tools
from fkc063.ancestry import observed_old,reviews
from fkc064.algebra import alias_map,expression,independent_has
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import verify_feedback

FAMILIES={"shared_abs":"min_shared_support","erase_abs":"min_erase_support","plotkin_lgg":"min_lgg_support"}


def indexes(cp,thresholds,policy):
    e=cp["online_endo_state"]; keys=[kpair(z) for z in e["gk_pair"]]
    need(e["v"]==2 and len(keys)==len(set(keys)) and e["params"]["support_policy"]==policy
         and {k:e["params"][v] for k,v in FAMILIES.items()}==thresholds,"different native ground identity or threshold rule")
    support=defaultdict(list);seen=set()
    for a,b,r,i in e["edge_to_gk"]:
        st=(a,b,r)
        need(st not in seen and 0<=i<len(keys),"invalid native exact ground support")
        seen.add(st);support[keys[i]].append(st)
    return e, set(keys), {k:sorted(z) for k,z in support.items()}


def key_for(l,r):
    row=V.orient(l,r)
    return V.key(*row[:2]) if row is not None else None


def form(key):
    return tuple(map(V.T,equation(key)))


def checked_ground(key,row,ext,ld,closed,values,reps):
    f,a,v=row["exact_raw_application"][1:]
    need(all(k in reps for k in (f,a,v)),"active ground lacks a complete native representative")
    l,r=(reps[f],reps[a]),reps[v]
    need(not (V.tvars(l)|V.tvars(r)) and key_for(l,r)==key,"closed native ground does not have this raw supportive representation")
    for term,e in ((reps[f],f),(reps[a],a),(r,v)):
        need(L.norm(L.lower(term,values))==closed(e),"native ground representative has wrong exact pure S/K value")
    ground=form(key)
    need(L.opens(ground,values),"new reported active ground proposition fails independent proof")
    return {"key":key,"native_presented_operands":[V.J(reps[f]),V.J(reps[a])],
            "native_presented_raw_return":V.J(reps[v]),"active_exact_raw_supporters":[[f,a,v]],
            "transition_cache_row_sha256":digest(row["exact_raw_application"])}


def by_ground(p,ld,cp,before_keys,now,support,ext,rows,closed,t,c):
    need(before_keys<=now,"native authentic cumulative ground-key inventory lost an earlier key")
    born=now-before_keys; i0=ld.cuts[t-4]; i1=ld.cuts[t];tracked={}
    vals=L.tool_terms(ld.core,ext["tool_eids"])
    reps={e:V.T(q) for e,q in ext["rep_tree"]}
    compiled={tuple(w["exact_raw_application"][1:]):w for w in rows.values()
              if i0<=w["exact_raw_application"][0]<i1 and t-4<w["app_period"]<=t}
    c["first_native_structural_ground_keys"]+=len(born)
    for k in sorted(born):
        supporters=support.get(k,[])
        hits=[compiled[edge] for edge in supporters if edge in compiled]
        if not hits:continue
        c["first_ground_keys_with_exact_verified_feedback_support"]+=1
        if len(supporters)!=1:
            c["first_ground_keys_mixed_raw_support"]+=1;continue
        row,=hits
        if row["resolution_kind"]!="cached_shortcut" or row["rewritten_path_also_uses_outer_exact_pair"]:
            c["sole_first_ground_feedback_excluded_for_resolution_kind"]+=1;continue
        if not any(g["actual_earlier_open_proof"] is not None for g in row["active_native_rules"]):
            c["sole_cached_ground_without_earlier_witnessed_open_theory"]+=1;continue
        need(row["snapshot_period"]<row["app_period"]<=t,"invalid temporal source of first synchronized ground")
        try:
            ev=checked_ground(k,row,ext,ld,closed,vals,reps)
        except (AssertionError,RecursionError):
            c["independent_ground_normalization_unresolved"]+=1;continue
        tracked[k]={**ev,"ground_birth_review":t,"actual_origin_feedback":row}
    c["independently_proved_first_ground_births_attributed_to_past_theory"]+=len(tracked)
    return tracked


def terms(t):
    yield t
    if V.is_app(t):
        yield from terms(t[0]);yield from terms(t[1])


def replace(t,selected,new):
    if t==selected:return new
    if V.is_app(t):return tuple(replace(x,selected,new) for x in t)
    return t


def erase_one(t):
    if type(t) is int:
        yield ("V",0)
        return
    for q in erase_one(t[0]):yield (q,t[1])
    for q in erase_one(t[1]):yield (t[0],q)


def anti_unify(a,b):
    memo={}
    def walk(x,y):
        if x==y:return x
        if V.is_app(x) and V.is_app(y):return walk(x[0],y[0]),walk(x[1],y[1])
        return ("V",memo.setdefault((x,y),len(memo)))
    return walk(a[0],b[0]),walk(a[1],b[1])


@lru_cache(maxsize=15000)
def shaped(tag,keys,child):
    if tag in ("erase_abs","shared_abs") and len(keys)==1:
        l,r=form(keys[0])
        need(not (V.tvars(l)|V.tvars(r)),"recorded closed abstraction evidence is open")
        if tag=="erase_abs":
            return V.size(r)<V.size(l) and any(key_for(v,r)==child for v in erase_one(l))
        return any(key_for(replace(l,x,("V",0)),replace(r,x,("V",0)))==child for x in set(terms(l))&set(terms(r)))
    if tag=="plotkin_lgg" and len(keys)==2 and keys[0]!=keys[1]:
        a,b=map(form,keys)
        need(not frozenset().union(*(V.tvars(x) for pair in (a,b) for x in pair)),"recorded anti-unification ground is open")
        l,r=anti_unify(a,b)
        return V.is_app(l) and bool(V.tvars(l)) and V.tvars(r)<=V.tvars(l) and key_for(l,r)==child
    return False


def score(ev,known_ground,available,t,thresholds,c):
    """Read exact native historical support multiplicity, not a simulated intervention."""
    src=ev["source"]; typed=ev["typed"]; xs=typed["threshold_roles"]
    need(src in thresholds and len(xs)==typed["support"] and xs and xs[0]==typed["generator"]
         and xs[0][0]==src and len(xs)>=thresholds[src],"wrong actual native support path, generator or threshold")
    known_family={"shared_abs","erase_abs"} if src!="plotkin_lgg" else {"plotkin_lgg"}
    attributed=[]
    for j,(tag,keys) in enumerate(xs):
        need(tag in known_family and (len(keys)==2 if tag=="plotkin_lgg" else len(keys)==1)
             and all(k in known_ground for k in keys),"invalid actual ordered extractor support family or input")
        used=[(i,k,available[k]) for i,k in enumerate(keys) if k in available]
        if used:attributed.append({"role_index":j,"kind":tag,"ground_keys":keys,"linked":used})
    if not attributed:return None
    for tag,ks in xs:
        need(shaped(tag,tuple(ks),ev["child"]),"recorded inductive premise cannot independently construct the child formula")
    need(all(x["ground_birth_review"]<=t and x["actual_origin_feedback"]["app_period"]<=t
             for a in attributed for _,_,x in a["linked"]),"extractor support appears before genuine ground birth")
    score,threshold=len(xs),thresholds[src]
    removed=len(attributed); n=score-removed
    return {"roles_at_birth":score,"threshold":threshold,"after_omitting_attributed_exact_roles":n,
            "group_marginal":n<threshold,"one_role_marginal":score-1<threshold,
            "feedback_role_at_generator_index":attributed[0]["role_index"]==0,
            "qualified_feedback_support_roles":attributed,
            "feedback_roles_all_same_review":all(x["ground_birth_review"]==t for a in attributed for _,_,x in a["linked"]),
            "has_at_least_one_older_feedback_ground":any(x["ground_birth_review"]<t for a in attributed for _,_,x in a["linked"])}


def assess(p,previous,logs,snapshots):
    b=p["boundary"]; ts=[b,*p["blocks"]];ld=Ledger(snapshots,ts); closed=closed_values(ld.core)
    thresholds=p["native_support_thresholds"];policy=p["native_support_policy"]
    named=tools(ld.core,ld.tools); amap=alias_map(named)
    tag=lru_cache(maxsize=None)(lambda k:meaning(k,named))
    norm=lru_cache(maxsize=None)(lambda k:expression(k,amap))
    known=set(observed_old(previous,snapshots[b],named,b))
    earlier={}; last=0
    for t,rr,_,_ in reviews(previous):
        need(last+4==t and t<=b,"wrong earlier native feedback proof history")
        last=t
        for e in rr["events"]:earlier.setdefault(e["child"],{"period":t,"lane":e["lane"],"source":e["source"]})
    need(last==b,"incomplete native proof scope at the exact prior boundary")
    _,old_ground,_=indexes(snapshots[b],thresholds,policy)
    births={};scopes={};active={};dormant={};tested=[];accepted=[];C=Counter(earlier_known_forms=len(known))
    for log,t,prev in zip(logs,p["blocks"],ts[:-1],strict=True):
        key=str(t);cp=snapshots[t];c=Counter();cy=log["audit"][key]["cycle"];ra=log["relations"][key]
        cert=verify_feedback(ld,log,snapshots[prev],cp,earlier,closed,c)
        ext,gs,sup=indexes(cp,thresholds,policy)
        newborn=by_ground(p,ld,cp,old_ground,gs,sup,ext,cert,closed,t,c);old_ground=gs
        need(not (newborn.keys()&births.keys()),"duplicate attributed birth")
        births.update(newborn)
        vals=L.tool_terms(ld.core,ext["tool_eids"])
        active[t]={tag(k) for k in cy["active_out_keys"]};dormant[t]={tag(k) for k in cy["dormant_out_keys"]}
        for n,ev in enumerate(ra["events"],1):
            k=ev["child"];sig=tag(k);fresh=sig not in known
            known.add(sig)
            earlier.setdefault(k,{"period":t,"lane":ev["lane"],"source":ev["source"]})
            if ev["lane"]!="extract":continue
            c["actual_native_extractions"]+=1; c["first_seen_extractions"]+=int(fresh)
            if ev["source"] not in FAMILIES:
                need(ev["source"]=="iter_lift" and not ev["typed"],"unexpected native extraction form")
                c["iter_lift_not_direct_ground_support_assay"]+=1;continue
            c["native_typed_threshold_extractions"]+=1
            q=score(ev,gs,births,t,thresholds,c)
            if not q:continue
            c["typed_extractions_with_actual_feedback_support"]+=1
            c["actual_feedback_support_role_entries"]+=len(q["qualified_feedback_support_roles"])
            c["actual_generator_involved_feedback"]+=int(q["feedback_role_at_generator_index"])
            c["actual_feedback_group_marginal_before_novelty"]+=int(q["group_marginal"])
            sources=sorted({u["key"] for role in q["qualified_feedback_support_roles"]
                            for _,_,x in role["linked"] for u in x["actual_origin_feedback"]["active_native_rules"]})
            need(bool(sources),"missing actually used producer rule")
            simpler=sorted(k0 for k0 in sources if independent_has(norm(k0),norm(k)))
            theorem=bool(V.tvars(V.T(equation(k)[0]))|V.tvars(V.T(equation(k)[1])))
            try:
                need(L.opens(equation(k),vals),"actual extraction result fails independent pure S/K proof")
            except (AssertionError,RecursionError):
                c["independent_child_semantic_normalization_unresolved"]+=1;continue
            yes=q["group_marginal"] and fresh and theorem and not simpler
            rec={"child":k,"period":t,"actual_native_relation_event_ordinal":n,"source":ev["source"],"native_event":ev,
                 "first_seen":fresh,"open":theorem,"actual_source_rules":sources,"child_is_literal_instance_of":simpler,
                 "active_at_birth":sig in active[t],"dormant_at_birth":sig in dormant[t],
                 "qualifying_marginal_novel_abstraction":yes,**q}
            tested.append(rec)
            c["actual_feedback_supported_nonfirst_child"]+=int(not fresh)
            c["actual_feedback_supported_child_relative_single_source_instance"]+=int(bool(simpler))
            if yes:
                accepted.append(rec); c["qualifying_novel_abstraction_supported_by_early_theory"]+=1
                c["qualified_single_role_alone_marginal"]+=int(q["one_role_marginal"])
                c["qualified_older_ground_from_previous_review"]+=int(q["has_at_least_one_older_feedback_ground"])
        for k in list(log["calls"][key]["raw"])+cy["carried_in_keys"]+cy["active_out_keys"]+cy["dormant_out_keys"]+cy["expansion_input_keys"]:
            known.add(tag(k))
        C.update(c);scopes[t]=dict(c)
    for rec in tested:
        sig=tag(rec["child"])
        rec["actual_post_birth_pool_by_review"]=[[t,"active" if sig in active[t] else "dormant" if sig in dormant[t] else "neither"] for t in active if t>=rec["period"]]
    for k in ("qualifying_novel_abstraction_supported_by_early_theory","typed_extractions_with_actual_feedback_support",
              "actual_feedback_group_marginal_before_novelty","independent_ground_normalization_unresolved",
              "independent_child_semantic_normalization_unresolved","qualified_older_ground_from_previous_review"):
        C[k]+=0
    need(len(accepted)==C["qualifying_novel_abstraction_supported_by_early_theory"],"qualified induction receipt count mismatch")
    C["qualified_active_at_birth"]=sum(x["active_at_birth"] for x in accepted)
    C["qualified_active_at_terminal"]=sum(x["actual_post_birth_pool_by_review"][-1][1]=="active" for x in accepted)
    return {"scope":dict(C),"review_census":scopes,"primary_verified_chains":accepted,
            "all_tested_feedback_related_child_proofs":tested,"certified_new_feedback_ground_births":list(births.values()),
            "verified_cache_prefix_cuts":ld.cuts,"exact_native_application_tape_sha256":digest(ld.rows)}
