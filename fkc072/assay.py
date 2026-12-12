"""Detached validation of real trace→ground→fresh-open proof ancestry."""
from collections import Counter,defaultdict
from functools import lru_cache

from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair,need,raw
from fkc057.transfer import meaning,tools
from fkc063.ancestry import observed_old,reviews
from fkc065.ground import Ledger
from fkc070.bank import closed_receipt,closed_values
from .run import MECHANISMS,OPS

COUNTERS=("online_law_evals_saved","online_uncached_rewrite_execs","online_law_hits")


def insert(t,path,new):
    if not path:return new
    need(V.is_app(t) and type(path[0]) is int and path[0] in (0,1),"invalid native rewrite path")
    return (insert(t[0],path[1:],new),t[1]) if not path[0] else (t[0],insert(t[1],path[1:],new))


def locate(t,path):
    for p in path:
        need(type(p) is int and p in (0,1) and V.is_app(t),"invalid rewrite path into a leaf")
        t=t[p]
    return t


def match(p,t,env):
    if type(p) is int:return p==t
    if V.is_var(p):
        key=str(p[1])
        if key in env:return env[key]==t
        env[key]=t;return True
    return V.is_app(t) and match(p[0],t[0],env) and match(p[1],t[1],env)


def subst(p,env):
    if type(p) is int:return p
    if V.is_var(p):return env[str(p[1])]
    return tuple(subst(q,env) for q in p)


def replay_rewrite(z,s):
    """Independent literal contextual replay, no native rewriter or name-based matching."""
    start,end=V.T(z["orig"]),V.T(z["rewritten"])
    ids=s["tool_eids"]; laws=s["laws"]
    need(V.is_app(start) and not (V.tvars(start)|V.tvars(end)) and V.size(start)>V.size(end) and bool(z["trace"]),
         "law-mediated native event does not shorten a closed actual application")
    t=start;actual=[]
    for step in z["trace"]:
        i=step["law_idx"];p=step["path"]
        need(type(i) is int and 0<=i<len(laws) and step["direction"]=="fwd" and type(p) is list,
             "invalid active-snapshot rule identity or direction")
        lr=laws[i]; a,b=(V.T(lr[k]) for k in ("lhs","rhs")); env={}
        need(lr["status"]=="PROVED" and type(step["subst"]) is dict and match(a,locate(t,p),env)
             and env=={k:V.T(v) for k,v in step["subst"].items()}
             and all(str(x) in env for x in V.tvars(b)),"rewrite substitution or active proof does not match")
        t=insert(t,p,subst(b,env));actual.append(i)
    need(t==end and sorted({laws[i].get("source","unknown") for i in actual})==z["rule_sources"],
         "rewrite trace fails to produce its reported exact native endpoint")
    return tuple(actual)


def replay_tree(t,ids,ld,upper,used):
    if type(t) is int:
        need(0<=t<len(ids),"invalid closed trace tool index")
        return ids[t]
    need(V.is_app(t),"open term in a closed execution trace")
    l=replay_tree(t[0],ids,ld,upper,used)
    r=replay_tree(t[1],ids,ld,upper,used)
    i,out=ld.pairs.get((l,r),(-1,None))
    need(0<=i<upper and out is not None,"missing exact data dependency in the native chronological cache")
    used.add(i);return out


def counters(cp):
    return [cp[x] for x in COUNTERS]


def verify_feedback(ld,log,before,after,actual_proofs,closed,c):
    """Bind complete native feedback census to the exact checkpoint and verify isolated roots."""
    e=log["law_provenance"];start=before["completed_periods"];end=after["completed_periods"]
    cut=len(before["app_cache"]);tail=len(after["app_cache"]);bank=len(before["id_key"]);full=len(after["id_key"])
    need(e["schema"]=="FKC072_NATIVE_LAW_RW_1" and set(e["periods"])=={str(q) for q in range(start+1,end+1)}
         and set(e["feedback"])<=set(e["periods"]) and e["start_feedback_counters"]==counters(before)
         and e["end_feedback_counters"]==counters(after),"incomplete native observer tape or counters")
    a0=before["online_law_snapshot_count"]-1; a1=after["online_law_snapshot_count"]-1
    adopted=e["snapshots"];s=before["online_law_snapshot"]
    need(a1==a0+1 and a0>=0 and set(adopted)=={str(a0),str(a1)} and adopted[str(a0)]==s
         and adopted[str(a1)]==after["online_law_snapshot"]
         and s["period"]==start and adopted[str(a1)]["period"]==end
         and s["source"]=="endogenous_unified" and s["tool_eids"]==before["online_theory"]["teids"],
         "archived active snapshot does not match the exact live native vocabulary and seam")
    values=L.tool_terms(ld.core,s["tool_eids"])
    law_cache={}; rows={}; stats=[0,0,0]; previous_trace_ordinal=-1
    checked_root=lru_cache(maxsize=None)(lambda i:closed_receipt(ld,i,closed))
    for t in range(start+1,end+1):
        live=e["periods"][str(t)]; p0,p1=live["app"]; q0,q1=live["bank"]
        counts=live["counter_delta"]; native=after["period_logs"][t-1]
        hits=Counter(x["resolution_kind"] for x in e["feedback"].get(str(t),[]))
        need(p0==cut<=p1<=tail and q0==bank<=q1<=full and native["period"]==t
             and q1==native["bank_size_cum"] and counts[0]==native["online_law_evals_saved_delta"]
             and counts[2]==native["online_law_hits_delta"] and set(hits)<=set(MECHANISMS)
             and counts[:2]==[hits[m] for m in MECHANISMS] and sum(counts[:2])<=counts[2],
             "native observer feedback counters, period scope, or bank prefix disagree")
        cut,bank=p1,q1
        stats=[x+y for x,y in zip(stats,counts,strict=True)]
        c["native_successful_feedback_rows"]+=sum(counts[:2])
        c["native_shortening_rewrites_without_recorded_success"]+=counts[2]-sum(counts[:2])
        c["new_raw_application_rows"]+=p1-p0
        for z in e["feedback"].get(str(t),[]):
            f,g,h=(z[k] for k in ("fi","ai","resolved_eid"));kind=z["resolution_kind"]
            i,res=ld.pairs.get((f,g),(-1,None))
            need(all(type(a) is int and 0<=a<q1 for a in (f,g,h)) and p0<=i<p1 and res==h
                 and z["snapshot_idx"]==a0 and z["period"]==t and i>previous_trace_ordinal,"law trace is not a new exact native raw row")
            previous_trace_ordinal=i
            c["native_feedback_"+kind]+=1
            steps=replay_rewrite(z,s)
            orig=V.T(z["orig"]); rw=V.T(z["rewritten"]); ids=s["tool_eids"]
            deps=set();inside=set()
            need(tuple(replay_tree(k,ids,ld,i,deps) for k in orig)==(f,g),"native original encoded different raw operands")
            need(replay_tree(rw,ids,ld,p1 if kind=="uncached_rewrite_exec" else i,inside)==h,
                 "the exact rewritten native evaluation cannot give the recorded result")
            overlap=i in inside
            need(overlap or all(j<i for j in inside),"a non-overlapping rewrite must finish all RHS work before outer insertion")
            c["uncached_outer_also_used_in_rewritten_subtree"]+=int(overlap)
            antecedents=[]
            try:
                for j in dict.fromkeys(steps):
                    if j not in law_cache:
                        row=s["laws"][j]; G=[row["lhs"],row["rhs"]]
                        need(L.opens(G,values),"active prior open rewrite rule fails independent pure S/K proof")
                        key=kpair(G);was=actual_proofs.get(key)
                        isopen=bool(V.tvars(V.T(G[0]))|V.tvars(V.T(G[1])))
                        law_cache[j]={"law_idx":j,"key":key,"actual_earlier_open_proof":was if isopen and was is not None and was["period"]<=s["period"] else None}
                    antecedents.append(law_cache[j])
                actual=checked_root(i)
                for j in deps|inside:checked_root(j)
                need(all(L.norm(L.lower(x,values))==closed(e) for x,e in zip(orig,(f,g),strict=True)),
                     "independent raw operand proof does not match the original native expression")
                norm=closed(h)
                need(all(L.norm(L.lower(x,values))==norm for x in (orig,rw)),
                     "native rewritten equation or resulting raw return is not independently true")
            except (AssertionError,RecursionError):
                c["feedback_independent_normalization_unresolved"]+=1;continue
            has=any(x["actual_earlier_open_proof"] for x in antecedents)
            c["proved_exact_native_feedback_rows"]+=1
            c["feedback_with_earlier_actual_open_proof"]+=int(has)
            c["feedback_without_earlier_actual_open_proof"]+=int(not has)
            rows[i]={"exact_raw_application":actual,"app_period":t,"snapshot_index":a0,"snapshot_period":s["period"],
                     "resolution_kind":kind,"trace_sha256":digest(z),"rewrite_steps":list(steps),"active_native_rules":antecedents,
                     "original_operand_dependencies":sorted(deps),"rewritten_endpoint_dependencies":sorted(inside),
                     "independent_rhs_normal_form_sha256":digest(norm),"rewritten_path_also_uses_outer_exact_pair":overlap}
    need(cut==tail and bank==full and [x-y for x,y in zip(counters(after),counters(before),strict=True)]==stats,
         "native per-period rows, bank or feedback counts do not reach the exact checkpoint")
    return rows


def intrinsic_ground(G,ids):
    Lhs,Rhs=G
    need(isinstance(Lhs,list) and len(Lhs)==2 and all(type(k) is int and 0<=k<len(ids) for k in [*Lhs,Rhs]),
         "ground premise is not an exact indexed native direct application")
    return tuple(ids[k] for k in [*Lhs,Rhs])


def input_support(cp,log,period,ld):
    """Independently reconstruct exact active raw-edge support from the sealed extractor."""
    key=str(period); inp=log["constructor_inputs_exact"][key]; call=log["calls"][key]; ctx=call["context"];e=cp["online_endo_state"]
    live=log["law_provenance"]["ground_support"][key]
    need(inp["tools"]==ctx["tools"]==e["tool_eids"] and inp["kw"]==ctx["kwargs"]
         and [[x["lhs"],x["rhs"]] for x in inp["red"]]==ctx["red"]
         and [[x["lhs"],x["rhs"]] for x in inp["bal"]]==ctx["bal"]
         and live["cache_prefix_at_constructor_entry"]==len(cp["app_cache"])==log["scopes"][key]["application_count"],
         "constructor did not consume this exact ground evidence after the observation")
    alias={kpair(g):g for g in inp["kw"]["ground_eqs"]}
    need(len(alias)==len(inp["kw"]["ground_eqs"]),"duplicate live ground premise")
    edge={}; support=defaultdict(list);keys=[kpair(q) for q in e["gk_pair"]]
    for f,a,r,j in e["edge_to_gk"]:
        k=keys[j]
        if k in alias:
            t=(f,a,r); i,out=ld.pairs.get((f,a),(-1,None))
            need(0<=i<live["cache_prefix_at_constructor_entry"] and out==r and t not in edge,
                 "ground registered as supported by a non-actual native cache row")
            need(intrinsic_ground(alias[k],inp["tools"])==t,"named direct ground marks a different raw EID tuple")
            support[k].append(list(t));edge[t]=k
    need(set(support)==set(alias),"exact live ground term has no active extractor receipt")
    used={kpair(x["evidence"]["parent_ground"]) for x in call["events"] if x["source"] in OPS}
    need(live["active_exact_raw_support"]=={k:sorted(support[k]) for k in used},
         "constructor-time ground attribution differs from independent extractor checkpoint")
    return inp,alias,edge,support,{tuple(q[:3]) for q in e["edge_to_gk"]}


def is_ground_consequence(ev):
    """Independent overlap mechanics with saved un-oriented construction sides."""
    e=ev["evidence"]; g=tuple(map(V.T,e["parent_ground"]))
    law,=e["parent_laws"];a,b=map(V.T,law)
    x,y=(g if ev["source"]==OPS[0] else g[::-1])
    expected="reduce_gl_to_gr" if ev["source"]==OPS[0] else "expand_gr_to_gl"
    need(e["derivation_direction"]==expected and not (V.tvars(x)|V.tvars(y)),"wrong recorded ground direction and role")
    goal=tuple(map(V.T,e["unoriented_pair"]))
    named=V.orient(*goal)
    need(named is not None and V.key(*named[:2])==ev["key"],
         "unoriented actual result disagrees with the stated open consequence")
    def walks(term,p=()):
        if V.is_var(term):return
        yield p,term
        if V.is_app(term):
            for i,q in enumerate(term):yield from walks(q,p+(i,))
    def ground_fit(pat,closed,env):
        return match(pat,closed,env)
    def subpart(t,env):
        if type(t) is int:return t
        if V.is_var(t):return env.get(str(t[1]),t)
        return tuple(subpart(q,env) for q in t)
    for target,opposite in ((a,b),(b,a)):
        for path,site in walks(target):
            if ev["source"]==OPS[0] and not V.is_app(site):continue
            env={}
            if ground_fit(site,x,env) and (insert(subpart(target,env),path,y),subpart(opposite,env))==goal:
                return True
    return False


def assess(p,previous,logs,snapshots):
    b=p["boundary"]; ts=[b,*p["blocks"]]
    ld=Ledger(snapshots,ts); closed=closed_values(ld.core); ns=tools(ld.core,ld.tools)
    tag=lru_cache(maxsize=None)(lambda k:meaning(k,ns)); known=set(observed_old(previous,snapshots[b],ns,b))
    actual={};last=0
    for t,r,_,_ in reviews(previous):
        need(t==last+4 and t<=b,"inherited native proofs do not cover exact prior history");last=t
        for e in r["events"]:
            actual.setdefault(e["child"],{"period":t,"lane":e["lane"],"source":e["source"]})
    need(last==b,"wrong boundary of authenticated prior continuation")
    initial=len(known);c=Counter(); all_rows={}; ground_rows=set(); used_rows=set(); exclusive_rows=set()
    by_period={}; chains=[]; active={}; seen_as_any_ground=set(); seen_vocabulary_ready=set()
    for log,t,prev in zip(logs,p["blocks"],ts[:-1],strict=True):
        r=log["relations"][str(t)];call=log["calls"][str(t)];cy=log["audit"][str(t)]["cycle"]
        check=Counter()
        fresh=verify_feedback(ld,log,snapshots[prev],snapshots[t],actual,closed,check)
        need(not (set(fresh)&set(all_rows)),"duplicate feedback ordinal across reviews")
        all_rows.update(fresh)
        inp,g,edges,support,active_ground_edges=input_support(snapshots[t],log,t,ld)
        current_tools=set(inp["tools"])
        vals=L.tool_terms(ld.core,inp["tools"]); by_key=defaultdict(list)
        for i,a in all_rows.items():
            f,x,o=a["exact_raw_application"][1:]; k=edges.get((f,x,o))
            if (f,x,o) in active_ground_edges:
                check["verified_feedback_active_any_ground_at_review"]+=1;seen_as_any_ground.add(i)
            if {f,x,o}<=current_tools:
                check["verified_feedback_raw_triplet_all_promoted_at_review"]+=1;seen_vocabulary_ready.add(i)
            if k is None:continue
            by_key[k].append(i); ground_rows.add(i)
            check["verified_feedback_active_direct_ground_at_review"]+=1
        for k in {e["child"] for e in r["events"] if e["lane"]=="extract"}|set(cy["expansion_input_keys"])|set(cy["carried_in_keys"]):
            known.add(tag(k))
        active[t]={tag(k) for k in cy["active_out_keys"]}
        for ev in call["events"]:
            k=ev["key"];m=tag(k);first=m not in known;known.add(m);check["successful_native_child_events"]+=1
            if first:check["first_seen_native_child_events"]+=1
            if ev["source"] not in OPS:continue
            check["native_ground_overlap_child_events"]+=1
            e=ev["evidence"];q=kpair(e["parent_ground"]); candidates=by_key.get(q,[])
            need(q in g and g[q]==e["parent_ground"] and is_ground_consequence(ev),
                 "native parent ground is not the actual valid constructor premise or derivation")
            if not candidates:
                check["ground_children_without_traced_feedback_operand"]+=1;continue
            check["ground_children_with_traced_feedback_operand"]+=1;used_rows.update(candidates)
            if len(support[q])!=1 or len(candidates)!=1:
                check["traced_feedback_child_mixed_ground_attribution"]+=1;continue
            i,=candidates; a=all_rows[i];exclusive_rows.add(i)
            check["ground_children_with_sole_traced_feedback_raw_support"]+=1
            need(support[q]==[a["exact_raw_application"][1:]] and a["app_period"]<=t and i<len(snapshots[t]["app_cache"]),
                 "the attributed feedback edge was not the available exact native parent ground")
            earlier=[x for x in a["active_native_rules"] if x["actual_earlier_open_proof"] is not None]
            if not earlier or a["rewritten_path_also_uses_outer_exact_pair"]:
                check["excluded_feedback_source_or_direct_overlap"]+=1;continue
            if not first or not (V.tvars(V.T(ev["lhs"]))|V.tvars(V.T(ev["rhs"]))):
                check["excluded_repeated_or_closed_child"]+=1;continue
            try:
                need(k not in {x["key"] for x in earlier}
                     and all(L.opens(pair,vals) for pair in ([ev["lhs"],ev["rhs"]],e["parent_ground"],*e["parent_laws"])),
                     "feedback chain endpoint, direct ground, or open copremise fails independent pure S/K proof")
            except (AssertionError,RecursionError):
                check["child_independent_normalization_unresolved"]+=1;continue
            chains.append({"child":k,"child_activity_fingerprint":m,"child_period":t,"child_native_event":ev,"ground":q,
                           "actual_earlier_native_feedback":a,"pre_entry_cache_cut":len(snapshots[t]["app_cache"]),
                           "same_review_app":a["app_period"]==t,"active_at_birth":m in active[t]})
            check["verified_fresh_open_feedback_chains"]+=1
            check["strictly_later_review_chains"]+=int(a["app_period"]<t)
        for e in r["events"]:
            actual.setdefault(e["child"],{"period":t,"lane":e["lane"],"source":e["source"]})
            known.add(tag(e["child"]))
        for k in list(call["raw"])+cy["active_out_keys"]+cy["dormant_out_keys"]:known.add(tag(k))
        c.update(check);by_period[t]=dict(check)
    for q in chains:
        k=q.pop("child_activity_fingerprint")
        q["child_active_trajectory"]=[[t,k in active[t]] for t in active if t>=q["child_period"]]
        q["child_active_at_terminal"]=k in active[ts[-1]]
    for k in ("verified_fresh_open_feedback_chains","strictly_later_review_chains","feedback_independent_normalization_unresolved",
              "child_independent_normalization_unresolved","ground_children_with_traced_feedback_operand",
              "ground_children_with_sole_traced_feedback_raw_support"):
        c[k]+=0
    need(len(chains)==c["verified_fresh_open_feedback_chains"] and len(all_rows)==c["proved_exact_native_feedback_rows"]
         and c["native_successful_feedback_rows"]==len(all_rows)+c["feedback_independent_normalization_unresolved"],
         "feedback attribution report misses native observed results")
    c["historical_known_formulae"]=initial
    c["unique_verified_feedback_records_ever_any_active_ground"]=len(seen_as_any_ground)
    c["unique_verified_feedback_records_ever_all_three_promoted"]=len(seen_vocabulary_ready)
    c["unique_verified_feedback_records_ever_direct_ground"]=len(ground_rows)
    c["unique_verified_feedback_records_ever_actual_ground_parent"]=len(used_rows)
    c["unique_verified_feedback_records_ever_sole_ground_parent"]=len(exclusive_rows)
    c["strict_chain_child_active_at_birth"]=sum(q["active_at_birth"] for q in chains)
    c["strict_chain_child_active_at_terminal"]=sum(q["child_active_at_terminal"] for q in chains)
    return {"scope":dict(c),"review_census":by_period,"verified_chain_receipts":chains,
            "exact_verified_feedback_receipts":list(all_rows.values()),"verified_cache_prefix_cuts":ld.cuts,
            "native_application_tape_sha256":digest(ld.rows)}
