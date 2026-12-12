"""Assess observed questions, formation and use, without translating potential into discovery."""
from collections import Counter,defaultdict
from functools import lru_cache
from fkc045 import verify as V
from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import raw,kpair,need
from fkc065.ground import Ledger
from fkc070.bank import closed_values,closed_receipt
from fkc072.assay import replay_tree,replay_rewrite,counters
from fkc076.retrospective.bounded_beta import Referee

def used(old,doc,verified,split):
    cp=doc["state"];start=old["completed_periods"];end=cp["completed_periods"]
    ld=Ledger({start:old,end:cp},[start,end]);closed=closed_values(cp)
    ids=old["online_theory"]["teids"];terms=L.tool_terms(cp,ids)
    shots=verified["snapshots"];history=cp["joint_review"]["pages"]
    need(cp["online_theory"]["teids"]==ids and set(shots)=={str(t//4-1)for t in range(start,end+1,4)}
         and shots[str(start//4-1)]==old["online_law_snapshot"] and shots[str(end//4-1)]==cp["online_law_snapshot"],
         "changed alphabet, missing law epoch or altered boundary")
    for k,m in shots.items():
        tick=(int(k)+1)*4
        need(m["period"]==tick and m["source"]=="endogenous_unified" and m["tool_eids"]==ids
             and sorted(map(raw,m["laws"]))==sorted(history[int(k)]["held"][0]),"active law snapshot")
    last=-1;cum=counters(old);uses=[];cut=len(old["app_cache"]);bank=len(old["id_key"])
    paid=Counter()
    from time import process_time
    predicted={tuple(q["pair"]) for page in cp["inquiry"]["pages"] if page["period"]>start for q in page["plans"]}
    @lru_cache(maxsize=None)
    def check(i):
        a,b,c=ld.rows[i]
        call=("A",closed(a),closed(b))
        referee=Referee(5000000)
        need(referee.run(call)==closed(c),"closed operation")
        try:
            need(closed_receipt(ld,i,closed)==[i,a,b,c],"wrong closed row")
        except AssertionError as e:
            if str(e)!="independent lambda bound reached":raise
            tic=process_time()
            # No relaxation for an inquiry, execution endpoint, or a chain of deferred lemmas.
            need((a,b) not in predicted and c is not None,"not an eligible composition")
            t,h=next((int(t),h) for t,hits in doc["feedback"].items() for h in hits
                     if h["fi"]==a and h["ai"]==b)
            pg=next(pg for pg in cp["inquiry"]["pages"]if pg["period"]==t)
            need(h["resolution_kind"]=="cached_shortcut" and h["resolved_eid"]==c and
                 all(trial.get("after",trial["before"])<=i for trial in pg["trials"]),"not an ordinary cached shortcut")
            epoch=(t-1)//4-1;snap=shots[str(epoch)]
            need(h["snapshot_idx"]==epoch,"wrong predecessor")
            ordinals=replay_rewrite(h,snap)
            keys=[]
            for j in ordinals:
                rule=snap["laws"][j];keys.append(raw(rule))
                left,right=[L.lower(rule[side],terms)for side in ("lhs","rhs")]
                need(Referee(5000000).full(left)==Referee(5000000).full(right)==L.norm(left)==L.norm(right),
                     "open composition premise")
            deps=set()
            need([replay_tree(z,ids,ld,i,deps)for z in V.T(h["orig"])]==[a,b]and
                 replay_tree(V.T(h["rewritten"]),ids,ld,i,deps)==c,"trace does not imply this closed result")
            for index in sorted(deps):
                x,y,z=ld.rows[index]
                need(Referee(5000000).run(("A",closed(x),closed(y)))==closed(z) and
                     closed_receipt(ld,index,closed)==[index,x,y,z],"unproven operand")
            split.append(dict(row=i,application=[a,b,c],period=t,trace=h,lemmas=keys,
                              first="DIRECT_LIMIT_6000",proof="OPEN_TRACE_AND_GROUND_SUBSTITUTION",
                              premises=sorted(deps),second_limit=5000000,second_used=5000000-referee.left,
                              split_cpu_s=process_time()-tic))
    for t in range(start+1,end+1):
        item=verified["periods"][str(t)]
        a,b=item["app"];f,g=item["bank"];counts=item["counter_delta"]
        hit=doc["feedback"].get(str(t),[]);summary=cp["period_logs"][t-1]
        need(a==cut<=b<=len(ld.rows) and f==bank<=g==summary["bank_size_cum"]
             and [a,b,f,g]==doc["periods"][str(t)] and counts[0]==summary["online_law_evals_saved_delta"]
             and counts[2]==summary["online_law_hits_delta"] and counts[:2]==[
                sum(r["resolution_kind"]==m for r in hit)for m in ("cached_shortcut","uncached_rewrite_exec")]
             and sum(counts[:2])==len(hit)<=counts[2],"incomplete raw exposure")
        cut=b;bank=g;cum=[x+y for x,y in zip(cum,counts,strict=True)]
        for h in hit:
            i,res=ld.pairs[h["fi"],h["ai"]]
            p=(t-1)//4-1;x=V.T(h["orig"]);y=V.T(h["rewritten"])
            need(a<=i<b and i>last and res==h["resolved_eid"] and h["period"]==t
                 and h["snapshot_idx"]==p,"misordered online use")
            ls=set();rs=set();snap=shots[str(p)];chosen=replay_rewrite(h,snap)
            need([replay_tree(j,ids,ld,i,ls) for j in x]==[h["fi"],h["ai"]] and
                 replay_tree(y,ids,ld,b if h["resolution_kind"]=="uncached_rewrite_exec" else i,rs)==res,
                 "incorrect trace or application")
            for j in ls|rs|{i}:check(j)
            keys=[]
            for j in chosen:
                r=snap["laws"][j]
                left,right=(L.lower(r[q],terms)for q in ("lhs","rhs"))
                need(Referee(5000000).full(left)==Referee(5000000).full(right)==L.norm(left)==L.norm(right),
                     "incorrect shortening law")
                keys.append(raw(r))
            last=i
            paid[h["resolution_kind"]]+=1
            uses.append({"period":t,"row":i,"rules":keys,"key":V.key(x,y),
                         "application":[h["fi"],h["ai"],res],"trace_sha":digest(h),"kind":h["resolution_kind"]})
    need(cut==len(ld.rows) and bank==len(cp["id_key"]) and cum==counters(cp),"truncated feedback")
    return uses

def historical_first(cp):
    first={};records=[]
    for page in cp["joint_review"]["pages"]:
        tick=page["period"]
        for i,e in enumerate(page["receipts"]):
            first.setdefault(e["child"],(tick,i))
            records.append((tick,i,e))
    return first,records


from fkc083.reach import Closure

def close(machine,term):
    """Every retained forward reducing/balanced path within a finite envelope.
    A cutoff cannot establish absence of an answer.
    """
    seen={term};todo=[term]
    if V.size(term)>80:return None
    while todo:
        z=todo.pop()
        for _,_,w in machine.next(z):
            if w in seen:continue
            if len(seen)>=512 or V.size(w)>80:return None
            seen.add(w);todo.append(w)
    need(all(w in seen for z in seen for *_,w in machine.other.reductions(z)),"prior coverage")
    return seen

def settled(ld,cut,m,q,item,answer):
    """Preexisting question closure vs already cached ground value, never an actor input."""
    source=V.parse_key(q["proposal"]);a,b=[close(m,k)for k in source]
    unknown=a is None or b is None
    if not unknown and a&b:return {"status":"OPEN_JOIN","witness":V.J(min(a&b,key=V.skey))}
    u=q["ground"][q["side"]];v=q["ground"][1-q["side"]]
    right=close(m,V.T(v));unknown|=right is None
    starts=[u,q["bridge"]["cache_only"],q["bridge"]["final"],item["minimal_pair"]]
    if item["ordinary_pair"]is not None:starts.append(item["ordinary_pair"])
    n=0
    for h in dict.fromkeys(map(V.T,starts)):
        terms=close(m,h)
        if terms is None:unknown=True;continue
        n+=len(terms)
        if right and terms&right:
            need(answer==q["prediction"],"proved ground equality disagrees")
            return {"status":"GROUND_JOIN","witness":V.J(min(terms&right,key=V.skey))}
        for x in sorted(terms,key=V.skey):
            witness=ld.eval(x,None)
            if not witness or witness[1]>=cut:continue
            need(witness[0]==answer,"cached value disagreeing with actual result")
            return {"status":"KNOWN_VALUE","source":V.J(h),"witness":V.J(x),"last_row":witness[1]}
    return {"status":"UNKNOWN"if unknown else "NOT_FOUND","examined":n}

def fresh_roles(cp,base,linked,audit,online):
    first,records=historical_first(cp)
    heads=cp["online_endo_state"]["params"]
    out=[]
    for t,i,e in records:
        k=e["child"];w=e["typed"];roles=w.get("threshold_roles")
        if t<=base or not roles or e["lane"]!="extract" or first[k]!=(t,i):continue
        a,b=V.parse_key(k)
        if first.get(V.key(b,a),(t,i))<(t,i):continue
        named=defaultdict(list)
        for index,(_,args)in enumerate(roles):
            for ground in args:named[ground].append(index)
        links=[]
        for h,rows in sorted(audit["query_ground"].items(),key=lambda x:int(x[0])):
            if int(h)>t:continue
            for raw,slot in rows.items():
                r=int(raw)
                if r not in linked or not slot["first"]or slot["count"]!=1 or slot["key"]not in named:continue
                need(linked[r]["t"]<=int(h),"temporal support")
                links.append(dict(row=r,tick=int(h),key=slot["key"],positions=named[slot["key"]]))
        if not links:continue
        threshold=heads[{"erase_abs":"min_erase_support","shared_abs":"min_shared_support","plotkin_lgg":"min_lgg_support"}[e["source"]]]
        need(w["support"]==len(roles)>=threshold,"contradictory support count")
        slots={slot for u in links for slot in u["positions"]}
        paid=len(roles)-len(slots)<threshold
        pages=cp["joint_review"]["pages"]
        active={v["period"] for v in pages if k in v["held"][0]or k in v["held"][1]}
        terms=L.tool_terms(cp,cp["online_theory"]["teids"])
        def correct(label):
            x,y=(L.lower(V.J(t),terms)for t in V.parse_key(label))
            need(Referee(5000000).full(x)==Referee(5000000).full(y)==L.norm(x)==L.norm(y),"law meaning")
        correct(k)
        rebirth=next(((s,j)for s,j,e2 in records if (s,j)>(t,i) and e2["child"]==k),(cp["completed_periods"]+4,0))
        later=[]
        for s,j,e2 in records:
            if (s,j)>=rebirth or s<=t or k not in e2["parents"] or e2["child"]==k or first[e2["child"]]!=(s,j):continue
            if not all(h in active for h in range(t,s,4)):continue
            correct(e2["child"]);later.append([s,j,e2["child"],e2["parents"]])
        use=[[u["period"],u["row"]]for u in online if k in u["rules"] and t<u["period"]<=rebirth[0]
             and all(h in active for h in range(t,u["period"],4))]
        out.append(dict(t=t,ordinal=i,key=k,links=links,marginal=paid,active=sorted(h for h in active if h>=t),
                        threshold=threshold,support=len(roles),roles=sorted(slots),later=later,online=use))
    return out

def score(p,old,doc,audit):
    cp=doc["state"];m=doc["arm"];b=p["boundary"];end=p["periods"]
    need(audit["final"]==doc["latest"] and doc["end"]==end and
         cp["core_version"]==("1.9.0+joint.nested"if m=="J"else"1.9.0+joint.planning"),"scored endpoint")
    split=[];feedback=used(old,doc,audit,split)
    ld=Ledger({b:old,end:cp},[b,end]);first,history=historical_first(cp)
    decisions=audit["selection"]
    books={x["period"]:x for x in decisions["menus"]}
    hits={(x["period"],x["slot"]):x for x in decisions["execution"]}
    pages={x["period"]:x for x in cp["inquiry"]["pages"]if x["period"]>b}
    scores=Counter();work=Counter();statuses=Counter();reasons=Counter()
    observed=[];strict={};control=[]
    previous=None;closure=None
    for t in range(b+1,end+1):
        x=pages[t];search=x["search"];full=books[t]
        need(x["rows_before"]==doc["periods"][str(t)][0] and full["search"]==search and
             len(x["plans"])==len(x["trials"])<=4,"plan at wrong time")
        scores["directed_slots"]+=len(x["plans"])
        if t%4==0:
            rev=cp["joint_review"]["pages"][t//4-1]
            scores["review_assessments"]+=len(rev["assessment"])
            scores["unresolved"]+=sum(r["action"]=="UNRESOLVED"for r in rev["assessment"])
        if m=="J":
            need("planning"not in search and not any("bridge"in q for q in x["plans"]),"baseline modified")
            continue
        plan=search["planning"];checks=full["planner_control"];work.update(plan["tally"])
        scores["menu_items"]+=len(plan["ordered"])
        if checks["informed"]!=checks["masked"]:
            control.append(dict(t=t,**{k:checks[k]for k in ("masked","informed","restorations","direct_schedule")}))
        if not plan["selected"]:
            need(plan["ordinary"]==digest(x["plans"]),"false fallback")
            scores["fallback"]+=1;continue
        e=(t-1)//4-1
        if previous!=e:
            held=cp["joint_review"]["pages"][e]["held"]
            closure=Closure(sorted(set(held[0]+held[1])),512,80)
            previous=e
        roles=audit["snapshots"][str(e)]["laws"]
        for j,(q,r,item)in enumerate(zip(x["plans"],x["trials"],checks["checked"],strict=True)):
            need(r["slot"]==j and item["index"]==plan["selected"][j] and
                 plan["ordered"][item["index"]]==[q["proposal"],q["pair"]],"wrong question")
            tag=r["status"];statuses[tag]+=1
            if tag not in ("BRIDGE_AGREEMENT","BRIDGE_COUNTEREXAMPLE"):continue
            ev=hits[t,j];row=ev["row"];v=r["answer"];before=x["rows_before"]
            need(row>=before and ev["application"]==cp["app_cache"][row]==q["pair"]+[v] and
                 tag==ev["status"]==ev["independent"] and ev["plan"]==q,"nonphysical or unverified")
            br=q["bridge"];lengths=[V.size(V.T(z))for z in (q["ground"][q["side"]],br["cache_only"],br["final"])]
            need(min(lengths[:2])>9>=lengths[2]==len(q["actions"]),"not over budget")
            sources=[w[0] for w in br["route"]]
            founded=[list(first[k]) for k in sources]
            need(all(u[0]<t for u in founded) and set(sources)<={raw(w)for w in roles}and
                 any(V.tvars(V.parse_key(k)[0])for k in sources),"late or empty proof")
            old_status=settled(ld,before,closure,q,item,v)
            reasons[old_status["status"]]+=1
            if old_status["status"] in ("OPEN_JOIN","GROUND_JOIN"):
                need(tag=="BRIDGE_AGREEMENT","prior proof misread")
            different=q["pair"]not in [l[1]for l in checks["direct_schedule"]]
            isolated=item["without_selected"]==item["closed_only"]=="BLOCKED"and different
            residual=isolated and old_status["status"]=="NOT_FOUND"
            z=dict(t=t,j=j,row=row,key=q["proposal"],argument=br["input"],root=q["pair"],answer=v,
                   forecast=q["prediction"],decision=tag,actual_new_id=v>=x["bank_before"],lengths=lengths,
                   roles=sources,first=founded,ordinary_other=different,alternative=item,
                   prior=old_status,isolated=isolated,residual=residual)
            observed.append(z)
            scores["measured"]+=1;scores["isolated"]+=int(isolated)
            if residual:
                strict[row]=z
                scores["residual"]+=1
                scores["residual_counter"]+=int(tag=="BRIDGE_COUNTEREXAMPLE")
                scores["residual_new_id"]+=int(z["actual_new_id"])
    links=fresh_roles(cp,b,strict,audit,feedback)
    scores["linked_first"]=len(links)
    scores["marginal_first"]=sum(z["marginal"] for z in links)
    scores["later_use"]=sum(bool(z["marginal"] and (z["online"]or z["later"])) for z in links)
    return dict(metrics=dict(scores),screen=dict(reasons),selected=dict(statuses),work=dict(work),
                observed=observed,contrasts=control,physical_roles=links,online_calls=len(feedback),
                feedback_digest=digest(feedback),composed=split)

def matched(p,docs,audits,details):
    # Compare two real histories only until the first prospective fork.
    W,M=docs["W"],docs["M"];b=p["boundary"]
    need(W["begin"]==M["begin"]==docs["J"]["begin"],"different original states")
    earlier={}
    for arm in ("W","M"):
        earlier[arm]={z["period"]:z for z in audits[arm]["selection"]["menus"]}
    real={(x["t"],x["j"]):x for x in details["W"]["observed"]}
    def ids(s):return sorted(tuple(q["pair"])for q in s)
    for i,t in enumerate(range(b+1,p["periods"]+1)):
        w,u=(a["state"]["inquiry"]["pages"][i]for a in (W,M))
        n,r=w["rows_before"],w["bank_before"]
        need(w["period"]==u["period"]==t and n==u["rows_before"] and r==u["bank_before"]
             and W["state"]["app_cache"][:n]==M["state"]["app_cache"][:n]
             and W["state"]["id_key"][:r]==M["state"]["id_key"][:r],"not a common physical prefix")
        wl,ml=(a["search"]["planning"]for a in (w,u))
        shared={k:v for k,v in wl.items()if k!="selected"}
        info=earlier["W"][t]["planner_control"]
        other=earlier["M"][t]["planner_control"]
        # Opportunity is pre-selection. Number of facts certified and
        # counterfactual proofs about executed slots are post-selection.
        ex_ante=("masked","informed","restorations","direct_schedule")
        need(set(info)==set(other)==set(ex_ante)|{"checked","cache_certified","open_certified"} and
             shared=={k:v for k,v in ml.items()if k!="selected"} and all(info[k]==other[k]for k in ex_ante)
             and wl["selected"]==info["informed"]and ml["selected"]==info["masked"],"different access")
        l,other_checks=({z["index"]:z for z in check["checked"]}for check in (info,other))
        need(list(l)==wl["selected"]and list(other_checks)==ml["selected"]and all(l[k]==other_checks[k]for k in l.keys()&other_checks.keys())
             and (wl["selected"]!=ml["selected"]or info==other),"wrong selected proof")
        if w["plans"]==u["plans"]:
            need(w["trials"]==u["trials"] and W["periods"][str(t)]==M["periods"][str(t)]
                 and W["feedback"].get(str(t))==M["feedback"].get(str(t)) and
                 (t%4 or W["ticks"][str(t)]["stable"]==M["ticks"][str(t)]["stable"]),"diverged before decision")
            continue
        need(wl["selected"]!=ml["selected"],"unexplained fork")
        chosen,masked=ids(w["plans"]),ids(u["plans"])
        def restore(group):
            rows=[wl["ordered"][k]for k in group]if group else info["direct_schedule"]
            return sorted(tuple(q[1])for q in rows)
        need(restore(info["informed"])==chosen and restore(info["masked"])==masked,"fork not realized")
        counter=[]
        for k,loc,group in info["restorations"]:
            trial=real[tuple(loc)]
            need(trial["key"]==k and trial["t"]<t and trial["decision"]=="BRIDGE_COUNTEREXAMPLE",
                 "not an earlier genuine counterexample")
            diff=restore(group)!=chosen
            counter.append(dict(cause=loc,proposal=k,alternate=group,changed=diff,residual=trial["residual"]))
        witnesses=[e["cause"]for e in counter if e["changed"] and e["residual"]]
        real_traces={}
        for arm,pairs in (("W",set(chosen)-set(masked)),("M",set(masked)-set(chosen))):
            real_traces[arm]=[[z["row"],z["application"],z["status"]]for z in audits[arm]["selection"]["execution"]
                              if z["period"]==t and tuple(z["application"][:2]) in pairs and z["status"]not in
                              ("INCOMPLETE","UNCHECKED","NO_RESULT","INCOMPLETE_PAIR","PREEMPTED")]
        need(type(n)is type(r)is int and r==W["periods"][str(t)][2],"preselection dimensions")
        return dict(t=t,prior_rows=n,prior_bank=r,menu_sha=wl["menu"],W=chosen,M=masked,
                    omitted=counter,relevant=witnesses,different_set=chosen!=masked,observed=real_traces,
                    steering=bool(witnesses and chosen!=masked and any(real_traces.values())))
    return None

def assess(p,old,docs,audits):
    out={m:score(p,old,x,audits[m])for m,x in docs.items()}
    fork=matched(p,docs,audits,out);s=Counter(out["W"]["metrics"])
    votes=dict(access=bool(s["isolated"]),residual=bool(s["residual"]),objection=bool(s["residual_counter"]),
               steer=bool(fork and fork["steering"]),formation=bool(s["marginal_first"]),use=bool(s["later_use"]))
    exact={a+"_"+z:[t for t in p["blocks"]if docs[a]["ticks"][str(t)]["stable"]==docs[z]["ticks"][str(t)]["stable"]]
           for a,z in (("W","J"),("M","J"),("W","M"))}
    return dict(votes=votes,first_fork=fork,details=out,coincident_reviews=exact,
                base_state_equal_at_every_review=all(x==p["blocks"]for x in exact.values()))
