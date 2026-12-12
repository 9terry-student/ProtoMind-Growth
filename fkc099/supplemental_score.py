"""Post-lock supplemental: consult the traversal-bounded interpreter first only in alphabet()."""
"""Assess observed questions, formation and use, without translating potential into discovery."""
from collections import Counter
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
                need(L.norm(left)==L.norm(right)==Referee(5000000).full(left)==Referee(5000000).full(right),
                     "open composition premise")
            deps=set()
            need([replay_tree(z,ids,ld,i,deps)for z in V.T(h["orig"])]==[a,b]and
                 replay_tree(V.T(h["rewritten"]),ids,ld,i,deps)==c,"trace does not imply this closed result")
            for index in sorted(deps):
                _,x,y,z=closed_receipt(ld,index,closed)
                need(Referee(5000000).run(("A",closed(x),closed(y)))==closed(z),"unproven operand")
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
                need(L.opens([r["lhs"],r["rhs"]],terms),"incorrect shortening law")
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

from types import SimpleNamespace
from collections import defaultdict,deque
from fkc083.reach import Closure,decide,full_check
from .choice_audit import PriorEvidence

from fkc097.retrospective.content import place,label
from fkc076.retrospective.bounded_beta import Censored

def question_type(k,terms,ids,bank_by_key,opening,closed):
    """Evaluator only. Never use a held-out output to select or score a ground answer."""
    def check(t):
        value=L.norm(t)
        need(value==Referee(5000000).run(t),"closed evaluators differ on a unary abstraction")
        return value
    try:
        left,right=(check(L.lower(t,terms))for t in L.parse_eq(k))
        if left!=right:return {"kind":"DISAGREEING_NORMAL_FORMS"}
        abstract=check(("L",place(left)))
        need(check(("A",abstract,("F",0)))==left,"incorrect unary abstraction")
        found=bank_by_key.get(digest(label(abstract)))
        if found is None or found>=opening:return {"kind":"OPEN_TRUE_NO_PRIOR_UNARY_ID"}
        need(closed(found)==abstract,"incorrect unary bank match")
        return {"kind":"OPEN_TRUE_ALREADY_NAMED"if found in ids else "OPEN_TRUE_IN_BANK","id":found}
    except (Censored,RecursionError,AssertionError) as e:
        if isinstance(e,AssertionError)and str(e)!="independent lambda bound reached":raise
        return {"kind":"SUPPLEMENTARY_NORMALIZATION_UNRESOLVED","cause":type(e).__name__}

def summarize_arm(p,old,doc,verified):
    cp=doc["state"];mode=doc["arm"];b=p["boundary"];end=p["periods"]
    first,events=historical_first(cp)
    split=[];uses=used(old,doc,verified,split);hit={x["row"]:x for x in uses}
    need(len(hit)==len(uses),"repeated chronology")
    @lru_cache(None)
    def closure(period):
        r,g=cp["joint_review"]["pages"][period//4-1]["held"][:2]
        return Closure(r+g,4096,80)
    def at_start(t):return (t-1)//4*4
    pages={h["period"]:h for h in cp["inquiry"]["pages"]if h["period"]>b}
    need(sorted(pages)==list(range(b+1,end+1)),"period coverage")
    records=verified["selection"]["execution"];scores=Counter();mode_count=Counter();labels=Counter()
    ids=cp["online_theory"]["teids"]
    evidence={(u,v):(i,y) for i,(u,v,y)in enumerate(cp["app_cache"])}
    need(len(evidence)==len(cp["app_cache"]),"nonunique application")
    values=closed_values(cp)
    @lru_cache(None)
    def concrete(t):
        if type(t)is int:return ids[t],-1
        a=concrete(t[0]);b=concrete(t[1])
        if a is None or b is None:return None
        row=evidence.get((a[0],b[0]))
        if row is None or row[1] is None:return None
        i,y=row
        return y,max(a[1],b[1],i)
    @lru_cache(None)
    def forward(t,term):
        machine=closure(at_start(t));seen={term:None};todo=deque([term])
        while todo:
            cur=todo.popleft()
            for k,path,nxt in machine.next(cur):
                if nxt in seen:continue
                if len(seen)>=4096 or V.size(nxt)>80:return None
                seen[nxt]=(cur,k,path);todo.append(nxt)
        need(all(all(v in seen for _,_,_,v in machine.other.reductions(u))for u in seen),"open set")
        return seen
    def joins(t,k):
        a,b=V.parse_key(k)
        x=forward(t,a);y=forward(t,b)
        if x is None or y is None:return {"status":"UNKNOWN"}
        return {"status":"YES" if any(term in y for term in x) else "NO",
                "left":list(map(V.J,x)),"right":list(map(V.J,y))}
    def available(t,q,before,expected):
        root=V.T(q["ground"][q["side"]])
        opts=forward(t,root)
        if opts is None:return {"status":"UNKNOWN"}
        for f in opts:
            hit=concrete(f)
            if hit and hit[1]<before:
                need(values(hit[0])==values(expected),"forward route returned different value")
                return {"status":"YES","form":V.J(f),"value":hit[0],"last":hit[1]}
        return {"status":"NO","closed":list(map(V.J,opts))}
    @lru_cache(None)
    def prior_row(u,v,w):
        i,y=evidence[u,v]
        z=("A",values(u),values(v))
        need(w==y and values(y)==L.norm(z)==Referee(5000000).run(z),"unverified earlier row")
        return i
    def history(facts,cut):
        rows=[prior_row(*h)for h in facts]
        need(all(i<cut for i in rows),"future premise")
        return rows
    def prior_contrary(q,cut,bank):
        # Strict finite exclusion: no rewrite or fresh application. An expression on each
        # side must already have physical records for the same arbitrary earlier ID.
        a,b=V.parse_key(q["proposal"])
        def stored(x,u):
            if type(x)is int:return ids[x],[]
            if V.is_var(x):return u,[]
            left=stored(x[0],u)
            if left is None:return None
            right=stored(x[1],u)
            if right is None:return None
            row=evidence.get((left[0],right[0]))
            if not row or row[0]>=cut or row[1]is None:return None
            return row[1],left[1]+right[1]+[row[0]]
        for u in range(bank):
            x=stored(a,u)
            if x is None:continue
            y=stored(b,u)
            if y is not None and x[0]!=y[0] and values(x[0])!=values(y[0]):
                rows=x[1]+y[1]
                need(all(prior_row(*cp["app_cache"][j])==j for j in rows),"counterexample chronology")
                return {"id":u,"outputs":[x[0],y[0]],"rows":rows}
        return None
    by_slot={(v["period"],v["slot"]):v for v in records}
    by_value={digest(key):i for i,key in enumerate(cp["id_key"])}
    need(len(by_value)==len(cp["id_key"]),"ambiguous bank ID")
    first_rows={}
    for i,(f,a,value) in enumerate(cp["app_cache"]):
        if value is not None:first_rows.setdefault(value,i)
    names=L.tool_terms(cp,ids)
    for i,v in zip(ids,names,strict=True):
        need(cp["id_key"][i]==label(v),"changed name semantics")
    for r in records:
        page=pages[r["period"]];i=r["row"];trial=page["trials"][r["slot"]]
        need(page["rows_before"]<=trial["before"]<=i<trial["after"] and cp["app_cache"][i]==r["application"]
             and r["status"]==trial["status"] and r["prior"]==["UNSETTLED"],"nonhistorical trial")
        scores["sample_changed"]+=int(r["changed"])
        scores["observed_"+(hit[i]["kind"] if i in hit else "physical_attempt")]+=1
        labels[r["prior"][0]]+=1
    @lru_cache(None)
    def alphabet(k):
        # Evaluator only. The earlier learner need not have asked any of these questions.
        rows=[];missing=[];failed=[];terms=V.parse_key(k)
        for i,v in enumerate(ids):
            try:
                replies=[]
                for x in terms:
                    root=L.lower(V.J(V.subst(x,{0:i})),names)
                    rhs=Referee(5000000).full(root);lhs=L.norm(root)
                    need(lhs==rhs,"reference normalization discrepancy")
                    replies.append(lhs)
                a,z=replies
                rows.append([i,digest(a),digest(z)])
                if a!=z:failed.append(i)
            except (AssertionError,RecursionError,Censored)as e:
                if isinstance(e,AssertionError)and str(e)!="independent lambda bound reached":raise
                missing.append(i)
        need(len(rows)+len(missing)==len(ids),"partial comparison")
        return dict(equal_all=not failed and not missing,failed=failed,unknown=missing,outcomes=rows)

    def qualified_law(t,k,alias,slots):
        # Follow direct anchor participation only. No new graph edges are inferred.
        grounds={kpair(alias["calls"][0]["ground"]),kpair(alias["calls"][0]["ground"][::-1])}
        unique=[]
        for review,history in verified["query_ground"].items():
            if int(review)<t:continue
            for ix in slots:
                row=history.get(str(ix))
                if row and row["first"]and row["count"]==1 and row["key"]in grounds:
                    unique.append([int(review),ix,row["key"]])
        if not unique:return []
        matches=[]
        for u,j,e in events:
            if u<t or e["lane"]!="extract"or first[e["child"]]!=(u,j):continue
            z=e["typed"];roles=z.get("threshold_roles",[])
            if not roles or len(roles)!=z.get("support"):continue
            touches=[r for r,(_,parts)in enumerate(roles)
                     if any(h<=u and key in parts for h,ix,key in unique)]
            if not touches:continue
            origin=V.parse_key(k);target=V.parse_key(e["child"])
            env=None
            for test in [target,target[::-1]]:
                sub={}
                if not all(V.match(r,w,sub)for r,w in zip(origin,test)):continue
                if not (set(sub)=={0} and V.is_app(sub[0])and V.tvars(sub[0])):continue
                need(tuple(V.subst(r,sub)for r in origin)==test,"not a specialization")
                env=V.J(sub[0]);break
            if env is None:continue
            name=e["child"];oracle=[L.lower(V.J(r),names)for r in target]
            need(L.norm(oracle[0])==L.norm(oracle[1])==Referee(5000000).full(oracle[0])
                 ==Referee(5000000).full(oracle[1]),"unverified open assertion")
            threshold=levels[e["source"]]
            need(len(roles)>=threshold,"acceptance support")
            lower=len(roles)-len(touches)<threshold
            active={pg["period"]:[n for n,pool in enumerate(pg["held"])if name in pool]
                    for pg in cp["joint_review"]["pages"]if pg["period"]>=u}
            next_formed=next(((r,a)for r,a,receipt in events if (r,a)>(u,j)and receipt["child"]==name),(end+4,0))
            related=[(r,a,receipt["child"])for r,a,receipt in events if u<r and (r,a)<next_formed
                     and name in receipt["parents"]and first[receipt["child"]]==(r,a)]
            direct=[(ev["period"],ev["row"])for ev in uses
                    if u<ev["period"]<=next_formed[0] and name in ev["rules"]
                    and all(active.get(p)for p in range(u,ev["period"],4))]
            matches.append(dict(time=u,no=j,literal=name,specialization=env,origin_rows=unique,
                                threshold=threshold,positions=touches,support=len(roles),
                                marginal=lower,held=active,children=related,online=direct))
        return matches
    groups=[]
    levels={k:old["config"][f"endo_min_{x}_support"]for k,x in
            [("shared_abs","shared"),("erase_abs","erase"),("plotkin_lgg","lgg")]}
    for t,page in pages.items():
        cut=page["rows_before"];bank=page["bank_before"]
        log=page["search"];plans=page["plans"];trials=page["trials"]
        scores.update({"periods":1,"slots":4,"planned":len(plans),"unfilled":4-len(plans),
                       "not_called":len(plans)-len(trials),"resolved":len(log["resolved"]),
                       "displayed":len(log["displayed"]),"fallback_draws":log.get("attempted_assignments",0)
                       +log.get("extra_assignments",0)+log.get("two_roots",{}).get("statistics",{}).get("draws",0)})
        scores.update("trial_"+e["status"] for e in trials)
        mode_count.update(e[0] for e in log.get("checks",[]))
        survey=log.get("binding_test")
        need((survey is None)==(mode=="P"),"control or challenge leakage")
        if survey:
            for name,n in survey["statistics"].items():scores["search_"+name]+=n
            for key,(v,u,w) in survey["objections"]:
                # Independent replay established these by earlier table alone.
                need(v<bank and u<bank and w<bank and values(u)!=values(w),"invalid older objection")
        if not survey or survey["status"]=="INHERIT":
            scores["reference_periods"]+=1
            scores["reference_trials"]+=len(plans)
            continue
        scores["scheduled"]+=1
        k=survey["proposal"]
        anchor,alias,other=survey["options"];chosen=other if mode=="A"else alias
        triple=[anchor,alias,other]
        origin=survey["origin"]
        origin_rows=[history(e,cut)for e in origin["evidence"]]
        need(k not in old["inquiry"]["excluded"] and all(v<bank for v in (origin["value"],origin["answer"])),
             "ineligible citation")
        evidence_rows=[]
        for item in triple:
            entry=item["input"];f,a,x=entry["application"];m,n=entry["recipe"]
            need(ids[m]==f and ids[n]==a and x>=2 and x<bank and entry["birth"]==cp["id_period"][x]<t
                 and entry["row"]==prior_row(f,a,x)<cut and entry["depth"]==cp["id_depth"][x]
                 and entry["action_depth"]==[cp["action_depth"][r+2]for r in (m,n)],
                 "ungrounded matched recipe")
            evidence_rows.append(entry)
        names_used=[r["application"][2]for r in evidence_rows]
        need(names_used[0]in ids and names_used[1]in ids and names_used[2]not in ids
             and len(set(names_used+[origin["value"]]))==4,"wrong type of operand")
        need(all(evidence_rows[1][q]==evidence_rows[2][q]for q in ["depth","action_depth"]),"depth imbalance")
        signatures=[[(q["side"],[int(r!=0)for r in q["actions"]])for q in u["calls"]]for u in triple]
        need(signatures[0]==signatures[1]==signatures[2]and len(plans)==2*len(signatures[0]) in (2,4),
             "different trial structure")
        oldjoin=joins(t,k);contrary=prior_contrary(plans[0],cut,bank)
        need(contrary is None,"an earlier recorded refutation leaked through")
        legs=[];ok=oldjoin["status"]=="NO"
        for j,q in enumerate(plans):
            trial=trials[j]if j<len(trials)else None
            r=by_slot.get((t,j));status=trial["status"]if trial else "NOT_CALLED"
            detail=dict(slot=j,status=status,qualified=False,side=q["side"],input=q["assignment"])
            legs.append(detail)
            if r is None or r["application"][2]is None:
                ok=False;continue
            i=r["row"];v=r["application"][2]
            need(r["plan"]==q and v==trial["answer"]and prior_row(*r["application"])==i,"selected call")
            if "prediction"in q:
                recorded=concrete(V.T(q["ground"][1-q["side"]]))
                need(recorded and recorded[0]==q["prediction"]<bank and recorded[1]<cut,"prior output")
                detail["prediction"]=recorded
            else:need(len(plans)==4 and q["mate"]==(None if j<2 else j-2),"relation without mate")
            alt=available(t,q,trial["before"],v);direct=evidence.get((0,v))
            known_constant=bool(direct and direct[0]<trial["before"]and direct[1]==q["pair"][0])
            if known_constant:need(prior_row(0,v,q["pair"][0])==direct[0],"not a constant")
            method=hit[i]["kind"]if i in hit else "physical_attempt"
            good=bool(status in ("FIRST_OBSERVATION","AGREEMENT","COUNTEREXAMPLE")
                      and r["independent"]==status and r["changed"] and method=="physical_attempt"
                      and alt["status"]=="NO"and not known_constant)
            ok &= good
            scores["leg_"+method]+=1;scores["available_"+alt["status"]]+=1
            scores["known_constant"]+=int(known_constant)
            detail.update(row=i,value=v,qualified=good,alternative=alt,direct_constant=known_constant,
                          method=method,fresh_value=first_rows[v]==i and v>=bank)
        a,h=legs[-2:]
        raw_dispute=a["status"]=="AGREEMENT"and h["status"]=="COUNTEREXAMPLE"
        named_ok=a["status"]=="AGREEMENT"and h["status"]=="AGREEMENT"
        if raw_dispute:need(k in cp["inquiry"]["excluded"],"missing exclusion")
        disputed=bool(ok and raw_dispute)
        opposite=h["status"]=="AGREEMENT"and a["status"]=="COUNTEREXAMPLE"
        nom=alphabet(k)if raw_dispute or opposite else None
        if (raw_dispute and mode=="N")or opposite:
            need(nom["equal_all"]is False,"a named counterexample cannot pass all names")
        exclusive=bool(disputed and nom["equal_all"])
        formal={when:states[k]for when,states in verified["native_formal_refutations"].items()
                if k in states and int(when)>=t}
        extra=qualified_law(t,k,anchor,[e["row"]for e in legs[::2]])if disputed else []
        limited=any(z["marginal"]for z in extra)
        after9=chosen["input"]["birth"]>9
        item=dict(period=t,opportunity=digest(survey),literal=k,earlier=origin_rows,offers=evidence_rows,
                  name_count=len(ids),open_join=oldjoin,legs=legs,after_naming=after9,
                  raw_dispute=raw_dispute,strict=bool(ok),rejection=disputed,
                  both_agree=bool(ok and named_ok),opposite=bool(ok and opposite),alphabet=nom,
                  beyond=exclusive,formal_refutation=formal,qualification=extra,limited=limited)
        groups.append(item)
        scores.update(dict(single_known=int(len(plans)==2),two_unknown=int(len(plans)==4),
                       withdrawn=int(k in cp["inquiry"]["excluded"]),raw_dispute=int(raw_dispute),
                       eligible=int(ok),eligible_late=int(ok and after9),joint_agreement=int(ok and named_ok),
                       opposite=int(ok and opposite),rejection=int(disputed),rejection_late=int(disputed and after9),
                       formal_rejection=int(disputed and bool(formal)),beyond=int(exclusive),
                       qualification=int(limited),both_contradict=int(ok and all(e["status"]=="COUNTEREXAMPLE"for e in (a,h)))))
    scores["distinct_matched"]=len({g["literal"]for g in groups})
    scores["distinct_rejected"]=len({g["literal"]for g in groups if g["rejection"]})
    scores["extra_review_visits"]=sum(len(g["assessment"])for g in cp["joint_review"]["pages"]if g["period"]>b)
    scores["unresolved_review_visits"]=sum(x["action"]=="UNRESOLVED"for g in cp["joint_review"]["pages"]
                                          if g["period"]>b for x in g["assessment"])
    return dict(arm=mode,metrics=dict(scores),screen=dict(mode_count),selected=dict(labels),
                groups=groups,feedback_rows=len(uses),feedback_sha256=digest(uses),composed=split)

def compare_first(p,docs,out):
    a=docs["A"];b=docs["N"]
    need(a["begin"]==b["begin"]==docs["P"]["begin"],"different comparison origins")
    for x,y in zip(a["state"]["inquiry"]["pages"],b["state"]["inquiry"]["pages"],strict=True):
        t=x["period"];u=x["rows_before"];v=x["bank_before"]
        need((t,u,v)==(y["period"],y["rows_before"],y["bank_before"])
             and x["search"]==y["search"],"opportunity histories diverged too early")
        if x["search"]["binding_test"]["status"]=="INHERIT":
            need(x["plans"]==y["plans"]and x["trials"]==y["trials"],"unmatched fallback")
            continue
        need(a["state"]["app_cache"][:u]==b["state"]["app_cache"][:u]and
             a["state"]["id_key"][:v]==b["state"]["id_key"][:v]and x["plans"][::2]==y["plans"][::2]
             and x["plans"][1]!=y["plans"][1] and len(x["plans"])==len(y["plans"])
             and all(a["ticks"][str(n)]["stable"]==b["ticks"][str(n)]["stable"]for n in p["blocks"]if n<t),
             "not the first common exposure")
        aa,nn=[out[m]["groups"][0]for m in ("A","N")]
        need(aa["period"]==nn["period"]==t and aa["opportunity"]==nn["opportunity"] and
             aa["legs"][0]==nn["legs"][0],"not the same witness")
        return dict(period=t,literal=aa["literal"],opportunity=aa["opportunity"],
                    A_clean=aa["strict"],N_clean=nn["strict"],
                    direct=aa["rejection"]and nn["both_agree"],reverse=nn["rejection"]and aa["both_agree"])
    return None

def assess(p,old,docs,audits):
    out={}
    for m,v in docs.items():
        need(m==v["arm"]and v["latest"]==audits[m]["final"],"end point")
        out[m]=summarize_arm(p,old,v,audits[m])
    first=compare_first(p,docs,out)
    x=Counter(out["A"]["metrics"])
    votes=dict(access=bool(x["eligible"]),refutation=bool(x["rejection"]),beyond=bool(x["beyond"]),
               contrast=bool(first and first["direct"]),qualification=bool(x["qualification"]))
    same={};times={}
    for a,b in (("A","N"),("A","P"),("N","P")):
        k=a+"_"+b
        times[k]=[t for t in p["blocks"]if docs[a]["ticks"][str(t)]["stable"]==docs[b]["ticks"][str(t)]["stable"]]
        same[k]=times[k]==p["blocks"]
    return dict(votes=votes,base_state_equal_at_every_review=same,coincident_reviews=times,common_opportunity=first,details=out)
