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
    # Preserve all committed relations, including those with an unavailable result.
    groups=[];support=defaultdict(list);exposed=set()
    for t,page in pages.items():
        search=page["search"];plans=page["plans"];trials=page["trials"]
        cut=page["rows_before"];bank=page["bank_before"]
        scores.update({"slots":4,"planned":len(plans),"unfilled":4-len(plans),"not_called":len(plans)-len(trials),
                       "resolved":len(search["resolved"]),"displayed":len(search["displayed"]),
                       "one_sided_draws":search.get("attempted_assignments",0)+search.get("extra_assignments",0),
                       "one_sided_visits":search.get("visited",0)})
        scores.update("trial_"+r["status"]for r in trials)
        mode_count.update(f[0]for f in search.get("checks",[]));exposed.update(search["displayed"])
        info=search.get("two_roots")
        if info:
            for a,u in info["statistics"].items():scores["both_"+a]+=u
        if not info or info["status"]=="INHERIT":
            need(all("prediction"in q and q["prediction"]<bank for q in plans),"one-sided reference")
            scores["one_sided_periods"]+=1
            scores["one_sided_trials"]+=len(plans)
            continue
        k=info["proposal"];origin=info["earlier"]
        prior_rows=[history(seq,cut)for seq in origin["evidence"]]
        need((prior_rows[0]or prior_rows[1])and origin["answer"]<bank and origin["value"]<bank,
             "unobserved first example")
        need(len(plans)==4 and len({tuple(q["pair"])for q in plans})==4 and
             all(q["proposal"]==k and "prediction" not in q and
                 (tuple(q["pair"])not in evidence or evidence[tuple(q["pair"])][0]>=cut)for q in plans),
             "ineligible four-way question")
        join=joins(t,k);counter=prior_contrary(plans[0],cut,bank)
        good=join["status"]=="NO" and counter is None
        group=dict(period=t,literal=k,origin=origin,origin_rows=prior_rows,before=cut,bank=bank,
                   opportunity=digest(info),open_join=join,prior_contrary=counter,legs=[])
        scores["quartets"]+=1
        scores["earlier_"+join["status"]]+=1
        scores["known_counter"]+=int(counter is not None)
        replies=[]
        for j,q in enumerate(plans):
            row=by_slot.get((t,j));leg=dict(pair=q["pair"],slot=j,assignment=q["assignment"],side=q["side"],
                status=trials[j]["status"]if j<len(trials)else "NOT_CALLED",qualified=False,created=False)
            group["legs"].append(leg)
            if not row or row["application"][2]is None:
                good=False;replies.append(None);continue
            i=row["row"];v=row["application"][2]
            need(row["plan"]==q and by_value[digest(label(values(v)))]==v and
                 prior_row(*row["application"])==i,"invalid observed entity")
            kind=hit[i]["kind"]if i in hit else "physical_attempt"
            current=trials[j]["before"]
            alternative=available(t,q,current,v)
            direct=evidence.get((0,v))
            const=bool(direct and direct[0]<current and direct[1]==q["pair"][0])
            if const:need(prior_row(0,v,q["pair"][0])==direct[0],"constant identity")
            fresh=(v>=bank and first_rows[v]==i and cp["id_pair"][v]==q["pair"] and cp["id_period"][v]==t)
            ok=(row["changed"] and row["status"]==row["independent"] and
                row["status"] in {"AGREEMENT","COUNTEREXAMPLE","FIRST_OBSERVATION","DETACHED"} and
                kind!="cached_shortcut"and alternative["status"]=="NO"and not const)
            leg.update(row=i,value=v,created=fresh,first_ever_row=first_rows[v],earlier_value=v<bank,
                       resolution=kind,qualified=ok,before=current,alternative=alternative,
                       direct_constant=const,changed=row["changed"])
            replies.append(v)
            good &= ok
            scores["leg_"+kind]+=1;scores["previous_reply_"+alternative["status"]]+=1
            scores["direct_constant"]+=int(const)
        complete=all(v is not None for v in replies)
        verify_pairs=[]
        for j in range(2):
            v,w=replies[j],replies[j+2]
            match=None if None in (v,w) else values(v)==values(w)
            if match is not None:
                need(match==(v==w),"different bank aliases")
                if mode=="P"and group["legs"][j+2]["status"]in {"AGREEMENT","COUNTEREXAMPLE"}:
                    need((group["legs"][j+2]["status"]=="AGREEMENT")==match,"pair feedback mismatch")
                scores["raw_pair_"+("agreement" if match else "disagreement")]+=1
            verify_pairs.append(match)
        paired=bool(complete and all(verify_pairs) and values(replies[0])!=values(replies[1]))
        if paired:need(all(values(replies[i])!=values(replies[3-i])for i in range(2)),"crossed equality")
        novel=[j for j in (0,1)if paired and group["legs"][j]["created"]]
        strong=bool(good and paired)
        new=bool(strong and novel)
        group.update(complete=complete,eligible=bool(good),positional=verify_pairs,distinct_agreements=paired,
                     paired=strong,fresh_positions=novel,new=new)
        scores["four_successes"]+=int(complete);scores["eligible_quartets"]+=int(good)
        scores["raw_positional"]+=int(paired);scores["raw_positional_fresh"]+=int(bool(novel))
        scores["paired"]+=int(strong);scores["new"]+=int(new);scores["fresh_answer_pairs"]+=len(novel)if new else 0
        if paired:
            group["open"]=question_type(k,names,ids,by_value,bank,values)
        if new and mode=="P":
            for j in novel:support[k].append((group,j))
        groups.append(group)
    scores["exposed_literals"]=len(exposed)
    scores["quartet_literals"]=len({g["literal"]for g in groups})
    scores["new_literals"]=len({g["literal"]for g in groups if g["new"]})
    scores["paired_literals"]=len({g["literal"]for g in groups if g["paired"]})

    born=[]
    for k,origin in sorted(support.items()):
        if k not in first:continue
        when,no=first[k];event=cp["joint_review"]["pages"][when//4-1]["receipts"][no]
        need(when>b and event["child"]==k and all(g["period"]<=when for g,j in origin),
             "a purportedly new conjecture was available earlier")
        roles=event["typed"].get("threshold_roles",[])
        enrollment={v for _,grounds in roles for v in grounds}
        fits=[];slots=set();cap=set()
        for g,j in origin:
            p0=pages[g["period"]]["plans"][j];threshold=p0["threshold"];cap.add(threshold)
            if not (roles and event["lane"]=="extract" and p0["source"]==event["source"] and
                    len(roles)==event["typed"]["support"]>=threshold):continue
            old_ground=p0["first_ground"]
            if not enrollment.intersection({kpair(old_ground),kpair(old_ground[::-1])}):continue
            trial={kpair(p0["ground"]),kpair(p0["ground"][::-1])}
            pair_rows=[g["legs"][a]["row"]for a in (j,j+2)]
            for tick,data in verified["query_ground"].items():
                if not g["period"]<=int(tick)<=when:continue
                for r in pair_rows:
                    one=data.get(str(r))
                    if not (one and one["first"]and one["count"]==1 and one["key"]in trial):continue
                    indices=[ix for ix,(_,entries)in enumerate(roles) if one["key"]in entries]
                    if indices:
                        slots.update(indices)
                        fits.append(dict(period=g["period"],pair_rows=pair_rows,row=r,first=int(tick),
                                         ground=one["key"],slots=indices,
                                         single=len(roles)-len(indices)<threshold))
        need(len(cap)==1 and len({f["ground"] for f in fits})==len(fits),"nonunique role")
        threshold,=cap
        ahead=joins(when,k)
        counts=bool(slots and len(roles)-len(slots)<threshold and ahead["status"]=="NO")
        held=[pg["period"]for pg in cp["joint_review"]["pages"]if pg["period"]>=when and
              any(k in pool for pool in pg["held"])]
        later=[(u,j,z)for u,j,z in events if (u,j)>(when,no)]
        again=next(((u,j)for u,j,z in later if z["child"]==k),(end+4,0))
        direct=[dict(period=u,ordinal=j,event=z)for u,j,z in later if u==when and k in z["parents"]]
        indirect=[dict(period=u,ordinal=j,event=z)for u,j,z in later if u>when and (u,j)<again
                  and k in z["parents"] and z["child"]!=k and first[z["child"]]==(u,j)]
        online=[r for r in uses if k in r["rules"] and when<r["period"]<=again[0] and
                all(m in held for m in range(when,r["period"],4))]
        taken=bool(counts and (indirect or online))
        if counts:
            need({r["row"]for r in online}.isdisjoint(x["row"]for x in split),
                 "a direct use needs its own direct check")
        born.append(dict(period=when,ordinal=no,literal=k,event=event,threshold=threshold,prior=ahead,
                         links=fits,joint_positions=sorted(slots),without=len(roles)-len(slots),marginal=counts,
                         next_birth=list(again) if again[0]<=end else None,held=held,same_tick=direct,
                         ordered_later=indirect,online=online,use=taken))
        scores.update({"birth_after_new":1,"exact_ground_count":len(fits),"linked":int(bool(slots)),
            "formation":int(counts),"formation_retained_after_review":int(counts and when in held),
            "formation_at_end":int(counts and when==end),"same_review":int(counts and bool(direct)),"use":int(taken)})
    scores["extra_review_visits"]=sum(len(g["assessment"])for g in cp["joint_review"]["pages"]if g["period"]>b)
    scores["unresolved_review_visits"]=sum(x["action"]=="UNRESOLVED"for g in cp["joint_review"]["pages"]
                                          if g["period"]>b for x in g["assessment"])
    return dict(arm=mode,metrics=dict(scores),screen=dict(mode_count),selected=dict(labels),
                groups=groups,formations=born,feedback_rows=len(uses),feedback_sha256=digest(uses),composed=split)

def compare_first(p,docs,out):
    # Comparison ends at the first genuinely common opportunity. No pooling of later divergent states.
    a=docs["P"];b=docs["D"];first=None
    need(a["begin"]==b["begin"]==docs["F"]["begin"],"different starting state")
    pages=lambda d:d["state"]["inquiry"]["pages"]
    for x,y in zip(pages(a),pages(b),strict=True):
        n=x["period"]
        need(n==y["period"] and x["rows_before"]==y["rows_before"]and x["bank_before"]==y["bank_before"]and
             x["search"]["two_roots"]==y["search"]["two_roots"],"mismatched first opportunity")
        if x["search"]["two_roots"]["status"]=="QUARTET":
            r=x["rows_before"];v=x["bank_before"]
            need(a["state"]["app_cache"][:r]==b["state"]["app_cache"][:r] and
                 a["state"]["id_key"][:v]==b["state"]["id_key"][:v] and x["plans"][:2]==y["plans"][:2] and
                 all(a["ticks"][str(t)]["stable"]==b["ticks"][str(t)]["stable"]for t in p["blocks"]if t<n),
                 "pre-intervention mismatch")
            z=out["P"]["groups"][0];u=out["D"]["groups"][0]
            need(z["period"]==u["period"]==n and z["opportunity"]==u["opportunity"] and
                 all((e.get("row"),e.get("value"))==(h.get("row"),h.get("value"))
                     for e,h in zip(z["legs"][:2],u["legs"][:2],strict=True)),"not an aligned comparison")
            first={"period":n,"opportunity":z["opportunity"],"literal":z["literal"],
                   "P_eligible":z["eligible"],"D_eligible":u["eligible"],"P_new":z["new"],"D_new":u["new"],
                   "control_complete":u["complete"],
                   "alignment":bool(z["new"] and u["eligible"] and not u["new"])}
            break
        need(x["plans"]==y["plans"] and x["trials"]==y["trials"]and x["search"]==y["search"],
             "different earlier actions")
    return first

def assess(p,old,docs,audits):
    out={}
    for m,v in docs.items():
        need(v["arm"]==m and v["latest"]==audits[m]["final"],"different terminal checkpoints")
        out[m]=summarize_arm(p,old,v,audits[m])
    opening=compare_first(p,docs,out)
    # Same result at another time, same law and same evidence are separate questions.
    births={m:historical_first(d["state"])[0]for m,d in docs.items()}
    for g in out["P"]["groups"]:
        if not g["distinct_agreements"]:continue
        g["births"]={m:row.get(g["literal"])for m,row in births.items()}
        g["other_experience"]={}
        for m in ("D","F"):
            cp=docs[m]["state"]
            lookup={digest(x):i for i,x in enumerate(cp["id_key"])}
            g["other_experience"][m]=[lookup.get(digest(docs["P"]["state"]["id_key"][v["value"]])) for v in g["legs"][:2]]
    for f in out["P"]["formations"]:
        f["births"]={m:row.get(f["literal"])for m,row in births.items()}
    x=Counter(out["P"]["metrics"]);y=Counter(out["D"]["metrics"])
    votes=dict(paired=bool(x["paired"]),new=bool(x["new"]),alignment=bool(opening and opening["alignment"]),
               breadth=x["new_literals"]>y["new_literals"],formation=bool(x["formation"]),use=bool(x["use"]))
    same={};timeline={}
    for a,b in (("P","D"),("P","F"),("D","F")):
        k=a+"_"+b
        timeline[k]=[u for u in p["blocks"]if docs[a]["ticks"][str(u)]["stable"]==docs[b]["ticks"][str(u)]["stable"]]
        same[k]=timeline[k]==p["blocks"]
    return dict(votes=votes,base_state_equal_at_every_review=same,coincident_reviews=timeline,
                common_opportunity=opening,details=out)
