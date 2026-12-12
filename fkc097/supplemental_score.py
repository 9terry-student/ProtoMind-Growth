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

def used(old,doc,verified):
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
    @lru_cache(maxsize=None)
    def check(i):
        from .composition import receipt
        _,a,b,c=receipt(ld,i,closed,doc,verified)
        need(Referee(5000000).run(("A",closed(a),closed(b)))==closed(c),"closed operation")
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

def summarize_arm(p,old,doc,verified):
    cp=doc["state"];mode=doc["arm"];b=p["boundary"];end=p["periods"]
    first,events=historical_first(cp)
    shots=verified["snapshots"]
    uses=used(old,doc,verified)
    hit={x["row"]:x for x in uses}
    need(len(hit)==len(uses),"repeated chronology")
    @lru_cache(None)
    def closure(period):
        snapshot=shots[str(period//4-1)]
        return Closure([raw(x) for x in snapshot["laws"]],4096,80)
    def query(period,k):
        machine=closure(period)
        result=decide(machine,k)
        full_check(result,k,machine.other)
        return result
    def at_start(t):return (t-1)//4*4

    pages={h["period"]:h for h in cp["inquiry"]["pages"]if h["period"]>b}
    need(sorted(pages)==list(range(b+1,end+1)),"period coverage")
    records=verified["selection"]["execution"];scores=Counter()
    entries={};active_rows={};labels=Counter()
    all_unsettled=defaultdict(list);confirmed=defaultdict(list)
    mode_count=Counter()
    for t,page in pages.items():
        scores["available_slots"]+=p["questions_per_period"]
        scores["missing_slots"]+=p["questions_per_period"]-len(page["plans"])
        scores["planned"]+=len(page["plans"])
        scores["not_called"]+=len(page["plans"])-len(page["trials"])
        for r in page["trials"]:scores["trial_"+r["status"]]+=1
        if mode!="I":
            for f in page["search"]["checks"]:mode_count[f[0]]+=1
    names=cp["online_theory"]["teids"]
    # Contemporary evidence immediately before each actual episode can have changed
    # since the four commitments. Rebuild a lookup table only up to each such cut.
    cache={};pos=0;allowed={"AGREEMENT","COUNTEREXAMPLE"}
    for y in records:
        q=y["plan"];k=q["proposal"];t=y["period"];i=y["row"];out=y["status"]
        trial=pages[t]["trials"][y["slot"]];cut=trial["before"]
        need(pos<=cut<=i<trial["after"] and cp["app_cache"][i]==y["application"] and
             tuple(q["pair"])==tuple(y["application"][:2]),"critical trial boundaries")
        while pos<cut:
            f,a,r=cp["app_cache"][pos];cache[f,a]=r;pos+=1
        need(tuple(q["pair"])not in cache,"repeated pair")
        tick=at_start(t)
        snapshot=shots[str(tick//4-1)]
        view=SimpleNamespace(id_pair=cp["id_pair"],actions=[None,None]+names,online_law_snapshot=snapshot,
             online_theory=SimpleNamespace(teids=names),cfg=SimpleNamespace(online_law_feedback=True,
             online_rewrite_max_steps=cp["config"]["online_rewrite_max_steps"]),app_cache=cache)
        now=PriorEvidence(view).classify(q)
        literal=y["prior"];labels[literal[0]]+=1
        if mode in ("F","X","T"):need(literal==["UNSETTLED"],"tested an old answer")
        if literal==["UNSETTLED"] and now!=literal:scores["became_answerable"]+=1
        reach=query(tick,k) if literal==["UNSETTLED"] else None
        kind=hit[i]["kind"] if i in hit else "physical_attempt"
        eligible=(literal==now==["UNSETTLED"] and out in allowed and out==y["independent"] and
                  y["changed"] and kind!="cached_shortcut" and reach["status"]=="NO")
        if literal==["UNSETTLED"]:scores["reach_"+reach["status"]]+=1
        scores["changed_sampling"]+=int(y["changed"])
        scores["observed_"+kind]+=1
        row={"period":t,"slot":y["slot"],"row":i,"key":k,"status":out,"opening":literal,
             "at_execution":now,"before":cut,"reach":reach,"resolution":kind,"gap":eligible}
        entries[i]=row;active_rows[t,y["slot"]]=row
        if eligible:
            scores["resolved_gap_trials"]+=1
            all_unsettled[k].append(i)
            scores["gap_"+out]+=1
            if out=="AGREEMENT":confirmed[k].append(i)
    scores["distinct_gap"]=len(all_unsettled)
    scores["distinct_gap_objections"]=len({e["key"]for e in entries.values()if e["gap"] and e["status"]=="COUNTEREXAMPLE"})
    scores["distinct_gap_agreements"]=len(confirmed)
    # Demand a closed finite forward explanation for an exclusion, not merely a timeout.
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
    menus={m["period"]:m for m in verified["selection"]["menus"]}
    need(sorted(menus)==sorted(pages),"decision coverage")
    by_slot={(r["period"],r["slot"]):r for r in records}
    for (t,j),e in active_rows.items():
        q=by_slot[t,j]["plan"];position=menus[t]["policy"][mode][j]
        test=next(x for x in menus[t]["options"]if x["index"]==position)
        need(q==test["question"],"wrong physical test")
        if e["status"]not in allowed:continue
        v=by_slot[t,j]["application"][2]
        e["prior_caller"]=available(t,q,e["before"],v)
        e["compound_contrary"]=prior_contrary(q,pages[t]["rows_before"],pages[t]["bank_before"])
        e["join"]=joins(t,e["key"])
        # The privileged name for K is zero in the physical application table.
        known=evidence.get((0,q["prediction"]))
        sol=None
        if known and known[0]<e["before"] and known[1]==q["pair"][0]:
            need(e["status"]=="AGREEMENT" and prior_row(0,q["prediction"],known[1])==known[0],
                 "counter to recorded constant")
            sol=known[0]
        e["prior_direct_constant"]=sol
        scores["constant_caller_already_known"]+=int(sol is not None)
        e["closed_at_selection"]=test["closed"]is not None
        e["explainable_at_selection"]=test["can_explain"]
        e["strict_new_test"]=bool(e["gap"] and not test["closed"] and not test["can_explain"]
                          and e["prior_caller"]["status"]=="NO" and e["compound_contrary"]is None
                          and e["join"]["status"]=="NO" and sol is None)
        scores["strict_new_tests"]+=int(e["strict_new_test"])
        scores["compound_objection_already_known"]+=int(bool(e["compound_contrary"]))
    scores["strict_new_literal_count"]=len(set(e["key"]for e in entries.values()if e.get("strict_new_test")))
    effects=[];redirected=set();all_trials=defaultdict(list);two=[]
    qualified=set();first_only=set();seen=set()
    for t,page in pages.items():
        menu=menus[t];search=page["search"];shadow=menu["shadow"];cut=page["rows_before"]
        need(menu["policy"][mode]==search["selected"] and len(menu["displayed"])==search["items"],"order")
        scores["displayed"]+=len(menu["displayed"])
        scores["repeated"]+=len(seen.intersection(menu["displayed"]));seen.update(menu["displayed"])
        scores["candidate_visits"]+=search["visited"]
        scores["assignment_draws"]+=search["attempted_assignments"]+search.get("extra_assignments",0)
        scores["extra_draws"]+=search.get("extra_assignments",0)
        scores["resolved"]+=len(search["resolved"])
        scores["objections"]+=len(menu["objections"])
        scores["variable_rhs"]+=sum("v0"in k.split("==")[1] for k in menu["displayed"])
        if shadow:
            need(mode in ("F","X") and len(shadow["F"])==len(shadow["X"]) and
                 [u for u,_ in shadow[mode]]==page["plans"],"unequal on-state commitments")
            real=[[q["proposal"],q["pair"]]for q in page["plans"]]
            scores["other_choice_order"]+=int(shadow["F"]!=shadow["X"])
            scores["other_choice_set"]+=int({tuple(q["pair"])for q,_ in shadow["F"]}!=
                                           {tuple(q["pair"])for q,_ in shadow["X"]})
            scores["extra_legal_bindings"]+=sum(len(u["variants"])-1 for u in search["alternatives"])
            scores["candidate_envelope"]+=len(search["alternatives"])
            scores["proposals_with_contrast"]+=sum(any(x for _,x in u["variants"])for u in search["alternatives"])
            scores["opportunities_in_F"]+=sum(int(y)for q,y in shadow["F"])
            scores["opportunities_in_X"]+=sum(int(y)for q,y in shadow["X"])
            effects.append(shadow)
        for j,q in enumerate(page["plans"]):
            pos=search["selected"][j]
            node=next(x for x in menu["options"]if x["index"]==pos)
            witness=node["prior"];diff=node["differs"]
            scores["planned_"+q["source"]]+=1
            scores["changed_answer_proposed"]+=int(diff)
            scores["source_unavailable"]+=int(witness is None)
            m=ids[q["assignment"][0]]
            if witness is not None:
                a,b_=V.parse_key(q["proposal"]);u=V.T(witness["operand"])
                pair=[V.J(V.subst(g,{0:u})) for g in (a,b_)]
                need(pair[::(-1 if witness["reverse"] else 1)]==q["first_ground"] and
                     (tuple(q["pair"])not in evidence or evidence[tuple(q["pair"])][0]>=cut),
                     "bad first assignment or earlier input")
                row_numbers=[history(path,cut)for path in witness["evidence"]]
                need(row_numbers[0] or row_numbers[1],"no experience")
                need(diff==(values(m)!=values(witness["value"]) and
                            values(q["prediction"])!=values(witness["answer"])),"wrong empirical comparison")
            else:
                row_numbers=None;need(not diff,"no basis")
            if (t,j)not in active_rows:continue
            e=active_rows[t,j]
            e.update(first=witness,first_rows=row_numbers,first_ground=q["first_ground"],forecast=q["prediction"],
                     operand=m,pair=q["pair"],differing=diff)
            if e.get("strict_new_test"):
                scores["strict_"+e["status"]]+=1
                scores["strict_differing_"+e["status"]]+=int(diff)
            if not (witness and e.get("strict_new_test")and e["status"]=="AGREEMENT"):continue
            old_trials=all_trials[e["key"]]
            for older in old_trials:
                if (older["period"]<t and older["first_ground"]==q["first_ground"] and older["first"]==witness
                    and older["pair"]!=q["pair"] and values(older["operand"])!=values(m)
                    and values(older["forecast"])!=values(q["prediction"]) and (older["differing"]or diff)):
                    two.append([e["key"],older["row"],e["row"]])
            old_trials.append(e)
            if not diff:continue
            e["strict_contrast"]=True
            redirected.add(e["row"]);qualified.add(e["key"])
            if shadow:
                base=shadow["F"]
                changed=all(u["pair"]!=q["pair"] and (u["proposal"]!=q["proposal"]or not yes)for u,yes in base)
                missing=all(u["pair"]!=q["pair"] and u["proposal"]!=q["proposal"]for u in shadow["T"])
                e.update(absent_in_T=missing,absent_contrast_in_F=changed)
                if missing:first_only.add(e["key"])
                if mode=="X" and changed:scores["choice_enabled"]+=1
    scores["different_displayed"]=len(seen);scores["distinct_success"]=len(qualified)
    scores["successful_differences"]=len(redirected);scores["local_access_literals"]=len(first_only)
    scores["paired_propositions"]=len({x[0]for x in two})
    # Link actual *first* formation records, exact registrations and later use.
    tests={r["row"]:r["plan"]for r in records}
    links=verified["query_ground"];facts=[]
    for k,indices in sorted(confirmed.items()):
        if k not in first:continue
        t,i=first[k];need(t>b and all(entries[r]["period"]<=t for r in indices),"already certified")
        event=cp["joint_review"]["pages"][t//4-1]["receipts"][i]
        need(event["child"]==k,"first birth")
        roles=event["typed"].get("threshold_roles",[])
        ahead=query(t-4,k)
        linked=[];touched=set();individual=False
        for r in indices:
            plan=tests[r];threshold=plan["threshold"]
            if not (roles and event["lane"]=="extract" and event["source"]==plan["source"] and
                    len(roles)==event["typed"]["support"] and len(roles)>=threshold):continue
            for h,rows in sorted(links.items(),key=lambda x:int(x[0])):
                x=rows.get(str(r))
                if int(h)>t or not x or not x["first"] or x["count"]!=1:continue
                positions=[j for j,(_,grounds)in enumerate(roles)if x["key"]in grounds]
                if not positions:continue
                need(entries[r]["period"]<=int(h),"premature support")
                exact=x["key"]in (kpair(plan["ground"]),kpair(plan["ground"][::-1]))
                touched.update(positions)
                individual|=len(roles)-len(positions)<threshold
                linked.append({"row":r,"first_ground_tick":int(h),"ground":x["key"],
                               "slots":positions,"exact_expression":exact,
                               "single_marginal":len(roles)-len(positions)<threshold})
        principal=bool(linked and len(roles)-len(touched)<threshold and ahead["status"]=="NO")
        enrolled={u for _,y in roles for u in y}
        def tied(v):
            ref=tests[v["row"]]["first_ground"]
            return (v["row"]in redirected and v["exact_expression"] and
                    bool(enrolled.intersection({kpair(ref),kpair(ref[::-1])})))
        changed_roles={j for v in linked if tied(v)for j in v["slots"]}
        consequence=bool(principal and changed_roles and len(roles)-len(changed_roles)<threshold)
        scores["consequential_construction"]+=int(consequence)
        held=[page["period"]for page in cp["joint_review"]["pages"]if page["period"]>=t
              and any(k in group for group in page["held"])]
        later=[(tick,j,x)for tick,j,x in events if (tick,j)>(t,i)]
        again=next(((w,j)for w,j,v in later if v["child"]==k),(end+4,0))
        children=[{"period":w,"ordinal":j,"event":x,"prior":query(t-4,x["child"])}
                  for w,j,x in later if w>t and (w,j)<again and k in x["parents"] and
                  x["child"]!=k and first[x["child"]]==(w,j)]
        online=[{**x,"prior":query(t-4,x["key"])}for x in uses if k in x["rules"] and
                t<x["period"]<=again[0] and all(w in held for w in range(t,x["period"],4))]
        direct=[{"ordinal":j,"child":x["child"],"source":x["source"],"parents":x["parents"]}for w,j,x in later if w==t and k in x["parents"]]
        uptake=bool(principal and (children or online))
        scores["consequential_use"]+=int(consequence and uptake)
        transfer=bool(principal and any(u["prior"]["status"]=="NO"for u in online))
        scores["gap_agreement_then_literal_birth"]+=1
        scores["single_new_laws"]+=int(principal and individual)
        scores["group_new_laws"]+=int(principal)
        scores["group_held_laws"]+=int(principal and bool(held))
        scores["group_birth_at_end"]+=int(principal and t==end)
        scores["group_later_use"]+=int(uptake)
        scores["group_new_exact_online_arrow"]+=int(transfer)
        facts.append({"key":k,"period":t,"ordinal":i,"event":event,"prior":ahead,"single":individual,
                      "principal":principal,"consequential":consequence,"redirected_roles":sorted(changed_roles),"observations":linked,"linked_slots":sorted(touched),"threshold":threshold,
                      "next_birth":list(again) if again[0]<=end else None,"held":held,"same_tick":direct,
                      "ordered":children,"online":online,"uptake":uptake,"new_exact_arrow":transfer})
    scores["extra_review_visits"]=sum(len(g["assessment"])for g in cp["joint_review"]["pages"] if g["period"]>b)
    scores["unresolved_review_visits"]=sum(x["action"]=="UNRESOLVED"for g in cp["joint_review"]["pages"]
                                               if g["period"]>b for x in g["assessment"])
    return {"arm":mode,"metrics":dict(scores),"screen":dict(mode_count),"selected":dict(labels),
            "trials":list(entries.values()),"changes":effects,"paired":two,
            "strict_contrasts":sorted(qualified),"local_access":sorted(first_only),"formations":facts,
            "feedback_rows":len(uses),"feedback_sha256":digest(uses)}

def assess(p,old,docs,audits):
    report={}
    for m,v in docs.items():
        need(v["arm"]==m and v["latest"]==audits[m]["final"],"actor correspondence")
        report[m]=summarize_arm(p,old,v,audits[m])
    table={m:Counter(r["metrics"])for m,r in report.items()};b=p["boundary"]
    for m in "FXT":
        others={x:historical_first(docs[x]["state"])[0]for x in docs if x!=m}
        for item in report[m]["formations"]:
            item["controls"]={x:g.get(item["key"])for x,g in others.items()}
    opening={}
    for m in ("F","X"):
        first=audits[m]["selection"]["menus"][0]["search"].copy()
        del first["selected"]
        opening[m]=digest(first)
    need(opening["F"]==opening["X"],"unequal initial envelope")
    different=sorted(set(report["F"]["local_access"])-set(report["T"]["strict_contrasts"]))
    votes={"exposure":bool(different),"choice":table["X"]["choice_enabled"]>0,
           "gain":table["X"]["distinct_success"]>max(table[z]["distinct_success"]for z in "FT")}
    for m in "FX":
        votes["paired_"+m]=bool(report[m]["paired"])
        votes["joint_"+m]=table[m]["consequential_construction"]>0
        votes["use_"+m]=table[m]["consequential_use"]>0
    same={};timeline={}
    for k,m,r in (("F_X","F","X"),("F_T","F","T"),("X_T","X","T")):
        timeline[k]=[t for t in p["blocks"]if docs[m]["ticks"][str(t)]["stable"]==docs[r]["ticks"][str(t)]["stable"]]
        same[k]=timeline[k]==p["blocks"]
    return {"votes":votes,"base_state_equal_at_every_review":same,"coincident_reviews":timeline,
            "first_common_envelope":opening["F"],"differential_exposure":different,"details":report}
