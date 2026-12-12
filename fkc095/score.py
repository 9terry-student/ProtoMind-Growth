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
        _,a,b,c=closed_receipt(ld,i,closed)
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
        if mode in ("G","C","U"):need(literal==["UNSETTLED"],"tested an old answer")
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
        # Sensitivity only: no rewrite or fresh application. An expression on each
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
        e["compound_contrary"]=prior_contrary(q,e["before"],pages[t]["bank_before"])
        e["closed_at_selection"]=test["closed"]is not None
        e["explainable_at_selection"]=test["can_explain"]
        e["strict_new_test"]=bool(e["gap"] and not test["closed"] and not test["can_explain"]
                          and e["prior_caller"]["status"]=="NO" and e["compound_contrary"]is None)
        scores["strict_new_tests"]+=int(e["strict_new_test"])
        scores["compound_objection_already_known"]+=int(bool(e["compound_contrary"]))
    scores["strict_new_literal_count"]=len(set(e["key"]for e in entries.values()if e.get("strict_new_test")))
    effects=[];created={};seen_reuse=set();redirected=set()
    for t,page in pages.items():
        menu=menus[t];policy=menu["policy"];cut=page["rows_before"]
        active={raw(v)for v in shots[str(at_start(t)//4-1)]["laws"]}
        need(policy[mode]==page["search"]["selected"],"wrong policy")
        scores["local_G_vs_C_selection_differences"]+=int(policy["G"]!=policy["C"])
        scores["local_C_vs_U_selection_differences"]+=int(policy["C"]!=policy["U"])
        scores["eligible_menu_positions"]+=len(menu["options"])
        scores["actual_positions_held_from_G"]+=len(set(policy["G"])-set(policy[mode]))
        scores["actual_replacements_vs_G"]+=len(set(policy[mode])-set(policy["G"]))
        scores["actual_replacements_vs_C"]+=len(set(policy[mode])-set(policy["C"]))
        for rec,shadow in zip(page["search"].get("resolved",[]),menu["effects"],strict=True):
            i=rec["index"];q=rec["question"];r=rec["result"]
            k=q["proposal"];o=next(x for x in menu["options"]if x["index"]==i)
            need(q==o["question"] and shadow["index"]==i and shadow["period"]==t,"wrong resolved input")
            need(tuple(q["pair"])not in evidence or evidence[tuple(q["pair"])][0]>=cut,"previous root")
            answer=r["answer"];kind=r["kind"]
            possible=available(t,q,cut,answer)
            facts=history(r["facts"],cut)
            decision={"period":t,"index":i,"key":k,"assignment":q["assignment"],"pair":q["pair"],
                      "answer":answer,"kind":kind,"rows":facts,"forward":possible,"shadow":shadow,
                      "one_input":o["closed"]is not None,"decision_relevant":i in policy["G"]}
            scores[kind]+=1
            if kind=="INSTANCE":
                need(o["closed"] and r=={**o["closed"],"kind":kind},"instance answer mismatch")
                changed=q["ground"][q["side"]]!=r["as"]
                path=[x[0]for x in r["route"]]
                need(path and all(x in active for x in path),"source inactive")
                criterion=bool(changed and facts and i in policy["G"] and possible["status"]=="NO")
                scores["recovered"]+=int(criterion)
                scores["instance_"+o["closed_outcome"]]+=1
                decision.update(changed_rep=changed,premises=path,recovered=criterion)
            elif kind=="EXPLAIN":
                proof=r["proof"];sources=proof["parents"]
                need(all(x in active for x in sources),"unavailable premise")
                changed=[history(row[4],cut) for branch in proof["branches"]for phase in ("before","then")
                         for row in branch[phase]]
                join=joins(t,k)
                mixed=bool(sources and any(changed))
                decision.update(join=join,changed_rows=changed,premises=sources,combined=mixed)
                scores["mixed_proof"]+=int(mixed)
                scores["mixed_no_open_join"]+=int(mixed and join["status"]=="NO")
                created[t,i]=(decision,digest(proof))
            else:
                need(kind=="REUSE"and mode=="U","wrong explanation channel")
                w,j,h=r["note"];initial,checksum=created[w,j];parents=initial["premises"]
                need(w<t and initial["key"]==k and h==checksum and all(x in active for x in parents),
                     "missed source or binding")
                fresh=initial["assignment"]!=q["assignment"] and initial["pair"]!=q["pair"]
                continuous=all(set(parents)<={raw(y)for y in shots[str(v//4-1)]["laws"]}
                               for v in range(at_start(w),at_start(t)+1,4))
                distinct=(k,tuple(q["pair"]))not in seen_reuse
                seen_reuse.add((k,tuple(q["pair"])))
                reuse=bool(initial["combined"] and initial["join"]["status"]=="NO" and fresh and i in policy["G"])
                more=bool(reuse and o["closed"]is None and possible["status"]=="NO" and i in policy["C"])
                displaced=[active_rows[t,z]["row"] for z in shadow["displaced"]
                           if (t,z)in active_rows and active_rows[t,z].get("strict_new_test") and
                           active_rows[t,z]["key"]!=k and active_rows[t,z]["row"]>=cut]
                effect=bool(more and i in shadow["restored"] and displaced)
                if effect:redirected.update(displaced)
                scores["later_explanation"]+=int(reuse)
                scores["later_distinct_pair"]+=int(reuse and distinct)
                scores["also_single"]+=int(reuse and o["closed"]is not None)
                scores["cross_review"]+=int(reuse and at_start(w)<at_start(t))
                scores["continuous_reuse"]+=int(reuse and continuous)
                scores["beyond_instance"]+=int(more)
                scores["displaced"]+=int(effect)
                decision.update(origin=[w,j],other_binding=fresh,first_reuse_of_pair=distinct,
                                continuous=continuous,reuse=reuse,beyond=more,displaced=displaced,effect=effect)
            effects.append(decision)
    scores["redirected_rows"]=len(redirected)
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
        changed_roles={j for v in linked if v["row"]in redirected for j in v["slots"]}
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
        direct=[{"ordinal":j,"child":x["child"]}for w,j,x in later if w==t and k in x["parents"]]
        uptake=bool(principal and (children or online))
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
            "trials":list(entries.values()),"changes":effects,"formations":facts,
            "feedback_rows":len(uses),"feedback_sha256":digest(uses)}

def assess(p,old,docs,audits):
    report={}
    for m,v in docs.items():
        need(v["arm"]==m and v["latest"]==audits[m]["final"],"actor correspondence")
        report[m]=summarize_arm(p,old,v,audits[m])
    table={m:Counter(r["metrics"])for m,r in report.items()};u=table["U"]
    for item in report["U"]["formations"]:
        item["controls"]={m:historical_first(docs[m]["state"])[0].get(item["key"])for m in ("C","G")}
    votes={"one_input":table["C"]["recovered"]>0,"open_reuse":u["later_explanation"]>0,
           "additional_reach":u["beyond_instance"]>0,"changed_investigation":u["displaced"]>0,
           "consequential":u["consequential_construction"]>0}
    same={k:all(docs[m]["ticks"][str(t)]["stable"]==docs[n]["ticks"][str(t)]["stable"]for t in p["blocks"])
          for k,m,n in (("U_C","U","C"),("U_G","U","G"),("C_G","C","G"))}
    return {"votes":votes,"base_state_equal_at_every_review":same,"details":report}
