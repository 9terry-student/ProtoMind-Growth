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

from fkc097.retrospective.content import label

def shape(key):
    a,b=V.parse_key(key)
    return sorted((key,V.key(b,a)))

def score(p,old,doc,audit):
    m=doc["arm"];cp=doc["state"];b=p["boundary"];end=p["periods"]
    need(audit["final"]==doc["latest"] and doc["end"]==end,"wrong scored arm")
    # Use the restored chronological state, not a list of later true laws.
    split=[];feedback=used(old,doc,audit,split)
    first,events=historical_first(cp)
    reviews={a["period"]:a for a in cp["joint_review"]["pages"]}
    pages={a["period"]:a for a in cp["inquiry"]["pages"] if a["period"]>b}
    need(sorted(pages)==list(range(b+1,end+1)),"interrupted actor")
    table=cp["app_cache"];heads=cp["online_theory"]["teids"]
    old_ext=old["online_endo_state"];old_names=old_ext["str_pool"]
    past={"==".join((old_names[i],old_names[j])):v for i,j,v in old_ext["verified_cache"]}
    old_forms={w["child"] for a in old["joint_review"]["pages"] for w in a["receipts"]}
    scores=Counter();cost=Counter();screen=Counter();selected=Counter()
    receipts=[];bank=closed_values(cp);signs=set()
    @lru_cache(None)
    def value(n):
        normal=bank(n)
        need(label(normal)==cp["id_key"][n],"noncanonical old or current value")
        return normal
    @lru_cache(None)
    def check(i):
        f,x,w=table[i];need(w is not None,"unknown is not evidence")
        application=("A",value(f),value(x))
        norm=Referee(5000000).full(application)
        need(norm==value(w)==L.norm(application),"invalid case evidence")
        signs.add(i)
    @lru_cache(None)
    def establish(key):
        l,r=V.parse_key(key)
        forms=[]
        for t in (l,r):
            root=L.lower(V.J(t),lambdas)
            f=Referee(5000000).full(root)
            need(f==L.norm(root),"open evaluators disagree")
            forms.append(f)
        return forms[0]==forms[1]
    def receipt(sign,cut):
        x,y,z,left,right=sign
        for i in left+right:
            need(0<=i<cut,"later observation")
            check(i)
        need((y==z)==(value(y)==value(z)),"equal numbered answers are not enough")
        return y==z
    lambdas=L.tool_terms(cp,heads)
    need(all(value(n)==v for n,v in zip(heads,lambdas,strict=True)),"alphabet mismatch")
    observations={};lookup={(u,f):(i,v)for i,(u,f,v)in enumerate(table)}
    def recorded(term,cut):
        if type(term)is int:return heads[term]
        a,b=term;i,val=lookup[recorded(a,cut),recorded(b,cut)]
        need(val is not None and i<cut,"unwitnessed agreement assignment")
        return val
    def read_agreements(book):
        if "prior"in book:read_agreements(book["prior"])
        for pg in book["pages"]:
            for v in pg["trials"]:
                if v["status"]!="AGREEMENT":continue
                q=pg["plans"][v["slot"]]
                if len(q["assignment"])!=1:continue
                x=recorded(q["assignment"][0],v["after"])
                observations.setdefault(q["proposal"],[]).append([pg["period"],v["slot"],x])
    read_agreements(cp["inquiry"])
    interventions={}
    for t,page in pages.items():
        scores["guided_rows"]+=len(page["trials"])
        scores["counterexamples"]+=sum(r["status"]=="COUNTEREXAMPLE"for r in page["trials"])
        scores["binding_matches"]+=page["search"]["binding_test"]["status"]=="MATCH"
        if t%4:continue
        snap=reviews[t];scores["review_visits"]+=len(snap["assessment"])
        scores["unresolved_visits"]+=sum(z["action"]=="UNRESOLVED"for z in snap["assessment"])
        extra=[(i,e) for i,e in enumerate(snap["receipts"]) if e["source"]=="refutation_spec"
               and sum(V.size(V.T(j))for j in e["typed"]["parent_refuted"])>5]
        if m=="A":
            need(not extra and "ranges" not in page["search"] and not doc.get("attempts"),
                 "new procedure in reference")
            continue
        d=page["search"]["ranges"];cost.update(d["counts"])
        need(t==d["period"]and len(d["menu"])<=36,"missed deadline")
        actions=doc["attempts"][str(t)]
        accepted=[];cut=page["rows_before"]
        for w,entry in zip(d["menu"],actions,strict=True):
            k=w["parent"];h=w["choices"][m];s=entry["status"]
            need(entry["receipt"]==digest(w) and entry["parent"]==k and entry["head"]==h and
                 k not in interventions,"repeated or switched failed hypothesis")
            interventions[k]=t
            need(all(receipt(z,cut)for z in w["positives"]) and len(w["positives"])>=2 and
                 all(not receipt(z,cut)for z in w["contradictions"])and w["contradictions"],
                 "not an empirical boundary")
            age,slot,rejection,x=w["challenge"]
            need(age<t and any(z[0]==x and rejection in z[3]+z[4]for z in w["contradictions"]),
                 "not a past failure")
            # Revalidate each selected image's actual rows; never label an
            # unexecuted application a correct answer by mere extrapolation.
            ids={q[0]:q[1]for q in w["positives"]}
            cover=next(i for i in w["menu"] if i["head"]==h)
            used_rows=[*cover["separation"],*(row for y,row in cover["joint"])]
            seen_result=set()
            for idx in used_rows:
                need(idx<cut and table[idx][0]==heads[h],"not this earlier head")
                check(idx);seen_result.add(table[idx][2])
            need(len(seen_result)>=2 and all(table[i][2]==y for y,i in cover["joint"]),
                 "single-output head or misassigned image")
            yvals=sorted({ids[y]for y,i in cover["joint"]})
            explicit=[x for x in observations.get(k,[]) if x[0]<t]
            need(all(v in ids for a,l,v in explicit) and past.get(k)!=0,"a sign conflicts with retained evidence")
            explicit_support=sorted({v for a,l,v in explicit})
            explicit_image=sorted(set(explicit_support)&{v for v,i in cover["joint"]})
            varied=[candidate["head"]for candidate in w["menu"] if len({ids[y]for y,i in candidate["joint"]})>1]
            scores["any_recorded_agreement"]+=bool(explicit_support)
            scores["signed_parent_answer_varies"]+=len(set(ids.values()))>1
            scores["any_observed_varied_choice"]+=bool(varied)
            scores["selected_observed_varied"]+=len(yvals)>1
            if m=="R":need(len(cover["joint"])>=2,"not guided by empirical support")
            scores["offered"]+=1
            scores["different_choice"]+=w["choices"]["R"]!=w["choices"]["B"]
            scores["observed_positive_pair"]+=len(cover["joint"])>=2
            scores["from_immediate_interval"]+=age>b
            scores["failure_before_interval"]+=age<=b
            scores["source_had_formal_rejection_at_fork"]+=past.get(k)==1
            screen[s]+=1
            if entry["screen"]:selected[entry["screen"]]+=1
            child=entry["candidate"]
            detail=dict(t=t,parent=k,challenge=w["challenge"],fork_verifier=past.get(k),head=h,
                        alternatives=len(w["menu"]),same=w["choices"]["R"]==w["choices"]["B"],
                        inputs=[z[0]for z in cover["joint"]],answers=yvals,
                        actual_chosen_agreements=explicit,positive_identifiers=sorted(ids),
                        explicit_in_image=explicit_image,image_options_with_varied_answer=varied,
                        outcome=entry,child=child,first=False)
            receipts.append(detail)
            if s in ("PROVED","REFUTED"):
                need(establish(child)==(s=="PROVED"),"admission without a proof or a mistaken negative")
            if s!="PROVED":continue
            idx,e=extra[len(accepted)];accepted.append((idx,e))
            need(e["lane"]=="expand" and e["child"]==child and not e["parents"] and
                 e["typed"]==dict(parent_refuted=w["terms"],spec_tool_idx=h),
                 "empirical trigger mistaken for an asserted premise")
            newborn=first[child]==(t,idx) and not any(z in first and first[z]<(t,idx)for z in shape(child))
            need(not newborn or child not in old_forms,"duplicate birth")
            where={j:[l for l,pool in enumerate(reviews[j]["held"]) if child in pool]
                   for j in p["blocks"]if j>=t}
            later=[dict(t=j,ordinal=i,key=q["child"],operator=q["source"],joint=q["parents"],
                        first=first[q["child"]]==(j,i) and not any(
                            z in first and first[z]<(j,i)for z in shape(q["child"])))
                   for j,i,q in events if j>t and child in q["parents"]]
            online=[a for a in feedback if a["period"]>t and child in a["rules"]]
            repeated=[(j,i)for j,i,q in events if j>t and q["child"]==child]
            def stable_to(j):
                return all(any(l in (0,1)for l in where[n]) for n in range(t,j,4)) and not any(t<v<j for v,i in repeated)
            child_use=[u for u in later if stable_to(u["t"]) and u["first"] and not any(
                j==u["t"] and i<u["ordinal"]for j,i in repeated)]
            need(all(establish(u["key"]) for u in child_use),"incorrect later joint conclusion")
            acting=[u for u in online if stable_to((u["period"]+3)//4*4)]
            retained=any(l in (0,1)for l in where[end])
            detail.update(first=newborn,ordinal=idx,where=where,held_active=retained,
                          repetition=repeated,later=later,online=online,later_new=child_use,
                          continuous_applications=acting,observed_distinct_answers=len(yvals)>=2)
            if not newborn:continue
            scores["first"]+=1
            scores["first_with_explicit_image_agreement"]+=bool(explicit_image)
            scores["first_immediate_failure"]+=age>b
            scores["first_nonconstant"]+=len(yvals)>=2
            scores["first_retained"]+=retained
            scores["first_online"]+=bool(acting)
            scores["first_later_child"]+=bool(child_use)
            scores["first_later_operation"]+=bool(acting or child_use)
            scores["first_before_terminal_review"]+=t<end
        need(accepted==extra,"unattributed empirical formation")
    return dict(metrics=dict(scores),screen=dict(screen),selected=dict(selected),work=dict(cost),offers=receipts,
                unique_signed_rows=len(signs),rows_sha=digest(sorted(signs)),online_calls=len(feedback),
                feedback_digest=digest(feedback),composed=split)

def common(p,docs,results):
    start=p["boundary"];t=start+4
    labels=("R","B","A");verified={}
    for mode in labels:
        d=docs[mode];cp=d["state"]
        end=d["periods"][str(t)]
        pg={q["period"]:q for q in cp["inquiry"]["pages"]if start<q["period"]<=t}
        verified[mode]=digest(dict(begin=d["begin"],app=cp["app_cache"][:end[1]],names=cp["id_key"][:end[3]],
                         trial=[[v,pg[v]["plans"],pg[v]["trials"],d["periods"][str(v)],d["feedback"].get(str(v),[])]
                                for v in range(start+1,t+1)]))
    need(len(set(verified.values()))==1,"not the same first investigation and physical state")
    dockets=[next(q for q in docs[m]["state"]["inquiry"]["pages"] if q["period"]==t)["search"]["ranges"]
             for m in ("R","B")]
    need(dockets[0]==dockets[1],"first choices are not matched")
    pairs={}
    for m in ("R","B"):pairs[m]=[z for z in results[m]["offers"] if z["t"]==t]
    here=[]
    for r,h in zip(pairs["R"],pairs["B"],strict=True):
        need(r["parent"]==h["parent"] and r["outcome"]["receipt"]==h["outcome"]["receipt"],
             "exposure differs")
        if r["head"]==h["head"]:continue
        # This compares the policies at the same review. An earlier
        # intra-review candidate may change a later gate, so require
        # a direct opposing formal verdict rather than missingness.
        def clear(x,y):return x["first"]and y["outcome"]["status"]=="REFUTED"
        here.append(dict(parent=r["parent"],R=r["child"],B=h["child"],R_decisive=clear(r,h),B_decisive=clear(h,r)))
    return {"origin":verified["A"],"review":t,"menu_digest":digest(dockets[0]),
            "total":len(pairs["R"]),"contrasts":here}

def assess(p,old,docs,audits):
    out={m:score(p,old,x,audits[m])for m,x in docs.items()}
    first=common(p,docs,out);r=Counter(out["R"]["metrics"]);q=Counter(out["B"]["metrics"])
    votes=dict(qualification=bool(r["first"]),selection=any(item["R_decisive"]for item in first["contrasts"]),
               breadth=r["first"]>q["first"],nonconstant=bool(r["first_nonconstant"]),
               retained=bool(r["first_retained"]),later=bool(r["first_later_operation"]))
    times={a+"_"+b:[t for t in p["blocks"]if docs[a]["ticks"][str(t)]["stable"]==docs[b]["ticks"][str(t)]["stable"]]
           for a,b in (("R","B"),("R","A"),("B","A"))}
    return dict(votes=votes,base_state_equal_at_every_review={k:q==p["blocks"]for k,q in times.items()},
                coincident_reviews=times,common_opportunity=first,details=out)
