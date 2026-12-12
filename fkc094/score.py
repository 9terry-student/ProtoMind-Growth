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
from collections import defaultdict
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
        if mode=="G":need(literal==["UNSETTLED"],"tested an old answer")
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
    # Reversal incidence: only when the earlier row was a real fresh contrary test,
    # and the next decision really displaced a different independently resolved test.
    effects=[]
    for d in verified["selection"]["effects"]:
        neg=entries[d["negative_row"]];t=d["period"]
        need(neg["status"]=="COUNTEREXAMPLE" and neg["period"]==t-1 and d["key"]==neg["key"],"wrong intervention")
        displaced=[active_rows[t,j]for j in d["displaced"]if (t,j)in active_rows and
                   active_rows[t,j]["status"]in allowed]
        resolved=[e["row"] for e in displaced if e["gap"]]
        admitted=(neg["gap"] and d["restored"] is not None and d["restored"]not in d["actual"] and
                  d["restored"]!=cp["app_cache"][neg["row"]][:2] and bool(resolved))
        effects.append({**d,"resolved_gap_displaced":resolved,"eligible":admitted})
    scores["displaced_after_new_objection"]=sum(x["eligible"]for x in effects)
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
                      "principal":principal,"observations":linked,"linked_slots":sorted(touched),"threshold":threshold,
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
    gaps={m:r["metrics"]["distinct_gap"]for m,r in report.items()}
    g=Counter(report["G"]["metrics"])
    for item in report["G"]["formations"]:
        item["controls"]={m:historical_first(docs[m]["state"])[0].get(item["key"])for m in ("I","P")}
    votes={"comparison":gaps["G"]>max(gaps["I"],gaps["P"]),
           "decision":g["displaced_after_new_objection"]>0,"construction":g["group_new_laws"]>0,
           "downstream":g["group_later_use"]>0,"individual_construction":g["single_new_laws"]>0,
           "new_exact_online_arrow":g["group_new_exact_online_arrow"]>0}
    return {"votes":votes,"trials":gaps,"details":report}
