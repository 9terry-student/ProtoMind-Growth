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
    from fkc076.retrospective.bounded_beta import Censored
    @lru_cache(None)
    def bounded(key):
        # The availability test cannot promote an untried hypothesis.
        try:
            out=[]
            for expr in V.parse_key(key):
                q=L.lower(V.J(expr),lambdas)
                f=Referee(150000).full(q)
                need(f==L.norm(q),"alternative interpreters disagree")
                out.append(f)
            def open_arg(u):
                return u[0]=="F"or u[0]=="L"and open_arg(u[1])or u[0]=="A"and(open_arg(u[1])or open_arg(u[2]))
            return "FALSE" if out[0]!=out[1] else ("TRUE_FREE" if open_arg(out[0]) else "TRUE_CLOSED")
        except (Censored,RecursionError):return "UNKNOWN"
        except AssertionError as e:
            if str(e)!="independent lambda bound reached":raise
            return "UNKNOWN"
    def placed(parent,binding):
        return [V.subst(term,{0:binding})for term in V.parse_key(parent)]
    def image(parent,h):return V.key(*placed(parent,(h,("V",0))))
    def path_row(i,h,x,cut):
        need(0<=i<cut,"future argument")
        check(i);a,v,y=table[i];need(a==heads[h]and y==x,"unrelated named operation")
        return v
    def exercise(d,cut):
        yes={x[0]:x for x in d["positives"]};no={x[0]:x for x in d["contradictions"]}
        need(len(yes)==len(d["positives"])>=2 and len(no)==len(d["contradictions"])>0 and
            yes.keys().isdisjoint(no)and all(receipt(r,cut)for r in yes.values())and
            not any(receipt(r,cut)for r in no.values()),"unsigned hypothesis")
        age,idx,j,why=d["challenge"]
        need(age<t and why in no and j in no[why][3]+no[why][4],"not a previous actual rejection")
        return yes,no
    def inspect_offer(u,slot,category):
        yes,no=exercise(u,opening);k=u["parent"];terms=u["terms"]
        need(V.key(*map(V.T,terms))==k,"wrong source")
        cause=u["challenge"];scores[category+"_offered"]+=1
        # Return the exact proposal selected by this arm, not a hypothetical admission.
        outer=None;negatives=[];chains=[];alternative=None
        if category=="ordinary":
            h=u["choices"]["R"]
            choice=next(v for v in u["menu"]if v["head"]==h)
            singles=choice["joint"]
            for i in choice["separation"]:check(i);need(i<opening and table[i][0]==heads[h],"wrong head")
            need(len({table[i][2] for i in choice["separation"]})==2,"degenerate operation")
        else:
            joined=u["J"][0];f=joined["outer"];g=joined["inner"]
            need(f!=g and len(joined["hits"])>=2 and joined["outer_objection"]is not None,
                 "no signed candidate")
            alternative=u["C"][0]if u["C"]else None
            for role,ix,bad in (("outer",f,joined["outer_objection"]),("inner",g,joined["inner_objection"])):
                if bad is None:continue
                y,row=bad;arg=path_row(row,ix,y,opening)
                need(y in no,"not an empirical objection to the constituent")
                negatives.append(dict(role=role,h=ix,application=row,argument=arg,root_disagreement=no[y]))
            for y,i,j in joined["hits"]:
                mid=path_row(j,f,y,opening);start=path_row(i,g,mid,opening)
                need(y in yes,"not an observed pair of matching answers")
                chains.append(dict(start=start,inner=i,intermediate=mid,outer=j,output=y,answer=yes[y][1],
                                   chronological=i<j))
            need(len({q["output"]for q in chains})==len(chains) and
                 len({q["intermediate"]for q in chains})==len(chains),"duplicated support")
            if alternative:
                need(alternative["head"]!=u["previous"] and len(set(alternative["distinct"]))==2,
                     "blind repetition of an old single test")
                vals=[]
                for i in alternative["distinct"]:
                    path_row(i,alternative["head"],table[i][2],opening);vals.append(table[i][2])
                need(len(set(vals))==2 and not set(vals)&no.keys(),"known objection")
                for y,i in alternative["hits"]:
                    path_row(i,alternative["head"],y,opening);need(y in yes,"invalid alternative hit")
            if m=="J":
                outer=f;h=g;terms=list(map(V.J,V.parse_key(image(k,f))))
                singles=None
                scores["measured_both"]+=len(negatives)==2
            elif m=="C":
                if not alternative:
                    scores["no_alternative"]+=1
                    return None
                h=alternative["head"];singles=alternative["hits"]
            else:raise AssertionError("new search in unchanged actor")
        if singles is not None:
            for y,i in singles:
                path_row(i,h,y,opening);need(y in yes,"not a known agreement")
            support=[x for x,i in singles]
        else:support=[i["output"]for i in chains]
        if m=="J" or category=="ordinary":need(len(support)>=2,"weak nested support")
        answers=sorted(set(yes[x][1]for x in support))
        entry=next(actions);status=entry["status"]
        antecedent=V.key(*map(V.T,terms))
        need(entry["receipt"]==digest(u)and entry["parent"]==antecedent and entry["head"]==h,
             "wrong docket linkage")
        child=entry["candidate"]
        term=V.orient(*placed(antecedent,(h,("V",0))))
        need((V.key(*term[:2])if term else None)==child,"not the actual substitution")
        if category=="nested":
            scores["attempts"]+=1
            screen[status]+=1;selected[entry["screen"]or "NO_GATE"]+=1
            scores["common"]+=bool(alternative)
            scores["two_sided_support"]+=bool(alternative and len(alternative["hits"])>=2)
            scores["fresh_failure"]+=cause[0]>b
            scores["both_chronological"]+=sum(q["chronological"]for q in chains)>=2
        if status in ("PROVED","REFUTED"):
            need(establish(child)==(status=="PROVED"),"actual open verdict disagrees")
        record=dict(t=t,slot=slot,category=category,root=k,terms=terms,antecedent=antecedent,
                    parent=antecedent,head=h,outer=outer,child=child,challenge=cause,
                    signed_path=chains,negative=negatives,origin_support=support,answers=answers,
                    outcome=entry,first=False,substantive_alternative=bool(alternative and len(alternative["hits"])>=2),
                    both_measured=len(negatives)==2,previous=u.get("previous"),C_available=bool(alternative))
        if status!="PROVED":return record
        i,ev=next(hits)
        need(ev["child"]==child and ev["lane"]=="expand"and not ev["parents"] and
             ev["typed"]==dict(parent_refuted=terms,spec_tool_idx=h),"lost actual specialization")
        fresh=first[child]==(t,i) and not any(z in first and first[z]<(t,i) for z in shape(child))
        need(not fresh or child not in old_forms,"earlier receipt")
        record.update(ordinal=i,first=fresh)
        if not fresh or category!="nested":return record
        where={step:[a for a,v in enumerate(reviews[step]["held"])if child in v]for step in p["blocks"] if step>=t}
        roles=[dict(t=step,ordinal=j,key=q["child"],operator=q["source"],joint=q["parents"],
                    first=first[q["child"]]==(step,j) and not any(z in first and first[z]<(step,j)
                           for z in shape(q["child"])))for step,j,q in events if step>t and child in q["parents"]]
        repeated=[(step,j)for step,j,q in events if step>t and q["child"]==child]
        online=[x for x in feedback if x["period"]>t and child in x["rules"]]
        def stable(step):
            return all(any(a in (0,1)for a in where[u]) for u in range(t,step,4))and not any(t<w<step for w,j in repeated)
        fired=[u for u in roles if stable(u["t"]) and u["first"] and not any(w==u["t"] and j<u["ordinal"] for w,j in repeated)]
        acting=[x for x in online if stable((x["period"]+3)//4*4)]
        need(all(establish(u["key"])for u in fired),"incorrect later first conclusion")
        alone=[];rev=None
        if m=="J":
            alone=[bounded(image(k,v))for v in range(len(heads))]
            rev=bounded(V.key(*placed(k,(h,(outer,("V",0))))))
            need(len(alone)==36 and all(alone[z["h"]]in ("UNKNOWN","FALSE")for z in negatives),
                 "measured counterexample versus mathematical verdict")
        meaningful=bool(alone and set(alone)=={"FALSE"})
        active=any(x in (0,1) for x in where[end])
        record.update(where=where,held_active=active,later_new=fired,continuous_applications=acting,
             repetition=repeated,later=roles,online=online,singles=alone,reverse=rev,beyond=meaningful,
             observed_distinct_answers=len(answers)>1)
        scores["first"]+=1
        scores["first_both"]+=len(negatives)==2
        scores["first_beyond"]+=meaningful
        scores["first_varied"]+=len(answers)>1
        scores["first_retained"]+=active
        scores["first_earlier"]+=t<end
        scores["first_later"]+=bool(fired or acting)
        scores["first_application"]+=bool(acting)
        scores["first_child"]+=bool(fired)
        return record
    inherited=[]
    for t,page in pages.items():
        scores["guided_rows"]+=len(page["trials"])
        scores["counterexamples"]+=sum(x["status"]=="COUNTEREXAMPLE"for x in page["trials"])
        if t%4:continue
        snap=reviews[t];scores["review_visits"]+=len(snap["assessment"])
        scores["unresolved_visits"]+=sum(z["action"]=="UNRESOLVED"for z in snap["assessment"])
        hits=iter((i,e)for i,e in enumerate(snap["receipts"])if e["source"]=="refutation_spec"and
                  sum(V.size(V.T(j))for j in e["typed"]["parent_refuted"])>5)
        opening=page["rows_before"];actions=iter(doc["attempts"][str(t)])
        inherited.extend(inspect_offer(item,j,"ordinary")for j,item in enumerate(page["search"]["ranges"]["menu"]))
        if m=="R":
            need("nested" not in page["search"],"nested baseline")
        else:
            batch=page["search"]["nested"]
            need(batch["period"]==t and len(batch["menu"])<=36,"unscheduled docket")
            cost.update(batch["counts"])
            for j,item in enumerate(batch["menu"]):
                action=inspect_offer(item,j,"nested")
                if action is not None:receipts.append(action)
        need(next(actions,None) is None and next(hits,None) is None,"unbound opportunity or law")
    return dict(metrics=dict(scores),screen=dict(screen),selected=dict(selected),work=dict(cost),offers=receipts,
                ordinary=inherited,unique_signed_rows=len(signs),rows_sha=digest(sorted(signs)),online_calls=len(feedback),
                feedback_digest=digest(feedback),composed=split)

def common(p,docs,result):
    b=p["boundary"];t=b+4;identity=[];menus={}
    for m in ("J","C","R"):
        d=docs[m];cp=d["state"];end=d["periods"][str(t)]
        pages=[x for x in cp["inquiry"]["pages"]if b<x["period"]<=t]
        need([v["period"]for v in pages]==list(range(b+1,t+1)),"prior inquiry cut")
        identity.append(digest(dict(begin=d["begin"],rows=cp["app_cache"][:end[1]],bank=cp["id_key"][:end[3]],
                             trial=[[z["plans"],z["trials"],d["periods"][str(z["period"])],
                                     d["feedback"].get(str(z["period"]),[])]for z in pages],
                             ordinary=pages[-1]["search"]["ranges"])))
        if m!="R":menus[m]=pages[-1]["search"]["nested"]
    need(len(set(identity))==1 and menus["J"]==menus["C"],"different original opportunities")
    links=[];total=0
    J={u["slot"]:u for u in result["J"]["offers"]if u["t"]==t}
    C={u["slot"]:u for u in result["C"]["offers"]if u["t"]==t}
    for j,u in enumerate(menus["J"]["menu"]):
        left=J[j];right=C.get(j);need(bool(u["C"])==(right is not None),"lost direct offer")
        if not right:continue
        total+=1
        need(left["root"]==right["root"]==u["parent"] and left["outcome"]["receipt"]==right["outcome"]["receipt"]==digest(u),
             "different original source")
        links.append(dict(slot=j,parent=u["parent"],witness=digest(u),
                  J_decisive=left["first"] and right["outcome"]["status"]=="REFUTED",
                  C_decisive=right["first"] and left["outcome"]["status"]=="REFUTED",
                  supported_alternative=left["substantive_alternative"]))
    return dict(origin=identity[0],review=t,menu_digest=digest(menus["J"]),total=len(J),paired=total,contrasts=links)

def assess(p,old,docs,audits):
    out={m:score(p,old,x,audits[m])for m,x in docs.items()}
    first=common(p,docs,out);s=Counter(out["J"]["metrics"])
    votes=dict(nested=bool(s["first"]),both=bool(s["first_both"]),
               paired=any(v["J_decisive"]for v in first["contrasts"]),beyond_single=bool(s["first_beyond"]),
               varied=bool(s["first_varied"]),later=bool(s["first_later"]))
    exact={a+"_"+z:[t for t in p["blocks"]if docs[a]["ticks"][str(t)]["stable"]==docs[z]["ticks"][str(t)]["stable"]]
           for a,z in (("J","R"),("C","R"),("J","C"))}
    return dict(votes=votes,common_opportunity=first,details=out,coincident_reviews=exact,
                base_state_equal_at_every_review=all(x==p["blocks"]for x in exact.values()))
