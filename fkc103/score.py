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
                # Ground representatives may change or receive a second source.
                # Require the same singleton edge at the review where its role is consumed.
                live=audit["query_ground"][str(t)].get(raw)
                if live is None or live["key"]!=slot["key"] or live["count"]!=1:continue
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

class PriorChecks:
    """Assess earlier aliases without supplying any learner input. Missing is not negative."""
    def __init__(self,cp,ld):
        self.ld=ld;self.ids=cp["online_theory"]["teids"]
        self.names=L.tool_terms(cp,self.ids)
        self.value=closed_values(cp);self.calls=defaultdict(list)
        for i,(u,v,w)in enumerate(ld.rows):
            if w is not None:
                self.calls[v].append((i,0,u,w));self.calls[u].append((i,1,v,w))
        self.checked=set()
    @lru_cache(maxsize=10000)
    def arrow(self,reverse,j):
        f=self.value(j);v=("F",0)
        return ("A",v,f)if reverse else Referee(150000).run(("A",f,v))
    @lru_cache(maxsize=2000)
    def form(self,key,i):
        term=V.parse_key(key)[i]
        u=L.lower(V.J(term),self.names)
        ans=Referee(150000).run(u)
        need(L.norm(u)==ans,"two readings of prior formula")
        return ans
    def alias(self,key,side,x,cut,answer):
        from fkc076.retrospective.bounded_beta import Censored
        try:
            target=self.form(key,side)
            def contains(t):
                if t[0]=="F":return True
                return any(map(contains,t[1:])) if t[0]in ("L","A")else False
            if not contains(target):
                need(self.value(answer)==target,"not a constant application")
                return dict(status="FIXED_FUNCTION")
            for i,rev,j,w in self.calls[x]:
                if i>=cut:break
                if self.arrow(rev,j)==target:
                    need(self.value(w)==self.value(answer),"alias disagrees")
                    return dict(status="KNOWN_APPLICATIVE_ALIAS",row=i,operand=j,input_right=not rev)
            return dict(status="NOT_FOUND")
        except (Censored,RecursionError,AssertionError):
            return dict(status="UNKNOWN")
    def proofs(self,q,case,g,cut):
        h=q["conditional"];idx={z[0]:z for z in case["observed"]}
        need(q["proposal"]==case["key"]and h["value"]not in idx,"question or assignment leak")
        todo=set(h["binding"]+h["operands"]+h["opposite"]+h["execution"])
        for m in ("E","B"):
            row,v,b,best=h[m];addr,y,_,predict,_=g[m]
            pair=(self.ids[addr//2],h["value"])
            if addr%2:pair=pair[::-1]
            need(self.ld.rows[row]==(*pair,v)and b==int(v==y)and best==predict[b],"unaudited forecast")
            need(row not in todo,"prediction feature in physical derivation")
        todo.update((h["E"][0],h["B"][0]))
        for x,er,br in g["hits"]:
            v=idx[x]
            need((self.value(v[1])==self.value(v[2]))==(v[1]==v[2]),"misclassified old disagreement")
            todo.update([er,br,*v[3],*v[4]])
        need(all(0<=i<cut for i in todo),"unavailable measurement")
        for i in sorted(todo-self.checked):
            u,v,w=self.ld.rows[i]
            need(w is not None and Referee(5000000).run(("A",self.value(u),self.value(v)))==self.value(w)
                 and closed_receipt(self.ld,i,self.value)==[i,u,v,w],"incorrect training or context witness")
            self.checked.add(i)
        return len(todo)

def settled(ld,cut,m,q,answer):
    """Earlier reducible/balanced paths; both virtual expression and physical spelling."""
    source=V.parse_key(q["proposal"]);a,b=[close(m,k)for k in source]
    unknown=a is None or b is None
    if not unknown and a&b:
        need(answer==q["prediction"],"open law disagrees")
        return {"status":"OPEN_JOIN","witness":V.J(min(a&b,key=V.skey))}
    u=q["ground"][q["side"]];v=q["ground"][1-q["side"]]
    right=close(m,V.T(v));unknown|=right is None;n=0
    for h in dict.fromkeys(map(V.T,[u,q["conditional"]["recipe"]])):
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

def reconsider(fd,next_fit,cases,seed,ld):
    # Leave out a signed example, not a model-wide deletion or another actor run.
    # The rest of the table and docket are fixed, so this is local necessity only.
    from .conditional_audit import score_groups,feature_rows
    rows={(l,r):(i,w)for i,(l,r,w)in enumerate(ld.rows[:next_fit["rows"]])if w is not None}
    probes=feature_rows(rows,ld.tools)
    latest={entry["key"]:entry for entry in next_fit["cases"]}
    report=[]
    for u in cases:
        if u["cut"]!=fd["cut"]or u["E"]==u["actual"]:continue
        k,x=u["key"],u["argument"];rec=latest.get(k)
        row=dict(origin=u["row"],key=k,x=x,recorded=u["actual"],prior=u["E"],
                 strict=u["strict"],trained=False,corrected=False,pivotal=False)
        report.append(row)
        if rec is None:continue
        db={r[0]:r for r in rec["observed"]}
        need(x in db and u["row"]in db[x][3]+db[x][4]and (db[x][1]==db[x][2])==u["actual"],
             "incorrect later reconsideration trace")
        group=rec["models"][0]
        if x not in set(r[0]for r in group["hits"]):continue
        def predict(g):
            j,h,counts,z,gain=g["E"]
            if x not in probes[j]:return None
            return z[int(probes[j][x][1]==h)]
        r=predict(group);need(r in (0,1),"no actual table cell")
        full=score_groups(seed,k,db,probes)
        need(full[:1]==rec["models"]and digest(full)==rec["pool"],"actual fit missing")
        del db[x]
        reduced=score_groups(seed,k,db,probes)
        omitted=predict(reduced[0])if reduced else None
        row.update(trained=True,post=r,corrected=r==u["actual"],post_condition=group["E"],
                   omitted=omitted,omitted_condition=reduced[0]["E"]if reduced else None,
                   pivotal=bool(u["strict"]and r==u["actual"]and omitted==u["E"]))
    return report

def predictions(xs):
    def summary(block):
        correct={m:sum(v[m]==v["actual"]for v in block)for m in ("E","B","base")}
        return dict(n=len(block),correct=correct,count_match=sum(v["actual"]for v in block),
                    count_disagreement=sum(v["E"]!=v["B"]for v in block),
                    directed_win=sum(v["E"]!=v["B"]and v["E"]==v["actual"]for v in block),
                    directed_loss=sum(v["E"]!=v["B"]and v["B"]==v["actual"]for v in block))
    overall=summary(xs);e=overall["correct"];m=overall["count_match"]
    groups=[]
    for k in sorted({z["key"]for z in xs}):
        items=[z for z in xs if z["key"]==k]
        need(len({z["argument"]for z in items})==len(items)and len({z["model"]for z in items})==1,
             "same input twice or moving predictor in common block")
        a=summary(items);r=a["correct"]
        success={z["actual"]for z in items if z["E"]==z["actual"]}
        groups.append(dict(key=k,**a,discriminates=(success=={0,1}and r["E"]>r["base"]),
            reverse=(success=={0,1}and r["E"]<r["base"]),rows=[z["row"]for z in items]))
    diverse=overall["n"]>=4 and 0<m<overall["n"]
    return dict(**overall,questions=groups,prediction=any(g["discriminates"]for g in groups),
                advantage=(diverse and e["E"]>max(e["B"],e["base"])),
                reverse_advantage=(diverse and e["B"]>max(e["E"],e["base"])))
def score(p,old,doc,audit):
    cp=doc["state"];m=doc["arm"];b=p["boundary"];end=p["periods"]
    need(audit["final"]==doc["latest"] and doc["end"]==end and
         cp["core_version"]==("1.9.0+joint.planning"if m=="W"else"1.9.0+joint.condition"),"scored endpoint")
    split=[];feedback=used(old,doc,audit,split)
    ld=Ledger({b:old,end:cp},[b,end]);pr=PriorChecks(cp,ld)
    decisions=audit["selection"]
    books={x["period"]:x for x in decisions["menus"]}
    hits={(x["period"],x["slot"]):x for x in decisions["execution"]}
    pages={x["period"]:x for x in cp["inquiry"]["pages"]if x["period"]>b}
    scores=Counter();work=Counter();statuses=Counter();reasons=Counter()
    observed=[];strict={};fits={};closure=None
    for t in range(b+1,end+1):
        x=pages[t];search=x["search"];full=books[t]
        need(x["rows_before"]==doc["periods"][str(t)][0] and full["search"]==search and
             len(x["plans"])==len(x["trials"])<=4,"plan at wrong time")
        scores["directed_slots"]+=len(x["plans"])
        if t%4==0:
            rev=cp["joint_review"]["pages"][t//4-1]
            scores["review_assessments"]+=len(rev["assessment"])
            scores["unresolved"]+=sum(r["action"]=="UNRESOLVED" for r in rev["assessment"])
        statuses.update(r["status"]for r in x["trials"])
        if m=="W":
            need("conditional"not in search and not any("conditional"in q for q in x["plans"]),"baseline modified")
            continue
        entry=search["conditional"];work.update(entry["tally"])
        scores["menu_items"]+=entry["size"]
        if t%4==1:
            fit=entry["review"];fits[t-1]=fit
            need(fit["cut"]==t-1 and fit["rows"]==x["rows_before"] and fit["bank"]==x["bank_before"],"fit date")
            work.update(fit["counts"])
            held=cp["joint_review"]["pages"][(t-1)//4-1]["held"]
            closure=Closure(sorted(set(held[0]+held[1])),512,80)
        need(fit and entry["fit"]==digest(fit)and entry["dispatch"]==("survey"if t<=b+4 else m),"unbound fit")
        if not entry["size"]:
            need("planning"in search and not any("conditional"in q for q in x["plans"]),"no inherited W")
            scores["fallback"]+=1;continue
        need(entry["pairs"][entry["dispatch"]]==[q["pair"]for q in x["plans"]],"unrealized choice")
        for j,(q,r)in enumerate(zip(x["plans"],x["trials"],strict=True)):
            tag=r["status"];z=q["conditional"];scores["assigned"]+=1
            case=fit["cases"][z["question"]];g=case["models"][z["group"]]
            before=x["rows_before"]
            need(r["slot"]==j and z["cut"]==fit["cut"]and q["proposal"]==case["key"]and
                 z["base"]==g["baseline"] and ld.pairs.get(tuple(q["pair"]),(before,None))[0]>=before,
                 "changed initiation")
            if tag not in ("TEST_AGREEMENT","TEST_COUNTEREXAMPLE"):continue
            ev=hits[t,j];row=ev["row"];v=r["answer"]
            need(before<=r["before"]<=row<r["after"]and ev["application"]==cp["app_cache"][row]==q["pair"]+[v]
                 and tag==ev["status"]==ev["independent"]and ev["plan"]==q,"nonphysical or unverified")
            nproof=pr.proofs(q,case,g,before)
            old_status=settled(ld,before,closure,q,v)
            alias=pr.alias(q["proposal"],q["side"],z["value"],before,v)
            actual=int(tag=="TEST_AGREEMENT")
            need(actual==int(v==q["prediction"]),"status not a signed comparison")
            reasons[old_status["status"]]+=1;reasons["ALIAS_"+alias["status"]]+=1
            residual=old_status["status"]==alias["status"]=="NOT_FOUND"
            u=dict(t=t,j=j,cut=z["cut"],row=row,key=q["proposal"],argument=z["value"],root=q["pair"],answer=v,
                   expected=q["prediction"],actual=actual,new_id=v>=x["bank_before"],evidence=nproof,
                   E=z["E"][-1],B=z["B"][-1],base=z["base"],model=digest(g),context=[z["E"],z["B"]],
                   predicates=[g["E"][:2],g["B"][:2]],support=g["support"],
                   earlier=old_status,alias=alias,strict=residual)
            observed.append(u)
            scores["measured"]+=1
            if residual:
                strict[row]=u;scores["strict"]+=1;scores["strict_positive"]+=actual
                scores["strict_new_id"]+=int(u["new_id"])
    links=fresh_roles(cp,b,strict,audit,feedback)
    scores["linked_first"]=len(links)
    scores["marginal_first"]=sum(z["marginal"]for z in links)
    scores["later_use"]=sum(bool(z["marginal"]and (z["online"]or z["later"]))for z in links)
    common=[z for z in observed if z["cut"]==b]
    raw=predictions(common);screened=predictions([z for z in common if z["strict"]])
    review=[]if m=="W"else reconsider(fits[b],fits[b+4],observed,doc["seed"],ld)
    scores["reconsidered"]=sum(z["trained"]for z in review)
    scores["corrected"]=sum(z["corrected"]for z in review)
    scores["pivotal"]=sum(z["pivotal"]for z in review)
    scores["checked_training_and_context_rows"]=len(pr.checked)
    return dict(metrics=dict(scores),screen=dict(reasons),selected=dict(statuses),work=dict(work),
                observed=observed,common=screened,unscreened=raw,review=review,physical_roles=links,
                online_calls=len(feedback),feedback_digest=digest(feedback),composed=split)

def matched(p,docs,details):
    # Same opportunity only until the first unequal dispatch.
    E,B=docs["E"],docs["B"];b=p["boundary"]
    need(E["begin"]==B["begin"]==docs["W"]["begin"],"different original states")
    for key in ("common","unscreened","review"):
        need(details["E"][key]==details["B"][key],"unpaired observations or different reassessment")
    for i,t in enumerate(range(b+1,p["periods"]+1)):
        x,y=(a["state"]["inquiry"]["pages"][i]for a in (E,B))
        n,r=x["rows_before"],x["bank_before"]
        need(x["period"]==y["period"]==t and n==y["rows_before"]and r==y["bank_before"]
             and E["state"]["app_cache"][:n]==B["state"]["app_cache"][:n]
             and E["state"]["id_key"][:r]==B["state"]["id_key"][:r],"not a common physical prefix")
        e,f=(j["search"]["conditional"]for j in (x,y))
        need({k:v for k,v in e.items()if k!="dispatch"}=={k:v for k,v in f.items()if k!="dispatch"},
             "different access or forecast evidence before first change")
        if x["plans"]==y["plans"]:
            need(x["trials"]==y["trials"]and E["periods"][str(t)]==B["periods"][str(t)]
                 and E["feedback"].get(str(t))==B["feedback"].get(str(t))and
                 (t%4 or E["ticks"][str(t)]["stable"]==B["ticks"][str(t)]["stable"]),"diverged before decision")
            continue
        need(t>b+4 and e["choices"]["E"]!=e["choices"]["B"]and e["size"],"unexplained fork")
        chosen={m:set(map(tuple,e["pairs"][m]))for m in ("E","B")}
        need(len(chosen["E"])==len(chosen["B"])==len(x["plans"])==len(y["plans"]),"unmatched slot budget")
        actual={}
        for m,o in (("E","B"),("B","E")):
            actual[m]=[dict(row=v["row"],pair=v["root"],argument=v["argument"],strict=v["strict"],
                          forecast=v[m],alternative=v[o],baseline=v["base"],actual=v["actual"])
                       for v in details[m]["observed"]if v["t"]==t and tuple(v["root"])not in chosen[o]]
        return dict(t=t,menu_sha=e["ordered"],prior_rows=n,prior_bank=r,selections=e["choices"],pairs=e["pairs"],
                    different_set=chosen["E"]!=chosen["B"],measured=actual,
                    steering=any(r["strict"]and r["forecast"]!=r["alternative"]and
                                 r["forecast"]!=r["baseline"]for r in actual["E"]))
    return None

def assess(p,old,docs,audits):
    out={m:score(p,old,x,audits[m])for m,x in docs.items()}
    fork=matched(p,docs,out);s=Counter(out["E"]["metrics"])
    first=out["E"]["common"]
    votes=dict(prediction=first["prediction"],advantage=first["advantage"],review=bool(s["pivotal"]),
               steering=bool(fork and fork["steering"]),formation=bool(s["marginal_first"]),use=bool(s["later_use"]))
    exact={a+"_"+z:[t for t in p["blocks"]if docs[a]["ticks"][str(t)]["stable"]==docs[z]["ticks"][str(t)]["stable"]]
           for a,z in (("E","W"),("B","W"),("E","B"))}
    return dict(votes=votes,first_fork=fork,details=out,coincident_reviews=exact,
                base_state_equal_at_every_review=all(x==p["blocks"]for x in exact.values()))
