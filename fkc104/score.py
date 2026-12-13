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

def evidence(pr,indices,cut):
    need(all(0<=i<cut for i in indices),"future evidence")
    for i in sorted(set(indices)-pr.checked):
        l,r,v=pr.ld.rows[i]
        need(v is not None and Referee(5000000).run(("A",pr.value(l),pr.value(r)))==pr.value(v)
             and closed_receipt(pr.ld,i,pr.value)==[i,l,r,v],"incorrect instrument basis")
        pr.checked.add(i)

def validate_probe(pr,q,fit,cut):
    z=q["probe"];x=z["value"];d=z["address"];pair=[pr.ids[d//2],x]
    if d%2:pair.reverse()
    need(cut==fit["rows"]and z["cut"]==fit["cut"]and q["pair"]==pair and
         "prediction"not in q and len(z["alternatives"])==2,"wrong measurement or fake prediction")
    used=set(z["binding"]);observed=set();slate=[tuple(pair)]
    for a in z["alternatives"]:
        u=a["task"];case=fit["cases"][u["question"]];g,=case["models"];coord,ref,_,bits,_=g["E"]
        labels={v[0]:v for v in case["observed"]}
        need([ref,bits,g["baseline"]]==u["rule"]and bits[0]!=bits[1] and d==coord==u["address"]
             and x==u["value"] and x not in labels and case["key"]==a["proposal"]and u["cut"]==z["cut"]
             and u["binding"]==z["binding"],"condition applied to wrong question")
        used.update(u["execution"]+u["operands"]+u["opposite"])
        slate.append(tuple(a["pair"]))
        for j,p,o in g["hits"]:
            _,v,w,l,r,_=labels[j]
            need((pr.value(v)==pr.value(w))==(v==w) and p not in l+r and o not in l+r,
                 "bad sign or circular training feature")
            used.update([p,o,*l,*r]);observed.add(pr.ld.rows[p][2])
    need(len(slate)==len(set(slate))==3 and all(pr.ld.pairs.get(v,(cut,None))[0]>=cut for v in slate),
         "not three distinct unobserved calls")
    zero,one=z["alternatives"]
    need(len(q["actions"])<len(zero["actions"])==len(one["actions"])<=9 and zero["proposal"]!=one["proposal"],
         "non-distinct or unmatched problem")
    need([w[0]for w in z["profiles"]]==sorted(observed),"fake alternate choice")
    evidence(pr,used,cut)
    return len(used)

def earlier_probe(pr,m,q,cut,v):
    # Query from the premeasurement physical spelling (the tool is a leaf).
    # Check both forward answers and previous uses of any unary alias on x.
    a=q["probe"]["address"];x=q["probe"]["value"];u=("V",0)
    form=(u,a//2)if a&1 else(a//2,u)
    key=V.key(form,u);old=pr.alias(key,0,x,cut,v)
    reach=close(m,V.T(q["probe"]["recipe"]))
    result=dict(status="UNKNOWN")
    if reach is not None:
        result=dict(status="NOT_FOUND",examined=len(reach))
        for term in sorted(reach,key=V.skey):
            past=pr.ld.eval(term,None)
            if past and past[1]<cut:
                need(past[0]==v,"probe disagrees with earlier reasoning")
                result=dict(status="KNOWN_VALUE",witness=V.J(term),last_row=past[1]);break
    return result,old

def semantic(pr,q):
    from fkc076.retrospective.bounded_beta import Censored
    try:
        a,b=(pr.form(q["proposal"],i) for i in (0,1))
        return dict(equation=sorted([digest(a),digest(b)]),unknown=digest([a,b][q["side"]]))
    except (Censored,RecursionError,AssertionError):
        return None

def real(pg,j,q,event,hits,cp):
    t=pg["period"];f=hits[t,j];idx=f["row"];v=event["answer"]
    need(v is not None and pg["rows_before"]<=event["before"]<=idx<event["after"] and
         cp["app_cache"][idx]==q["pair"]+[v]==f["application"] and event["slot"]==j
         and event["status"]==f["status"]==f["independent"]and q==f["plan"],"unverified physical inquiry")
    return idx,v

def forecast(z,y):
    # Independent truth table, not the operational instruction.
    result=[];baseline=[]
    for p in z["alternatives"]:
        cell,bits,ordinary=p["task"]["rule"];baseline.append(ordinary)
        result.append(bits[1 if y==cell else 0])
    return result,baseline

def earlier_103(cp,base,feedback):
    seed=cp["config"]["seed"];bank={92131:(5,"((1,21),(12,v0))==(2,v0)"),
                                  92143:(24,"((30,v0),25)==(v0,(v0,25))")}
    if seed not in bank or base!=192:return None
    j,k=bank[seed];first,events=historical_first(cp)
    need(first[k]==(base,j),"nonhistorical carried expression")
    active={x["period"]for x in cp["joint_review"]["pages"]if k in x["held"][0]+x["held"][1]}
    until=next(((s,i)for s,i,e in events if s>base and e["child"]==k),(base+12,0))
    ongoing=lambda s:all(t in active for t in range(base,s,4))
    named=[[s,i,e["child"],e["parents"]]for s,i,e in events if base<s and (s,i)<until
           and k in e["parents"] and ongoing(s)]
    actual=[[r["period"],r["row"]]for r in feedback if k in r["rules"]and r["period"]<=until[0] and ongoing(r["period"])]
    return dict(key=k,birth=[base,j],active=sorted(t for t in active if t>=base),rebirth=list(until)if until[0]<=base+8 else None,
                direct=named,online=actual)

def adjudicate(g):
    z=g["targets"]
    each=[v["test"]for v in z]
    g["answered"]=all(i is not None for i in each)
    g["renewed"]=g["strict"] and all(i and i["strict"] for i in each)
    g["joint"]=g["renewed"] and g["distinct"]
    g["departure"]=sum(i["sign"]!=i["baseline"]for i in each if i)
    g["correct"]=sum(i["actual"]==i["sign"]for i in each if i)
    g["base_correct"]=sum(i["actual"]==i["baseline"]for i in each if i)
    # Separate evidence for actual success, prediction of both signs, and loss.
    g["forecast_win"]=g["joint"] and g["correct"]==2 and g["departure"]>0
    g["mixed"]=g["forecast_win"]and len({i["actual"]for i in each})==2

def periodic_link(fit,g):
    if fit is None:return None
    indexed={x["key"]:x for x in fit["cases"]};out=[]
    for q in g["targets"]:
        r=q["test"];case=indexed.get(q["key"]);x=g["argument"]
        z=dict(key=q["key"],present=case is not None,label=False,trained=False,probe_context=False)
        if case and r:
            labels={a[0]:a for a in case["observed"]}
            if x in labels:
                e=labels[x]
                z["label"]=r["row"]in e[3]+e[4]
                need((e[1]==e[2])==bool(r["actual"]),"later signed status wrong")
                hit=next((h for h in case["models"][0]["hits"]if h[0]==x),None)
                z["trained"]=bool(z["label"]and hit)
                z["probe_context"]=bool(z["trained"] and hit[1]==g["row"])
        out.append(z)
    return out

def score(p,old,doc,audit):
    cp=doc["state"];arm=doc["arm"];b=p["boundary"];end=p["periods"]
    need(audit["final"]==doc["latest"] and doc["end"]==end and
         cp["core_version"]==("1.9.0+joint.condition"if arm=="E"else"1.9.0+joint.instrument"),"scored endpoint")
    split=[];feedback=used(old,doc,audit,split)
    ld=Ledger({b:old,end:cp},[b,end]);pr=PriorChecks(cp,ld)
    books={x["period"]:x for x in audit["selection"]["menus"]}
    hits={(x["period"],x["slot"]):x for x in audit["selection"]["execution"]}
    pages={x["period"]:x for x in cp["inquiry"]["pages"]if x["period"]>b}
    scores=Counter();work=Counter();statuses=Counter();reasons=Counter()
    groups={};conditional=[];strict={};fits={}
    for t in range(b+1,end+1):
        pg=pages[t];search=pg["search"];before=pg["rows_before"]
        need(before==doc["periods"][str(t)][0] and books[t]["search"]==search and
             len(pg["plans"])==len(pg["trials"])<=4,"plan at wrong time")
        scores["directed_slots"]+=len(pg["plans"])
        if t%4==0:
            rev=cp["joint_review"]["pages"][t//4-1]
            scores["assessments"]+=len(rev["assessment"])
            scores["unresolved"]+=sum(r["action"]=="UNRESOLVED" for r in rev["assessment"])
        statuses.update(r["status"]for r in pg["trials"])
        outer=search["conditional"if arm=="E"else"instrument"]
        if t%4==1:
            fit=outer["review"];fits[t-1]=fit
            need(fit["cut"]==t-1 and fit["rows"]==before and fit["bank"]==pg["bank_before"],"fit date")
            work.update(fit["counts"])
            held=cp["joint_review"]["pages"][(t-1)//4-1]["held"]
            closure=Closure(sorted(set(held[0]+held[1])),512,80)
            if arm!="E":work.update(outer["work"]["counts"])
        need(outer["fit"]==digest(fit),"unbound experiment")
        if "conditional"in search:
            h=search["conditional"]
            need(h["fit"]==digest(fit)and h["dispatch"]=="E"and
                 (not h["size"] or h["pairs"]["E"]==[q["pair"]for q in pg["plans"]]),"wrong ordinary fallback")
            if not h["size"]:need("planning"in search,"missing W")
            scores["ordinary_periods"]+=1
        else:need(arm!="E" and outer["instrumental"] and len(pg["plans"])>0,"unexpected replacement")
        for j,(q,r)in enumerate(zip(pg["plans"],pg["trials"],strict=True)):
            tag=r["status"]
            if "conditional"in q:
                z=q["conditional"];case=fit["cases"][z["question"]];g=case["models"][z["group"]]
                need(case["key"]==q["proposal"]and z["base"]==g["baseline"],"different ordinary prediction")
                if tag not in ("TEST_AGREEMENT","TEST_COUNTEREXAMPLE"):continue
                idx,v=real(pg,j,q,r,hits,cp);pr.proofs(q,case,g,before)
                conditional.append(dict(t=t,row=idx,sign=z["E"][-1],actual=int(tag=="TEST_AGREEMENT"),
                                        base=z["base"],pair=q["pair"],answer=v))
                continue
            if "probe"in q:
                z=q["probe"];cost=validate_probe(pr,q,fit,before);scores["probes_scheduled"]+=1
                if tag!="PROBE_OBSERVATION":continue
                idx,v=real(pg,j,q,r,hits,cp);scores["received"]+=1
                prior,alias=earlier_probe(pr,closure,q,idx,v)
                reasons["PROBE_"+prior["status"]]+=1;reasons["PROBE_ALIAS_"+alias["status"]]+=1
                eligible=prior["status"]==alias["status"]=="NOT_FOUND"
                signs,bases=forecast(z,v)
                targets=[dict(key=a["proposal"],root=a["pair"],reference=a["prediction"],actions=len(a["actions"]),
                              semantic=semantic(pr,a),test=None) for a in z["alternatives"]]
                valid=all(z["semantic"]for z in targets)
                different=bool(valid and targets[0]["semantic"]["equation"]!=targets[1]["semantic"]["equation"]
                               and targets[0]["semantic"]["unknown"]!=targets[1]["semantic"]["unknown"])
                entry=dict(t=t,j=j,address=z["address"],argument=z["value"],row=idx,root=q["pair"],answer=v,
                           new_id=v>=pg["bank_before"],earlier=prior,alias=alias,strict=eligible,actions=len(q["actions"]),
                           prior_rows=cost,tier=z["tier"],profiles=z["profiles"],signs=signs,bases=bases,targets=targets,
                           distinct=different,first=None)
                groups[t,j]=entry
                continue
            if "task"not in q:continue
            z=q["task"];link=q["link"];key=link["period"],link["slot"];entry=groups[key]
            order=link["choice"];position=link["stage"]
            need(t==entry["t"]+position and entry["row"]==link["row"]<before and entry["answer"]==link["answer"]
                 and link["signs"]==entry["signs"] and q["pair"]==entry["targets"][order]["root"],"unbound followup")
            if position==1:
                need(all(link["available"]),"not an actual two-way choice")
                entry["first"]=dict(t=t,j=j,choice=order,adaptive=link["adaptive"],reply=link["answer"],row=link["row"],
                                    supported_other=[v for v,_,k in entry["profiles"]if k!=link["adaptive"]])
            else:need(entry["first"] and entry["first"]["choice"]!=order,"invalid second test")
            scores["follow_scheduled"]+=1
            if tag not in ("FOLLOW_AGREEMENT","FOLLOW_COUNTEREXAMPLE"):continue
            idx,v=real(pg,j,q,r,hits,cp);scores["follow_measured"]+=1
            settled_at=settled(ld,idx,closure,dict(q,conditional=z),v)
            alias=pr.alias(q["proposal"],q["side"],z["value"],idx,v)
            eligible=settled_at["status"]==alias["status"]=="NOT_FOUND"
            reasons["TARGET_"+settled_at["status"]]+=1;reasons["TARGET_ALIAS_"+alias["status"]]+=1
            actual=int(tag=="FOLLOW_AGREEMENT")
            need(actual==int(v==q["prediction"])and
                 entry["row"]not in z["binding"]+z["operands"]+z["execution"]+z["opposite"],
                 "self-measured answer masquerading as prediction")
            task=dict(t=t,j=j,row=idx,answer=v,actual=actual,sign=link["signs"][order],baseline=entry["bases"][order],
                      earlier=settled_at,alias=alias,strict=eligible,new_id=v>=pg["bank_before"],ordinal=position,
                      cached_shortcut=any(u["row"]==idx and u["kind"]=="cached_shortcut"for u in feedback))
            need(entry["targets"][order]["test"]is None,"duplicate assignment")
            entry["targets"][order]["test"]=task
    need(len(fits)==2,"review missing")
    for g in groups.values():
        adjudicate(g)
        g["next_fit"]=periodic_link(fits.get(g["t"]+3),g)
        scores["both_answers"]+=g["answered"]
        scores["strict_probe"]+=g["strict"]
        scores["first_dispatch"]+=bool(g["first"])
        scores["strict_both"]+=g["renewed"]
        scores["distinct_both"]+=g["joint"]
        scores["dual_win"]+=g["forecast_win"]
        scores["dual_both_signs"]+=g["mixed"]
        if not g["joint"]:continue
        scores["strict_signed"]+=2
        scores["correct"]+=g["correct"]
        scores["prior_correct"]+=g["base_correct"]
        scores["always_reject_correct"]+=sum(not i["test"]["actual"]for i in g["targets"])
        scores["joint_refit"]+=bool(g["next_fit"]and all(v["trained"]for v in g["next_fit"]))
        scores["same_probe_refit"]+=bool(g["next_fit"]and all(v["probe_context"]for v in g["next_fit"]))
        for item in (g,*[v["test"]for v in g["targets"]]):
            strict[item["row"]]=item
    links=fresh_roles(cp,b,strict,audit,feedback)
    scores["linked_first"]=len(links);scores["marginal_first"]=sum(z["marginal"]for z in links)
    scores["later_use"]=sum(bool(z["marginal"] and (z["online"]or z["later"]))for z in links)
    scores["checked_training_and_context_rows"]=len(pr.checked)
    scores["ordinary_signed"]=len(conditional)
    scores["ordinary_correct"]=sum(i["sign"]==i["actual"] for i in conditional)
    return dict(metrics=dict(scores),screen=dict(reasons),selected=dict(statuses),work=dict(work),
                groups=list(groups.values()),ordinary=conditional,physical_roles=links,
                inherited=earlier_103(cp,b,feedback),online_calls=len(feedback),
                feedback_digest=digest(feedback),composed=split)
def matched(p,docs,details):
    from copy import deepcopy
    A,M=docs["A"],docs["M"];b=p["boundary"]
    need(A["begin"]==M["begin"]==docs["E"]["begin"],"different origins")
    # The previous commitment's identity is separately authenticated in each arm.
    # Differences in unavailable order fields do not constitute a physical choice.
    def comparable(z):
        u=deepcopy(z);u.pop("previous",None);u.pop("commitment",None);u.pop("trials",None)
        for item in u["plans"]:
            if "link"in item:item["link"].pop("source")
        for z in u["search"]["instrument"]["work"]if u["period"]%4 in (2,3)else ():
            z.pop("source",None);z.pop("choice",None)
        return u
    def index(m):return {(g["t"],g["j"]):g for g in details[m]["groups"]}
    indexes={m:index(m) for m in ("A","M")}
    for i,t in enumerate(range(b+1,p["periods"]+1)):
        x,y=(a["state"]["inquiry"]["pages"][i] for a in (A,M))
        n,r=x["rows_before"],x["bank_before"]
        need(x["period"]==y["period"]==t and n==y["rows_before"] and r==y["bank_before"]
             and A["state"]["app_cache"][:n]==M["state"]["app_cache"][:n]
             and A["state"]["id_key"][:r]==M["state"]["id_key"][:r],"non-identical pre-fork exposure")
        a,m=comparable(x),comparable(y)
        xa=a.pop("plans");ym=m.pop("plans")
        a["search"].pop("displayed");m["search"].pop("displayed")
        need(a==m and len(xa)==len(ym),"different matched evidence or capacity")
        if xa==ym:
            need(x["trials"]==y["trials"] and A["periods"][str(t)]==M["periods"][str(t)] and
                 A["feedback"].get(str(t))==M["feedback"].get(str(t)) and
                 (t%4 or A["ticks"][str(t)]["stable"]==M["ticks"][str(t)]["stable"]),"divergence before choice")
            continue
        need(t%4==2,"unexpected source of first divergence")
        changed=[];lead=Counter()
        for j,(first,other)in enumerate(zip(xa,ym,strict=True)):
            if first==other:continue
            l,r0=first["link"],other["link"]
            need({**l,"choice":0}==r0 and l["choice"]==l["adaptive"]==1 and r0["choice"]==0
                 and l["period"]==t-1 and l["stage"]==1 and all(l["available"])
                 and first["pair"]!=other["pair"]and len(first["actions"])==len(other["actions"]),
                 "not exclusively an order choice")
            key=t-1,l["slot"];f=indexes["A"][key];g=indexes["M"][key]
            need(all(f[h]==g[h]for h in ("root","row","answer","profiles","signs","strict","distinct"))
                 and f["first"]["choice"]==1 and g["first"]["choice"]==0,"different instrument")
            one=f["targets"][1]["test"];zero=g["targets"][0]["test"]
            exact=bool(one and zero and one["strict"] and zero["strict"]and f["strict"]and f["distinct"]
                       and f["first"]["supported_other"])
            instance=dict(slot=j,probe=list(key),measurement=f["row"],alternative=f["first"]["supported_other"],
                          tests=[first["pair"],other["pair"]],strict=exact,results=[one,zero])
            if exact:
                need(one["sign"]!=one["baseline"]and zero["sign"]==zero["baseline"] and
                     one["t"]==zero["t"]==t and one["j"]==zero["j"]==j,"wrong decision target")
                lead["A"]+=one["actual"]!=one["baseline"]
                lead["M"]+=zero["actual"]!=zero["baseline"]
                lead["A_correct"]+=one["actual"]==one["sign"]
                lead["M_correct"]+=zero["actual"]==zero["sign"]
                lead["n"]+=1
            changed.append(instance)
        need(changed,"no actual fork")
        return dict(t=t,prior_rows=n,prior_bank=r,changed=changed,lead=dict(lead),
                    steering=bool(lead["n"]),advantage=lead["A"]>lead["M"],reverse=lead["M"]>lead["A"])
    return None

def overlap(p,docs,details):
    looked={m:{} for m in docs};bank={};b=p["boundary"]
    for m,doc in docs.items():
        cp=doc["state"];bank[m]=[digest(x)for x in cp["id_key"]]
        for t in range(b+1,b+9):
            left,right=doc["periods"][str(t)][:2]
            for i in range(left,right):
                u,v,w=cp["app_cache"][i]
                looked[m][bank[m][u],bank[m][v]]=[t,i,bank[m][w]if w is not None else None]
    matches=[]
    for z in details["A"]["groups"]:
        for k,q in enumerate((z,*z["targets"])):
            test=z if not k else q["test"]
            if not test:continue
            result=bank["A"][test["answer"]]
            pair=tuple(bank["A"][i]for i in q["root"])
            item=dict(t=test["t"],row=test["row"],value=test["answer"],group=[z["t"],z["j"]],
                      position=k,joint=z["joint"],new_id=test["new_id"])
            for m in ("M","E"):
                alt=looked[m].get(pair)
                if alt and alt[2]is not None:need(alt[2]==result,"opposed deterministic results")
                item[m]=dict(same_call=alt[:2]if alt else None,answered=bool(alt and alt[2]is not None),
                             value_present=result in bank[m])
            matches.append(item)
    return matches

def assess(p,old,docs,audits):
    out={m:score(p,old,x,audits[m])for m,x in docs.items()}
    fork=matched(p,docs,out);s=Counter(out["A"]["metrics"])
    votes=dict(two_questions=bool(s["distinct_both"]),prediction=bool(s["dual_win"]),
               steering=bool(fork and fork["steering"]),advantage=bool(fork and fork["advantage"]),
               review=bool(s["joint_refit"]),formation=bool(s["marginal_first"]),use=bool(s["later_use"]))
    exact={a+"_"+z:[t for t in p["blocks"]if docs[a]["ticks"][str(t)]["stable"]==docs[z]["ticks"][str(t)]["stable"]]
           for a,z in (("A","E"),("M","E"),("A","M"))}
    return dict(votes=votes,first_fork=fork,details=out,coincident_reviews=exact,overlap=overlap(p,docs,out),
                base_state_equal_at_every_review=all(x==p["blocks"]for x in exact.values()))
