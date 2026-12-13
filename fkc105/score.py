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
    base_ids=old["online_theory"]["teids"];ids=cp["online_theory"]["teids"];terms=L.tool_terms(cp,ids)
    shots=verified["snapshots"];history=cp["joint_review"]["pages"]
    need(ids[:36]==base_ids and len(ids) in (36,37) and set(shots)=={str(t//4-1)for t in range(start,end+1,4)}
         and shots[str(start//4-1)]==old["online_law_snapshot"] and shots[str(end//4-1)]==cp["online_law_snapshot"],
         "changed alphabet, missing law epoch or altered boundary")
    for k,m in shots.items():
        tick=(int(k)+1)*4
        need(m["period"]==tick and m["source"]=="endogenous_unified" and m["tool_eids"]==(base_ids if tick==start else ids)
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
            need([replay_tree(z,snap["tool_eids"],ld,i,deps)for z in V.T(h["orig"])]==[a,b]and
                 replay_tree(V.T(h["rewritten"]),snap["tool_eids"],ld,i,deps)==c,"trace does not imply this closed result")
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
            need([replay_tree(j,snap["tool_eids"],ld,i,ls) for j in x]==[h["fi"],h["ai"]] and
                 replay_tree(y,snap["tool_eids"],ld,b if h["resolution_kind"]=="uncached_rewrite_exec" else i,rs)==res,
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
         cp["core_version"]==("1.9.0+joint.instrument"if arm=="A"else"1.9.0+joint.demand"),"scored endpoint")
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
        outer=search["instrument"]
        if t%4==1:
            fit=outer["review"];fits[t-1]=fit
            need(fit["cut"]==t-1 and fit["rows"]==before and fit["bank"]==pg["bank_before"],"fit date")
            work.update(fit["counts"])
            held=cp["joint_review"]["pages"][(t-1)//4-1]["held"]
            closure=Closure(sorted(set(held[0]+held[1])),512,80)
            work.update(outer["work"]["counts"])
        need(outer["fit"]==digest(fit),"unbound experiment")
        if "conditional"in search:
            h=search["conditional"]
            need(h["fit"]==digest(fit)and h["dispatch"]=="E"and
                 (not h["size"] or h["pairs"]["E"]==[q["pair"]for q in pg["plans"]]),"wrong ordinary fallback")
            if not h["size"]:need("planning"in search,"missing W")
            scores["ordinary_periods"]+=1
        else:need(outer["instrumental"] and len(pg["plans"])>0,"unexpected replacement")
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
    need(len(fits)==3,"review missing")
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
    named=physical(p,old,doc,audit,ld,pr,feedback,scores)
    scores["checked_training_and_context_rows"]=len(pr.checked)
    scores["ordinary_signed"]=len(conditional)
    scores["ordinary_correct"]=sum(i["sign"]==i["actual"] for i in conditional)
    return dict(metrics=dict(scores),screen=dict(reasons),selected=dict(statuses),work=dict(work),
                groups=list(groups.values()),ordinary=conditional,physical_roles=links,
                naming=named,online_calls=len(feedback),
                feedback_digest=digest(feedback),composed=split)

def physical(p,old,doc,audit,ld,pr,feedback,scores):
    """Do not count a new spelling of a value as an unanswered physical call.
    A new call, an answer, a fresh value, and a later use are separate events.
    """
    cp=doc["state"];arm=doc["arm"];b=p["boundary"];end=p["periods"]
    when=p["naming_clock"];record=audit["selection"]["naming"]
    offer=record["menu"];adm=record["admission"]
    names=old["actions"]
    need(len(names)==len(set(names))==38 and names[:2]==[0,1] and
         cp["config"]["tool_add_schedule"]==old["config"]["tool_add_schedule"] and
         len(cp["config"]["tool_add_schedule"])<=b and cp["config"]["horizon"]==9,
         "different ordinary alphabet or budget")
    observed={(a,x):v for a,x,v in old["app_cache"]}
    leaf_pairs={(u,v)for u in names for v in names}
    absent=len(leaf_pairs-observed.keys())
    through=set(names)|{observed[z]for z in leaf_pairs if observed.get(z)is not None}
    need(absent==record["missing"] and len(through)==record["low"] and
         offer["period"]==when==b+4 and adm["n"]==doc["periods"][str(when)][1] and
         adm["bank"]==doc["periods"][str(when)][3],"unverified saturation or clock")
    if absent:need(offer["direct_missing"]>0 or offer["direct_size"]>=len(through),"missing table")
    else:need(offer["direct_missing"]==0 and offer["direct_size"]==len(through),"closure drift")
    pick=offer["selected"];activated=adm["installed"]
    need((not activated or len(activated)==1 and activated[0]["eid"]==pick and
            activated[0]["period_added"]==when and activated[0]["tool_idx"]==36) and
          cp["promoted_meta"]==old["promoted_meta"]+activated and
          cp["actions"]==names+([pick]if activated else [])and
          cp["online_theory"]["teids"]==cp["actions"][2:],"unmatched execution handle")
    if arm=="A":need(pick is None and not activated,"late name leaked to A")
    elif pick is not None:
        need(offer[arm][0]==pick and pick not in through and pick<offer["bank"] and
             cp["id_rel"][pick] and cp["id_pair"][pick] and offer["reasons"],"fabricated name")
    if activated:
        need(pr.value(pick)==pr.names[36] and sum(record["charged"].values())==cp["action_push_counts"][-1],
             "incorrect denotation or missing pushes")
    else:need(not record["charged"],"used without admission")
    basis={};reasons=defaultdict(list)
    for i,x,j,a,r,v,side,price,er,br,sign,rows in offer["reasons"]:
        need(pick==(a,r)[side] and price in (5,7)and v is not None and a not in through and r not in through
             and ld.pairs.get((a,r),(offer["before"],None))[0]>=offer["before"] and
             er not in rows and br not in rows and sign in (0,1),"invalid motivating question")
        evidence(pr,[er,br,*rows],offer["before"])
        reasons[a,r].append([i,x,j,v,sign])
    for t in range(b+1,end+1):
        first,last=doc["periods"][str(t)][:2]
        for row in range(first,last):
            a,r,v=ld.rows[row]
            if a in through or r in through:continue
            need(absent or (activated and t>when),"inaccessible without late name")
            basis[row]=[t,a,r,v]
    actual={int(k):z for k,z in record["all_blocked"].items()}
    direct={i["row"]:i for i in record["direct"]}
    need(basis=={k:z[:4]for k,z in actual.items()} and set(direct)=={k for k,z in actual.items()if z[4]}
         and len(direct)==len(record["direct"]),"raw barrier mismatch")
    paid=[];targets=[];links={};births={};refs=set()
    shortcuts={u["row"]:u for u in feedback}
    names=cp["actions"]
    directed={e["row"]:e for e in audit["selection"]["execution"]}
    for row,j in sorted(direct.items()):
        t,a,x,y=basis[row];program=j["program"];n=j["bank"]
        need(j["application"]==[a,x,y]and t==j["period"] and j["start"]<=row
             and len(program)<=j["step"]+1<=9 and program[-1]==0,"missing application identity")
        stack=[];witness=[]
        for op in program[:-1]:
            if op:
                need(1<=op<=len(names),"unknown name");stack.append(names[op-1]);continue
            l,r=stack[-2:];del stack[-2:]
            edge,v=ld.pairs[l,r]
            need(edge<j["start"] and v is not None,"operand not yet known")
            witness.append(edge);stack.append(v)
        need(stack==[a,x] and (absent or 39 in program),"closed program does not materialize these operands")
        if absent:continue
        evidence(pr,witness,j["start"])
        info=dict(j,required=witness,motivation=reasons.get((a,x),[]),
                  directed_root=row in directed,feedback=shortcuts[row]["kind"]if row in shortcuts else None)
        if y is None:
            scores["direct_no_result"]+=1;paid.append(info);continue
        evidence(pr,[row],row+1)
        info["first"]=bool(y>=n and row not in shortcuts and row==j["start"])
        info["result_key"]=digest(cp["id_key"][y])
        info["already_in_original"]=y<len(old["id_key"])
        if info["first"]:
            need(cp["id_pair"][y]==[a,x] and y==n and y not in births,"ambiguous result birth")
            births[y]=(row,t)
        for seq,bind,side,predicted,sign in info["motivation"]:
            need((pr.value(y)==pr.value(predicted))==(y==predicted),"alternative equivalence for response")
            refs.add(seq)
        info["requested_again"]=False
        if info["motivation"]:
            targets.append(row)
            if row in directed:
                literal=directed[row]["plan"].get("proposal")
                fit=next(z["search"]["instrument"]["review"] for z in cp["inquiry"]["pages"]if z["period"]==b+1)
                info["requested_again"]=any(fit["cases"][r[0]]["key"]==literal for r in info["motivation"])
        scores["planned_access"if j["planned"]else"spontaneous_access"]+=1
        paid.append(info);links[row]=dict(t=t)
    descendants=[]
    for period in range(when+1,end+1):
        first,last=doc["periods"][str(period)][:2]
        for row in range(first,last):
            a,x,y=ld.rows[row]
            source=[(q,*births[q])for q in sorted({a,x}&births.keys())if births[q][1]<period]
            if not source:continue
            if y is not None:evidence(pr,[row],row+1)
            descendants.append(dict(t=period,row=row,application=[a,x,y],source=source,
                     feedback=shortcuts[row]["kind"]if row in shortcuts else None))
    same_runs=[];traced=set()
    fit0=next(z["search"]["instrument"]["review"]for z in cp["inquiry"]["pages"]if z["period"]==b+1)
    fits={pg["period"]-1:pg["search"]["instrument"]["review"]for pg in cp["inquiry"]["pages"]
          if pg["period"]>when and pg["period"]%4==1}
    for item in paid:
        if "result_key"not in item:continue
        row=item["row"];tick=item["period"];y=item["application"][2]
        for i,x,j,opp,sign in item["motivation"]:
            original=fit0["cases"][i]
            for epoch,fit1 in fits.items():
                if epoch<tick:continue
                group=next((z for z in fit1["cases"]if z["key"]==original["key"]),None)
                if not group:continue
                case=next((v for v in group["observed"]if v[0]==x),None)
                if not case or row not in case[3+j]:continue
                need(case[1+j]==y and case[2-j]==opp and row<fit1["rows"],"misassigned new training receipt")
                hit=next((v for v in group["models"][0]["hits"]if v[0]==x),None)
                if hit:
                    evidence(pr,[*hit[1:],*case[3],*case[4]],fit1["rows"])
                    traced.add(row)
                same_runs.append(dict(period=tick,row=row,refit=epoch,case=i,binding=x,initial_prediction=sign,
                     answer=int(y==opp),new_training_hit=hit))
    scores["demand_training_rows"]=len(traced)
    scores["ordinary_opportunity_periods"]=len(record["ordinary_exposure"])
    scores["ordinary_with_demands"]=sum(q["roots"]>0 for q in record["ordinary_exposure"])
    scores["ordinary_selected_demands"]=sum(q["selected"]for q in record["ordinary_exposure"])
    referred=fresh_roles(cp,b,links,audit,feedback)
    tagged=fresh_roles(cp,b,{k:v for k,v in links.items()if k in targets},audit,feedback)
    scores["direct_table_missing"]=absent;scores["name_pool"]=len(offer["menu"])
    scores["name_given"]=int(bool(activated));scores["presses"]=sum(record["charged"].values())
    scores["review_new"]=sum(len(v["receipts"])for v in cp["joint_review"]["pages"]if v["period"]>b)
    scores["blocked_rows_including_unresolved"]=len(basis)if not absent else 0
    scores["requested_roots"]=len(reasons);scores["sought_again"]=sum(bool(v.get("requested_again"))for v in paid)
    scores["covered_questions"]=len(refs);scores["direct_access"]=len(links)
    scores["demand"]=len(targets);scores["fresh_value"]=len(births)
    scores["later_input"]=sum(d["application"][2]is not None for d in descendants)
    scores["marginal"]=sum(o["marginal"]for o in referred)
    scores["demand_marginal"]=sum(o["marginal"]for o in tagged)
    scores["use"]=sum(bool(o["marginal"]and(o["online"]or o["later"]))for o in referred)
    header={k:offer[k]for k in offer if k not in ("menu","reasons")}
    return dict(clock=when,admission=adm,nomination=header,menu_digest=digest(offer["menu"]),
                reasons_digest=digest(offer["reasons"]),presses=record["charged"],direct=paid,
                downstream=descendants,certified=referred,demand_certified=tagged,
                ordinary_exposure=record["ordinary_exposure"],refit=same_runs)

def common(p,docs,checks):
    from copy import deepcopy
    t=p["naming_clock"];b=p["boundary"]
    def view(arm):
        doc=docs[arm];cp=doc["state"]
        offer=checks[arm]["selection"]["naming"];alias=offer["admission"]
        report={k:v for k,v in offer["menu"].items()if k not in ("selected","reasons")}
        pg=[]
        for z in cp["inquiry"]["pages"]:
            if not b<z["period"]<=t:continue
            q=deepcopy(z)
            q.pop("previous");q.pop("commitment")
            for r in q["plans"]:
                if "link"in r:r["link"].pop("source")
            if z["period"]%4 in (2,3):
                for h in q["search"]["instrument"]["work"]:h.pop("source")
            q["search"].pop("naming",None)
            pg.append(digest(q))
        need(len(pg)==4,"common interval")
        return dict(menus=pg,nomination=digest(report),cut=alias["before"],
             rows=alias["n"],bank=alias["bank"],application=digest(cp["app_cache"][:alias["n"]]),
             values=digest(cp["id_key"][:alias["bank"]]))
    prefix=view("Q")
    need(view("H")==prefix==view("A"),"unmatched state, action exposure or legal name menu")
    return prefix

def cross(docs,details):
    bank={a:{digest(x):i for i,x in enumerate(doc["state"]["id_key"])}for a,doc in docs.items()}
    for a,d in docs.items():
        need(len(bank[a])==len(d["state"]["id_key"]),"non-injective bank")
    for arm,h in details.items():
        for r in h["naming"]["direct"]:
            if "result_key"not in r:continue
            r["other_bank_ids"]={m:tab.get(r["result_key"])for m,tab in bank.items()if m!=arm}
            if not r["first"]:continue
            other=r["other_bank_ids"]
            if all(v is None for v in other.values()):
                h["metrics"]["fresh_absent_both"]=h["metrics"].get("fresh_absent_both",0)+1

def assess(p,old,docs,audits):
    match=common(p,docs,audits)
    out={m:score(p,old,x,audits[m])for m,x in docs.items()}
    cross(docs,out)
    Q,H=out["Q"]["metrics"],out["H"]["metrics"]
    dq,dh=out["Q"]["naming"],out["H"]["naming"]
    contrast=bool(Q["name_given"] and H["name_given"] and
                  dq["nomination"]["selected"]!=dh["nomination"]["selected"])
    exact={a+"_"+z:[t for t in p["blocks"]if docs[a]["ticks"][str(t)]["stable"]==docs[z]["ticks"][str(t)]["stable"]]
           for a,z in (("Q","H"),("H","A"),("Q","A"))}
    if dq["nomination"]["selected"]==dh["nomination"]["selected"]:
        need(exact["Q_H"]==p["blocks"],"same treatment different histories")
    votes=dict(access=bool(Q["direct_access"]),demand=bool(Q["demand"]),
               contrast=contrast and Q["demand"]>H["demand"],
               value=bool(Q.get("fresh_absent_both")),follow=bool(Q["later_input"]),
               formation=bool(Q["marginal"]),use=bool(Q["use"]))
    return dict(votes=votes,common=match,contrast_eligible=contrast,reverse=contrast and H["demand"]>Q["demand"],
                details=out,coincident_reviews=exact,
                base_state_equal_at_every_review=all(x==p["blocks"]for x in exact.values()))
