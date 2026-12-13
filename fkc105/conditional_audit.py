"""Identify earlier signed samples by relational joins and independently
derive all conditional predictions. No access from or imports of the learner."""
from collections import Counter,defaultdict
from hashlib import sha256
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from .scope_audit import table
from .plan_audit import witness

def remember_links(a,page):
    for j,r in enumerate(page["trials"]):
        if not r["status"].startswith("BRIDGE_"):continue
        q=page["plans"][j];key=q["proposal"]
        need(j==r["slot"]and r["status"]in ("BRIDGE_AGREEMENT","BRIDGE_COUNTEREXAMPLE"),
             "untraceable planning event")
        if r["status"]=="BRIDGE_COUNTEREXAMPLE":
            a.bridge_denials.setdefault(key,[page["period"],j])
        a.links.setdefault(key,[]).append((page["period"],q,r))

def feature_rows(rows,ids):
    idx={v:i*2 for i,v in enumerate(ids)}
    found=defaultdict(dict)
    for (l,r),slot in rows.items():
        if l in idx:found[idx[l]][r]=slot
        if r in idx:found[idx[r]+1][l]=slot
    return found

def signed_examples(k,links,signed,rows):
    # A join requires both finite evaluations, never absence of refutation.
    send,deny=signed(V.parse_key(k))
    indexed={z[0]:[*z,None]for z in send+deny}
    for at,p,v in links.get(k,()):
        mark=p["bridge"];x=mark["input"];j=v["slot"]
        last,reply=rows[tuple(p["pair"])]
        need(v["before"]<=last<v["after"] and v["answer"]==reply and
             (reply==p["prediction"])==(v["status"]=="BRIDGE_AGREEMENT"),"invalid earlier measurement")
        vals=[reply,p["prediction"]];paths=[mark["operands"]+[last],mark["opposite"]]
        if p["side"]==1:vals.reverse();paths.reverse()
        # The short proof in the previously authenticated receipt licenses a
        # label. It never licenses a cache entry at the original expression.
        ev=[x,*vals,*paths,[at,j,last,digest(mark)]]
        need(indexed.setdefault(x,ev)[:3]==ev[:3],"two values for a signed example")
    return indexed

def score_groups(seed,k,db,probes):
    """Calculate contingency tables independently from disjoint partitions."""
    signed={x:int(z[1]==z[2])for x,z in db.items()}
    by_domain=defaultdict(list)
    for addr,vals in probes.items():
        domain=tuple(x for x in sorted(signed)if x in vals and vals[x][0]not in db[x][3]+db[x][4])
        if len(domain)<3 or len({signed[x]for x in domain})!=2:continue
        split=defaultdict(list)
        for x in domain:split[vals[x][1]].append(x)
        if len(split)<2:continue
        prior=[len(domain)-sum(signed[x] for x in domain),sum(signed[x]for x in domain)]
        base=prior.index(max(prior))
        for target,subset in split.items():
            if len(subset)<2:continue
            hits=sum(signed[x]for x in subset)
            inner=[len(subset)-hits,hits]
            outer=[a-b for a,b in zip(prior,inner,strict=True)]
            signal=[outer,inner];pred=[]
            for bag in signal:pred.append(base if bag[0]==bag[1]else bag.index(max(bag)))
            gain=max(outer)+max(inner)-prior[base]
            rank=sha256(("predicate/%d/%s/%d/%d"%(seed,k,addr,target)).encode("ascii")).digest()
            by_domain[domain].append((rank,[addr,target,signal,pred,gain]))
    retained=[]
    for domain,bag in by_domain.items():
        if len(bag)<2:continue
        bag.sort();all_tests=[f for _,f in bag]
        best=min(bag,key=lambda z:(-z[1][4],z[0]))[1];first=all_tests[0]
        cnt=Counter(signed[x]for x in domain)
        retained.append(dict(choices=len(bag),ordered=digest(all_tests),tie=digest([k,list(domain)]),
                         hits=[[x,probes[best[0]][x][0],probes[first[0]][x][0]]for x in domain],
                         baseline=int(cnt[1]>cnt[0]),support=[cnt[0],cnt[1]],E=best,B=first))
    retained.sort(key=lambda z:(-len(z["hits"]),z["tie"]))
    return retained

def census(c,a,rows,signed,probes):
    at=c.completed_periods
    need(at%4==0,"unscheduled fit")
    events=[(-r["t"],r["observation"]["slot"],k)for k,r in a.failures.items()]
    events.extend((-time,slot,k)for k,(time,slot)in a.bridge_denials.items())
    orig={}
    for m,j,k in sorted(events,reverse=True):orig.setdefault(k,[-m,j])
    # For equal dates the original witness is the first actual episode.
    for mt,j,k in events:orig[k]=min(orig[k],[-mt,j])
    docket=sorted((-d[0],d[1],k)for k,d in orig.items())[:384]
    tally=dict(failed=len(orig),docket=len(docket),unary=0,signed=0,enough=0,
               models=0,contexts=0,comparisons=0,training_improvements=0)
    cases=[]
    for mt,j,k in docket:
        if set.union(*map(V.tvars,V.parse_key(k)))!={0}:continue
        tally["unary"]+=1
        z=signed_examples(k,a.links,signed,rows)
        if len({v[1]==v[2]for v in z.values()})!=2:continue
        tally["signed"]+=1
        if len(z)<3:continue
        tally["enough"]+=1
        domains=score_groups(c.cfg.seed,k,z,probes)
        if not domains:continue
        tally["models"]+=1;tally["comparisons"]+=len(domains)
        tally["contexts"]+=sum(g["choices"]for g in domains)
        tally["training_improvements"]+=sum(bool(g["E"][4])for g in domains)
        cases.append(dict(key=k,cause=[-mt,j],observed=sorted(z.values()),pool=digest(domains),
                          domains=len(domains),models=[domains[0]]))
    return dict(cut=at,rows=len(c.app_cache),bank=len(c.id_key),counts=tally,cases=cases)

def assign(index,seen):
    """Derive a balanced, same-question diagnostic with unique physical roots."""
    split=defaultdict(list)
    for i,q in enumerate(index):split[q["proposal"]].append(i)
    menus={}
    for k,entries in split.items():
        signatures={};held=set();remain=[]
        for i in entries:
            root=tuple(index[i]["pair"]);r=index[i]["conditional"]
            sig=(r["E"][3],r["B"][3])
            if root in held:continue
            if sig not in signatures:signatures[sig]=i;held.add(root)
            else:remain.append(i)
        selected=list(signatures.values())
        for i in remain:
            root=tuple(index[i]["pair"])
            if root not in held and len(selected)<4:
                selected.append(i);held.add(root)
        tag=(int(k in seen),int(len(signatures)==1),int(all(u==v for u,v in signatures)),
             4-len(selected),entries[0])
        menus[tag]=selected
    return menus[min(menus)]if menus else []

def schedule(index,name):
    def departures(i):
        r=index[i]["conditional"]
        return int(r[name][3]!=r["base"])
    used={}
    for i in sorted(range(len(index)),key=lambda i:(-departures(i),i)):
        used.setdefault(tuple(index[i]["pair"]),i)
        if len(used)==4:break
    return list(used.values())

def regenerate(c,t,a,prior):
    from .choice_audit import flatten,work
    rows,_,rel,signed=table(c)
    probes=feature_rows(rows,prior.ids)
    if t%4==1:a.fit=census(c,a,rows,signed,probes)
    need(a.fit["cut"]==4*((t-1)//4),"fit clock")
    best=witness(c,prior,rows)
    def cached(node,x=None):
        # Evaluate an open application by a postfix walk of previously observed rows.
        path=[];stack=[node];vals=[]
        while stack:
            u=stack.pop()
            if u is None:
                r=vals.pop();l=vals.pop()
                if (l,r)not in rows:return None,None
                i,v=rows[l,r];vals.append(v);path.append(i)
            elif V.is_var(u):vals.append(x)
            elif V.is_app(u):stack.extend([None,u[1],u[0]])
            else:vals.append(prior.ids[u])
        need(len(vals)==1,"ill-formed observation")
        return vals[0],path
    counters=dict(comparable=0,fresh=0,unanswered=0,reachable=0,separate=0)
    packets=[]
    for seq,record in enumerate(a.fit["cases"]):
        k=record["key"];g,=record["models"];u,v=V.parse_key(k)
        known=set(z[0]for z in record["observed"])
        known.update(q["bridge"]["input"]for _,q,_ in a.links.get(k,()))
        ei,bi=probes[g["E"][0]],probes[g["B"][0]]
        for x in sorted((ei.keys()&bi.keys()&best.keys())-known):
            counters["comparable"]+=1
            lhs,rhs=cached(u,x),cached(v,x)
            if (lhs[0]is None)==(rhs[0]is None):continue
            counters["fresh"]+=1
            side=int(rhs[0]is None);root=(u,v)[side]
            if not V.is_app(root):continue
            (l,pl),(r,pr)=cached(root[0],x),cached(root[1],x)
            if None in (l,r)or (l,r)in c.app_cache:continue
            counters["unanswered"]+=1
            if l not in best or r not in best:continue
            shorter=(best[l],best[r])
            if V.size(shorter)>9:continue
            counters["reachable"]+=1
            actual,path=cached(best[x]);first,ls=cached(shorter[0]);second,rs=cached(shorter[1])
            reference,other=(rhs,lhs)[side]
            need((actual,first,second)==(x,l,r),"missing prior recipe")
            all_other=path+pl+pr+ls+rs+other
            if ei[x][0]in all_other or bi[x][0]in all_other:continue
            counters["separate"]+=1
            test=dict(cut=a.fit["cut"],question=seq,group=0,value=x,base=g["baseline"],
                      binding=path,opposite=other,operands=pl+pr,recipe=V.J(shorter),execution=ls+rs)
            for name,field in (("E",ei),("B",bi)):
                pos,val=field[x]
                positive=int(val==g[name][1]);choice=g[name][3][positive]
                test[name]=[pos,val,positive,choice]
            code=flatten(shorter)
            need(work(code,c)==("new",[l,r]),"not executable")
            spell=[V.J(V.subst(q,{0:best[x]}))for q in (u,v)]
            item=dict(proposal=k,assignment=[V.J(best[x])],ground=spell,side=side,
                      pair=[l,r],prediction=reference,actions=code,conditional=test)
            rank=sha256(("survey/%d/%d/%s/%d"%(c.cfg.seed,t,k,x)).encode("ascii")).digest()
            packets.append((rank,item))
    ordered=[p for _,p in sorted(packets,key=lambda z:z[0])]
    chosen=dict(survey=assign(ordered,a.tested),E=schedule(ordered,"E"),B=schedule(ordered,"B"))
    mode="E"
    a.named.pressure(c,t,ordered,chosen[mode])
    recorded=dict(tally=counters,ordered=digest(ordered),size=len(ordered),choices=chosen,
                  pairs={m:[ordered[j]["pair"]for j in picks]for m,picks in chosen.items()},
                  dispatch=mode,fit=digest(a.fit))
    if t%4==1:recorded["review"]=a.fit
    return [ordered[i]for i in chosen[mode]],recorded
