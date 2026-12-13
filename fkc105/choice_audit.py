"""Separate search and action verification; deliberately no inquiry planner import."""
from hashlib import sha256
from collections import Counter
from struct import unpack
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,kpair
from fkc053 import lambda_check as L
from fkc070.bank import closed_values
from fkc076.retrospective.bounded_beta import Referee
from .shadow_period import replay_period
from . import scope_audit as E
from .plan_audit import rebuild
from .conditional_audit import remember_links,regenerate

def draw(prefix,names):
    return (v%names for v in unpack(">16H",sha256(prefix.encode("ascii")).digest()))

def flatten(t):
    code=[];visit=[t]
    while visit:
        u=visit.pop()
        if u is None:code.append(0)
        elif type(u)is int:code.append(u+3)
        else:visit.extend([None,u[1],u[0]])
    return code

def work(code,m):
    stk=[]
    for index,op in enumerate(code):
        if op:
            stk.append(m.actions[op-1])
        else:
            x,y=stk[-2:];del stk[-2:]
            if (x,y) not in m.app_cache:
                return ("new",[x,y]) if index==len(code)-1 and not stk else ("missing",None)
            result=m.app_cache[x,y]
            if result is None:return "missing",None
            stk.append(result)
    need(len(stk)==1,"not a tree")
    return "cached",stk[0]

def priorities(c,born,avoid,limit=384):
    x=c._online_endo_state
    untested=set(x.cand_eq)-set(x.proved)-set(x.verified_cache)-set(x.refuted_meta)
    out=[]
    for pair in untested:
        label="==".join(pair)
        if label in avoid or label in born or "==".join(pair[::-1]) in born:continue
        method=x.cand_src[pair]
        threshold={"plotkin_lgg":x.min_lgg_support,"shared_abs":x.min_shared_support,"erase_abs":x.min_erase_support}[method]
        count=(x.lgg_pair_sup if method=="plotkin_lgg" else x.cand_sup).get(pair,0)
        if count<1 or count>=threshold:continue
        code=sha256(f"{c.cfg.seed}/{label}".encode("ascii")).hexdigest()
        out.append((threshold-count,-count,code,pair))
    return sorted(out)[:limit]

def derive(c,t,born,avoid,max_count=4,free=False):
    seq=priorities(c,born,avoid,None) if free else priorities(c,born,avoid)
    if free:seq=sorted(seq,key=lambda z:(z[2],z[3]))[:384]
    n=len(c.actions)-2
    out=[];reserved=set();tried=processed=other=0
    for i,(deficit,neg,_,pair) in enumerate(seq):
        processed+=1
        x=c._online_endo_state;label="==".join(pair);terms=V.parse_key(label)
        left,right,num=x.cand_eq[pair]
        need(kpair([left,right])==label,"pending identity")
        if max_count!=4 and num!=1:
            other+=1;continue
        if not 1<=num<=16:continue
        for k in range(12):
            tried+=1
            stream=draw(f"query/{c.cfg.seed}/{t}/{label}/{k}",n)
            sub={j:next(stream) for j in range(num)}
            ground=[V.subst(q,sub) for q in terms]
            code=list(map(flatten,ground));cases=[work(q,c)for q in code]
            if sorted(u[0] for u in cases)!=["cached","new"]:continue
            idx=int(cases[0][0]=="cached");inp=cases[idx][1]
            if len(code[idx])>9 or tuple(inp) in reserved:continue
            reserved.add(tuple(inp))
            out.append({"proposal":label,"rank":i,"draw":k,"side":idx,"pair":inp,"prediction":cases[1-idx][1],
                        "assignment":list(sub.values()),"actions":code[idx],"source":x.cand_src[pair],
                        "ground":[V.J(q)for q in ground],"first_ground":x.cand_witnesses[pair][0],
                        "support":-neg,"threshold":deficit-neg})
            break
        if len(out)==max_count:break
    stat={"visited":processed,"attempted_assignments":tried,"ranked":len(seq)}
    if max_count!=4:stat["other_arities"]=other
    return out,stat

def independent_answer(c,p,observed):
    if observed is None:return "NO_RESULT"
    closed=closed_values({"id_pair":c.id_pair})
    f,g=p["pair"]
    def apply(u,v):
        k=("A",u,v);a=Referee(5000000).run(k)
        need(a==L.norm(k),"closed evaluators disagree")
        return a
    need(apply(closed(f),closed(g))==closed(observed),"selected execution is incorrect")
    if "prediction" not in p:return "BLIND_OBSERVATION"
    def tree(term):
        if type(term)is int:return closed(c.actions[term+2])
        return apply(tree(term[0]),tree(term[1]))
    values=[tree(z)for z in p["ground"]]
    need(values[p["side"]]==closed(observed) and values[1-p["side"]]==closed(p["prediction"]),
         "closed assignment or prediction incorrect")
    return "AGREEMENT" if values[0]==values[1] else "COUNTEREXAMPLE"

class PriorEvidence:
    """Compares instantiated proposals against an earlier cache. No operational screen import."""
    def __init__(self,c):
        self.c=c
        self.values=closed_values({"id_pair":c.id_pair})
        self.ids=c.actions[2:]
        need(self.ids==c.online_law_snapshot["tool_eids"]==c.online_theory.teids and c.cfg.online_law_feedback,"names")
        self.rules=[(V.T(r["lhs"]),V.T(r["rhs"])) for r in c.online_law_snapshot["laws"]]
        self.norm=V.NF(self.rules,c.cfg.online_rewrite_max_steps)
        self.memo={};self.used=set();self.retrieved=0

    def cached(self,t,hidden):
        data=[]
        for x in flatten(t):
            if x:data.append(self.ids[x-3]);continue
            i,j=data[-2:];del data[-2:]
            if (i,j)==hidden or self.c.app_cache.get((i,j)) is None:return None
            y=self.c.app_cache[i,j]
            if (i,j)not in self.used:
                need(L.norm(("A",self.values(i),self.values(j)))==self.values(y),"incorrect evidence row")
                self.used.add((i,j))
            data.append(y)
        need(len(data)==1,"prior tree")
        return data[0]

    def known(self,t,hidden):
        if (t,hidden)in self.memo:return self.memo[t,hidden]
        v=self.cached(t,hidden);origin="R"
        if v is None:
            normal=self.norm.path(t)[0]
            if V.size(normal)<V.size(t):
                v=self.cached(normal,hidden);origin="A"
        self.memo[t,hidden]=v,origin if v is not None else "?"
        return self.memo[t,hidden]

    def classify(self,q,hidden=None):
        if len(q["assignment"])!=1:return ["OUTSIDE"]
        a,b=V.parse_key(q["proposal"])
        for i,(x,y)in enumerate(self.rules):
            env={}
            if V.match(x,a,env) and V.subst(y,env)==b:return ["OPEN",i]
        for j in range(len(self.ids)):
            self.retrieved+=1
            m,u=self.known(V.subst(a,{0:j}),hidden)
            n,v=self.known(V.subst(b,{0:j}),hidden)
            if m is not None and n is not None and self.values(m)!=self.values(n):
                return ["COUNTER",j,m,n,u+v]
        z,w=self.known(V.T(q["ground"][q["side"]]),hidden)
        if z is not None:return ["ANSWER",z,w]
        return ["UNSETTLED"]


def prove(rule,model):
    t1,t2=V.parse_key(rule)
    terms=L.tool_terms({"id_pair":model.c.id_pair},model.ids)
    a,b=(L.lower(V.J(x),terms)for x in (t1,t2))
    x,y=(Referee(5000000).full(z) for z in (a,b))
    need(x==y==L.norm(a)==L.norm(b),"invalid open equality")

class Evidence:
    """Independent operand valuation and two frozen rule interpreters; never loads a proposal generator."""
    def __init__(self,prior):
        self.p=prior;self.reps=prior.c._online_endo_state.rep_tree
        self.laws=[V.key(*r) for r in prior.rules]
        self.live=set(self.laws)
        self.cache={};self.tested=set();self.row_number=None

    def value(self,t):
        if t in self.cache:return self.cache[t]
        stack=[(t,False)];work=[];history=[]
        while stack:
            term,done=stack.pop()
            if type(term)is int:work.append(self.p.ids[term])
            elif V.is_var(term):return None
            elif not done:stack.extend([(term,True),(term[1],False),(term[0],False)])
            else:
                at=tuple(work[-2:]);del work[-2:]
                r=self.p.c.app_cache.get(at)
                if r is None:return None
                h=("A",self.p.values(at[0]),self.p.values(at[1]))
                need(self.p.values(r)==L.norm(h)==Referee(5000000).run(h),"unjustified memory read")
                history.append([*at,r]);work.append(r)
        need(len(work)==1,"wrong arity")
        self.cache[t]=(work[0],history)
        return self.cache[t]

    def normalized(self,t):
        y,_,_,steps=self.p.norm.path(t)
        route=[[self.laws[j],list(site)]for j,site,_ in steps]
        return y,route

    def single(self,q):
        before=V.T(q["ground"][q["side"]])
        rep=[];facts=[]
        for code,item in zip(q["pair"],before,strict=True):
            if code not in self.reps:return None
            alt=V.T(self.reps[code]);l=self.value(item);r=self.value(alt)
            need(l and r and l[0]==code==r[0],"unknown operand")
            rep.append(alt);facts.extend(l[1]);facts.extend(r[1])
        new=tuple(rep)
        short,trace=self.normalized(new)
        if not trace or V.size(new)<=V.size(short):return None
        reply=self.value(short)
        if reply is None:return None
        return {"answer":reply[0],"as":V.J(new),"route":trace,"final":V.J(short),"facts":facts+reply[1]}

    def recode(self,t):
        positions=[];todo=[((),t)];swaps={}
        while todo:
            path,z=todo.pop()
            if type(z)is int or V.is_var(z):continue
            old=self.value(z)
            if old:
                val,initial=old;new=self.reps.get(val)
                if new is not None and V.T(new)!=z:
                    info=self.value(V.T(new))
                    need(info and info[0]==val,"inconsistent expression")
                    positions.append([list(path),val,V.J(z),new,initial+info[1]])
                    swaps[path]=V.T(new)
            else:
                todo.extend([(path+(1,),z[1]),(path+(0,),z[0])])
        def replace(p,z):
            if p in swaps:return swaps[p]
            if type(z)is int or V.is_var(z):return z
            return (replace(p+(0,),z[0]),replace(p+(1,),z[1]))
        return replace((),t),positions

    def general(self,key):
        sides=[];sources=[]
        for term in V.parse_key(key):
            x,first=self.recode(term);y,steps=self.normalized(x);z,last=self.recode(y)
            sides.append({"from":V.J(term),"before":first,"as":V.J(x),"route":steps,
                          "after":V.J(y),"then":last,"to":V.J(z)})
            sources.extend(k for k,_ in steps)
        if sides[0]["to"]!=sides[1]["to"]:return None
        return {"branches":sides,"parents":sources}

    def validate(self,key):
        if key not in self.tested:
            prove(key,self.p);self.tested.add(key)

    def instantiate(self,q,proof):
        lhs,rhs=V.parse_key(q["proposal"])
        need([V.J(lhs),V.J(rhs)]==[v["from"] for v in proof["branches"]],"wrong note")
        both=[V.subst(x,{0:q["assignment"][0]}) for x in (lhs,rhs)]
        need(list(map(V.J,both))==q["ground"] and tuple(q["pair"])not in self.p.c.app_cache,
             "not an open input")
        self.validate(q["proposal"])
        for law in proof["parents"]:self.validate(law)
        value,rows=self.value(both[1-q["side"]])
        need(value==q["prediction"] and independent_answer(self.p.c,q,value)=="AGREEMENT","instantiation failed")
        return value,rows

def reconstruct(c,t,born,avoid,mode,prior,notes,free=False):
    pool,info=derive(c,t,born,avoid,64,free)
    flags=[prior.classify(q)for q in pool]
    pending=[i for i,r in enumerate(flags)if r==["UNSETTLED"]]
    e=Evidence(prior);base=pending[:4];closed=[];universal=[];options=[];events=[]
    for i in pending:
        q=pool[i];key=q["proposal"]
        single=e.single(q);past=notes.get(key)
        if past and not all(k in e.live for k in past[2]["parents"]):past=None
        proof=past[2] if past else e.general(key)
        if single is not None:
            for law,_ in single["route"]:e.validate(law)
            status=independent_answer(c,q,single["answer"])
        else:
            closed.append(i);status=None
        if proof is None and single is None:universal.append(i)
        node={"index":i,"question":q,"closed":single,"closed_outcome":status,
              "can_explain":proof is not None,"prior_note":[past[0],past[1]]if past else None}
        options.append(node)
        # Earlier plans stand once a physical quota is reached. Counterfactual checks are assessor-only.
        if mode=="G"or (mode=="C"and len(closed)>4)or (mode=="U"and len(universal)>4):continue
        if mode=="U"and proof is not None and len(universal)<4:
            value,rows=e.instantiate(q,proof)
            if past:
                outcome={"kind":"REUSE","note":[past[0],past[1],digest(proof)],"answer":value,"facts":rows}
            else:
                outcome={"kind":"EXPLAIN","proof":proof,"answer":value,"facts":rows}
                notes[key]=(t,i,proof)
            events.append({"index":i,"question":q,"result":outcome})
        elif single is not None and (len(closed) if mode=="C" else len(universal))<4:
            events.append({"index":i,"question":q,"result":{"kind":"INSTANCE",**single}})
    selected={"G":base,"U":universal[:4],"C":closed[:4]}[mode]
    info.update(menu=digest(pool),items=len(pool),checks=flags,selected=selected,available=len(pending))
    if mode!="G":info["resolved"]=events
    meta={"pool":pool,"options":options,"policy":{"G":base,"C":closed[:4],"U":universal[:4]},
          "displayed":[q["proposal"] for q in pool]}
    return [pool[i] for i in selected],info,[flags[i]for i in selected],meta


def notes_before(old):
    records=notes_before(old["prior"]) if "prior" in old else {}
    for page in old["pages"]:
        for e in page["search"].get("resolved",[]):
            r=e["result"]
            if r["kind"]=="EXPLAIN":
                records[e["question"]["proposal"]]=(page["period"],e["index"],r["proof"])
    return records


def attach(store,names,flags):
    ids=[];e=Evidence(store);checks=[]
    for i,flag in enumerate(flags):
        if flag[0]!="COUNTER"or flag[-1]!="RR":continue
        _,v,m,n,_=flag
        a,b=V.parse_key(names[i])
        x=e.value(V.subst(a,{0:v}));y=e.value(V.subst(b,{0:v}))
        need(x and y and [x[0],y[0]]==[m,n] and store.values(m)!=store.values(n),
             "not an observation-grounded rejection")
        checks.append([i,v,m,n,[x[1],y[1]]])
    return checks


def earlier_success(q,check):
    forms=V.parse_key(q["proposal"]);original=tuple(map(V.T,q["first_ground"]))
    for rev,target in enumerate((original,original[::-1])):
        env={}
        if not all(V.match(f,g,env) for f,g in zip(forms,target,strict=True)) or 0 not in env:continue
        need(tuple(V.subst(y,env)for y in forms)==target,"incorrect oriented source")
        obs=[check.value(y) for y in (*target,env[0])]
        if None in obs:continue
        x,y,w=obs
        need(x[0]==y[0] and (x[1]or y[1]),"unwitnessed prior equality")
        return dict(reverse=rev,operand=V.J(env[0]),value=w[0],answer=x[0],evidence=[z[1]for z in obs])
    return None

def extend_candidates(c,when,meta,prior):
    checks=Evidence(prior);groups=[];trials=0
    taken=set(map(lambda q:tuple(q["pair"]),meta["pool"]))
    for node in meta["options"]:
        if node["can_explain"]or node["closed"]is not None:continue
        q=node["question"];k=q["proposal"]
        s=earlier_success(q,checks);expanded=[q];terms=V.parse_key(k)
        for j in range(1+q["draw"],12):
            trials+=1
            u=next(draw(f"query/{c.cfg.seed}/{when}/{k}/{j}",len(prior.ids)))
            ga,gb=(V.subst(z,{0:u})for z in terms)
            operations=[flatten(z)for z in (ga,gb)]
            proof=[work(program,c)for program in operations]
            if sorted(m for m,_ in proof)!=["cached","new"]:continue
            side=0 if proof[0][0]=="new"else 1
            key=tuple(proof[side][1])
            if key in taken or len(operations[side])>9:continue
            variant=dict(q,draw=j,side=side,pair=list(key),prediction=proof[1-side][1],assignment=[u],
                         actions=operations[side],ground=[V.J(ga),V.J(gb)])
            if prior.classify(variant)!=["UNSETTLED"] or checks.single(variant) is not None:continue
            taken.add(key);expanded.append(variant)
        distinct=[]
        for x in expanded:
            if s is None:contrast=False
            else:
                contrast=prior.values(s["value"])!=prior.values(prior.ids[x["assignment"][0]]) and (
                         prior.values(s["answer"])!=prior.values(x["prediction"]))
            distinct.append([x,contrast])
        groups.append({"index":node["index"],"prior":s,"variants":distinct})
    order=[[g["index"],0]for g in groups[:4]]
    prefs=[]
    for g in groups:
        valid=[j for j,(_,different)in enumerate(g["variants"])if different]
        prefs.append((not valid,g["index"],valid[0] if valid else 0))
    best=[[i,j]for _,i,j in sorted(prefs)[:4]]
    need(len(best)==len(order),"unequal local slate cardinality")
    return groups,trials,{"F":order,"X":best}

def visited_before(old):
    # Only the earlier turnover and support-neutral intervals defer all displayed items.
    recalled=set()
    for scheme,mode in (("instrumental-experiments.1","A"),("conditional-experiment.1","E"),("planning-by-held-rules.1","W"),("nested-objection.1","J"),("self-restriction.1","R"),("observed-bindings.1","A"),
                        ("independent-open-results.1","P"),("contrast-of-grounded-hypotheses.1","F")):
        need((old["header"]["scheme"],old["header"]["mode"])==(scheme,mode),"foreign lineage")
        recalled.update(k for pg in old["pages"]for k in pg["search"]["displayed"])
        old=old["prior"]
    need(old["header"]["mode"]=="T","not the registered exploration lineage")
    recalled.update(k for pg in old["pages"]for k in pg["search"]["displayed"])
    return recalled

def both_unknown(c,t,born,omit,prior,notes):
    support=c._online_endo_state
    tests=sorted(priorities(c,born,omit,None),key=lambda r:r[2:])[:384]
    stat=dict(ranked=len(tests),visited=0,draws=0,pairable=0,unresolved=0,incomplete_groups=0)
    ev=Evidence(prior)
    for index,(missing,minus,tie,key)in enumerate(tests):
        stat["visited"]+=1
        name="==".join(key)
        terms=V.parse_key(name)
        lhs,rhs,v=support.cand_eq[key]
        need(kpair([lhs,rhs])==name,"disconnected candidate")
        if v!=1:continue
        options=[];args=set();used=set()
        for d in range(12):
            stat["draws"]+=1
            x=next(draw(f"query/{c.cfg.seed}/{t}/{name}/{d}",len(prior.ids)))
            if prior.ids[x]in args:continue
            actual=[V.subst(side,{0:x})for side in terms]
            codes=[flatten(term)for term in actual]
            if max(map(len,codes))>9:continue
            data=[work(seq,c)for seq in codes]
            if [r[0] for r in data]!=["new","new"]:continue
            left,right=(tuple(u[1]) for u in data)
            if left==right or left in used or right in used:continue
            stat["pairable"]+=1
            comparisons=[dict(side=side,pair=data[side][1],actions=codes[side],rank=index,
                          first_ground=support.cand_witnesses[key][0],source=support.cand_src[key],proposal=name,
                          draw=d,support=-minus,threshold=missing-minus,assignment=[x],
                          ground=[V.J(u)for u in actual])for side in range(2)]
            if any(prior.classify(u)!=["UNSETTLED"]or ev.single(u)is not None for u in comparisons):continue
            if not options:
                note=notes.get(name)
                if note and set(note[2]["parents"])<=ev.live:break
                if ev.general(name):break
                earlier=earlier_success(comparisons[0],ev)
                if not earlier:break
            stat["unresolved"]+=1
            options.append(comparisons)
            args.add(prior.ids[x]);used.update((left,right))
            if len(options)==4:
                need(len(args)==4 and len(used)==8,"repeated root or argument")
                orders={kind:[[j,0]for j in range(2)]+[[j+delta,1]for j in range(2)]
                        for kind,delta in (("P",0),("D",2))}
                return dict(status="QUARTET",statistics=stat,orders=orders,proposal=name,earlier=earlier,options=options)
        if options:stat["incomplete_groups"]+=1
    return dict(status="INHERIT",statistics=stat)

def before(c,t,born,avoid,mode,prior,notes,visited):
    skip=avoid|visited
    if mode!="F":
        new=both_unknown(c,t,born,skip,prior,notes)
        if new["status"]=="QUARTET":
            display=[new["proposal"]]
            need(new["proposal"]not in skip,"previously excluded test")
            stat=dict(two_roots=new,displayed=display,resolved=[],released=len(visited),
                      deferred_hash=digest(sorted(visited)),tests_equal=mode=="P")
            selected=[dict(new["options"][i][j],mate=i if j and mode=="P"else None)
                      for i,j in new["orders"][mode]]
            return selected,stat,[["UNSETTLED"]]*4,dict(displayed=display,shadow=None)
    planned,info,labels,meta=reconstruct(c,t,born,skip,"U",prior,notes,True)
    names=meta["displayed"]
    groups,extra,orders=extend_candidates(c,t,meta,prior)
    need(not visited.intersection(names)and
         info["attempted_assignments"]+extra<=12*info["visited"] and
         orders["F"]==[[i,0]for i in info["selected"]],"wrong prior schedule")
    info.update(displayed=names,objections=attach(prior,names,info["checks"]),released=len(visited),
                deferred_hash=digest(sorted(visited)),alternatives=groups,schedules=orders,
                extra_assignments=extra)
    if mode!="F":info["two_roots"]=new
    return planned,info,labels,dict(displayed=names,shadow=None)

def assigned_binding_model(c,t,born,avoid,prior,notes):
    # Independent enumeration from earlier edges, not from nominal policy options.
    # Each earlier physical row of a named-pair recipe is dated by its cache offset.
    seen={};by_name=dict(zip(prior.ids,range(len(prior.ids)),strict=True))
    for (a,b),v in c.app_cache.items():
        if v is None or v in (0,1) or v in seen or a not in by_name or b not in by_name:continue
        seen[v]=a,b
    table={pair:i for i,pair in enumerate(c.app_cache)}
    side=[set(seen)&set(by_name),set(seen)-set(by_name)]
    count=min(36,*map(len,side))
    candidates=sorted(priorities(c,born,avoid,None),key=lambda r:r[2:])[:384]
    stat=dict(visible=len(candidates),named=len(side[0]),other=len(side[1]),slots_per_class=count,
              considered=0,settled=0,assignments=0,available=0,paired=0,lookbacks=0,contrary=0)
    x=c._online_endo_state
    ev=Evidence(prior);objects=[]
    def describe(val):
        first,second=seen[val]
        seq=[by_name[first],by_name[second]]
        return dict(application=[first,second,val],recipe=seq,depth=c.id_depth[val],row=table[first,second],
                    action_depth=list(map(lambda i:c.action_depth[i+2],seq)),birth=c.id_period[val])
    def aged(left,right):
        def previous(typ,v):
            if type(typ)is int:return prior.ids[typ]
            if V.is_var(typ):return v
            f=previous(typ[0],v)
            if f is None:return None
            u=previous(typ[1],v)
            return c.app_cache.get((f,u))
        for v in range(len(c.id_pair)):
            a=previous(left,v)
            if a is None:continue
            b=previous(right,v)
            if b is None or a==b:continue
            need(prior.values(a)!=prior.values(b),"ambiguous stored contradiction")
            return [v,a,b]
        return None
    def ranklabel(l,tr):
        return sha256(("history/%d/%d/%s/%d"%(c.cfg.seed,t,l,tr)).encode("ascii")).hexdigest(),tr
    for i,(gap,number,h,pair) in enumerate(candidates):
        stat["considered"]+=1
        if x.cand_eq[pair][2]!=1:continue
        name="==".join(pair)
        base=V.parse_key(name)
        first=None;groups=[[],[]];skip=False
        for bank,values in enumerate(side):
            for pos,v in enumerate(sorted(values,key=lambda v:ranklabel(name,v))[:count]):
                stat["assignments"]+=1
                desc=describe(v);form=V.T(desc["recipe"])
                g=[V.subst(z,{0:form}) for z in base]
                ops=list(map(flatten,g));outs=[work(code,c)for code in ops]
                required=[j for j,u in enumerate(outs)if u[0]!="cached"]
                if not required or any(len(ops[j])>9 or outs[j][0]!="new"for j in required):continue
                roots=frozenset(tuple(outs[j][1])for j in required)
                if len(roots)!=len(required):continue
                qs=[]
                for j in required:
                    job=dict(proposal=name,first_ground=x.cand_witnesses[pair][0],support=-number,rank=i,
                             source=x.cand_src[pair],threshold=gap-number,draw=pos,ground=[V.J(r)for r in g],
                             side=j,pair=outs[j][1],assignment=[V.J(form)],actions=ops[j])
                    if len(required)==1:job["prediction"]=outs[1-j][1]
                    qs.append(job)
                if not all(prior.classify(job)==["UNSETTLED"] and ev.single(job)is None for job in qs):continue
                if first is None:
                    note=notes.get(name)
                    if note is not None and set(note[2]["parents"])<=ev.live or ev.general(name) is not None:
                        skip=True
                    else:
                        first=earlier_success(qs[0],ev)
                        if first is None:skip=True
                    if skip:
                        stat["settled"]+=1;break
                if first["value"]==v:continue
                stat["available"]+=1
                groups[bank].append((dict(input=desc,calls=qs),roots,required,
                                     [desc["depth"],*desc["action_depth"]]))
            if skip:break
        if skip:continue
        left,right=groups
        def configurations():
            for a,roots_a,sides_a,depth_a in right:
                for n,roots_n,sides_n,depth_n in left:
                    if sides_a!=sides_n or depth_a!=depth_n or not roots_a.isdisjoint(roots_n):continue
                    for z,roots_z,sides_z,_ in left:
                        if sides_a==sides_z and roots_z.isdisjoint(roots_a|roots_n):
                            yield [z,n,a]
        triple=next(configurations(),None)
        if not triple:continue
        stat["paired"]+=1;stat["lookbacks"]+=1
        bad=aged(*base)
        if bad:
            stat["contrary"]+=1;objects.append([name,bad]);continue
        # Prove the three recorded recipe results in both interpreters.
        for entry in triple:
            u,w,o=entry["input"]["application"]
            expression=("A",prior.values(u),prior.values(w))
            need(prior.values(o)==L.norm(expression)==Referee(5000000).full(expression),"recipe proof")
        return dict(status="MATCH",statistics=stat,proposal=name,origin=first,options=triple,objections=objects)
    return dict(status="INHERIT",statistics=stat,objections=objects)

def respond(c,t,born,avoid,mode,prior,notes,visited):
    if mode=="P":return before(c,t,born,avoid,"P",prior,notes,visited)
    check=assigned_binding_model(c,t,born,avoid|visited,prior,notes)
    if check["status"]=="INHERIT":
        plans,meta,tags,extra=before(c,t,born,avoid,"P",prior,notes,visited)
        return plans,dict(meta,binding_test=check),tags,extra
    i=2 if mode=="A"else 1
    a,b=(check["options"][j]["calls"]for j in [0,i])
    plans=([a[0],b[0]] if len(a)==1 else
           [dict(a[0],mate=None),dict(b[0],mate=None),dict(a[1],mate=0),dict(b[1],mate=1)])
    display=[check["proposal"]]
    info=dict(displayed=display,binding_test=check,resolved=[],released=len(visited),deferred_hash=digest(sorted(visited)))
    return plans,info,[["UNSETTLED"]]*len(plans),dict(displayed=display,shadow=None)

def compare(c,assigned,trial,previous,plans,arm):
    # A closed application and its grounded expression must independently agree.
    f,a=assigned["pair"];v=trial["answer"]
    closed=closed_values({"id_pair":c.id_pair})
    def run(term):
        if type(term)is int:return closed(c.actions[2+term])
        ast=("A",run(term[0]),run(term[1]))
        value=Referee(5000000).run(ast)
        need(value==L.norm(ast),"ambiguous closed tree")
        return value
    need(run(assigned["ground"][assigned["side"]])==closed(v) and "prediction" not in assigned,
         "a new result was supplied or is incorrect")
    slot=trial["slot"]
    if arm=="D":
        need(assigned["mate"]is None,"spurious equality")
        return "DETACHED"
    if slot<2:
        need(assigned["mate"]is None,"premature answer")
        return "FIRST_OBSERVATION"
    p=plans[slot-2];e=previous[slot-2]
    need(slot-2==assigned["mate"] and p["side"]==0 and assigned["side"]==1 and
         p["ground"]==assigned["ground"] and p["assignment"]==assigned["assignment"],
         "wrong binding link")
    if e["status"]!="FIRST_OBSERVATION":return "INCOMPLETE_PAIR"
    trial["checked_with"]=[slot-2,e["answer"]]
    return "AGREEMENT" if closed(v)==closed(e["answer"])else "COUNTEREXAMPLE"

def publish(notes,t,search):
    # Do not replay notes from the shadowed ordinary menu. Only the final
    # commitment can produce a proof receipt, and reuse requires prior history.
    for e in search["resolved"]:
        z=e["result"];key=e["question"]["proposal"]
        if z["kind"]=="EXPLAIN":notes[key]=(t,e["index"],z["proof"])
        elif z["kind"]=="REUSE":
            need(key in notes,"phantom explanation")
            at,idx,proof=notes[key]
            need(at<t and z["note"]==[at,idx,digest(proof)],"stale explanation identity")
        else:need(z["kind"]=="INSTANCE","unrecognized note type")

def save_choice(choices,visited):
    names=[q["proposal"]for q in choices if "proposal"in q]
    return (dict(displayed=names,resolved=[],released=len(visited),deferred_hash=digest(sorted(visited))),
            [["UNSETTLED"]for _ in choices],dict(displayed=names,shadow=None))

class Independent:
    restrict=E.verify_attempts
    def __init__(self,arm,origin,doc,reviews):
        self.failures=E.history(origin["inquiry"])
        from .name_audit import Access
        self.named=Access(origin)
        book=origin["inquiry"]
        self.previous={q["parent"]:q["choices"]["R"]for block in (book["prior"]["prior"]["prior"]["prior"],book["prior"]["prior"]["prior"],book["prior"]["prior"],book["prior"],book)
                       for pg in block["pages"]if not pg["period"]%4 for q in pg["search"]["ranges"]["menu"]}
        self.issued=set(self.previous)
        self.revisited={q["parent"]for block in (book["prior"]["prior"]["prior"],book["prior"]["prior"],book["prior"],book) for pg in block["pages"]if not pg["period"]%4 for q in pg["search"]["nested"]["menu"]}
        self.bridge_denials={};self.links={};self.tested=set();self.fit=None
        for block in (book["prior"]["prior"],book["prior"],book):
            for pg in block["pages"]:
                remember_links(self,pg)
                self.tested.update(p["proposal"]for p in pg["plans"]if "conditional"in p)
        self.solved={V.key(*map(V.T,e["typed"]["parent_refuted"]))for v in origin["joint_review"]["pages"]
                     for e in v["receipts"]if e["source"]=="refutation_spec"}
        self.arm=arm;self.history=origin["joint_review"]["pages"]
        self.born={y["child"]for x in self.history for y in x["receipts"]}
        self.pages={r["period"]:r for r in doc["state"]["inquiry"]["pages"]}
        self.reviews=reviews;self.avoid=set(origin["inquiry"]["excluded"])
        self.records=[];self.notes=notes_before(origin["inquiry"]);self.impacts=[];self.books=[];self.trial=None;self.doc=doc
        self.visited=visited_before(origin["inquiry"]);self.inbox=[]

    def step(self,c):
        t=c.completed_periods+1;self.t=t
        n=len(c.app_cache);b=len(c.id_key)
        page=self.pages[t]
        need(page["rows_before"]==n and page["bank_before"]==b and
             page["commitment"]==digest({k:v for k,v in page.items() if k not in ("commitment","trials")}),
             "untimely prediction")
        store=PriorEvidence(c)
        from .probe_audit import dispatch
        planned,meta_probe=dispatch(c,t,self,store)
        result=None
        if not planned:
            planned,result=regenerate(c,t,self,store)
            if t%4==1:
                need(result.pop("review")==meta_probe["review"],"nonidentical fallback review")
        if planned:
            plans=planned
            search,self.labels,meta=save_choice(plans,self.visited)
            self.tested.update(q["proposal"]for q in plans if "conditional"in q)
        else:
            plans,search,self.labels,meta=respond(c,t,self.born,self.avoid,'A',store,
                                                 self.notes.copy(),self.visited)
            queue,check,extra=rebuild(c,t,self.born,self.avoid,self.visited,store,self.notes,self.bridge_denials,"W",plans)
            if queue:
                plans=queue
                search,self.labels,meta=save_choice(plans,self.visited)
            search["planning"]=check
            meta["planner_control"]=extra
        if meta_probe is not None:search["instrument"]=meta_probe
        if result is not None:search["conditional"]=result
        need(set(self.failures)==self.avoid,"not the actual history of exclusions")
        self.round=None;self.more=None;self.round_done=False
        if t%4==0:
            search["ranges"]=self.round=E.docket(c,t,self.failures,self.issued)
            search["nested"]=self.more=E.chain(c,t,self.failures,self.revisited,self.previous,self.solved,self.round)
        if t==self.named.at:
            from .name_audit import audit
            offer=self.named.offer=audit(c,self.fit,self.links,store,t,self.arm)
            self.named.literal=[q["key"]for q in self.fit["cases"]]
            if self.arm!="A":search["naming"]=offer
        need(page["plans"]==plans and search==page["search"],"inquiry reconstruction disagreed: %d %s"%(t,
             [k for k in search.keys()|page["search"].keys()if search.get(k)!=page["search"].get(k)]))
        self.books.append({"period":t,"prior_checks":len(store.used),"assignment_visits":store.retrieved,
                           "labels":self.labels,"search":search,**meta})
        self.plans=plans;self.rows=[]
        if meta["shadow"]:self.impacts.append(meta["shadow"])
        self.inbox.append((t,meta))
        result=replay_period(c)
        self.named.finish(c,t)
        if self.round is not None:
            need(self.round_done,"scheduled assessment missing")
            self.issued.update(w["parent"]for w in self.round["menu"])
            self.previous.update({w["parent"]:w["choices"]["R"]for w in self.round["menu"]})
            if self.more:
                self.revisited.update(w["parent"]for w in self.more["menu"])
            self.solved.update(V.key(*map(V.T,e["typed"]["parent_refuted"]))for e in self.reviews[t]["events"]
                               if e["source"]=="refutation_spec")
        E.record(page,self.failures)
        need(self.rows==page["trials"] and self.trial is None,"incorrect trial record")
        publish(self.notes,t,search)
        remember_links(self,page)
        need(self.doc["periods"][str(t)]==[n,len(c.app_cache),b,len(c.id_key)],"chronological cut")
        if t%4==0:
            self.born.update(e["child"] for e in self.reviews[t]["events"])
            for w,entry in self.inbox:
                self.visited.update(entry["displayed"])
            self.inbox.clear()
        return result

    def touch(self,c,ep,num,act,stack):
        paid=bool(self.trial is not None and num<len(self.trial[0]["actions"]))
        self.named.touch(c,self.t,ep,num,act,stack,paid)

    def begin(self,c,ep):
        self.named.start()
        if ep>len(self.plans):return
        i=ep-1;p=self.plans[i]
        r={"slot":i,"before":len(c.app_cache),"sampled":[]}
        self.rows.append(r)
        if tuple(p["pair"]) in c.app_cache:
            r["status"]="PREEMPTED";return
        self.trial=p,r

    def program(self,index,sample,legal):
        if self.trial is None:return sample
        p,r=self.trial
        if index>=len(p["actions"]):return sample
        r["sampled"].append(sample);op=p["actions"][index]
        need(op in legal and sample in legal,"illegal stack choice")
        return op

    def done(self,c):
        if self.trial is None:return
        p,r=self.trial;self.trial=None
        pair=tuple(p["pair"]);r["after"]=len(c.app_cache)
        if pair not in c.app_cache or len(r["sampled"])!=len(p["actions"]):
            r["status"]="INCOMPLETE";return
        result=c.app_cache[pair]
        r["answer"]=result
        if "bridge"in p:
            physical=p["ground"].copy();physical[p["side"]]=p["bridge"]["final"]
            answer=independent_answer(c,dict(p,ground=physical),result)
            if answer in ("AGREEMENT","COUNTEREXAMPLE"):answer="BRIDGE_"+answer
        elif "probe"in p:
            answer=independent_answer(c,p,result)
            if answer=="BLIND_OBSERVATION":answer="PROBE_OBSERVATION"
        elif "task"in p:
            answer=independent_answer(c,p,result)
            if answer in ("AGREEMENT","COUNTEREXAMPLE"):answer="FOLLOW_"+answer
        elif "conditional"in p:
            answer=independent_answer(c,p,result)
            if answer in ("AGREEMENT","COUNTEREXAMPLE"):answer="TEST_"+answer
        else:answer=independent_answer(c,p,result)
        actual=self.pages[self.t]["trials"][r["slot"]]["status"]
        if "mate" in p and answer=="BLIND_OBSERVATION":
            answer=compare(c,p,r,self.rows,self.plans,self.arm)
        if actual=="UNCHECKED" and answer!="NO_RESULT":
            r.pop("checked_with",None);r["status"]="UNCHECKED"
        else:r["status"]=answer
        if r["status"]=="COUNTEREXAMPLE":self.avoid.add(p["proposal"])
        at=list(c.app_cache)[r["before"]:r["after"]]
        need(pair in at,"input was not newly observed")
        index=at.index(pair)+r["before"]
        self.records.append({"period":self.t,"slot":r["slot"],"row":index,"application":[*pair,result],
                             "status":r["status"],"independent":answer,
                             "changed":r["sampled"]!=p["actions"],"plan":p,"prior":self.labels[r["slot"]]})

    def report(self,doc):
        expected=sorted(t for t in self.pages if t>self.history[-1]["period"] and t%4==0)
        need(sorted(map(int,doc.get("attempts",{})))==expected,"missing trial log")
        need(sorted(self.avoid)==doc["state"].get("inquiry",{}).get("excluded",[]),"incorrect post-observation status")
        return {"execution":self.records,"effects":self.impacts,"menus":self.books,"naming":self.named.records()}
