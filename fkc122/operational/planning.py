"""Use an earlier open proof to turn a long question into a short *experiment*.

An observation of the short program is real. Its attribution is a conditional
inference, not a new physical application or universal theorem. No outside call.
"""
from hashlib import sha256
from .inquiry import Notebook,close,opening,outcome,SLOTS
from .nested import NestedBook,offers,supplementary
from .answer import Reasoner
from .formation import canonical,checksum,exact
from .contrast import rank

SCHEME="planning-by-held-rules.1"
WIDTH=48

def select(items,blocked):
    used=set();order=[]
    for j,q in enumerate(items):
        x=tuple(q["pair"])
        if x in used or q["proposal"] in blocked:continue
        order.append(j);used.add(x)
        if len(order)==SLOTS:break
    return order

def plan(c,book):
    from .core import _psize
    ext=c._online_endo_state
    engine=Reasoner(c);ids=engine.ids
    exact(ids==c.actions[2:]==c.online_law_snapshot["tool_eids"] and
          len(ids)==len(set(ids)) in (36,37) and c.cfg.horizon==9,"changing alphabet")
    cache=c.app_cache
    rows={edge:i for i,edge in enumerate(cache)}
    def lookup(t,x=None,seen=None):
        if type(t)is int:return ids[t]
        if t[0]=="V":return x
        l=lookup(t[0],x,seen)
        if l is None:return None
        r=lookup(t[1],x,seen)
        if r is None:return None
        val=cache.get((l,r))
        if val is not None and seen is not None:seen.append(rows[l,r])
        return val

    # All shortest witnessed recipes up to the exact action horizon.
    # Positive costs exclude zero-cost cycles. Ties use observation order.
    recipes={v:k for k,v in enumerate(ids)}
    for size in (3,5,7,9):
        extra={}
        for (u,v),z in cache.items():
            if z is None or z in recipes or u not in recipes or v not in recipes:continue
            a,b=recipes[u],recipes[v]
            if _psize(a)+_psize(b)+1==size:extra.setdefault(z,[a,b])
        recipes.update(extra)

    def squeeze(t,steps=None,path=()):
        if type(t)is int or t[0]=="V":return t
        both=[squeeze(j,steps,path+(i,))for i,j in enumerate(t)]
        val=lookup(both);rep=recipes.get(val)
        if rep is None or _psize(rep)>=_psize(both):return both
        if steps is not None:
            a=[];b=[]
            exact(lookup(both,None,a)==lookup(rep,None,b)==val,"unwitnessed replacement")
            steps.append([list(path),val,both,rep,a,b])
        return rep

    def via(t):
        return squeeze(engine.reduce(squeeze(t))[0])

    # Filter by arity BEFORE truncating the inherited deterministic order.
    barred=book.ignore|book.deferred|{"==".join(k)for k,v in ext.cand_eq.items() if v[2]!=1}
    agenda=rank(c,barred)
    candidates=[v for v,t in ext.rep_tree.items()if v>=2 and v not in ids and 1<_psize(t)<=9]
    counts=dict(ranked=len(agenda),arguments=len(candidates),recipes=len(recipes),prior_checks=0,
                prior_disproved=0,grounded=0,draws=0,one_unknown=0,long=0,cache_blocked=0,
                path=0,executable=0,open_route=0,screened=0)
    menu=[]
    for i,(short,neg,_,k) in enumerate(agenda):
        a,b,n=ext.cand_eq[k];key="==".join(k)
        exact(n==1,"arity")
        witness=None
        for x in range(len(c.id_key)):
            counts["prior_checks"]+=1
            l=lookup(a,x)
            if l is None:continue
            r=lookup(b,x)
            if r is None:continue
            if l!=r:
                counts["prior_disproved"]+=1;witness=None;break
            if witness is None:
                p=[];q=[]
                exact(lookup(a,x,p)==lookup(b,x,q)==l,"unwitnessed support")
                witness=[x,l,p,q]
        if witness is None:continue
        counts["grounded"]+=1
        def order(v):
            return sha256((key+"/"+str(v)).encode("ascii")).digest(),v
        for draw,x in enumerate(sorted(candidates,key=order)[:WIDTH]):
            counts["draws"]+=1
            template=ext.rep_tree[x]
            exact(lookup(template)==x,"argument without old recipe")
            terms=[close(z,[template])for z in (a,b)]
            prior=[lookup(w)for w in terms]
            if prior.count(None)!=1:continue
            counts["one_unknown"]+=1
            side=prior.index(None);question=terms[side]
            if _psize(question)<=9:continue
            counts["long"]+=1
            before=[];minimum=squeeze(question,before)
            if _psize(minimum)<=9:continue
            counts["cache_blocked"]+=1
            changed,route=engine.reduce(question)
            if not route:continue
            counts["path"]+=1
            after=[];shorter=squeeze(changed,after)
            slot=opening(shorter,ids,cache,9)
            if not slot:continue
            counts["executable"]+=1
            if not any("v" in rule for rule,_ in route):continue
            counts["open_route"]+=1
            pair,actions=slot
            exact(all(v in recipes for v in pair),"short operands")
            q=dict(proposal=key,rank=i,source=ext.cand_src[k],support=-neg,threshold=short-neg,
                   first_ground=ext.cand_witnesses[k][0],draw=draw,assignment=[template],ground=terms,
                   side=side,prediction=prior[1-side],pair=pair,actions=actions)
            old=book.notes.get(key)
            if (old is not None and all(h in engine.active for h in old[2]["parents"])) or (
                    engine.explain(key)is not None or via(a)==via(b)):
                break
            if engine.screen(q)!=["UNSETTLED"]:continue
            actual=[z if j!=side else shorter for j,z in enumerate(terms)]
            if engine.instance({**q,"ground":actual})is not None:continue
            tests=[via(h)for h in (question,shorter,[recipes[v]for v in pair])]
            if any(lookup(h)is not None for h in tests) or tests[0]==via(terms[1-side]):continue
            counts["screened"]+=1
            opposite=[];operand=[];binding=[]
            exact(lookup(terms[1-side],None,opposite)==q["prediction"] and
                  lookup(template,None,binding)==x and [lookup(z,None,operand)for z in shorter]==pair,
                  "missing antecedent")
            q["bridge"]=dict(input=x,binding=binding,old_agreement=witness,opposite=opposite,
                cache_only=minimum,substitutions=before,route=route,reduced=changed,final=shorter,
                shorten=after,operands=operand)
            menu.append(q)
            break
    chosen=select(menu,book.denied if book.mode=="W"else ())
    return [menu[i]for i in chosen],dict(tally=counts,menu=checksum(menu),
            ordered=[[q["proposal"],q["pair"]]for q in menu],selected=chosen)

class PlanBook(NestedBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("W","M")and start%4==0,"planner seam")
        Notebook.__init__(self,"I",start,anchor)
        old=NestedBook.restore(prior,prior["state"],start)
        exact(old.mode=="J"and not old.pending,"verified J only")
        self.mode=mode;self.previous=canonical(prior);self.ignore=set(old.ignore)
        self.deferred=set(old.deferred);self.pending=set();self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed=dict(old.failed)
        self.past=dict(old.past);self.issued=set(old.issued)
        self.denied={}
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)

    def begin(self,c,t):
        super().begin(c,t)
        earlier=self.active;plans,work=plan(c,self)
        work["ordinary"]=checksum(earlier["plans"])
        if plans:
            earlier["plans"]=plans
            report=dict(displayed=[q["proposal"]for q in plans],resolved=[],
                        released=len(self.deferred),deferred_hash=checksum(sorted(self.deferred)))
            for k in ("ranges","nested"):
                if k in earlier["search"]:report[k]=earlier["search"][k]
            earlier["search"]=report
        earlier["search"]["planning"]=work
        earlier["commitment"]=checksum({k:v for k,v in earlier.items()if k not in ("commitment","trials")})

    def schedule(self,t):
        exact(self.active is not None and t==self.active["period"]and t%4==0,"wrong review")
        s=self.active["search"]
        return offers(s["ranges"],"R")+supplementary(s["nested"],"J")

    def end_episode(self,c):
        if self.click is None or "bridge"not in self.click[0]:return super().end_episode(c)
        q,e=self.click;self.click=None
        pair=tuple(q["pair"]);e["after"]=len(c.app_cache)
        if len(e["sampled"])!=len(q["actions"]) or pair not in c.app_cache:
            e["status"]="INCOMPLETE";return
        e["answer"]=c.app_cache[pair]
        reply=outcome(c,q,e["answer"])
        # The original tree was NOT observed. Never treat a bridge as the
        # direct physical trigger required by the earlier scope constructors.
        e["status"]=("BRIDGE_"+reply if reply in ("AGREEMENT","COUNTEREXAMPLE")else reply)

    def record(self,page):
        super().record(page)
        for e in page["trials"]:
            if e["status"]!="BRIDGE_COUNTEREXAMPLE":continue
            q=page["plans"][e["slot"]]
            exact("bridge"in q and e["answer"]!=q["prediction"],"not a counterexample")
            self.denied.setdefault(q["proposal"],(page["period"],e["slot"]))
