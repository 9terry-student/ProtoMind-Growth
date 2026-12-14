"""A second question inside a witnessed failed family; no trial answers supplied.

Notation: a slot (f,g) means x -> f(g(x)).  The application rows inside a
path are ordered by role [inner, outer], NOT implicitly by time. No two bank
entries become law parents merely because their composition is considered.
"""
from hashlib import sha256
from types import SimpleNamespace
from .history import choose
from .inquiry import Notebook,close
from .scope import ScopeBook,ranges,offers,decode,scan_pages
from .formation import canonical,checksum,exact,joint

SCHEME="nested-objection.1"
SLOTS=36

def ordered(c,t,failures,issued,prior_heads,settled,ordinary):
    from .core import _psize,pat_vars
    ids=c.online_theory.teids
    exact(t%4==0 and len(ids) in (36,37) and c.actions[2:]==ids,"unexpected names")
    tape={pair:(i,w)for i,(pair,w) in enumerate(c.app_cache.items())}
    where={a:h for h,a in enumerate(ids)}
    singles=[{}for _ in ids]
    for (a,u),(j,w) in tape.items():
        if a in where and w is not None:singles[where[a]].setdefault(w,j)
    paths={};links=0
    for g,mid in enumerate(singles):
        for f,a in enumerate(ids):
            if f==g:continue
            produced={}
            for v,i in mid.items():
                links+=1
                j,y=tape.get((a,v),(-1,None))
                if y is not None:produced.setdefault(y,[i,j])
            if len(produced)>=2:paths[f,g]=produced
    def evaluate(expr,x,visit):
        if type(expr)is int:return ids[expr]
        if expr[0]=="V":return x
        a=evaluate(expr[0],x,visit)
        if a is None:return None
        b=evaluate(expr[1],x,visit)
        if b is None:return None
        i,y=tape.get((a,b),(-1,None))
        if y is not None:visit.append(i)
        return y
    def profile(p):
        positive={};negative={}
        for x in range(len(c.id_key)):
            l=[];r=[];a=evaluate(p[0],x,l)
            if a is None:continue
            b=evaluate(p[1],x,r)
            if b is not None:(positive if a==b else negative)[x]=[x,a,b,l,r]
        return positive,negative
    counts=dict(earlier=len(issued),failures=len(failures),path_joins=links,
                spread_pairs=len(paths),visited=0,wrong_shape=0,too_long=0,
                ordinary=0,already_served=0,bindings=0,short_positives=0,
                not_nested=0,nested_scans=0,outer_clean=0,observed_objection=0,
                too_few_hits=0,no_alternative=0)
    pending={u["parent"]for u in ordinary["menu"]}
    fresh=[]
    for key in sorted(failures,key=lambda q:(failures[q][:2],q)):
        if key in issued:continue
        counts["visited"]+=1
        if key in pending:counts["ordinary"]+=1;continue
        if key in settled:counts["already_served"]+=1;continue
        terms=decode(key)
        if pat_vars(terms[0])|pat_vars(terms[1])!={0}or sum(map(_psize,terms))<=5:
            counts["wrong_shape"]+=1;continue
        if max(_psize(close(v,[[0,[0,["V",0]]]]))for v in terms)>11:
            counts["too_long"]+=1;continue
        age,slot,assignment,pair,answer,ground,side=failures[key]
        index,computed=tape[tuple(pair)];cause=evaluate(assignment[0],None,[])
        yes,no=profile(terms);counts["bindings"]+=len(c.id_key)
        exact(cause in no and age<t and answer==computed and index==no[cause][3+side][-1]
              and [close(e,assignment)for e in terms]==ground,"lost empirical objection")
        if len(yes)<2:counts["short_positives"]+=1;continue
        objections=[];direct=[]
        earlier=prior_heads.get(key)
        for h,img in enumerate(singles):
            negatives=sorted(no.keys()&img.keys())
            objections.append([negatives[0],img[negatives[0]]]if negatives else None)
            if len(img)<2 or negatives or h==earlier:continue
            direct.append(dict(head=h,count=len(img),distinct=list(img.values())[:2],
                               hits=[[x,img[x]]for x in sorted(yes.keys()&img.keys())]))
        nested=[]
        for (f,g),image in paths.items():
            counts["nested_scans"]+=1
            if objections[f]is None:counts["outer_clean"]+=1;continue
            if no.keys()&image.keys():counts["observed_objection"]+=1;continue
            vals=sorted(yes.keys()&image.keys())
            if len(vals)<2:counts["too_few_hits"]+=1;continue
            nested.append(dict(outer=f,inner=g,count=len(image),
                       hits=[[x,*image[x]]for x in vals],
                       outer_objection=objections[f],inner_objection=objections[g]))
        if not nested:counts["not_nested"]+=1;continue
        if not direct:counts["no_alternative"]+=1
        def order(q):
            seq=[q["head"]]if "head"in q else [q["outer"],q["inner"]]
            keybytes="/".join(["nest",str(c.cfg.seed),key,*map(str,seq)]).encode("ascii")
            return -len(q["hits"]),sha256(keybytes).digest(),seq
        direct.sort(key=order);nested.sort(key=order)
        fresh.append(dict(parent=key,terms=terms,challenge=[age,slot,index,cause],previous=earlier,
                          positives=list(yes.values()),contradictions=list(no.values()),
                          J=nested,C=direct))
        if len(fresh)==SLOTS:break
    return dict(period=t,counts=counts,menu=fresh)

def supplementary(docket,mode):
    out=[]
    for item in docket["menu"]:
        if not item[mode]:
            exact(mode=="C","unavailable joined attempt");continue
        winner=item[mode][0];terms=item["terms"]
        if mode=="J":
            terms=[close(w,[[winner["outer"],["V",0]]])for w in terms]
            h=winner["inner"]
        else:h=winner["head"]
        out.append(dict(lhs=terms[0],rhs=terms[1],nvars=1,status="EMPIRICALLY_REJECTED",
                        source="inquiry_contrast",support=len(winner["hits"]),
                        head=h,receipt=checksum(item)))
    return out

class NestedBook(ScopeBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("J","C")and start%4==0,"unknown nested policy")
        Notebook.__init__(self,"I",start,anchor)
        old=ScopeBook.restore(prior,prior["state"],start)
        exact(old.mode=="R" and not old.pending,"requires verified R")
        self.mode=mode;self.previous=canonical(prior);self.ignore=set(old.ignore)
        self.deferred=set(old.deferred);self.pending=set();self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed={};self.issued=set()
        self.past={x["parent"]:x["choices"]["R"]for p in prior["pages"]if p["period"]%4==0
                   for x in p["search"]["ranges"]["menu"]}
        exact(set(self.past)==self.tried,"previous one-step agenda")
        scan_pages(prior,self.failed)
        exact(set(self.failed)==self.ignore,"counterexample mismatch")
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)

    def begin(self,c,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1 and set(self.failed)==self.ignore,
              "not the proper review")
        view=SimpleNamespace(mode="A",ignore=self.ignore,deferred=self.deferred,notes=self.notes)
        plans,report=choose(c,t,view)
        if t%4==0:
            ordinary=ranges(c,t,self.failed,self.tried)
            solved={joint(ev["typed"]["parent_refuted"])for pg in c.formation.history()
                    for ev in pg["receipts"]if ev["source"]=="refutation_spec"}
            report["ranges"]=ordinary
            report["nested"]=ordered(c,t,self.failed,self.issued,self.past,solved,ordinary)
        entry=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                   plans=plans,search=report)
        self.active={**entry,"commitment":checksum(entry),"trials":[]}

    def schedule(self,t):
        exact(self.active is not None and t==self.active["period"]and t%4==0,"early assessment")
        report=self.active["search"]
        return offers(report["ranges"],"R")+supplementary(report["nested"],self.mode)

    def record(self,page):
        super().record(page)
        t=page["period"];rounds=page["search"].get("nested")
        exact((t%4==0)==(rounds is not None),"lost supplemental docket")
        if rounds is not None:
            exact(t==rounds["period"] and len(rounds["menu"])<=SLOTS,"supplementary schedule")
            for w in rounds["menu"]:
                k=w["parent"]
                exact(k in self.failed and k not in self.issued and w["challenge"][:2]==list(self.failed[k][:2]),
                      "changed challenge")
                self.issued.add(k)
            for w in page["search"]["ranges"]["menu"]:
                self.past[w["parent"]]=w["choices"]["R"]
