"""The actor's own rejected questions can trigger a search for their validity domain.
No new binding, solution or side channel enters this module. The notebook remembers the
inputs causing an attempt; proof and retention belong to the ordinary operating system.
"""
from hashlib import sha256
from types import SimpleNamespace
from .history import HistoryBook,choose
from .inquiry import Notebook,close
from .formation import canonical,checksum,exact,joint

SCHEME="self-restriction.1"
CAP=36

def decode(key):
    # Receive the immutable literal from the actual failed question, not a
    # new observational label or a relationship discovered by an assessor.
    def parse(s):
        def at(i):
            if s.startswith("v",i):
                j=i+1
                while j<len(s) and s[j].isdigit():j+=1
                return ["V",int(s[i+1:j])],j
            if s[i].isdigit():
                j=i+1
                while j<len(s)and s[j].isdigit():j+=1
                return int(s[i:j]),j
            exact(s[i]=="(","not a stored literal")
            a,m=at(i+1)
            exact(s[m]==",","application delimiter")
            b,n=at(m+1)
            exact(s[n]==")","application suffix")
            return [a,b],n+1
        term,i=at(0)
        exact(i==len(s),"literal suffix")
        return term
    out=[parse(z)for z in key.split("==")]
    exact(len(out)==2 and joint(out)==key,"not a canonical question")
    return out

def scan_pages(old,failed):
    chain=[]
    while old:
        chain.append(old)
        old=old.get("prior")
    for block in reversed(chain):
        for page in block["pages"]:remember(page,failed)

def remember(page,failed):
    for event in page["trials"]:
        if event["status"]!="COUNTEREXAMPLE":continue
        q=page["plans"][event["slot"]]
        failed.setdefault(q["proposal"],(page["period"],event["slot"],q["assignment"],
                         q["pair"],event["answer"],q["ground"],q["side"]))

def ranges(c,t,failed,done):
    from .core import _psize,pat_vars
    ids=c.online_theory.teids
    exact(t%4==0 and len(ids) in (36,37) and ids==c.actions[2:],"wrong review or foundation")
    tape={edge:(i,v) for i,(edge,v) in enumerate(c.app_cache.items())}
    positions={u:i for i,u in enumerate(ids)}
    maps=[{}for _ in ids]
    for (f,a),(i,y) in tape.items():
        if y is not None and f in positions:maps[positions[f]].setdefault(y,i)
    def lookup(e,n,path):
        if type(e)is int:return ids[e]
        if e[0]=="V":return n
        f=lookup(e[0],n,path)
        if f is None:return None
        x=lookup(e[1],n,path)
        if x is None:return None
        i,y=tape.get((f,x),(-1,None))
        if y is not None:path.append(i)
        return y
    size=len(c.id_key)
    def profile(expr):
        yes={};no={}
        for x in range(size):
            l=[];r=[]
            a=lookup(expr[0],x,l)
            if a is None:continue
            b=lookup(expr[1],x,r)
            if b is None:continue
            (yes if a==b else no)[x]=[x,a,b,l,r]
        return yes,no
    def rank(k,h):
        return sha256(f"range/{c.cfg.seed}/{k}/{h}".encode("ascii")).digest(),h
    counts=dict(rejected=len(failed),earlier_attempts=len(done),visited=0,
                other_arity=0,native_size=0,oversize=0,lookup_bindings=0,insufficient=0,
                no_matching_image=0,heads_examined=0,heads_contrary=0,heads_constant_or_unseen=0)
    docket=[]
    for k in sorted(failed,key=lambda x:(failed[x][:2],x)):
        if k in done:continue
        counts["visited"]+=1
        left,right=decode(k)
        if pat_vars(left)|pat_vars(right)!={0}:counts["other_arity"]+=1;continue
        if _psize(left)+_psize(right)<=5:counts["native_size"]+=1;continue
        # The size computation uses a variable application shape only, without
        # choosing a head. The cap already applies to the ordinary constructor.
        shape=[["V",0],["V",0]]
        if max(_psize(close(e,[shape])) for e in (left,right))>11:
            counts["oversize"]+=1;continue
        at,slot,assignment,pair,value,ground,j=failed[k]
        i,y=tape[tuple(pair)]
        x=lookup(assignment[0],None,[])
        exact(at<t and x is not None and value==y and
              [close(e,assignment)for e in (left,right)]==ground,"missing challenge")
        yes,no=profile((left,right))
        counts["lookup_bindings"]+=size
        exact(x in no and i==no[x][3+j][-1] and no[x][1+j]==value,"unwitnessed disagreement")
        if len(yes)<2:counts["insufficient"]+=1;continue
        legal=[];cover={}
        for f,image in enumerate(maps):
            counts["heads_examined"]+=1
            if len(image)<2:
                counts["heads_constant_or_unseen"]+=1;continue
            if no.keys()&image.keys():
                counts["heads_contrary"]+=1;continue
            positives=sorted(image.keys()&yes.keys())
            cover[f]=positives
            legal.append(f)
        best=max((len(cover[f])for f in legal),default=0)
        if best<2:counts["no_matching_image"]+=1;continue
        order=sorted(legal,key=lambda j:rank(k,j))
        guided=next(f for f in order if len(cover[f])==best)
        control=order[0]
        def record(f):
            image=maps[f]
            return dict(head=f,distinct_outputs=len(image),
                        separation=list(image.values())[:2],
                        joint=[[v,image[v]] for v in cover[f]])
        menu=[record(h) for h in order]
        item=dict(parent=k,terms=[left,right],challenge=[at,slot,i,x],
                  positives=list(yes.values()),contradictions=list(no.values()),
                  menu=menu,choices={"R":guided,"B":control})
        docket.append(item)
        if len(docket)==CAP:break
    return dict(period=t,counts=counts,menu=docket)

def offers(docket,mode):
    proposals=[]
    for u in docket["menu"]:
        l,r=u["terms"]
        proposals.append(dict(lhs=l,rhs=r,nvars=1,status="EMPIRICALLY_REJECTED",
                             source="inquiry_contrast",support=len(u["positives"]),
                             head=u["choices"][mode],receipt=checksum(u)))
    return proposals

class ScopeBook(HistoryBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("R","B")and start%4==0,"incorrect operating version")
        Notebook.__init__(self,"I",start,anchor)
        old=HistoryBook.restore(prior,prior["state"],start)
        exact(old.mode=="A"and not old.pending,"not an own-history endpoint")
        self.mode=mode;self.previous=canonical(prior);self.ignore=set(old.ignore)
        self.deferred=set(old.deferred);self.pending=set();self.notes=dict(old.notes)
        self.tried=set();self.failed={}
        scan_pages(prior,self.failed)
        exact(set(self.failed)==self.ignore,"unbacked refusal")
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)

    def begin(self,c,t):
        exact(self.active is None and self.skeletons is None and
              t==self.header["start"]+len(self.pages)+1 and set(self.failed)==self.ignore,
              "not the proper inner clock")
        view=SimpleNamespace(mode="A",ignore=self.ignore,deferred=self.deferred,notes=self.notes)
        plans,report=choose(c,t,view)
        if t%4==0:report["ranges"]=ranges(c,t,self.failed,self.tried)
        entry=dict(period=t,previous=self.tip,rows_before=len(c.app_cache),bank_before=len(c.id_key),
                   plans=plans,search=report)
        self.active={**entry,"commitment":checksum(entry),"trials":[]}

    def schedule(self,t):
        exact(self.active is not None and t==self.active["period"]and t%4==0,"off-cycle attempt")
        return offers(self.active["search"]["ranges"],self.mode)

    def record(self,page):
        super().record(page)
        t=page["period"];dates=page["search"].get("ranges")
        exact((dates is not None)==(t%4==0),"lost periodic record")
        if dates is not None:
            exact(dates["period"]==t and len(dates["menu"])<=CAP,"bad proposal clock")
            for w in dates["menu"]:
                k=w["parent"]
                exact(k in self.failed and k not in self.tried and w["challenge"][:2]==list(self.failed[k][:2]),
                      "lost or repeated trigger")
                self.tried.add(k)
        remember(page,self.failed)

def try_images(refutations,tools,limit,seen,joinable,test,checks,decisions):
    from .core import _orient_law,_eq_key_pair,_subst_pat_int,_psize,pat_has_primitive_ks
    # A failed claim is never an asserted premise. Only its literal supplies
    # a new test candidate. One call at most, including ordinary screening.
    log=[]
    for rc in refutations or ():
        if rc.get("source")!="inquiry_contrast":continue
        l,r=rc["lhs"],rc["rhs"];h=rc["head"]
        exact(0<=h<len(tools)and rc["nvars"]==1 and
              rc["status"]=="EMPIRICALLY_REJECTED" and _psize(l)+_psize(r)>5,
              "legacy collision or invalid image")
        item=dict(parent=joint((l,r)),receipt=rc["receipt"],head=h,candidate=None,screen=None)
        log.append(item)
        pair=_orient_law(*(_subst_pat_int(x,{0:[h,["V",0]]}) for x in (l,r)))
        if pair is None:
            item["status"]="NO_ORIENTATION";continue
        a,b,n=pair
        exact(n==1 and max(_psize(a),_psize(b))<=int(limit) and
              not any(pat_has_primitive_ks(x,tools)for x in (a,b)),"not an allowed scoped candidate")
        item["candidate"]=joint((a,b))
        if _eq_key_pair(a,b)in seen:item["status"]="SEEN";continue
        if joinable(a,b):item["status"]="JOINABLE";continue
        d0=decisions.copy();g0=checks.copy()
        v=test(a,b,n,"refutation_spec",{"parent_laws":[],"parent_refuted":[l,r],
             "parent_refuted_support":rc["support"],"spec_tool_idx":h,"empirical_receipt":rc["receipt"],
             **({"role_receipt":rc["receipt"]} if rc.get("replacement") else {})})
        gate=[k for k,x in checks.items() if x!=g0[k]]
        delta=[k for k,x in decisions.items() if x!=d0[k]]
        exact(len(gate)<=1 and len(delta)<=1 and bool(gate or delta) and v==(delta==["PROVED"]),
              "unlogged resolution")
        item["status"]=delta[0]if delta else "SCREENED"
        if gate:item["screen"]=gate[0]
    return log
