"""Qualified responses of an isolated operational candidate.

The old actor commissions experiments on two provisional output roles. At
one scheduled review, let the actor ask if either *fallible* replacement,
rather than the failed reference itself, holds on an observed image.
This module has no access to an evaluator, lookup oracle or future event.
"""
import json
from collections import Counter,defaultdict
from .formation import canonical,checksum,exact,joint
from .inquiry import Notebook,close
from .conditional import Tape
from .scope import decode
from .commission import CommissionBook,direct,ROLES,GOOD
from .responses import tie

SCHEME="qualified-responses.1"
BOUND=24

def paid(pages,trace):
    """Index the learner's own earlier probes paired with a measured test."""
    requests={};links={}
    for p in pages:
        for q,e in zip(p["plans"],p["trials"],strict=True):
            if "probe"in q and e["status"]=="PROBE_OBSERVATION":
                a=q["probe"];i=trace.rows[tuple(q["pair"])]
                requests[a["link"],a["role"]]=[p["period"],e["slot"],i]
            if "test"not in q or e["status"]not in GOOD:continue
            a=q["test"];r=trace.rows[tuple(q["pair"])]
            for z in ROLES:
                x=requests.get((a["link"],z))
                if not x:continue
                exact(x[0]<p["period"]and x[2]<r,"unsecured prediction")
                links[q["proposal"],q["conditional"]["value"],z,x[2],r]=[
                    *x,p["period"],e["slot"],r,a["link"]]
    return links

def shared(m,trace,lookup,paid_rows):
    """Collect only real observations. Missing answers are not negatives.

    Positive credit requires the same target, reference, and both alternative
    applications. A contradiction independently vetoes each particular role,
    including outside that common contest or where B is unavailable.
    """
    terms=decode(m["key"]);s=m["side"];a,b=terms[s],terms[1-s]
    source={z:lookup[m[z]["address"]]for z in ROLES}
    cases=[];missing=0
    for x in sorted(source["H"].keys()|source["C"].keys()):
        aa=[];bb=[];y=trace.value(a,x,aa)
        if y is None or not aa:missing+=1;continue
        ref=trace.value(b,x,bb)
        seen={};records=[]
        for z in ROLES:
            if x not in source[z]:continue
            r,ret=source[z][x]
            ticket=paid_rows.get((m["key"],x,z,r,aa[-1]))
            seen[z]=[r,ret,ticket]
            records.append(r)
        match=(ref is not None and len(set(records))==2 and
               not set(records).intersection(aa+bb))
        cases.append(dict(x=x,y=y,reference=ref,target_rows=aa,ref_rows=bb,
                       observations=seen,common=match,training=x in m["domain"]))
    return cases,missing

def docket(seed,item,z,m,images,ids):
    from .core import _psize,pat_has_primitive_ks,pat_vars
    a=decode(m["key"])[m["side"]];h=m[z]["expression"]
    selected=joint([a,h]);bad=[];good={};fix=[]
    for u in item["cases"]:
        if z not in u["observations"]:continue
        x=u["x"];r,y,_=u["observations"][z]
        if y!=u["y"]:bad.append(x)
        elif u["common"]:
            good[x]=u["y"]
            if y!=u["reference"]:fix.append(x)
    pin=dict(key=m["key"],side=m["side"],role=z,previous=item["previous"],
             model=item["model"],address=m[z]["address"],terms=[a,h],claim=selected,
             support=sorted(good),corrections=fix,negative=bad,case_hash=checksum(item["cases"]),
             menu=[],chosen=None)
    def stop(why):return dict(pin,status=why)
    if a==h or selected in (m["key"],joint(decode(m["key"])[::-1])):return stop("DUPLICATE")
    if (pat_vars(a)|pat_vars(h))!={0}:return stop("ARITY")
    if _psize(a)+_psize(h)<=5:return stop("OUTSIDE_CONSTRUCTOR")
    if max(_psize(close(term,[[0,["V",0]]]))for term in (a,h))>11:return stop("STRUCTURAL_CAP")
    if any(pat_has_primitive_ks(v,ids)for v in (a,h)):return stop("PRIMITIVE")
    if not bad:return stop("NO_CONTRADICTION")
    if not fix:return stop("NO_CORRECTION")
    if len(good)<2:return stop("NO_SECOND_INPUT")
    options=[]
    for tool,image in enumerate(images):
        contrary=sorted(image.keys()&set(bad))
        plus=sorted(image.keys()&good.keys())
        repaired=sorted(image.keys()&set(fix))
        span=len({good[x]for x in plus})
        legal=bool(not contrary and repaired and len(plus)>=2 and ids[tool]>=2)
        pin["menu"].append([tool,len(contrary),len(plus),len(repaired),span,legal])
        if not legal:continue
        order=tie("scope-replacement",seed,m["key"],tool)
        options.append(((-span,-len(repaired),-len(plus),order,tool),dict(head=tool,
            images=[[x,*image[x]]for x in plus],corrected=repaired,distinct=span,order=order)))
    if not options:return stop("NO_SUPPORTED_IMAGE")
    pin["chosen"]=min(options)[1]
    return stop("PROPOSED")

def build(c,book,t):
    trace=Tape(c);seed=c.cfg.seed
    exact(t%4==0 and c.completed_periods+1==t and len(book.pages)==3,"not a qualification review")
    old={m["key"]:m for m in book.origin_survey["models"]}
    selected=[]
    for m in book.old["models"]:
        k=m["key"];prev=old.get(k)
        if not prev or prev["side"]!=m["side"]or any(
              m[z]["address"]!=prev[z]["address"]for z in ROLES):continue
        if prev["exact"]<=prev["blind"]or m["exact"]<=m["blind"]:continue
        selected.append((tie("role-issue",seed,t,k),k,m))
    selected.sort(key=lambda z:z[:2])
    wanted={m[z]["address"]for _,_,m in selected[:BOUND]for z in ROLES}
    lookup=defaultdict(dict)
    positions={k:i for i,k in enumerate(trace.ids)}
    images=[{}for _ in positions]
    for (f,x),y in trace.values.items():
        if y is None:continue
        ri=trace.rows[f,x]
        if f in positions:images[positions[f]].setdefault(y,[x,ri])
        if f*2 in wanted:lookup[f*2][x]=(ri,y)
        if x*2+1 in wanted:lookup[x*2+1][f]=(ri,y)
    pages=book.paid_origin+[json.loads(x)for x in book.pages]
    paid_rows=paid(pages,trace)
    lists=[];counts=Counter()
    for order,k,m in selected[:BOUND]:
        cases,n=shared(m,trace,lookup,paid_rows)
        entry=dict(key=k,previous=checksum(old[k]),model=checksum(m),order=order,
                   cases=cases,missing_target=n)
        cards=[]
        for z in sorted(ROLES,key=lambda r:tie("role-order",seed,t,k,m[r]["address"])):
            card=docket(seed,entry,z,m,images,trace.ids)
            counts[card["status"]]+=1;cards.append(card)
        entry["cards"]=cards
        lists.append(entry)
    return dict(period=t,boundary=len(trace.values),origin=checksum(book.origin_survey),
            survey=checksum(book.old),carried=len(selected),issues=lists,counts=dict(counts))

class QualifiedBook(CommissionBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode=="Z"and start%4==0,"wrong qualification entry")
        Notebook.__init__(self,"I",start,anchor)
        old=CommissionBook.restore(prior,prior["state"],start)
        exact(old.mode=="U"and not old.pending and old.old["cut"]==start-4,"missing own survey")
        self.mode=mode;self.previous=canonical(prior);self.pending=set()
        self.ignore=set(old.ignore);self.deferred=set(old.deferred);self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed=dict(old.failed);self.past=dict(old.past)
        self.issued=set(old.issued);self.denied=dict(old.denied)
        self.links={k:list(v)for k,v in old.links.items()};self.tested=set(old.tested)
        self.fit=None;self.preparation=None;self.first=None;self.old=old.old
        self.origin_survey=old.old
        self.paid_origin=prior["pages"][-4:-1]
        self.recent=[d for p in prior["pages"][-4:]for d in direct(p)]
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)

    def begin(self,c,t):
        super().begin(c,t)
        if t==self.header["start"]+4:
            self.active["search"]["qualification"]=build(c,self,t)
            self.active["commitment"]=checksum({k:v for k,v in self.active.items()if k not in ("commitment","trials")})

    def schedule(self,t):
        out=super().schedule(t)
        if t!=self.header["start"]+4:return out
        for entry in self.active["search"]["qualification"]["issues"]:
            for card in entry["cards"]:
                if card["status"]!="PROPOSED":continue
                a,h=card["terms"]
                out.append(dict(lhs=a,rhs=h,nvars=1,status="EMPIRICALLY_REJECTED",
                    source="inquiry_contrast",support=len(card["support"]),
                    head=card["chosen"]["head"],receipt=checksum(card),replacement=True))
        return out
