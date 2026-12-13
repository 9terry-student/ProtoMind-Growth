"""An opportunity for a late self-chosen name, not an external fact or prescription.

No provisional question, requested result or candidate menu comes from outside.
Desire for a name is evaluated *before* acting in the reconsideration period.
Only the ordinary DAG admission check can actually add a name.
"""
from .formation import canonical,checksum,exact
from .inquiry import Notebook,post
from .instrument import InstrumentBook
from .conditional import Tape
from .scope import decode

SCHEME="demand-name.1"

def docket(c,book,t):
    tr=Tape(c);cells=c.app_cache;leaves=c.actions
    exact(t%4==0 and book.fit["cut"]==t-4 and len(leaves)==38 and
          c.cfg.extract_mode=="compact_rel"and c.cfg.expand and t>len(c.cfg.tool_add_schedule),
          "not the late naming seam")
    rec=tr.recipes();charges={k:len(post(q))for k,q in rec.items()}
    direct={(l,r)for l in leaves for r in leaves}
    low=set(leaves)
    low.update(cells[k]for k in direct if cells.get(k)is not None)
    missing=len(direct-cells.keys())
    pool={};conflicts=0;search=0;openings=0;two_long=0
    # Only demands that correspond to previous fitted questions. Retain
    # both prediction contexts and provenance even in the blind arm.
    for i,case in enumerate(book.fit["cases"]):
        key=case["key"];trees=decode(key);model=case["models"][0]
        address,cell,_,tags,_=model["E"]
        if tags[0]==tags[1]or missing:continue
        other=model["B"][0]
        e=tr.images[address];b=tr.images[other]
        seen={row[0]for row in case["observed"]}
        seen.update(q["bridge"]["input"]for _,_,q,z in book.links.get(key,[]))
        for x in sorted((e.keys()&b.keys()&rec.keys())-seen):
            search+=1
            used=[[],[]];answers=[tr.value(tree,x,used[j])for j,tree in enumerate(trees)]
            if answers.count(None)!=1:continue
            h=answers.index(None);tree=trees[h]
            if type(tree)is int or tree[0]=="V":continue
            operands=[];pair=tuple(tr.value(q,x,operands)for q in tree)
            if None in pair or pair in cells or any(v not in rec for v in pair):continue
            openings+=1
            if low.intersection(pair):continue
            two_long+=1
            old=[]
            exact(tr.value(rec[x],None,old)==x and
                  tuple(tr.value(rec[u],None,old)for u in pair)==pair,"unbacked handle request")
            proof=sorted(set(old+operands+used[1-h]))
            if e[x][0]in proof or b[x][0]in proof:
                conflicts+=1;continue
            for j,num in enumerate(pair):
                if j and num==pair[0]:continue
                if (num not in c.discovered_set or not c.id_rel[num]or
                        charges[pair[1-j]]>7):continue
                line=[i,x,h,*pair,answers[1-h],j,charges[pair[1-j]],e[x][0],b[x][0],
                      tags[int(e[x][1]==cell)],proof]
                pool.setdefault(num,[]).append(line)
    scores=[]
    for v,lines in sorted(pool.items()):
        literals=len({z[0]for z in lines})
        distinct=len({(z[3],z[4])for z in lines})
        tie=checksum(["abbreviation",c.cfg.seed,t,v])
        scores.append([v,literals,distinct,tie,checksum(lines)])
    h=min(scores,key=lambda z:z[3])if scores else None
    q=min(scores,key=lambda z:(-z[1],-z[2],z[3]))if scores else None
    preferred=q if book.mode=="Q"else h
    nominee=preferred[0]if preferred else None
    return dict(period=t,before=len(cells),bank=len(c.id_key),current=len(leaves),direct_missing=missing,
                direct_size=len(low),questions=checksum(book.fit),exposures=search,openings=openings,
                blocked=two_long,conflicts=conflicts,menu=scores,Q=q,H=h,selected=nominee,
                reasons=pool.get(nominee,[]))

class DemandBook(InstrumentBook):
    def __init__(self,mode,start,anchor,prior):
        exact(mode in ("Q","H")and start%4==0,"unexpected demand boundary")
        Notebook.__init__(self,"I",start,anchor)
        old=InstrumentBook.restore(prior,prior["state"],start)
        exact(old.mode=="A"and not old.pending,"verified A boundary required")
        self.mode=mode;self.previous=canonical(prior);self.pending=set()
        self.ignore=set(old.ignore);self.deferred=set(old.deferred);self.notes=dict(old.notes)
        self.tried=set(old.tried);self.failed=dict(old.failed);self.past=dict(old.past)
        self.issued=set(old.issued);self.denied=dict(old.denied)
        self.links={k:list(v)for k,v in old.links.items()};self.tested=set(old.tested)
        self.fit=None;self.preparation=None;self.first=None
        self.header=dict(scheme=SCHEME,mode=mode,start=start,anchor=anchor,prior_seal=prior["seal"])
        self.tip=checksum(self.header)

    def begin(self,c,t):
        super().begin(c,t)
        if t==self.header["start"]+4:
            block=self.active
            block["search"]["naming"]=docket(c,self,t)
            block["commitment"]=checksum({k:v for k,v in block.items()if k not in ("commitment","trials")})

    def nominee(self,t):
        block=self.active
        exact(block["period"]==t,"stale offer")
        if t!=self.header["start"]+4:
            exact("naming"not in block["search"],"off-cycle name")
            return None
        exact(block["commitment"]==checksum({k:v for k,v in block.items()if k not in ("commitment","trials")}),
              "changed after action")
        return block["search"]["naming"]["selected"]
