"""New measurement of the explanatory scope of prior knowledge, not a repeat of the graph assay."""
from collections import defaultdict,Counter
from itertools import combinations,product
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc054.run import checksum
from fkc077.retrospective.splits import enter
from fkc079 import index as previous
from fkc079.source import operational as anchor
from fkc079.graph import extract,exact_factor,display
from fkc079.observation import pack
from fkc079.retrospective.lifts import lift
from .source import PREVIOUS
from .schema import Archive


def assigned(p,s):
    c=p["cohort"];base=PREVIOUS.parent
    rule=base/"registry"/(c.upper()+".json");f=PREVIOUS/p["earlier_table"]
    need(checksum(rule)==p["entry_protocol_sha256"] and checksum(f)==p["earlier_table_sha256"],"changed scientific input")
    prior=json.loads(rule.read_bytes());doc=json.loads(f.read_bytes())
    need(doc["cohort"]==c and doc["plan"]==digest(prior) and prior["boundary"]+4==p["boundary"],"prior cohort")
    rec,=(r for r in doc["results"] if r["seed"]==s)
    need(rec["period"]==prior["boundary"] and rec["checkpoint"]==prior["source_sha256"][str(s)] and not rec["unknown_factors"],
         "wrong or ambiguous exposure")
    cp,h=anchor(prior,s)
    history=previous.read(prior,s)
    need(checksum(previous.path(prior,s))==p["prior_index_sha256"][str(s)],"unbound age record")
    return rec,cp["final_checkpoint"],history


def alternatives(r,book):
    """Only earlier, actually observed active spellings of the two fixed factor roles."""
    forms={pack(x):i for i,x in enumerate(r["forms"])}
    held={(i,j) for i,j,*_ in r["active"]};reps=defaultdict(set)
    for k,d,e in extract(book.held):
        z=exact_factor(book.a,d,e)
        need(z is not None,"unknown earlier spelling")
        i,j=(forms[t] for t in z)
        if (i,j) not in held:continue
        reps["D",i].add(d);reps["E",j].add(e)
    ordered={k:sorted(v,key=display) for k,v in reps.items()}
    need(len(ordered)==sum(len(v) for v in r["symbols"].values()) and
         all(V.T(r["symbols"][role][str(i)][0])==v[0] for (role,i),v in ordered.items()),"wrong registered spelling")
    return ordered


def distinct(a,pairs,one,two):
    for role in ("D","E"):
        l=V.T(pairs[one][role]);r=V.T(pairs[two][role])
        if a.symbol(l)==a.symbol(r):continue
        for i in a.order:
            x,y=a.probe(l,i),a.probe(r,i)
            if x is not None and y is not None and x!=y:return [role,i,digest(x),digest(y)]


def families(book,rows,field):
    groups=defaultdict(list)
    for pos,r in enumerate(rows):
        if not r["excluded"]:
            for k in r[field]:groups[k].append(pos)
    out=[]
    for k,idx in sorted(groups.items()):
        if len(idx)<2:continue
        proof=None
        for i,j in combinations(idx,2):
            w=distinct(book.a,rows,i,j)
            if w is not None:proof=[i,j,w];break
        out.append({"rule":k,"row_indices":idx,"first_distinction":proof})
    return out


def measure(p,s):
    rec,cp,history=assigned(p,s);book=Archive(p,cp,history)
    reps=alternatives(rec,book);cases=[];stats=Counter();unknown=[]
    for i,j,n,path,label,w in rec["rows"]:
        ds,es=reps["D",i],reps["E",j];d,e=ds[0],es[0];t=enter(d,e)
        if label!="IDENTITY":
            matches=book.checked(t,True)
            stats["negative" if label=="DIFFERENT" else "unresolved"]+=1
            if label=="DIFFERENT":
                need(not matches and not book.query(t,True),"a concrete negative matched a prior theorem")
            elif matches:unknown.append([i,j,matches])
            continue
        excluded=p["exclusion"]==[s,i,j];canonical=book.checked(t,True)
        prior=[k for k in canonical if k not in book.held]
        direct=[k for k in canonical if k in book.held]
        alias={}
        for u,v in product(ds,es):
            root=enter(u,v)
            for k in book.checked(root):
                alias.setdefault(k,{"D":V.J(u),"E":V.J(v),"substitution":dict(book.query(root,False))[k]})
        need(set(direct)<=set(alias),"canonical coverage lost")
        priority=book.priority(t)
        selected=[k for k in direct if all(x["exact"] and x["rule"]==k and x["path"]==[] for x in priority)]
        record={"pair":[i,j],"D":V.J(d),"E":V.J(e),"excluded":excluded,"motif":n>0,"constant_width":lift(pack(rec["forms"][j])),
                "active":direct,"prior_only_rules":prior,"all_spellings":alias,"spellings":len(ds)*len(es),
                "canonical_substitutions":dict(book.query(t,True)),"priority":priority,"same_selected":selected}
        cases.append(record)
    strata={k:families(book,cases,k) for k in ("active","all_spellings","same_selected")}
    return {"seed":s,"checkpoint":rec["checkpoint"],"period":rec["period"],"forecast_universe":rec["candidate_digest"],
            "fixed_positive_count":rec["truth"].get("IDENTITY",0),"controls":dict(stats),"matches_on_previously_unresolved":unknown,
            "cases":cases,"families":strata,"book":book.information()}
