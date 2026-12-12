"""Detached evidence cut, no invented applications. No theorem or query supplied to learning."""
from collections import Counter,defaultdict
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,raw
from fkc065.ground import Ledger
from fkc070.bank import closed_values,closed_receipt
from fkc075.retrospective.lazy_sk import Machine,Bound
from .root import build,direct,directions,alternate,Limit

G="((19,(18,v0)),v1)==(v0,(5,v1))"
ROW="((19,(18,0)),v0)==(0,(5,v0))"
COLUMN="((19,(18,v0)),16)==(v0,(5,16))"
U="((19,v0),v1)==(5,(v0,v1))"
W="(5,((18,v0),v1))==(v0,(5,v1))"


class Missing(Exception):
    pass


def evaluate(t,env,ld,used):
    if type(t) is int:return ld.tools[t]
    if V.is_var(t):return env[t[1]]
    f=evaluate(t[0],env,ld,used);a=evaluate(t[1],env,ld,used)
    entry=ld.pairs.get((f,a))
    if entry is None or entry[1] is None:raise Missing
    used.add(entry[0]);return entry[1]


def actual(cp,period):
    need(cp["completed_periods"]==period,"state boundary changed")
    return Ledger({period:cp},[period])


def active(cp):
    return [raw(z) for k in ("active_red","active_bal") for z in cp["online_theory"][k]]


def rows(ld):
    """Independent join A: start from the function half and join every supported RHS."""
    i=ld.tools;f18,f19,f5=i[18],i[19],i[5]
    west={};east={};hits=[]
    for (f,x),(ord1,val) in ld.pairs.items():
        if val is None:continue
        if f==f18 and x!=i[0]:
            ord2,fv=ld.pairs.get((f19,val),(-1,None))
            if fv is not None:west[x]=(fv,ord1,ord2)
        if f==f5 and x!=i[16]:east[x]=(val,ord1)
    for x,(f,m,n) in west.items():
        for y,(jy,a) in east.items():
            b,r=ld.pairs.get((x,jy),(-1,None))
            if r is None or (f,y) in ld.pairs:continue
            hits.append((max(m,n,a,b),f,y,x,r,m,n,a,b))
    return sorted(hits),[len(west),len(east)]


def independent_rows(ld):
    """Independent join B: start at actual right-side outputs and invert the argument."""
    op={(f,a):(k,r) for k,(f,a,r) in enumerate(ld.rows) if r is not None}
    earlier={(f,a) for f,a,_ in ld.rows};pre=defaultdict(list);seen=[]
    for (f,a),(k,r) in op.items():
        if f==ld.tools[5] and a!=ld.tools[16]:pre[r].append((a,k))
    for (x,j),(b,r) in op.items():
        if x==ld.tools[0] or j not in pre or (ld.tools[18],x) not in op:continue
        m,c=op[ld.tools[18],x]
        if (ld.tools[19],c) not in op:continue
        n,f=op[ld.tools[19],c]
        for y,a in pre[j]:
            if (f,y) not in earlier:seen.append((max(m,n,a,b),f,y,x,r,m,n,a,b))
    return sorted(seen)


def bank_rows(ld,cap):
    ordered,dims=rows(ld);other=independent_rows(ld)
    need(ordered==other,"two exact ground joins disagree")
    roots={};by_value={}
    for row in ordered:
        f,y,x,r=row[1:5];need(by_value.setdefault((f,y),r)==r,"one raw prediction has conflicting outcomes")
        roots.setdefault((f,y),row)
    return list(roots.values())[:cap],{"nonliteral_left_and_right_dimensions":dims,"joint_assignments":len(ordered),
             "distinct_unattempted_roots":len(roots),"ordered_join_sha256":digest(ordered),"screened_roots":min(cap,len(roots))}


def certify_ground(ld,row,machine,closed,p):
    _,f,y,x,r,*idx=row;ids=ld.tools;lx,rx=V.parse_key(G);used=set();env={0:x,1:y}
    need((f,y) not in ld.pairs and tuple(evaluate(z,env,ld,used) for z in (*lx,rx))==(f,y,r)
         and used==set(idx),"unseen root or support mismatch")
    def sem(t,z):
        return machine.normal(t,z,p["semantic_fuel"])
    var=("V",0)
    test_envs=(env,{0:ids[0],1:y},{0:x,1:ids[16]})
    first=sem(lx,env);vals=[sem(rx,d) for d in test_envs]
    need(first==vals[0]==sem(var,{0:r}),"independent combinator application result differs")
    for d,v in zip(test_envs,vals,strict=True):
        need(sem(lx,d)==v,"one of the exact slice computations differs")
        lhs=L.norm(("A",("A",closed(ids[19]),("A",closed(ids[18]),closed(d[0]))),closed(d[1])))
        rhs=L.norm(("A",closed(d[0]),("A",closed(ids[5]),closed(d[1]))))
        need(v==lhs==rhs,"two ground normalizers disagree")
    receipts=[closed_receipt(ld,n,closed) for n in sorted(used)]
    need(closed(r)==vals[0] and L.norm(("A",closed(f),closed(y)))==closed(r),"prediction did not give the claimed exact return")
    state="DISTINCT"
    if closed(x)==closed(ids[0]) or closed(y)==closed(ids[16]):state="SLICE_INPUT_ALIAS"
    elif first in vals[1:]:state="SLICE_OUTPUT_ALIAS"
    return {"separation":state,"support":receipts,"result_order":["xy","old_row","old_column"],
            "result_digests":[digest(v) for v in vals]}


def focus(cp,index,p):
    ld=actual(cp,p["boundary"]);i=ld.tools;keys=set(index["proofs"])
    need(not index["extra_observations"] and p["focus"]==index["seed"]==54113 and len(i)==36 and
         index["proofs"][G]==[300,"expand","law_lgg"] and {ROW,COLUMN,U,W,G}<=keys and {G,U,W}<=set(active(cp)),
         "registered natural knowledge no longer present")
    data,den=bank_rows(ld,p["root_cap"]);closed=closed_values(cp);m=Machine(cp,i)
    cur=V.parse_key(G)
    need(m.normal(cur[0])==m.normal(cur[1]) and L.opens([V.J(t) for t in cur],L.tool_terms(cp,i)),"target S/K mismatch")
    # This proof inventory includes the P300 descendants: only G itself is withheld.
    g,tab,library=build(i,ld.rows,keys-{G})
    selected=next(v for v in directions(G,g,tab) if v.side==0)
    def profile(k):
        a,b=V.parse_key(k);return V.size(a),V.size(b),len(V.tvars(a)|V.tvars(b))
    base=profile(G);others=sorted(set(active(cp))-{G,ROW,COLUMN,U,W})
    sham=min(others,key=lambda k:(sum(abs(x-y) for x,y in zip(base,profile(k))),k))
    need(sham in keys and any(z.key==sham for z in library),"nonparticipant not available")
    den.update(earlier_distinct_keys=len(keys),other_rules_including_SK=len(keys)+1,directed_other_applications=len(library))
    rows_out=[];totals=Counter()
    for j,q in enumerate(data,1):
        latest,f,y,x,r,*_=q;target=((f,y),r)
        row={"ordinal":j,"last_support_row":latest,"target":[f,y,r],"x":x,"y":y}
        try:
            evidence=certify_ground(ld,q,m,closed,p);row["calculation"]=evidence
            if evidence["separation"]!="DISTINCT":row["status"]=evidence["separation"]
            else:
                ok=direct(selected,g,tab,target,p["solver_bound"],{0:x,1:y})
                row["G"]=ok
                alt=alternate(library,g,tab,target,p["solver_bound"]);row["without_G"]=alt
                if alt["status"]=="NO_ALTERNATIVE":
                    need(sham!=selected.key and sham in keys,"G absent after sham")
                    row["sham_keeps_direct_witness"]=True
                    row["status"]="UNIQUE_DIRECT_ROOT"
                else:row["status"]=alt["status"]
        except (Bound,Limit,RecursionError,AssertionError) as e:
            row.update(status="CENSORED",reason=type(e).__name__)
        totals[row["status"]]+=1;rows_out.append(row)
    return {"seed":index["seed"],"period":p["boundary"],"law":G,"scope":den,
            "nominal_control":sham,"control_profile":profile(sham),"G_profile":base,
            "counts":dict(totals),"candidates":rows_out}


def pilot_probe(cp,index,p):
    """One held-out positive *historically observed* edge, never a scientific prediction."""
    ld=actual(cp,p["boundary"]);ids=ld.tools;keys=set(index["proofs"])
    considered=0
    offers=[]
    for k in set(active(cp))&keys:
        a,b=V.parse_key(k);n=V.tvars(a)|V.tvars(b)
        if not V.is_app(a) or not 1<=len(n)<=2:continue
        offers.append((-len(n),V.size(a)+V.size(b),k))
    for _,_,k in sorted(offers)[:64]:
        a,b=V.parse_key(k);v=sorted(V.tvars(a)|V.tvars(b))
        for values in product(ids,repeat=len(v)):
            env=dict(zip(v,values));used=set()
            try:f,y,r=(evaluate(z,env,ld,used) for z in (*a,b))
            except Missing:continue
            seq,out=ld.pairs.get((f,y),(-1,None))
            if out!=r or seq in used:continue
            considered+=1
            held=[*ld.rows];held[seq]=(f,y,None)
            g,table,bank=build(ids,held,keys-{k})
            rule=next(d for d in directions(k,g,table) if d.side==0)
            try:
                proof=direct(rule,g,table,((f,y),r),p["solver_bound"],env)
            except (Limit,RecursionError):
                if considered>=2:return {"status":"CENSORED","tries":considered}
                continue
            old=alternate(bank,g,table,((f,y),r),p["solver_bound"])
            return {"status":"HELD_OUT_REAL_CONTROL","seed":index["seed"],"key":k,"target":[f,y,r],"with":proof,
                    "without":old,"removed_row":seq,"positive_support":sorted(used)}
    return {"status":"NO_CONTROL_ROOT","tries":considered}
