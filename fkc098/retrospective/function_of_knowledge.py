"""Exploratory only. Characterize a law formed in 92123; no data flow to the model."""
from collections import Counter,defaultdict,deque
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time
from zipfile import ZipFile
import json,sys
from fkc045 import verify as V
from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,raw
from fkc072.assay import replay_rewrite
from fkc083.reach import Closure
from fkc097.retrospective.content import label,place
from fkc076.retrospective.bounded_beta import Referee
from fkc098.archive import read,put_atomic
from fkc098.source import ROOT,plan_for
from fkc098.retrospective.values import Observations

def beta(term):
    # Use .full, never unary .run which instantiates every F-slot with a single argument.
    value=Referee(5000000).full(term)
    need(L.norm(term)==value,"normalization disagreement")
    return value

SEED=92123
C="(((22,v0),v1),v2)==(v0,(v1,v2))"
H="((22,13),(22,v0))==((22,v0),13)"
def schema(i):return f"({i},((22,v0),v1))==(v0,({i},v1))"
J=schema(13)
LAST="(13,((22,v0),13))==(13,(13,(22,v0)))"
W="(13,(13,(22,v0)))==(v0,(13,13))"

def family(view):
    cp=view.cp;ids=cp["online_theory"]["teids"];terms=L.tool_terms(cp,ids)
    I=("L",("B",0));X=("F",0)
    def normal(k):
        return [beta(L.lower(x,terms))for x in L.parse_eq(k)]
    def identity(k):
        x,y=normal(k)
        need(x==y,"not an open identity")
        return x
    identity(C)
    compose=("L",("L",("L",("A",("B",2),("A",("B",1),("B",0))))))
    need(terms[22]==compose,"not composition")
    suitable={}
    for tool,fn in enumerate(terms):
        explicit=beta(("A",fn,I))
        equation=beta(("A",fn,X))==beta(("A",X,explicit))
        a,b=normal(schema(tool))
        c,d=normal(f"((22,{tool}),(22,v0))==((22,v0),{tool})")
        need(equation==(a==b)==(c==d),"extensional equivalence failed")
        if equation:
            z=view.ids.get(digest(label(explicit)))
            if z is not None:need(view.close(z)==explicit,"wrong point")
            suitable[tool]={"callable":ids[tool],"point":z,"point_normal":explicit,"tool_birth":cp["id_period"][ids[tool]]}
    hist=cp["joint_review"]["pages"]
    events=[(page["period"],j,e)for page in hist for j,e in enumerate(page["receipts"])]
    first={}
    for t,j,e in events:first.setdefault(e["child"],(t,j,e))
    def precondition(k,cut):
        return [u for u,h in enumerate(hist[cut//4-1]["held"])if k in h]
    stages={p:{i:precondition(schema(i),p) for i in suitable if precondition(schema(i),p)}
            for p in (128,132,136,140,144)}
    ci=identity(H);eq=identity(J)
    prior_function=view.ids.get(digest(label(beta(("L",place(ci))))))
    argument=suitable[13]["point"];identity_id=view.ids[digest(label(I))]
    r,v=view.lookup[ids[13],identity_id]
    need(v==argument and r<view.doc["periods"]["129"][0] and view.verify(r)=="CHECKED","recorded E I")
    formula=dict(known_example=[r,ids[13],identity_id,v],E_normal=terms[13],C_normal=terms[22],H_normal=ci,
                 J_normal=eq,earlier_unary_or_final=prior_function,point_pair=cp["id_pair"][argument],
                 point_birth=cp["id_period"][argument])
    starts={schema(k):first[schema(k)][:2] for k in suitable if schema(k)in first}
    trace=dict(ordinary_code=C,composition=first[C],seed=SEED,properties=suitable,
               head_dates=starts,reducing_and_held=stages,content=formula)
    if H not in first:
        need(J not in first,"later law appeared independently")
        return trace
    h=first[H];j=first[J];w=first[LAST]
    need(first[C][0]<h[0]==j[0]<w[0]and h[1]<j[1] and j[2]["parents"][1]==C
         and j[2]["lane"]=="revision"and w[2]["parents"]==[H,J],"chain of participation")
    mid=first[j[2]["parents"][0]]
    need(mid[2]["parents"]==[H,C] and mid[0]==j[0] and h[1]<mid[1]<j[1],"first-step provenance")
    for _,_,e in [h,mid,j,w]:identity(e["child"])
    ground=[]
    for _,examples in h[2]["typed"]["threshold_roles"]:
        key,=examples
        def evaluate(term):
            if type(term)is int:return ids[term],None
            fi=evaluate(term[0])[0];ai=evaluate(term[1])[0]
            k,res=view.lookup[fi,ai]
            need(view.verify(k)=="CHECKED","uncertain premise")
            return res,k
        (x,i),(y,l)=[evaluate(t)for t in V.parse_key(key)]
        need(x==y and i!=l,"not a paired record")
        ground.append(dict(expression=key,value=x,rows=[i,l],periods=[view.period.get(i),view.period.get(l)],
                           committed=[view.directed.get(i),view.directed.get(l)]))
    descendants={}
    for target in (H,J,W):
        rows=[]
        for t,no,e in events:
            if target not in e["parents"]:continue
            k=e["child"];meaning=identity(k)
            rows.append(dict(period=t,ordinal=no,literal=k,parents=e["parents"],lane=e["lane"],source=e["source"],
                             first=first[k][:2]==(t,no),at_birth=precondition(k,t),terminal=precondition(k,144),
                             semantic_sha=digest(meaning)))
        descendants[target]=rows
    successor=first[W]
    need(successor[2]["parents"]==[LAST,J] and successor[2]["lane"]=="revision","unobserved change")
    identity(W)
    revised=[]
    prior={e["literal"] for e in descendants[W]}
    for t,no,e in events:
        if not prior.intersection(e["parents"]):continue
        identity(e["child"])
        revised.append(dict(t=t,ordinal=no,receipt=e,terminal=precondition(e["child"],144)))
    last=beta(("L",place(identity(LAST))))
    need(last==terms[6] and view.close(ids[6])==last,"incorrect interpretation of the later equation")
    trace.update(H=h,grounds=ground,intermediate=mid,J=j,joint_child=w,joint_meaning=[6,ids[6],cp["id_period"][ids[6]]],
                 joint_held=[precondition(LAST,t)for t in [140,144]],children=descendants,
                 successor=successor,successor_status={t:precondition(W,t)for t in [140,144]},revised=revised)
    return trace

def availability(view,audit):
    doc=view.doc;cp=view.cp;ids=cp["online_theory"]["teids"];limit=cp["config"]["online_rewrite_max_steps"]
    @lru_cache(None)
    def menu(t):
        return [raw(k)for k in audit["snapshots"][str(t//4-1)]["laws"]]
    @lru_cache(None)
    def mechanical(keys):
        return V.NF([V.parse_key(k)for k in keys],limit)
    @lru_cache(None)
    def system(keys):return Closure(list(keys),4096,80)
    def summarize(origin,keys,cut):
        def known(t):
            if type(t)is int:return (ids[t],[])
            a=known(t[0]);b=known(t[1])
            if not a or not b:return None
            h=view.lookup.get((a[0],b[0]))
            if h is None or h[0]>=cut or h[1]is None:return None
            return h[1],a[1]+b[1]+[h[0]]
        mech=mechanical(keys);out,_,_,steps=mech.path(origin)
        rec=known(out)if steps and V.size(out)<V.size(origin)else None
        if rec:need(all(view.verify(j)=="CHECKED" for j in rec[1]),"premise")
        return {"chosen":[[keys[i],path]for i,path,y in steps],"rewritten":V.J(out),"cached":rec}
    def possible(origin,keys,cut):
        formal=system(keys);states={origin:[]};todo=deque([origin]);example=None
        while todo:
            x=todo.popleft()
            for k,path,y in formal.next(x):
                if y in states:continue
                if V.size(y)>80 or len(states)>=4096:return dict(status="UNRESOLVED")
                states[y]=states[x]+[[k,path,V.J(y)]]
                todo.append(y)
                if V.size(y)>=V.size(origin):continue
                atoms=[]
                def past(z):
                    if type(z)is int:return ids[z]
                    a=past(z[0]);b=past(z[1]);h=view.lookup.get((a,b))
                    if h is None or h[0]>=cut or h[1]is None:return None
                    atoms.append(h[0]);return h[1]
                v=past(y)
                if v is not None and example is None:
                    need(all(view.verify(j)=="CHECKED" for j in atoms),"substitute evidence")
                    example=[states[y],atoms,v]
        need(all(all(w in states for *_,w in formal.other.reductions(z))for z in states),"incomplete bound")
        return dict(status="YES" if example else "NO",example=example,states=len(states))
    rows=[]
    for t,items in doc["feedback"].items():
        for h in items:
            a,b=h["fi"],h["ai"];row,value=view.lookup[a,b]
            epoch=(int(t)-1)//4*4;active=menu(epoch)
            rules=audit["snapshots"][str(h["snapshot_idx"])]
            if not any(active[z["law_idx"]]in (H,J)for z in h["trace"]):continue
            steps=replay_rewrite(h,rules)
            need(value==h["resolved_eid"] and view.verify(row)=="CHECKED","impermissible hit")
            old=tuple(menu(132));now=tuple(active);opened=V.T(h["orig"])
            current=summarize(opened,now,row)
            need([now[i] for i in steps]==[z[0]for z in current["chosen"]] and current["rewritten"]==h["rewritten"],
                 "normalizer mismatch")
            if h["resolution_kind"]=="cached_shortcut":need(current["cached"][0]==value,"not a shortcut")
            used=set(active[i]for i in steps).intersection([H,J])
            alt={};balanced=cp["joint_review"]["pages"][epoch//4-1]["held"][1]
            for key in sorted(used):
                reduced=tuple(r for r in now if r!=key);combined=reduced+tuple(balanced)
                alt[key]=dict(exact_without=summarize(opened,reduced,row),
                              any_shorter_reducing=possible(opened,reduced,row),
                              with_balanced=possible(opened,combined,row))
            rows.append(dict(period=int(t),row=row,mode=h["resolution_kind"],expression=h["orig"],value=value,
                             first_value=view.first[value],source=[a,b],current=current,
                             earlier_menu_same_cache=summarize(opened,old,row),removals=alt))
    return rows

def exam(home):
    cpu=process_time();wall=perf_counter();p=plan_for("confirmatory");docs,binding=read(p,home,SEED)
    output={};zipfile=home/f"FKC-098_confirmatory_{SEED}_reproof.zip"
    with ZipFile(zipfile)as z:
        report=json.loads(z.read(f"confirmatory-reports/{SEED}.json"))
        need(binding==report["binding"] and report["status"]=="PASSED","report")
        for m in "PDF":
            details=z.read(f"confirmatory-replay/{SEED}/{m}.json")
            need(sha256(details).hexdigest()==report["replay_binding"][m]["summary"],"different replay summary")
            v=Observations(p,docs[m])
            output[m]={**family(v),"online":availability(v,json.loads(details))}
    return dict(seed=SEED,binding=binding,reproof=sha256(zipfile.read_bytes()).hexdigest(),observations=output,
          limits="Exploratory extensional classification and local substitution checks, never fed into any candidate.",
          costs=dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss))

if __name__=="__main__":
    result=exam(Path(sys.argv[1]))
    put_atomic(ROOT/"retrospective"/"composition_92123.json",blob(result)+b"\n")
    for k,v in result["observations"].items():
        print(k,v["head_dates"],[(e["period"],e["row"],e["current"]["chosen"])for e in v["online"]])
    print(result["costs"])
