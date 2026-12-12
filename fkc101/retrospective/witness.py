"""Optional post-verdict functional interpretation; never an operational input or primary endpoint."""
from collections import Counter,deque
from functools import lru_cache
from pathlib import Path
import gzip,json
from zipfile import ZipFile
from hashlib import sha256
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc047.observe import digest
from fkc070.bank import closed_values
from fkc076.retrospective.bounded_beta import Censored,Referee
from fkc083.reach import Closure
from fkc097.retrospective.content import place,label
from ..source import ROOT
from ..score import historical_first,shape

def close_in(previous,key):
    machine=Closure(previous,4096,80)
    def closure(x):
        reached={x};stack=deque([x])
        while stack:
            t=stack.popleft()
            for op,path,h in machine.next(t):
                if h in reached:continue
                if len(reached)>=4096 or V.size(h)>80:return None
                reached.add(h);stack.append(h)
        need(all(all(y in reached for _,_,_,y in machine.other.reductions(x)) for x in reached),
             "open contextual prefix")
        return reached
    a,b=(closure(x) for x in V.parse_key(key))
    if a is None or b is None:return {"status":"UNKNOWN"}
    shared=sorted(a&b,key=V.skey)
    return dict(status="YES"if shared else "NO",
                left=[V.J(x)for x in sorted(a,key=V.skey)],right=[V.J(x)for x in sorted(b,key=V.skey)],
                witness=V.J(shared[0])if shared else None)

def upper(cp,k):
    tools=L.tool_terms(cp,cp["online_theory"]["teids"])
    def known(x):
        v=Referee(5_000_000).full(x)
        need(v==L.norm(x),"cross-interpreter disagreement")
        return v
    def free(x):return x[0]=="F"or x[0]=="L"and free(x[1])or x[0]=="A"and(free(x[1])or free(x[2]))
    try:
        a,b=[known(L.lower(V.J(x),tools))for x in V.parse_key(k)]
        need(a==b,"not a theorem")
        y=known(("L",place(a)))
        need(known(("A",y,("F",0)))==a,"unbound abstraction")
        return {"status":"NORMAL","callable_key":label(y),"ignores_argument":not free(a)}
    except (Censored,AssertionError,RecursionError)as e:
        if isinstance(e,AssertionError)and str(e)!="independent lambda bound reached":raise
        return {"status":"UNKNOWN","reason":type(e).__name__}

def trace(scope,a,cp):
    """Actual role-ordered joins and signed counterexamples, not a new relationship graph."""
    t=scope["t"];term=scope["child"];before=a["periods"][str(t)][0]
    page=next(x for x in cp["inquiry"]["pages"]if x["period"]==t)
    docket=page["search"]["nested"]["menu"][scope["slot"]]
    need(docket["parent"]==scope["root"]and digest(docket)==scope["outcome"]["receipt"],"slot")
    mode=a["arm"];selected=docket[mode][0]
    need(mode in ("J","C")and (mode=="C"or
        (scope["outer"],scope["head"])==(selected["outer"],selected["inner"])),"wrong candidate")
    support={u[0]:u for u in docket["positives"]}
    rows=[]
    for x,*role in selected["hits"]:
        a0,b0,c0,left,right=support[x]
        need(a0==x and b0==c0 and all(i<before for i in left+right+role)and
             cp["app_cache"][role[-1]][2]==x,"support cut")
        rows.append(dict(output=x,role=role,answer=c0,left=left,right=right))
    original,=[v for v in docket["contradictions"]if v[0]==docket["challenge"][-1]]
    need(all(i<before for i in original[3]+original[4]),"late challenge")
    changes=[];assessments=[];direct=[]
    for pg in cp["joint_review"]["pages"]:
        j=pg["period"]
        if j<t:continue
        changes.extend([j,*w]for w in pg["changes"]if w[1]==term)
        assessments.extend([j,i,w["action"]]for i,w in enumerate(pg["assessment"]) if w["target"]==term)
        direct.extend([j,i,w["child"],w["parents"],w["source"]]for i,w in enumerate(pg["receipts"]) if term in w["parents"])
    return dict(challenge=docket["challenge"],original=original,selection=selected,
                alternatives=[len(docket[u])for u in ("J","C")],support=rows,
                negative_constituent=scope["negative"] if mode=="J" else [],
                changed=changes,assessed=assessments,direct_roles=direct,
                later_active_uses=scope.get("continuous_applications",[]))

def mark(res,cp,old,a,t):
    if res["status"]!="NORMAL":return res
    key=res["callable_key"];i=cp["id_key"].index(key) if key in cp["id_key"] else None
    res.update(id=i,at_fork=i is not None and i<old,
               by_selection=i is not None and i<a["periods"][str(t)][2],
               by_review=i is not None and i<a["periods"][str(t)][3],named=i in cp["online_theory"]["teids"])
    return res

def study(r,arm):
    s=r["seed"];folder=ROOT/"results";name=f"{s}/{arm}.json.gz";stamp=r["binding"]
    with ZipFile(folder/stamp["name"])as z:body=z.read(name)
    need(sha256(body).hexdigest()==stamp["members"][name],"changed observations")
    a=json.loads(gzip.decompress(body));cp=a["state"]
    need(a["latest"]==r["terminal"][arm]["state_digest"],"unverified panel")
    begin=min(map(int,a["periods"]))-1;old=a["periods"][str(begin+1)][2]
    ev,events=historical_first(cp);records=[]
    for q in r["outcome"]["details"][arm]["offers"]:
        if not q["first"]:continue
        t=q["t"];k=q["child"];res=upper(cp,k)
        prev=cp["joint_review"]["pages"][t//4-2]
        need(prev["period"]==t-4 and ev[k]==(t,q["ordinal"]),"out-of-order scope")
        joins=close_in(prev["held"][0]+prev["held"][1],k)
        arg=(q["head"],("V",0))
        if arm=="J":arg=(q["outer"],arg)
        operation=mark(upper(cp,V.key(arg,arg)),cp,old,a,t)
        res=mark(res,cp,old,a,t)
        records.append(dict(arm=arm,t=t,k=k,scope=q["root"],observations=q["answers"],
                            operation=operation,behavior=res,prior_active_join=joins,trace=trace(q,a,cp)))
    return dict(records=records,keys={digest(q):i for i,q in enumerate(cp["id_key"])},old=old,first=ev)

def line(r):
    histories={m:study(r,m)for m in ("J","C","R")};results=[]
    for m,c in histories.items():
        for item in c["records"]:
            item["forms"]={n:[h["first"][k] for k in shape(item["k"]) if k in h["first"]]
                          for n,h in histories.items()}
            if item["behavior"]["status"]=="NORMAL":
                tag=digest(item["behavior"]["callable_key"])
                item["bank"]={n:h["keys"].get(tag)for n,h in histories.items()}
            results.append(item)
    return {"seed":r["seed"],"profile":results}

if __name__=="__main__":
    tic=process_time();w=perf_counter()
    group=json.loads((ROOT/"results/confirmatory_verification.json").read_bytes())
    need(group["status"]=="PASSED"and group["complete"],"not a complete decision")
    findings=[line(r)for r in group["lineages"]]
    print(json.dumps(dict(analysis="Exploratory only",records=findings,cpu_s=process_time()-tic,
                          wall_s=perf_counter()-w,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss),
                     separators=(",",":"),sort_keys=True))
