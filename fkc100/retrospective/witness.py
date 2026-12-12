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
    """Link a new certificate to its causal input rows and exact subsequent dispositions.

    Counting the observed image of an operation is a measure of coverage, not
    a claim that the actor consulted a mathematical oracle or found a law.
    """
    t=scope["t"];term=scope["child"];before=a["periods"][str(t)][0]
    page=next(x for x in cp["inquiry"]["pages"]if x["period"]==t)
    dossier,= [u for u in page["search"]["ranges"]["menu"] if u["parent"]==scope["parent"]]
    queue={x["head"]:x for x in dossier["menu"]};chosen=scope["head"]
    have=queue[chosen]
    pairs={x:(y,l,r)for x,y,z,l,r in dossier["positives"]if y==z}
    bindings={x:r for x,r in have["joint"]};ex=set(scope["explicit_in_image"])
    root=[v for v in dossier["contradictions"] if v[0]==dossier["challenge"][-1]]
    need(len(root)==1 and all(i<before for i in root[0][3]+root[0][4]),"late rejection")
    ids=[]
    for x,i in sorted(bindings.items()):
        y,l,r=pairs[x];values=cp["app_cache"][i]
        need(all(a<before for a in l+r+[i]) and values[2]==x,"image trace cut")
        ids.append(dict(x=x,head_row=i,head_input=values[1],answer=y,left=l,right=r,deliberate=x in ex))
    changed=[];withheld=[];simultaneous=[];joint=[]
    for review in cp["joint_review"]["pages"]:
        j=review["period"]
        if j<t:continue
        for z in review["changes"]:
            if z[1]==term:changed.append([j,*z])
        for i,e in enumerate(review["receipts"]):
            if term in e["parents"]:
                joint.append([j,i,e["child"],e["parents"],e["source"]])
                if j==t:simultaneous.append(i)
        for i,u in enumerate(review["assessment"]):
            if term==u["target"]:withheld.append([j,i,u["action"]])
    ids_by_head={h:len(k["joint"])for h,k in queue.items()}
    most_seen=max(z["distinct_outputs"]for z in queue.values())
    widest=[h for h,z in queue.items()if z["distinct_outputs"]==most_seen]
    return dict(challenge=dossier["challenge"],negative=root[0],signed=ids,
                ordinary_formal_status_at_fork=scope["fork_verifier"],
                widest=widest,chosen_widest=chosen in widest,coverage=ids_by_head,
                equal_best=[h for h,z in ids_by_head.items()if z==max(ids_by_head.values())],
                changed=changed,assessed=withheld,same_review_joint=simultaneous,all_direct_roles=joint,
                later_active_uses=scope.get("continuous_applications",[]))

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
        if res["status"]=="NORMAL":
            key=res["callable_key"]
            i=cp["id_key"].index(key)if key in cp["id_key"]else None
            res.update(id=i,at_fork=i is not None and i<old,
                       by_selection=i is not None and i<a["periods"][str(t)][2],
                       by_review=i is not None and i<a["periods"][str(t)][3],
                       named=i in cp["online_theory"]["teids"])
        records.append(dict(arm=arm,t=t,k=k,scope=q["parent"],observations=q["answers"],
                            behavior=res,prior_active_join=joins,trace=trace(q,a,cp)))
    return dict(records=records,keys={digest(q):i for i,q in enumerate(cp["id_key"])},old=old,first=ev)

def line(r):
    histories={m:study(r,m)for m in ("A","B","R")};results=[]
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
