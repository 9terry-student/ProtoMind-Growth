"""Retrospective trajectory overlap; no new experiment, intervention or forecast."""
import sys,json,gzip,gc
from hashlib import sha256
from collections import Counter,defaultdict
from time import process_time,perf_counter
from resource import setrlimit,RLIMIT_AS,RLIMIT_CPU,getrusage,RUSAGE_SELF
from zipfile import ZipFile
from io import BytesIO
from ..source import ROOT,ARMS,schedule
from ..pack import restore,card,canon

def bank_key(x):
    return sha256(canon(x)).hexdigest()

def evidence(doc,coverage):
    cp=doc["state"];ids=[bank_key(k) for k in cp["id_key"]]
    assert len(ids)==len(set(ids))
    when={i:int(t)for t,(a,b,_,_)in doc["periods"].items()for i in range(a,b)}
    rows=cp["app_cache"];keys={}
    born={}
    for i,(f,x,y) in enumerate(rows):
        sig=ids[f],ids[x]
        assert sig not in keys
        keys[sig]=[i,when.get(i),None if y is None else ids[y]]
        if y is not None and y>=2 and cp["id_pair"][y]==[f,x]:born[y]=i
    first=min(p[0]for p in doc["periods"].values())
    base=min(p[2]for p in doc["periods"].values())
    assert all(i in born and born[i]>=first for i in range(base,len(ids)))
    before={k:i for i,k in enumerate(ids)}
    lookup={}
    for k in coverage:
        left,right=k.split("==")
        reverse=right+"=="+left
        proof=[];active=[]
        for page in cp["joint_review"]["pages"]:
            for j,e in enumerate(page["receipts"]):
                if e["child"] in (k,reverse):proof.append([page["period"],j,e["source"],e["child"]==k])
            for h,bucket in enumerate(page["held"][:2]):
                for target in (k,reverse):
                    if target in bucket:active.append([page["period"],h,target==k])
        lookup[k]=dict(certifications=proof,active=active)
    return dict(ids=ids,inverse=before,cache=keys,birth=born,when=when,rows=rows,base=base,first=first,proof=lookup)

def analyse(s):
    start=process_time();wall=perf_counter()
    c="confirmatory"
    g=json.loads((ROOT/"results"/"confirmatory_verification.json").read_bytes())
    assert g["complete"] and g["status"]=="PASSED"
    y=next(q for q in g["lineages"]if q["seed"]==s);d=y["outcome"]["details"]
    a=y["binding"];b=restore((ROOT/"results"/a["name"]).read_bytes(),{k:a[k]for k in ("bytes","sha256")},"raw",c,s,ARMS)
    assert card(b)==a["logical_zip"]
    texts={p["key"] for m in ("E","B")for p in d[m]["physical_roles"] if p["marginal"]}
    arms={}
    with ZipFile(BytesIO(b))as z:
        for m in ARMS:
            name=f"{s}/{m}.json.gz"
            data=z.read(name);assert sha256(data).hexdigest()==a["members"][name]
            doc=json.loads(gzip.decompress(data));del data
            assert doc["latest"]==y["terminal"][m]["state_digest"] and doc["arm"]==m
            arms[m]=evidence(doc,texts)
            del doc;gc.collect()
    assert len({(v["base"],v["first"])for v in arms.values()})==1
    old=arms["E"];base=old["base"]
    assert all(v["ids"][:base]==old["ids"][:base]and v["rows"][:v["first"]]==old["rows"][:old["first"]]for v in arms.values())
    output=[];fork=y["outcome"]["first_fork"]
    for m,o in (("E","B"),("B","E")):
        arm=arms[m];ids=arm["ids"]
        linked=defaultdict(list)
        for r in d[m]["physical_roles"]:
            if not r["marginal"]:continue
            for z in r["links"]:linked[z["row"]].append([r["t"],r["ordinal"],r["key"]])
        turned={q["row"]for q in fork["measured"][m]if q["strict"]and q["forecast"]!=q["alternative"]and q["forecast"]!=q["baseline"]}if fork else set()
        for r in d[m]["observed"]:
            i=r["row"]
            if not r["strict"] or (i not in linked and i not in turned):continue
            f,x,y0=arm["rows"][i];key=ids[f],ids[x];value=ids[y0]
            assert [f,x]==r["root"] and y0==r["answer"]and arm["when"][i]==r["t"]
            first=arm["birth"].get(y0)==i and y0>=base
            seen={}
            for u,ctrl in arms.items():
                call=ctrl["cache"].get(key)
                if call and call[2]is not None:assert call[2]==value
                w=ctrl["inverse"].get(value)
                seen[u]=dict(call=call,value_id=w,old=w is not None and w<base,
                             creation_row=ctrl["birth"].get(w))
            assert seen[m]["call"]==[i,r["t"],value]
            further=[]
            if first:
                for j in range(i+1,len(arm["rows"])):
                    op,arg,res=arm["rows"][j]
                    if y0 not in (op,arg):continue
                    new=res is not None and arm["birth"].get(res)==j and res>=base
                    further.append(dict(row=j,t=arm["when"][j],application=[op,arg,res],
                           new_return=new,also_in=[t for t in ARMS if res is not None and ids[res] in arms[t]["inverse"]]))
            output.append(dict(arm=m,period=r["t"],row=i,application=[f,x,y0],forecast=r[m],actual=r["actual"],
                         literal=r["key"],steered=i in turned,marginal=linked[i],created_at_call=first,
                         seen=seen,further_operand_rows=further))
    return dict(seed=s,source=a["sha256"],events=output,proofs={m:t["proof"]for m,t in arms.items()},
                resource=dict(cpu_s=process_time()-start,wall_s=perf_counter()-wall,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss))
if __name__=="__main__":
    setrlimit(RLIMIT_AS,(1000*1024**2,)*2)
    setrlimit(RLIMIT_CPU,(180,182))
    s=int(sys.argv[1]);v=analyse(s)
    with (ROOT/"retrospective"/f"trajectory-{s}.json").open("xb")as f:f.write(canon(v))
    print(s,len(v["events"]),v["resource"],flush=True)
