"""P308→P312 pilots only. Are there future blind application tests?"""
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
from hashlib import sha256
import json,gzip
from fkc053 import lambda_check as L
from fkc088.future import ROOT,plan_for,operational
from fkc088.index import read
from fkc045 import verify as V
from fkc047.observe import digest
from .grounding import close,fixed


def trace(cp,ids,grounded,roots):
    links={ids[i]:(1,i) for i in sorted(grounded)}
    initial=len(links)
    while True:
        added=0
        for f,a,r in cp["app_cache"]:
            if r is None or f not in links or a not in links:continue
            k=links[f][0]+links[a][0]
            if k<=128 and k<links.get(r,[129])[0]:
                links[r]=(k,(links[f][1],links[a][1]));added+=1
        if not added:break
    c=Counter();first=[]
    for i,(f,a,r) in enumerate(roots,len(cp["app_cache"])):
        if f not in links or a not in links:continue
        n=links[f][0]+links[a][0]
        c["available"]+=1;c["leaves_"+str(n)]+=1
        if r is not None:
            c["successful"]+=1;c["new_value"]+=int(r>=len(cp["id_key"]))
            if len(first)<3:first.append([i,f,a,r,n])
    return {"initial":initial,"reachable":len(links),"events":dict(c),"first":first}


def main():
    p=plan_for("pilot");res=ROOT/"results"
    cal=json.loads((res/"pilot_access.json").read_bytes())["results"]
    proof=json.loads((res/"pilot_archive_receipts.json").read_bytes())
    out=[]
    for q in cal:
        s=q["seed"];cp=operational(p,s)[0]["final_checkpoint"]
        archive,=(r for r in proof if [s]==r["seeds"])
        name=f"{s}/shared-P312.checkpoint.json.gz"
        with ZipFile(res/archive["name"]) as zp:buf=zp.read(name)
        assert sha256(buf).hexdigest()==archive["members"][name]
        final=json.loads(gzip.decompress(buf))["final_checkpoint"]
        cut=len(cp["app_cache"]);ids=q["tool_eids"]
        assert cp["app_cache"]==final["app_cache"][:cut]
        roots=final["app_cache"][cut:];n=len(ids)
        seen={(f,a) for f,a,v in cp["app_cache"]}
        newpairs=sum((f,a) not in seen for f in ids for a in ids)
        result={"seed":s,"pre":cut,"post_new":len(roots),"unseen_direct_pairs":newpairs}
        for role,keys in [("online",q["online"]),("active",q["active_red"]+q["balanced"]),("history",read(p,s)["proofs"])]:
            shape,counts=fixed(keys,n);values,refs,waves,fails=close(keys,n)
            true=L.tool_terms(cp,ids)
            assert all(v==true[k] for k,v in values.items())
            assert set(values)=={i for i in shape if type(i) is int}
            result[role]={**counts,"waves_semantic":waves,"censored":fails,"meanings_digest":digest(values)}
            if role=="active":
                result["active_sources"]=[[i,*refs[i][:4],list(map(V.fmt,refs[i][4]))] for i in sorted(values)]
                first={k for k in values if refs[k][0]==1}
                for label,family in [("direct",first),("decoded",values),("all",set(range(n)))]:
                    result["coverage_"+label]=trace(cp,ids,family,roots)
        out.append(result)
        print(s,result["post_new"],result["unseen_direct_pairs"],[(k,result[k]["named"]) for k in ["online","active","history"]],result["active"]["waves_semantic"],flush=True)
        for who in ["direct","decoded","all"]:print(who,result["coverage_"+who],flush=True)
    f=res/"pilot_only_grounding.json"
    with f.open("x") as stream:json.dump(out,stream,sort_keys=True,separators=(",",":"))
if __name__=="__main__":main()
