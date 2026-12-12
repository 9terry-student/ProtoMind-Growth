"""Exploratory limits of the gap label. Separate the active actor from omniscient analysis.
Only the frozen operational G observations, never a new question or a training signal."""
import gzip,json,sys
from collections import Counter,defaultdict,deque
from functools import lru_cache
from hashlib import sha256
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from zipfile import ZipFile
from fkc045 import verify as V
from fkc046.run import blob
from fkc053.verify import raw,need
from fkc053 import lambda_check as L
from fkc070.bank import closed_values
from fkc083.reach import Closure
from fkc093.retrospective.diagnose import status
from ..archive import put_atomic
from ..source import ROOT


def all_forward(machine,term):
    seen={term:None};queue=deque([term])
    while queue:
        x=queue.popleft()
        for k,d,y in machine.next(x):
            if y in seen:continue
            if len(seen)>=4096 or V.size(y)>80:return None
            seen[y]=(x,k,d)
            queue.append(y)
    # A second implementation enumerates all applications, not just one normalization path.
    need(all(all(v in seen for _,_,_,v in machine.other.reductions(t))for t in seen),"not a closed set")
    return seen


def path(start,edges,t):
    steps=[]
    while t!=start:
        prev,k,d=edges[t];steps.append([k,list(d),V.J(t)]);t=prev
    return steps[::-1]


def inspect(z):
    s=z["seed"];c=z["cohort"];v=z["outcome"]["details"]["G"]
    home=ROOT/"results"
    original=home/z["binding"]["name"]
    need(sha256(original.read_bytes()).hexdigest()==z["binding"]["sha256"],"closed capsule")
    with ZipFile(original)as f:
        doc=json.loads(gzip.decompress(f.read(f"{s}/G.json.gz")))
    with ZipFile(home/f"FKC-094_{c}_{s}_reproof.zip")as f:
        b=f.read(f"{c}-replay/{s}/G.json")
        need(sha256(b).hexdigest()==z["replay_binding"]["G"]["summary"],"replay bindings")
        audit=json.loads(b)
    cp=doc["state"];names=cp["online_theory"]["teids"]
    meanings=L.tool_terms(cp,names)
    checks=closed_values(cp)
    table={(l,r):(i,y) for i,(l,r,y) in enumerate(cp["app_cache"])}
    decisions={x["row"]:x for x in audit["selection"]["execution"]}
    nodes=defaultdict(list)
    for q in v["trials"]:
        if q["gap"]:nodes[q["key"]].append(q)
    counts=Counter()
    @lru_cache(None)
    def theory(epoch):
        return Closure([raw(h) for h in audit["snapshots"][str(epoch)]["laws"]],4096,80)
    @lru_cache(None)
    def cached(term):
        if type(term)is int:return names[term],-1
        left=cached(term[0]);right=cached(term[1])
        if left is None or right is None:return None
        hit=table.get((left[0],right[0]))
        if hit is None or hit[1] is None:return None
        i,y=hit
        need(L.norm(("A",checks(left[0]),checks(right[0])))==checks(y),"invalid cache edge")
        return y,max(i,left[1],right[1])
    def reachable(machine,term,before,result):
        seen=all_forward(machine,term)
        if seen is None:return {"status":"UNKNOWN"}
        for candidate in seen:
            rc=cached(candidate)
            if rc and rc[1]<before:
                need(checks(rc[0])==checks(result),"alternative yields different prior answer")
                return {"status":"YES","route":path(term,seen,candidate),"returned":rc[0],"last":rc[1]}
        return {"status":"NO","closed":list(map(V.J,seen))}
    rows=[]
    for k,events in sorted(nodes.items()):
        one=events[0];time=one["period"];epoch=(time-1)//4-1
        truth=status(k,meanings);kind="unformed"
        entry=next((x for x in v["formations"] if x["key"]==k),None)
        if entry:kind="principal" if entry["principal"] else "other"
        if any(x["status"]=="COUNTEREXAMPLE"for x in events):need(truth!="TRUE","true universal with counterexample")
        if entry:need(truth!="FALSE","false certification")
        # Does the *open* assertion have a common reduct despite lacking the directed arrow?
        sides=V.parse_key(k);left=set(map(V.T,one["reach"]["closed_candidates"]))
        right=all_forward(theory(epoch),sides[1])
        join="UNKNOWN"if right is None else ("YES" if left.intersection(right) else "NO")
        if join=="YES":need(truth!="FALSE","open join for refutation")
        counts["distinct_"+truth]+=1
        counts["open_join_"+truth+"_"+join]+=1
        counts["state_"+truth+"_"+kind]+=1
        if any(x["status"]=="AGREEMENT"for x in events) and truth=="FALSE":counts["misleading_literal"]+=1
        detail=[]
        for x in events:
            i=x["row"];q=decisions[i]["plan"];t=x["period"]
            asked=V.T(q["ground"][q["side"]]);predicted=V.T(q["ground"][1-q["side"]])
            result=cp["app_cache"][i][2]
            alt=reachable(theory((t-1)//4-1),asked,x["before"],result)
            counts["root_cache_path_"+alt["status"]]+=1
            relation=None
            if x["status"]=="AGREEMENT":
                key=audit["query_ground"][str(((t+3)//4)*4)].get(str(i))
                if key is None:relation="NO_DECOMPOSED_GROUND"
                else:
                    observed=V.parse_key(key["key"])
                    if asked in observed and predicted in observed:relation="SAME"
                    elif asked in observed:relation="COMPARISON_CHANGED"
                    elif predicted in observed:relation="EXECUTED_CHANGED"
                    else:relation="BOTH_CHANGED"
                counts["matches_"+truth+"_"+kind+"_"+relation]+=1
            detail.append({"row":i,"period":t,"trial":x["status"],"ground_retention":relation,
                           "alt_cache_path":alt})
        rows.append({"formula":k,"truth":truth,"first_period":time,"admission":kind,"join":join,
                     "right_closure":None if right is None else list(map(V.J,right)),"records":detail})
    need(len(rows)==v["metrics"]["distinct_gap"],"dropped question")
    return {"seed":s,"counts":dict(counts),"questions":rows}


def run(c):
    tick=process_time();wall=perf_counter()
    v=json.loads((ROOT/"results"/(c+"_verification.json")).read_bytes())
    need(v["status"]=="PASSED" and v["complete"],"only analyze fully scored evidence with this tool")
    histories=[inspect(z)for z in v["lineages"]]
    summary=Counter()
    for h in histories:summary.update(h["counts"])
    rec={"cohort":c,"status":"UNREGISTERED_DIAGNOSIS_ONLY","lineages":histories,"counts":dict(summary),
         "CPU_s":process_time()-tick,"wall_s":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    out=ROOT/"retrospective"/(c+"_context.json")
    if not out.exists():put_atomic(out,blob(rec)+b"\n")
    else:need(json.loads(out.read_bytes())["lineages"]==histories,"comparison drift")
    print(c,dict(summary),rec["CPU_s"])
if __name__=="__main__":run(sys.argv[1])
