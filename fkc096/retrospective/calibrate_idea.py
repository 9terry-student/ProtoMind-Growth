"""Exploratory only. Can observed agreements identify a useful argument class?
Never imports the simulator, never presents a proposition to a learner.
The agreement and nonagreement groups are measured before checking an open form.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from time import perf_counter,process_time
from resource import getrusage,RUSAGE_SELF
from pathlib import Path
from zipfile import ZipFile
import json,gzip,sys
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc046.run import blob
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc096.source import ROOT
from fkc096.archive import put_atomic

X=("V",0)
def examine(binding):
    s=binding["seeds"][0];m="N";file=ROOT/"results"/binding["name"]
    need(sha256(file.read_bytes()).hexdigest()==binding["sha256"],"original reset")
    with ZipFile(file)as z:
        ref=f"{s}/{m}.json.gz";raw=z.read(ref)
        need(sha256(raw).hexdigest()==binding["members"][ref],"missing member")
        cp=json.loads(gzip.decompress(raw))["state"]
    ids=cp["online_theory"]["teids"]
    tools=L.tool_terms(cp,ids)
    past={e["child"]for h in cp["joint_review"]["pages"] for e in h["receipts"]}
    family=Counter(e["source"]for h in cp["joint_review"]["pages"]for e in h["receipts"])
    observed={}
    for h in cp["inquiry"]["pages"]:
        z=h["search"];names=z["displayed"]
        for i,u,x,y,facts in z["objections"]:
            observed.setdefault(names[i],(h["period"],i,u,x,y))
    bank=range(len(cp["id_pair"]))
    table={(a,b):r for a,b,r in cp["app_cache"] if r is not None}
    by_head=defaultdict(dict);by_output=defaultdict(list)
    for (a,b),y in table.items():
        if a in ids:
            f=ids.index(a);by_head[(f,0)][b]=y;by_output[y].append(((f,0),b))
        if b in ids:
            f=ids.index(b);by_head[(f,1)][a]=y;by_output[y].append(((f,1),a))
    def eval_at(t,r):
        if type(t)is int:return ids[t]
        if V.is_var(t):return r
        return table.get((eval_at(t[0],r),eval_at(t[1],r)))
    def path(guard):
        (i,d),*rest=guard
        y=path(rest) if rest else X
        return (y,i)if d else (i,y)
    @lru_cache(maxsize=5000)
    def fast(t):
        a=L.lower(t,tools)
        return Referee(50000).run(a)
    def success(eq):
        x,y=map(fast,eq)
        if x!=y:return False
        if not L.opens(eq,tools):raise RuntimeError("open semantics disagreement")
        return True
    def variable(a):
        return a[0]=="F"or(a[0]=="L"and variable(a[1]))or(a[0]=="A"and(variable(a[1])or variable(a[2])))
    def cached(z):
        if type(z)is int:return ids[z]
        return table.get((cached(z[0]),cached(z[1])))
    totals=Counter();examples=[];all_support=[];groups=defaultdict(set)
    def add(k,key,n=1):totals[k]+=n;groups[k].add(key)
    for key,(t,i,u,x,y)in sorted(observed.items()):
        a,b=V.parse_key(key);ok={};bad=set()
        for r in bank:
            l=eval_at(a,r);q=eval_at(b,r)
            if l is None or q is None:continue
            if l==q:ok[r]=l
            else:bad.add(r)
        need(ids[u]in bad,"terminal objection lost")
        add("rejected",key)
        if not ok:continue
        add("with_confirming_input",key)
        if len(ok)<2:continue
        add("two_distinct_positive_arguments",key)
        if len(set(ok.values()))>1:add("two_distinct_positive_outputs",key)
        guide=defaultdict(dict)
        for val in ok:
            for part,r in by_output[val]:
                guide[part,][r]=val
                for part2,r2 in by_output[r]:
                    guide[part,part2][r2]=val
        for guard,good in guide.items():
            if len(set(good.values()))<2:continue
            label=f"arity{len(guard)}"
            add(label+"_repeated",key)
            denotation=by_head[guard[-1]]
            if len(guard)==2:
                denotation={r:by_head[guard[0]].get(v) for r,v in denotation.items()}
            if any(v in bad for v in denotation.values()):continue
            add(label+"_compatible",key)
            image=path(guard);eq=tuple(V.subst(z,{0:image}) for z in (a,b))
            if max(map(V.size,eq))>11:continue
            add(label+"_within_size",key)
            try:
                if not success(eq):continue
                meaning=fast(image)
                if not variable(meaning):continue
            except (Censored,AssertionError,RecursionError):
                add(label+"_not_assessed",key);continue
            add(label+"_agreement",key)
            candidate=V.key(*eq)
            if candidate in past or V.key(*eq[::-1])in past:continue
            add(label+"_unseen",key)
            prior_ops={fast((i,X))for i in range(len(ids))}
            simple=meaning in prior_ops or meaning==("F",0)
            if not simple:add(label+"_new_context",key)
            different=len(set(ok[v]for v in good.values()))>1
            if different:add(label+"_different_predictions",key)
            missing=[]
            for var in range(len(ids)):
                gs=[V.subst(q,{0:var})for q in eq]
                ans=list(map(cached,gs))
                if ans.count(None)!=1:continue
                item=gs[ans.index(None)]
                if type(item)is int or V.size(item)>9:continue
                pair=tuple(map(cached,item))
                if None in pair or pair in table:continue
                missing.append((var,pair,ans[1-ans.index(None)]))
            if missing:
                add(label+"_possible_query",key)
                if not simple:add(label+"_possible_nonsimple",key)
                if different:add(label+"_possible_different",key)
            examples.append([key,t,i,guard,candidate,list(good.items())[:3],different,len(missing),simple])
    return {"seed":s,"cases":dict(totals),"hypotheses":{k:len(v)for k,v in groups.items()},"samples":examples,
            "historical_spec":family["refutation_spec"],"ordinary_history":len(past)}
def run(cohort,dest):
    cpu=process_time();wall=perf_counter()
    groups=json.load(open(ROOT/"results"/(cohort+"_archive_receipts.json")))
    data=[]
    for b in groups:
        x=examine(b);data.append(x);print(x["seed"],x["cases"],flush=True)
    stat={"label":"Terminal observer-only assessment; no prospective scope or learned repair implied.",
          "cohort":cohort,"data":data,"CPU_s":process_time()-cpu,"wall_s":perf_counter()-wall,
          "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    put_atomic(dest/(cohort+"_opening.json"),blob(stat)+b"\n")
    print("done",stat["CPU_s"])
if __name__=="__main__":run(sys.argv[1],Path(sys.argv[2]))
