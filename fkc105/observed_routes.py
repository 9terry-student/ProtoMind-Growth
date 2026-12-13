"""Descriptive only: request survival and reuse of previously available vocabulary.

Read sealed, already assessed observations alone. Do not simulate an alternate
learner or execute any new application. Neither actor nor official grade uses this.
"""
import json, gzip, sys, resource, time, gc
from io import BytesIO
from collections import Counter
from hashlib import sha256
from zipfile import ZipFile

def freeze(x):
    return (json.dumps(x,separators=(",",":"),sort_keys=True)+"\n").encode()

def join(rows,leaves):
    """Any reached recipe is a recombination of *recorded* successes only."""
    routes={v:(1,())for v in leaves}
    for price in (3,5,7,9):
        pending={}
        for i,(a,b,v)in enumerate(rows):
            if v is None or v in routes or a not in routes or b not in routes:continue
            p,x=routes[a];q,y=routes[b]
            if p+q+1==price:pending.setdefault(v,(price,x+y+(i,)))
        routes.update(pending)
    return routes

def stale(p,doc,detail):
    """Split physically enabled needs into input, context and scheduling losses."""
    from fkc045 import verify as V
    cp=doc["state"];original=p["boundary"];name=p["naming_clock"]
    leaves=cp["actions"];rows=cp["app_cache"];idx={(a,b):i for i,(a,b,v)in enumerate(rows)}
    pages={z["period"]:z for z in cp["inquiry"]["pages"]if z["period"]>original}
    offer=pages[name]["search"]["naming"]
    survey=detail["naming"]["ordinary_exposure"]
    table=pages[original+1]["search"]["instrument"]["review"]["cases"]
    reasons=offer["reasons"]
    assert sha256(freeze(offer["reasons"]).rstrip(b"\n")).hexdigest()==detail["naming"]["reasons_digest"]
    result={"raw_reasons":len(reasons),"distinct_roots":len({tuple(z[3:5])for z in reasons}),
            "question_count":len({z[0]for z in reasons}),"window":[]}
    if len(leaves)==38:return result
    assert len(leaves)==39 and leaves[-1]==offer["selected"]
    ids=leaves[2:]
    for one in survey:
        t=one["period"];pg=pages[t];end=pg["rows_before"]
        fit=pages[(t-1)//4*4+1]["search"]["instrument"]["review"]
        current={q["key"]:q for q in fit["cases"]}
        recipes=join(rows[:end],ids)
        actual=pg["search"]["conditional"]
        assert actual["size"]==one["total"]
        def lookup(a,b):
            i=idx.get((a,b),end)
            return (None,None)if i>=end else (rows[i][2],i)
        def compute(term,x,u):
            if type(term)is int:return ids[term]
            if term[0]=="V":return x
            a=compute(term[0],x,u);b=compute(term[1],x,u)
            v,i=lookup(a,b)
            if v is not None:u.add(i)
            return v
        def context(s,x):
            pair=(ids[s//2],x)
            return lookup(*(pair if not s%2 else pair[::-1]))
        def fate(line):
            i,x,j,a,b,opp,side,other,er,br,tag,proof=line
            k=table[i]["key"]
            if idx.get((a,b),end)<end:return "already_asked"
            if k not in current:return "question_not_fitted"
            case=current[k];g,=case["models"]
            if x in {z[0]for z in case["observed"]}:return "already_labelled"
            es,ei=context(g["E"][0],x);bs,bi=context(g["B"][0],x)
            if es is None or bs is None:return "context_missing"
            if any(z not in recipes for z in (x,a,b)):return "recipe_missing"
            if recipes[a][0]+recipes[b][0]+1>9:return "over_budget"
            accounted=set(recipes[a][1]+recipes[b][1]+recipes[x][1])
            terms=V.parse_key(k)
            assert compute(terms[1-j],x,accounted)==opp
            assert [compute(z,x,accounted) for z in terms[j]]==[a,b]
            if ei in accounted or bi in accounted:return "context_overlap"
            return "eligible_departure" if g["E"][3][int(es==g["E"][1])]!=g["baseline"] else "eligible_baseline"
        cuts=Counter();expected=Counter()
        for z in reasons:
            f=fate(z);cuts[f]+=1
            if f.startswith("eligible_"):expected[z[3],z[4],int(f=="eligible_departure")]+=1
        witnessed=Counter((a,b,d)for ix,a,b,precise,paid,d in one["slots"]if precise)
        # An ordinary screen may suppress additional prior bridge exposures.
        # Do not infer eligibility solely from a retrospective decomposition.
        unknown=sum((expected-witnessed).values())+sum((witnessed-expected).values())
        paid=[(q["pair"],int(q["conditional"]["E"][-1]!=q["conditional"]["base"]))
              for q in pg["plans"]if "conditional"in q]
        chosen=[u for u in one["slots"]if u[3]and u[4]]
        result["window"].append(dict(t=t,cut=fit["cut"],tally=dict(cuts),witnessed=sum(witnessed.values()),
            decomposition_discrepancies=unknown,available=one["total"],eligible_observed_roots=one["specific"],
            departures_observed=sum(z[3]*z[5] for z in one["slots"]),chosen=len(chosen),
            selected_departures=sum(z[1] for z in paid),actual_positions=actual["choices"]["E"],
            first_eligible_in_hash_order=next((z[0]for z in one["slots"]if z[3]),None)))
    return result

def describe(p,doc,info):
    cp=doc["state"];rows=cp["app_cache"];leaves=cp["actions"][:38]
    base,after=doc["periods"][str(p["boundary"]+1)][0],doc["periods"][str(p["naming_clock"])][1]
    q=info["naming"];new={}
    prior=join(rows[:after],leaves);later=join(rows,leaves)
    births={z["application"][2]:z for z in q["direct"]if z.get("first")}
    seen=Counter()
    slots={}
    for t in range(p["naming_clock"]+1,p["periods"]+1):
        lo,hi,before,stop=doc["periods"][str(t)]
        for i in range(lo,hi):slots[i]=t
    for x,z in births.items():
        n=z["row"]
        assert x not in prior
        calls=[(i,v) for i,(a,b,v)in enumerate(rows)if i>n and x in (a,b)]
        seen["births"]+=1
        seen["with_any_later_row"]+=bool(calls)
        seen["with_later_period_answer"]+=any(slots[i]>z["period"]and v is not None for i,v in calls)
        seen["old_alphabet_recombination_after"]+=x in later
        new[str(n)]={"used_as_operand":[[i,slots[i],v]for i,v in calls],"subsequent_alternative":later.get(x)}
    tokens=[sha256(freeze(z)).hexdigest() for z in cp["id_key"]]
    assert len(set(tokens))==len(tokens)
    pairs={(tokens[a],tokens[b]):None if v is None else tokens[v] for a,b,v in rows[base:]}
    assert len(pairs)==len(rows)-base
    note={"seam_ids_observed_from_old_alphabet":len(prior),"final_ids_observed_from_old_alphabet":len(later),
          "new_calls":len(pairs),"births":new,"reach":dict(seen)}
    if doc["arm"]!="A":note["request_survival"]=stale(p,doc,info)
    return note,pairs

def main(cohort,seed):
    from .source import ROOT,schedule,ARMS
    from .pack import restore,card
    from .archive import put_atomic
    from .capacity import check
    from .retention import HOME
    check(HOME)
    start=time.process_time();t0=time.monotonic()
    top=ROOT/"results";p=schedule(cohort)
    assert seed in p["seeds"]
    a=json.loads((top/(cohort+"_verification.json")).read_bytes())
    assert a["complete"] and a["status"]=="PASSED" and len(a["lineages"])==len(p["seeds"])
    row,=[v for v in a["lineages"]if v["seed"]==seed]
    assert row["status"]=="PASSED";seal=row["binding"]
    b=restore((top/seal["name"]).read_bytes(),{k:seal[k]for k in("bytes","sha256")},"raw",cohort,seed,ARMS)
    assert card(b)==seal["logical_zip"]
    pairs={};notes={}
    with ZipFile(BytesIO(b))as f:
        for m in ARMS:
            k=f"{seed}/{m}.json.gz";body=f.read(k)
            assert sha256(body).hexdigest()==seal["members"][k]
            doc=json.loads(gzip.decompress(body))
            notes[m],pairs[m]=describe(p,doc,row["outcome"]["details"][m])
            del doc,body
            gc.collect()
    for m,here in pairs.items():
        for n,there in pairs.items():
            if m==n:continue
            subset=here.keys()&there.keys()
            notes[m]["shared_with_"+n]=dict(roots=len(subset),
                     answered_here=sum(here[key]is not None for key in subset),
                     answered_there=sum(there[key]is not None for key in subset),
                     different_answers=sum(here[key]is not None and there[key]is not None and
                                           here[key]!=there[key]for key in subset))
        rest=set(here).difference(*(set(v)for n,v in pairs.items()if n!=m))
        notes[m]["exclusive_answered_roots"]=sum(here[u]is not None for u in rest)
    d=dict(seed=seed,cohort=cohort,scope="Post-collection descriptive recombination only, no new executions; absence is not impossibility.",
           limits_mib_s=[1000,180],source=seal["sha256"],notes=notes,
           cpu_s=time.process_time()-start,wall_s=time.monotonic()-t0,
           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    path=top/(cohort+"_observed_routes_"+str(seed)+".json")
    put_atomic(path,freeze(d));print(path.name,len(freeze(d)),sha256(freeze(d)).hexdigest(),d["cpu_s"],d["peak_kib"])

if __name__=="__main__":
    resource.setrlimit(resource.RLIMIT_AS,(1000<<20,1000<<20))
    resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    main(sys.argv[1],int(sys.argv[2]))
