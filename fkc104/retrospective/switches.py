"""Retrospective only. Compare intended order contrasts to actually observed prior response support.
No actor code, nominations, additional tests, or modification of registered decisions.
"""
from hashlib import sha256
from pathlib import Path
from collections import Counter
from time import process_time,perf_counter
import argparse,gzip,json,resource
from ..archive import put_atomic
from ..source import ROOT

def inspect(path,seal):
    tape=path.read_bytes()
    assert sha256(tape).hexdigest()==seal
    return json.loads(gzip.decompress(tape))

def price(table,ids):
    best={x:1 for x in ids}
    # Prefix only. A price over all named leaves includes the primitive buttons.
    # This is an upper bound on the cost of a witnessed route, not all mathematics.
    for length in (3,5,7,9):
        for l,r,y in table:
            if y is not None and y not in best and 1+best.get(l,10)+best.get(r,10)==length:
                best[y]=length
    def effort(pair):
        return 1+sum(best[v]for v in pair)
    return effort

def check(home,lineage,cohort):
    s=lineage["seed"]
    assert lineage["status"]=="PASSED"
    doc=inspect(home/cohort/str(s)/"A.json.gz",lineage["binding"]["members"][f"{s}/A.json.gz"])
    cp=doc["state"]
    assert doc["arm"]=="A" and doc["latest"]==lineage["terminal"]["A"]["state_digest"]
    events={(x["t"],x["j"]):x for x in lineage["outcome"]["details"]["A"]["groups"]}
    links=[]
    for page in cp["inquiry"]["pages"]:
        if page["period"]%4!=1:continue
        table=cp["app_cache"][:page["rows_before"]]
        named=price(table,cp["actions"][2:]);full=price(table,cp["actions"])
        for j,q in enumerate(page["plans"]):
            if "probe" not in q:continue
            p=q["probe"]
            a,b=p["alternatives"]
            left,right=a["task"]["rule"],b["task"]["rule"]
            c0,u,m0=left
            c1,v,m1=right
            assert sorted(u)==sorted(v)==[0,1]
            d0,d1=u[0]^m0,v[0]^m1
            def depart(y):
                return d0 ^ int(y==c0),d1 ^ int(y==c1)
            def pos(y):
                return int(depart(y)==(0,1))
            prior={x for x,_,_ in p["profiles"]}
            assert all((u[int(x==c0)],v[int(x==c1)])==tuple(w) and pos(x)==r for x,w,r in p["profiles"])
            lead=[x for x in sorted(prior) if pos(x)]
            if p["tier"]==0:
                assert {(0,1),(1,0)}<={depart(x) for x in prior}
                # Disjoint exceptional values flip only one bit each; one
                # exceptional value must trigger the non-default order.
                if c0!=c1:
                    assert d0==d1 and lead==[c0 if d0 else c1]
                else:assert d0!=d1
            t=page["period"];g=events.get((t,j))
            assert bool(g)==(page["trials"][j]["status"]=="PROBE_OBSERVATION")
            calls=q,a,b
            costs=[len(k["actions"])for k in calls]
            assert costs==[named(k["pair"])for k in calls] and costs[0]<costs[1]==costs[2]
            with_primitives=[full(k["pair"])for k in calls]
            assert all(r<=v for r,v in zip(with_primitives,costs,strict=True))
            row=dict(t=t,j=j,tier=p["tier"],same_cell=c0==c1,cells=[c0,c1],base=[m0,m1],
                     planned=costs,witnessed=with_primitives,still_cheaper=with_primitives[0]<min(with_primitives[1:]),
                     still_equal=with_primitives[1]==with_primitives[2],
                     default=[d0,d1],prior=len(prior),second_triggers=len(lead),status=page["trials"][j]["status"])
            if g:
                y=g["answer"]
                assert tuple(x^z for x,z in zip(g["signs"],g["bases"],strict=True))==depart(y)
                if g["first"]:assert g["first"]["choice"]==pos(y)
                tests=[q["test"]for q in g["targets"]if q["test"]]
                row.update(receipt=g["row"],reply=y,inside=y in prior,cell_hit=y in (c0,c1),
                           departed=list(depart(y)),would_choose=pos(y),actually_scheduled=bool(g["first"]),
                           switched=bool(g["first"]and pos(y)),both_strict=g["joint"],
                           tests=len(tests),agreements=sum(x["actual"]for x in tests),
                           predicted_agreements=sum(x["sign"]for x in tests),majority_agreements=sum(x["baseline"]for x in tests))
            links.append(row)
    assert len(events)==sum("reply"in x for x in links)
    return dict(seed=s,probes=links)

def main(home,cohort):
    resource.setrlimit(resource.RLIMIT_AS,(1000*1024**2,)*2)
    resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    tic=process_time();start=perf_counter()
    raw=(ROOT/"results"/(cohort+"_verification.json")).read_bytes()
    deck=json.loads(raw)
    assert deck["status"]=="PASSED" and deck["complete"] and deck["cohort"]==cohort
    samples=[check(home,x,cohort)for x in deck["lineages"]]
    allrows=[x for d in samples for x in d["probes"]]
    groups={}
    for key,subset in (("all",allrows),("tier0",[x for x in allrows if not x["tier"]]),
                       ("distinct_cell_tier0",[x for x in allrows if not x["tier"]and not x["same_cell"]])):
        live=[x for x in subset if "reply"in x]
        groups[key]=dict(issued=len(subset),received=len(live),
                         still_cheaper=sum(x["still_cheaper"]for x in subset),still_equal=sum(x["still_equal"]for x in subset),
                         shared_cell=sum(x["same_cell"]for x in subset),
                         outside=sum(not x["inside"] for x in live),defaults=dict(Counter(str(x["default"])for x in subset)),
                         **{k:sum(x[k]for x in live)for k in ("cell_hit","would_choose","actually_scheduled","switched",
                                                              "both_strict","tests","agreements","predicted_agreements","majority_agreements")})
    result=dict(nonvoting=True,cohort=cohort,source="A only; no new queries",verification=sha256(raw).hexdigest(),
                lineages=samples,groups=groups,scope="Not a prior probability distribution or a new exposure criterion.")
    result["cost"]=dict(cpu_s=process_time()-tic,wall_s=perf_counter()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    put_atomic(ROOT/"results"/(cohort+"_posthoc_switches.json"),(json.dumps(result,sort_keys=True)+"\n").encode())
    print(groups,result["cost"])
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("home",type=Path);ap.add_argument("cohort",choices=["pilot","confirmatory"])
    p=ap.parse_args();main(p.home,p.cohort)
