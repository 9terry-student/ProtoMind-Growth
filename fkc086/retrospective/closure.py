"""Post hoc exact inclusion for unlimited words in the observed passive-action dictionary."""
import json
from collections import Counter
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc086.run import plan_for
from fkc086.future import sealed_bank
from fkc086.source import ROOT


def path(word,D):
    """A path through atom positions, or the exact closed set excluding the final position."""
    need(word and all(v for v in D.values()),"empty code")
    n=len(word);reach={0:[]}
    for i in range(n):
        if i not in reach:continue
        for key,pattern in sorted(D.items()):
            j=i+len(pattern)
            if j<=n and word[i:j]==pattern:
                trial=reach[i]+[key]
                if j not in reach or (len(trial),trial)<(len(reach[j]),reach[j]):reach[j]=trial
    # Independent recurrence enumerates possible splits of every suffix.
    book=set(map(tuple,D.values()));dist=[None]*(n+1);dist[n]=0
    for i in range(n-1,-1,-1):
        possible=[1+dist[j] for j in range(i+1,n+1) if dist[j] is not None and tuple(word[i:j]) in book]
        if possible:dist[i]=min(possible)
    if n in reach:
        seq=reach[n];need(len(seq)==dist[0] and [q for key in seq for q in D[key]]==list(word),"bad expression")
        return {"steps":seq}
    need(dist[0] is None and 0 in reach and all(i+len(z) in reach for i in reach for z in D.values()
         if word[i:i+len(z)]==z),"not a closed obstruction")
    return {"reachable_positions":sorted(reach)}


def irreducibles(D):
    smaller=lambda w:{k:v for k,v in D.items() if len(v)<len(w)}
    result={k:w for k,w in D.items() if "steps" not in path(w,smaller(w))}
    need(all("steps" in path(w,result) for w in D.values()),"smaller family lost a generator")
    return sorted(result)


def direction(D,G):
    records={k:path(w,D) for k,w in sorted(G.items())}
    distinct=set(G)-set(D);blocked={k for k,q in records.items() if "steps" not in q}
    old_atoms={a for w in D.values() for a in w};missing={k for k,w in G.items() if set(w)-old_atoms}
    need(missing<=blocked<=distinct,"wrong containment")
    return {"programs":records,"absent_as_single":len(distinct),"obstructed":sorted(blocked),
            "new_atom":sorted(missing),"old_atoms_only_obstructed":sorted(blocked-missing),
            "composed_instead":sorted(distinct-blocked)}


def comparison(D,G):
    newer=direction(D,G);older=direction(G,D)
    status={(False,False):"EQUAL",(True,False):"GROWTH",(False,True):"LOSS",(True,True):"INCOMPARABLE"}[bool(newer["obstructed"]),bool(older["obstructed"])]
    return {"old_basis":irreducibles(D),"new_basis":irreducibles(G),"new_from_old":newer,"old_from_new":older,"status":status}


def controls():
    old={"ab":["a","b"],"b":["b"]};bigger={**old,"a":["a"]};other={"ac":["a","c"]}
    eq=comparison(old,{**old,"abb":["a","b","b"]})
    up=comparison(old,bigger);down=comparison(bigger,old);cross=comparison(old,other)
    need(eq["status"]=="EQUAL" and eq["new_from_old"]["composed_instead"]==["abb"] and
         up["status"]=="GROWTH" and up["new_from_old"]["old_atoms_only_obstructed"]==["a"] and
         down["status"]=="LOSS" and cross["status"]=="INCOMPARABLE" and
         len(path(["a","b"]*100,old)["steps"])==100,"invalid examples")


def inspect(r,z):
    trial=z["future"]["trial"];d=r["report"];g=trial["report"]
    for label in ("atoms","contexts"):
        need(all(d[label][k]==g[label][k] for k in set(d[label])&set(g[label])),"semantic digest collision")
    result=comparison(d["forms"],g["forms"])
    src=trial["fresh_links"];evidence={}
    for sig,(code,a,b,c) in sorted(g["spelled"].items()):
        if code not in result["new_from_old"]["obstructed"]:continue
        keys=[a,b,c]
        evidence.setdefault(code,[]).append({"literal_digest":sig,"sources":keys,
            "first_slots":[i for i,k in enumerate(keys) if k in src],"active_before":[k in set(r["active_red"]+r["balanced"]) for k in keys]})
    need(set(evidence)==set(result["new_from_old"]["obstructed"]),"source completeness")
    result.update(seed=r["seed"],origin=evidence,old_explicit=len(d["forms"]),terminal_explicit=len(g["forms"]))
    need(all(q["forms"][1] in result["new_from_old"]["new_atom"] for q in g["tests"]),"missing primary exclusion")
    return result


if __name__=="__main__":
    controls();records={}
    for cohort in ("pilot","confirmatory"):
        p=plan_for(cohort);rows=sealed_bank(p)["results"]
        v=json.loads((ROOT/"results"/(cohort+"_verification.json")).read_bytes())
        need(v["complete"] and v["status"]=="PASSED","main first")
        result=[inspect(x,z) for x,z in zip(rows,v["lineages"],strict=True)]
        records[cohort]=result
        for t in result:
            print(t["seed"],t["status"],t["old_explicit"],t["terminal_explicit"],len(t["old_basis"]),len(t["new_basis"]),
                  *[(len(t[k]["obstructed"]),len(t[k]["new_atom"]),len(t[k]["composed_instead"])) for k in ("new_from_old","old_from_new")])
    file=ROOT/"results"/"posthoc_closure.json";need(not file.exists(),"already recorded");write(file,records)
