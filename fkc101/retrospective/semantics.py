"""Post hoc only: align successful reductions by literal instead of bank-local offsets."""
from collections import Counter
from hashlib import sha256
from zipfile import ZipFile
import json,gzip,itertools
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from fkc053.verify import raw,need
from fkc047.observe import digest
from ..source import ROOT

def one(source,arm,seal):
    s=source["seed"];sm=seal["members"];name=f"{s}/{arm}.json.gz";folder=ROOT/"results"
    with ZipFile(folder/seal["name"])as z:x=z.read(name)
    need(sha256(x).hexdigest()==sm[name],"wrong original")
    doc=json.loads(gzip.decompress(x));cp=doc["state"]
    with ZipFile(folder/seal["proof"])as z:p=z.read(f"confirmatory-replay/{s}/{arm}.json")
    need(sha256(p).hexdigest()==source["replay_binding"][arm]["summary"],"incorrect snapshot set")
    evidence=json.loads(p)
    values=[]
    for step in sorted(map(int,doc["feedback"])):
        for y in doc["feedback"][str(step)]:
            snap=evidence["snapshots"][str(y["snapshot_idx"])]
            keys=[{**q,"law_idx":raw(snap["laws"][q["law_idx"]])}for q in y["trace"]]
            values.append(dict(raw_sha=digest(y),literal_sha=digest({**y,"trace":keys}),
                              argument_pair=[y["fi"],y["ai"]],answer=y["resolved_eid"],t=step,
                              kind=y["resolution_kind"],literal_keys=[k["law_idx"] for k in keys],
                              surface=[y["orig"],y["rewritten"]]))
    heads=[]
    for q in source["outcome"]["details"][arm]["offers"]:
        if not q["first"]:continue
        i=cp["online_theory"]["teids"][q["head"]]
        heads.append(dict(outer=q["outer"],t=q["t"],k=q["child"],ordinal=q["ordinal"],head=q["head"],eid=i,
                          normal=cp["id_key"][i],different=len(q["answers"])>1))
    return values,heads
def main():
    directory=ROOT/"results"
    docs=json.loads((directory/"confirmatory_verification.json").read_bytes())
    seals=json.loads((directory/"confirmatory_archive_receipts.json").read_bytes())
    need(docs["status"]=="PASSED"and docs["complete"],"no cohort")
    for row in docs["lineages"]:
        s=row["seed"];seal,=[k for k in seals if k["seeds"]==[s]]
        histories={arm:one(row,arm,seal)for arm in ("J","C","R")}
        results={}
        for a,b in itertools.combinations(histories,2):
            x=histories[a][0];y=histories[b][0];counts=Counter();different=[]
            compare=lambda row:(row["t"],*row["argument_pair"])
            xx={compare(k):k for k in x};yy={compare(k):k for k in y}
            need(len(x)==len(xx)and len(y)==len(yy),"duplicate successful feedback at one input")
            for key in sorted(set(xx)|set(yy)):
                l,r=xx.get(key),yy.get(key)
                if l is None or r is None:
                    counts["unpaired"]+=1;different.append([key,l,r]);continue
                counts["matched"]+=1
                if l["raw_sha"]!=r["raw_sha"]:counts["different_original"]+=1
                if l["literal_sha"]!=r["literal_sha"]:
                    counts["different_substituted_literal"]+=1
                    different.append([key,l,r])
                for k in ("literal_keys","surface","answer","kind"):
                    if l[k]!=r[k]:counts["different_"+k]+=1
            results[a+b]=dict(counts=dict(counts),differences=different)
        yield dict(seed=s,feedback=results,heads={k:v[1]for k,v in histories.items()})
if __name__=="__main__":
    start=process_time();w=perf_counter()
    records=list(main())
    print(json.dumps(dict(scope="Exploratory semantic concentration and trace offset comparison only",records=records,
        cpu_s=process_time()-start,wall_s=perf_counter()-w,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss),
        separators=(",",":"),sort_keys=True))
