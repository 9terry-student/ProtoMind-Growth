"""Separate, read-only evaluator for the bounded 011 replay."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

from inquiry_010.run import source_bytes
from inquiry_010.world import World
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .run import ROOT, probability


def check(condition, label):
    if not condition:
        raise ValueError(label)


def read(p):
    return json.loads(p.read_bytes())


def log_loss(p,y):
    return -math.log(p if y else 1-p)


def audit(root, ident, family, c, metadata):
    w=World.generate(ident,"revision",c["nsealed"])
    path=root/f"{ident}.jsonl"
    check(sha256(path.read_bytes()).hexdigest()==metadata["sha256"],"file seal")
    recs=list(verified_records(path))
    check(recs[-1]["sha256"]==metadata["tip"],"terminal seal")
    train_lock,train_rngs={},{}
    candidates,initial,decisions={}, {}, {}
    guard_lock={}
    probes=0
    counts=Counter()
    for row in recs:
        kind,p=row["kind"],row["payload"]
        if kind=="prediction_lock":
            ph,a,valid=p["phase"],p["action"],p["kind"]=="validation"
            check(all(x not in w.sealed for x in p["contexts"]),"sealed exposure")
            train_lock[row["sha256"]]=(ph,a,valid,p["contexts"])
            train_rngs.setdefault((ph,a,valid),stream(ident,f"di11-fit/{ph}/{a}/{valid}/outcomes"))
        elif kind=="observed":
            ph,a,valid,xs=train_lock.pop(p["lock"])
            r=train_rngs[ph,a,valid]
            check([int(r.random()<probability(w,family,ph,a,x)) for x in xs]==p["bits"], "training replay")
            probes+=len(xs)
        elif kind=="rival_program_lock":
            candidates[p["action"]]=p
            initial[p["action"]]=row["sha256"]
        elif kind=="guard_lock":
            check(p["rival_lock"]==initial[p["action"]] and all(x not in w.sealed for x in p["contexts"]),"guard lock")
            guard_lock[row["sha256"]]=p
        elif kind=="guard_observation":
            lock=guard_lock.pop(p["lock"])
            a=lock["action"]; block=lock["block"]; xs=lock["contexts"]
            r=stream(ident,f"di11-guard/{a}/{block}")
            check([int(r.random()<probability(w,family,1,a,x)) for x in xs]==p["bits"], "guard replay")
            seen=decisions.setdefault(a,{})
            check(block not in seen,"duplicate validation split")
            seen[block]=(xs,p["bits"])
            probes+=len(xs)
        elif kind=="guard_decision":
            counts[p["stage"]]+=1
    check(not train_lock and not guard_lock and probes==metadata["probes"]==metadata["settings"],"budgets")
    check(counts=={"screen":2,"verify":2},"decision coverage")
    terminal=recs[-1]
    check(terminal["kind"]=="terminal_prediction_lock" and terminal["payload"]["contexts"]==list(w.sealed),"terminal readout")
    scores={}
    for a in (2,3):
        v=terminal["payload"]["forecasts"][str(a)]
        g=candidates[a]["grids"]
        s,t=decisions[a]["screen"],decisions[a]["verify"]
        check(set(s[0]).isdisjoint(t[0]) and len(s[0])==c["screen"] and len(t[0])==c["verify"],"split contamination")
        def gain(route, evidence):
            xs,ys=evidence
            return mean(log_loss(g["RAW"][x],y)-log_loss(g[route][x],y) for x,y in zip(xs,ys))
        ranks={k:gain(k,s) for k in g if k!="RAW"}
        candidate=max(ranks,key=ranks.get) if ranks and max(ranks.values())>=c["screen_margin"] else "RAW"
        chosen=candidate if candidate!="RAW" and gain(candidate,t)>=c["verify_margin"] else "RAW"
        check(v["chosen"]==chosen,"independent action route")
        for name,k in (("archive_always","ARCHIVE"),("remap_always","REMAP"),("raw_quarantine","RAW"),("validated",chosen)):
            check(v["variants"][name]==[g.get(k,g["RAW"])[x] for x in w.sealed],"frozen predictions")
        r=stream(ident,f"di11-heldout/{a}")
        panel=[]
        for x in w.sealed:
            q=probability(w,family,1,a,x)
            panel.append([q,[int(r.random()<q) for _ in range(c["draws"])]])
        scores[a]={"eligible":list(g),"choice":chosen,"scores":{}}
        for name,forecast in v["variants"].items():
            props=list(zip(forecast,panel))
            scores[a]["scores"][name]={
                "brier":mean((p-y)**2 for p,(_,ys) in props for y in ys),
                "log_loss":mean(log_loss(p,y) for p,(_,ys) in props for y in ys),
                "oracle_brier":mean((p-q)**2 for p,(q,_) in props)}
    return {"targets":scores,"resource":metadata}


def main(root):
    start=time.process_time()
    m=read(root/"manifest.json")
    col=read(root/"collection.json")
    receipt=read(root/"CPU_RELEASE.json")
    c=m["contract"]
    check(col["manifest_sha256"]==sha256((root/"manifest.json").read_bytes()).hexdigest() and
          receipt["status"]=="RELEASED" and m["lease"]==receipt["lease"],"collection custody")
    check(all(sha256(source_bytes(ROOT/n)).hexdigest()==sha for n,sha in m["pinned_lf"].items()),"checkout bytes")
    raw, families={}, {}
    for family,ids in c["families"].items():
        for w in ids:
            raw[w]=audit(root,w,family,c,col["roster"][w])
        rows=[t for w in ids for t in raw[w]["targets"].values()]
        variants=rows[0]["scores"]
        families[family]={"choices":dict(Counter(t["choice"] for t in rows)),
                          "usable_archive":sum("ARCHIVE" in t["eligible"] for t in rows),
                          "usable_remap":sum("REMAP" in t["eligible"] for t in rows),
                          "means":{v:{k:mean(t["scores"][v][k] for t in rows)
                                      for k in ("brier","log_loss","oracle_brier")} for v in variants},
                          "validations_worse_than_raw":sum(t["choice"]!="RAW" and
                          t["scores"]["validated"]["brier"]>t["scores"]["raw_quarantine"]["brier"] for t in rows)}
    check(set(raw)==set(col["roster"]),"complete exact roster")
    write_new(root/"evaluation.json",{"status":"DEV_TESTED","scientific_status":"EVALUATION_PENDING_INTERPRETATION",
                       "worlds":len(raw),"families":families,"links":raw,"sealed_result_leaks":0,
                       "evaluator_cpu_seconds":time.process_time()-start})


if __name__=="__main__":
    main(Path(sys.argv[1]))
