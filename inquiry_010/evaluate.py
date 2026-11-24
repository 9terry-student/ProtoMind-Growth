"""Independent raw-chronology verification and scoring for Track B 010."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

from world_discovery_b.record import digest,verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .run import ROOT, schedule, source_bytes, specifications
from .world import World


def read(p):
    return json.loads(p.read_bytes())


def check(x, name):
    if not x:
        raise ValueError(name)


def losses(predictions, cells):
    return {"brier":mean((p-y)**2 for p,(_,bits) in zip(predictions,cells) for y in bits),
            "log_loss":mean(-math.log(p if y else 1-p) for p,(_,bits) in zip(predictions,cells) for y in bits),
            "oracle_brier":mean((p-q)**2 for p,(q,_) in zip(predictions,cells))}


def phase_panel(world,c):
    panels={}
    for phase in (0,1):
        for a in (2,3):
            rng=stream(world.ident,f"di10-sealed-eval/{phase}/{a}")
            rows=[]
            for x in world.sealed:
                p=world.probability(x,a,phase)
                rows.append((p,[int(rng.random()<p) for _ in range(c["holdout_draws"])]))
            panels[phase,a]=rows
    return panels


def inspect(root, w, arm, mode, c, pin, panels):
    tag=f"{w.ident}.{mode}.{arm}"
    path=root/f"{tag}.jsonl"
    receipt=read(root/f"{tag}.resource.json")
    check(sha256(path.read_bytes()).hexdigest()==pin==receipt["journal_sha256"],tag)
    records=iter(verified_records(path))
    def take(kind):
        rec=next(records)
        check(rec["kind"]==kind,f"{tag} {kind}")
        return rec
    init=take("init")["payload"]
    check(init["learned_concepts"]==init["learned_relations"]==0 and init["arm"]==arm and
          init["world"]==w.ident and init["mode"]==mode, "cold start")
    trace=[]
    events=[]
    probes=0
    trained={}
    for phase,action,nt,nv in specifications(c):
        check(take("phase")["payload"]=={"phase":phase,"action":action},tag)
        for valid,n in ((False,nt),(True,nv)):
            cand=take("candidate_lock")["sha256"] if valid else None
            rng=stream(w.ident,f"di10-data/{phase}/{action}/{valid}")
            planned=schedule(w,phase,action,valid,n)
            seen=set()
            for i in range(0,n,c["batch"]):
                lock=take("prediction_lock")
                r=lock["payload"]
                xs=r["contexts"]
                check(r["phase"]==phase and r["action"]==action and r["candidate_lock"]==cand and
                      r["setup_cost"]==r["probe_cost"]==len(xs)==c["batch"] and
                      all(x in w.live for x in xs), f"setup/holdout {tag}")
                if valid or mode=="REPLAY":
                    check(xs==planned[i:i+c["batch"]],f"paired schedule {tag}")
                check(len(r["predictions"])==len(xs), "prediction count")
                y=take("observed")["payload"]
                actual=[w.observed(x,action,phase,rng) for x in xs]
                check(y["lock"]==lock["sha256"] and actual==y["bits"],f"physical replay {tag}")
                trace.append([phase,action,valid,xs,actual])
                probes+=len(xs)
                seen.update(w.factors(x,phase) for x in xs)
            if not valid:
                trained[phase,action]=seen
        events.append(take("decision")["payload"])
        if action==3 and phase==0:
            check(take("snapshot")["payload"]["name"]=="base", tag)
        if action==1 and phase==1:
            check(take("snapshot")["payload"]["name"]=="after_source_revision", tag)
    check(take("snapshot")["payload"]["name"]=="final",tag)
    last=take("heldout_lock")
    check(next(records,None) is None and last["sha256"]==receipt["terminal_hash"] and
          last["payload"]["contexts"]==list(w.sealed),f"heldout lock {tag}")
    check(probes==receipt["probes"]==receipt["setup_actions"] and 2*probes==receipt["total_actions"],tag)
    check(receipt["worker_cpu_seconds"]<=c["limits"]["worker_cpu_seconds"] and
          receipt["worker_peak_rss_bytes"]<=c["limits"]["worker_peak_rss_bytes"],tag)
    locked=last["payload"]
    scored={}
    for name,phase in (("base",0),("base_in_new_regime",1),("after_source_revision",1),("final",1)):
        original="base" if name=="base_in_new_regime" else name
        s={}
        for a in (2,3):
            row=locked["predictions"][original][str(a)]
            cells=panels[phase,a]
            for k in ("main","ablate","raw"):
                check(len(row[k])==len(cells) and all(0<p<1 for p in row[k]),"predictions")
            s[a]={k:losses(row[k],cells) for k in ("main","ablate","raw")}
            s[a]["single_concept_ablations"]={j:losses(p,cells) for j,p in row["ablate_single"].items()}
            s[a]["dependencies"]=row["dependencies"]
        scored[name]=s
    concepts=locked["concepts"]
    capacity={}
    for key,concept in concepts.items():
        i=int(key)
        def value(x):
            if concept["format"]=="table":
                return concept["value"][x]
            graph=concept["value"]; index=graph["root"]
            while index>1:
                j, l, r=graph["nodes"][index-2]
                index=r if (x>>j)&1 else l
            return index
        capacity[key]={"nodes":len(concept["value"]["nodes"]) if concept["format"]=="dag" else 64,
                       "heldout_source_accuracy":mean(value(x)==w.factors(x,1)[i] for x in w.sealed)}
    return {"trace_sha256":digest(trace),"forecast_sha256":digest(locked["predictions"]),
            "family":w.family,"world":w.ident,"scores":scored,"resource":receipt,
            "storage":locked["storage"],"decisions":events,"concepts":capacity,
            "sealed_cells_without_training_factor_pair":{
                f"{phase}/{a}":sum(w.factors(x,phase) not in trained[phase,a] for x in w.sealed)
                for phase in (0,1) for a in (2,3)
            }}


def main(root):
    start=time.process_time()
    m=read(root/"manifest.json")
    c=m["contract"]
    seal=read(root/"collection.json")
    check(seal["manifest_sha256"]==sha256((root/"manifest.json").read_bytes()).hexdigest(),"source seal")
    check(all(sha256(source_bytes(ROOT/n)).hexdigest()==s for n,s in m["source_lf_sha256"].items()), "source hashes")
    cpu=read(root/"CPU_RELEASE.json")
    check(cpu["lease"]==m["lease"] and cpu["state"]=="RELEASED","CPU ownership")
    out, groups, same = {}, {}, []
    for family,ids in c["families"].items():
        result={}
        for ident in ids:
            w=World.generate(ident,family,c["holdout_contexts"])
            panel=phase_panel(w,c)
            result[ident]={}
            for mode in c["modes"]:
                result[ident][mode]={}
                for arm in c["arms"]:
                    tag=f"{ident}.{mode}.{arm}"
                    value=inspect(root,w,arm,mode,c,seal["journey"][tag],panel)
                    result[ident][mode][arm]=out[tag]=value
                g=result[ident][mode]
                if mode=="REPLAY":
                    check(len({row["trace_sha256"] for row in g.values()})==1,"same experience")
                for a in ("trace_sha256","forecast_sha256"):
                    check(g["DAG-REUSE"][a]==g["TABLE-REUSE"][a],f"packed representation alters semantics {ident} {mode}")
                same.append([ident,mode])
        groups[family]={}
        for mode in c["modes"]:
            groups[family][mode]={}
            for arm in c["arms"]:
                rows=[g[mode][arm] for g in result.values()]
                specs=[s for row in rows for s in row["decisions"]]
                post=[d for d in specs if d.get("source") is not None]
                rewrites=[d for d in specs if d.get("operation")=="COMPRESS_WITH_CONCEPT"]
                def agg(checkpoint,metric):
                    return mean(z[metric]["brier"] for r in rows for z in r["scores"][checkpoint].values())
                groups[family][mode][arm]={
                    "sealed_final_brier":agg("final","main"),
                    "sealed_log_loss":mean(z["main"]["log_loss"] for r in rows for z in r["scores"]["final"].values()),
                    "prechange_on_new_regime":agg("base_in_new_regime","main"),
                    "post_source_on_new_regime":agg("after_source_revision","main"),
                    "ablation_degradation":agg("final","ablate")-agg("final","main"),
                    "rewrites":len(rewrites),"active_compositions":sum(bool(z["dependencies"]) for r in rows
                                                                     for z in r["scores"]["final"].values()),
                    "invalidations":sum(len(d["dependency_invalidations"]) for d in post),
                    "source_gate_decisions":dict(Counter(d["status"] for d in post)),
                    "bytes":{k:mean(r["storage"][k] for r in rows) for k in rows[0]["storage"]},
                    "worker_cpu_seconds":sum(r["resource"]["worker_cpu_seconds"] for r in rows),
                    "worker_peak_rss_bytes":max(r["resource"]["worker_peak_rss_bytes"] for r in rows),
                }
    check(len(out)==len(seal["journey"]) and set(out)==set(seal["journey"]),"arm completeness")
    write_new(root/"evaluation.json",{"status":"DEV_TESTED","no_sealed_training_context":True,"world_count":9,
              "runs":len(out),"table_dag_equivalence":same,"families":groups,"raw":out,
              "evaluation_cpu_seconds":time.process_time()-start})


if __name__=="__main__":
    main(Path(sys.argv[1]))
