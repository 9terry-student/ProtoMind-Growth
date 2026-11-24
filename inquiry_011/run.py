"""Prospective paired replay of source and target changes."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from inquiry_010.run import BROKER_DB, BROKER_REPO, source_bytes
from inquiry_010.world import World
from world_discovery_b.record import Journal
from world_discovery_b.run import kst, staged_worker,write_new
from world_discovery_b.worlds import stream


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def probability(world,family,phase,action,x):
    if action<2:
        return world.probability(x,action,phase)
    if family=="independent":
        return 0.1+0.8*world.nuisance_tables[action-2][x]
    return world.probability(x,action,0 if family=="target_retains" else phase)


def one(output,stage,ident,family,c):
    world=World.generate(ident,"revision",c["nsealed"])
    path=output/f"{ident}.jsonl"
    error=output/f"{ident}.stderr"
    journal=Journal(path)
    count=0
    with staged_worker(stage,error,c["limits"]) as core:
        numerical={key:c[key] for key in ("source_gates","screen_margin","verify_margin")}
        journal.append("init",{"world":ident,"family":family,**core.ask("init",live=world.live,config=numerical)})
        for phase in (0,1):
            for a in range(4 if phase==0 else 2):
                journal.append("phase",core.ask("begin",phase=phase,action=a))
                for valid in (False,True):
                    role="source" if a<2 else "target"
                    n=c[role+("_verify" if valid else "_train")]
                    seal=journal.append("candidate_fit_lock",core.ask("freeze")) if valid else None
                    prefix=f"di11-fit/{phase}/{a}/{valid}"
                    xs=world.live
                    rng=stream(ident,prefix+"/settings")
                    rng.shuffle(xs); xs=(xs*((n+len(xs)-1)//len(xs)))[:n]
                    y=stream(ident,prefix+"/outcomes")
                    for i in range(0,n,8):
                        given=xs[i:i+8]
                        pred=core.ask("batch",count=len(given),given=given,validation=valid)
                        pred_lock=journal.append("prediction_lock",{"phase":phase,"action":a,
                                                "candidate":seal,**pred})
                        bits=[int(y.random()<probability(world,family,phase,a,x)) for x in pred["contexts"]]
                        journal.append("observed",{"lock":pred_lock,"bits":bits})
                        count+=len(bits)
                        core.ask("observe",outcomes=bits)
                journal.append("fit_decision",core.ask("close"))
            if phase==0:
                journal.append("archive",core.ask("save"))
        for a in (2,3):
            candidate=journal.append("rival_program_lock",core.ask("candidate_lock",action=a))
            xs=world.live; stream(ident,f"di11-guard/{a}/settings").shuffle(xs)
            pos=0
            for role in ("screen","verify"):
                n=c[role]
                chosen=xs[pos:pos+n]; pos+=n
                rng=stream(ident,f"di11-guard/{a}/{role}")
                seal=journal.append("guard_lock",{"action":a,"block":role,"contexts":chosen,"rival_lock":candidate})
                bits=[int(rng.random()<probability(world,family,1,a,x)) for x in chosen]
                journal.append("guard_observation",{"lock":seal,"bits":bits})
                count+=len(bits)
                journal.append("guard_decision",core.ask("receive",action=a,block=role,contexts=chosen,bits=bits))
        journal.append("terminal_prediction_lock",{"contexts":world.sealed,
                                                   "forecasts":core.ask("readout",contexts=list(world.sealed))})
        resource=core.finish()
    if not error.stat().st_size:error.unlink()
    result={**resource,"probes":count,"settings":count,"tip":journal.previous,
            "sha256":sha256(path.read_bytes()).hexdigest()}
    write_new(output/f"{ident}.resource.json",result)
    return result


def run(output):
    c=json.loads((HERE/"contract.json").read_bytes())
    if c["stage"]!="DEVELOPMENT_ONLY" or c["confirmation"]!="HOLD" or not BROKER_DB.is_file():
        raise ValueError("invalid development or resource boundary")
    sys.path.insert(0,str(BROKER_REPO))
    from pm_autonomous.adapters.windows import WindowsAdapter
    from pm_autonomous.broker import ResourceBroker
    adapter=WindowsAdapter(); broker=ResourceBroker(BROKER_DB,adapter)
    lease=None
    receipts={}
    started=time.process_time()
    try:
        lease=broker.acquire(resource="cpu",observation=adapter.observe_cpu().to_dict(),
                             estimate=c["limits"]["total_cpu_seconds"],agent_id="codex-track-b-inquiry-011",ttl=300)
        output.mkdir()
        proc=psutil.Process()
        utilization=psutil.cpu_percent(interval=0.3,percpu=True)
        affinity=min(proc.cpu_affinity(),key=lambda i:(utilization[i],i))
        proc.cpu_affinity([affinity]); proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        pins=[f"inquiry_011/{n}" for n in ("run.py","policy.py","evaluate.py","contract.json","CONTRACT_KO.md","test_contract.py")]
        pins += ["inquiry_010/core.py","inquiry_010/world.py","inquiry_010/run.py",
                 "world_discovery_b/worlds.py","world_discovery_b/record.py","world_discovery_b/run.py"]
        write_new(output/"manifest.json",{"contract":c,"lease":lease,"processor":affinity,"start_kst":kst(),
            "code_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip(),
            "pinned_lf":{n:sha256(source_bytes(ROOT/n)).hexdigest() for n in pins}})
        with tempfile.TemporaryDirectory(prefix="di11-cpu-") as temp:
            stage=Path(temp)
            for n,p in (("core.py",HERE/"policy.py"),("prior.py",ROOT/"inquiry_010/core.py")):
                (stage/n).write_bytes(source_bytes(p))
            for family,ids in c["families"].items():
                for ident in ids:
                    receipts[ident]=one(output,stage,ident,family,c)
                    if time.process_time()-started+sum(v["worker_cpu_seconds"] for v in receipts.values()) > c["limits"]["total_cpu_seconds"]:
                        raise RuntimeError("CPU cap")
        write_new(output/"collection.json",{"status":"COLLECTED","done_kst":kst(),
                  "manifest_sha256":sha256((output/"manifest.json").read_bytes()).hexdigest(),"roster":receipts})
    except BaseException as error:
        if output.is_dir() and (output/"manifest.json").exists():
            write_new(output/"failure.json",{"message":str(error),"completed":list(receipts)})
        raise
    finally:
        if lease:
            total=time.process_time()-started+sum(v["worker_cpu_seconds"] for v in receipts.values())
            broker.release(lease,actual=total)
            if output.is_dir() and (output/"manifest.json").exists():
                write_new(output/"CPU_RELEASE.json",{"lease":lease,"status":"RELEASED","cpu":total})
        broker.close()


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
