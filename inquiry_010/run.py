"""Prospective collection for 010. Scoring is a separate read-only replay."""
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time

import psutil

from world_discovery_b.record import Journal
from world_discovery_b.run import kst, staged_worker,write_new
from world_discovery_b.worlds import stream
from .world import World


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BROKER_REPO=Path("C:/pm-ag-workspace/ProtoMind-Growth-worktree")
BROKER_DB=Path("C:/pm-ag-workspace/broker/ledger/leases.sqlite")


def specifications(c):
    return [(phase,a,c["train_source" if a<2 else "train_target"],
                        c["validate_source" if a<2 else "validate_target"])
            for phase in (0,1) for a in range(4)]


def schedule(world, phase, action, validation, number):
    r=stream(world.ident,f"di10-schedule/{phase}/{action}/{validation}")
    points=world.live
    out=[]
    while len(out)<number:
        r.shuffle(points)
        out.extend(points)
    return out[:number]


def source_bytes(path):
    return path.read_bytes().replace(b"\r\n",b"\n")


def collect(world,arm,mode,c,output,stage):
    tag=f"{world.ident}.{mode}.{arm}"
    path=output/f"{tag}.jsonl"
    log=Journal(path)
    stderr=output/f"{tag}.stderr"
    count=0
    with staged_worker(stage,stderr,c["limits"]) as w:
        cold=w.ask("init",arm=arm,live=world.live,gates=c["gates"])
        log.append("init",{"world":world.ident,"arm":arm,"mode":mode,**cold})
        for phase,action,n_train,n_validate in specifications(c):
            log.append("phase",w.ask("begin",phase=phase,action=action))
            for validation,n in ((False,n_train),(True,n_validate)):
                if validation:
                    lock=log.append("candidate_lock",w.ask("freeze"))
                else:
                    lock=None
                planned=schedule(world,phase,action,validation,n)
                outcomes=stream(world.ident,f"di10-data/{phase}/{action}/{validation}")
                for i in range(0,n,c["batch"]):
                    given=planned[i:i+c["batch"]] if validation or mode=="REPLAY" else None
                    plan=w.ask("batch",count=c["batch"],given=given,validation=validation)
                    if any(x not in world.live for x in plan["contexts"]) or len(plan["contexts"])!=c["batch"]:
                        raise ValueError("invalid training plans")
                    locked=log.append("prediction_lock",{"candidate_lock":lock,"phase":phase,
                                      "action":action,"setup_cost":c["batch"],"probe_cost":c["batch"],**plan})
                    bits=[world.observed(x,action,phase,outcomes) for x in plan["contexts"]]
                    log.append("observed",{"lock":locked,"bits":bits})
                    count+=len(bits)
                    w.ask("observe",outcomes=bits)
            log.append("decision",w.ask("close"))
            if action==3 and phase==0:
                log.append("snapshot",w.ask("checkpoint",name="base"))
            if action==1 and phase==1:
                log.append("snapshot",w.ask("checkpoint",name="after_source_revision"))
            w.measure()
        log.append("snapshot",w.ask("checkpoint",name="final"))
        final=w.ask("readout",contexts=list(world.sealed))
        log.append("heldout_lock",{"contexts":world.sealed,**final})
        receipt=w.finish()
    if stderr.stat().st_size==0:
        stderr.unlink()
    return {**receipt,"probes":count,"setup_actions":count,"total_actions":2*count,
            "journal_sha256":sha256(path.read_bytes()).hexdigest(),"terminal_hash":log.previous}


def main(output):
    c=json.loads((HERE/"contract.json").read_bytes())
    if c["stage"]!="DEVELOPMENT_ONLY" or c["confirmation"]!="HOLD":
        raise ValueError("development-only launcher")
    if not BROKER_DB.is_file():
        raise RuntimeError("WAIT_RESOURCE:canonical CPU broker missing")
    sys.path.insert(0,str(BROKER_REPO))
    from pm_autonomous.adapters.windows import WindowsAdapter
    from pm_autonomous.broker import ResourceBroker
    adapter=WindowsAdapter()
    broker=ResourceBroker(BROKER_DB,adapter)
    lease=None
    start=time.process_time()
    roster={}
    try:
        lease=broker.acquire(resource="cpu",observation=adapter.observe_cpu().to_dict(),estimate=c["limits"]["total_cpu_seconds"],
                             agent_id="codex-track-b-inquiry-010",ttl=600)
        output.mkdir()
        proc=psutil.Process()
        utilization=psutil.cpu_percent(interval=0.5,percpu=True)
        affinity=min(proc.cpu_affinity(),key=lambda i: (utilization[i],i))
        proc.cpu_affinity([affinity])
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        names=["inquiry_010/"+n for n in ("core.py","world.py","run.py","evaluate.py","contract.json","CONTRACT_KO.md",
                                           "test_contract.py")]
        names.extend(("world_discovery_b/run.py","world_discovery_b/record.py","world_discovery_b/worlds.py"))
        m={"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip(),
           "start_kst":kst(),"contract":c,"source_lf_sha256":{n:sha256(source_bytes(ROOT/n)).hexdigest() for n in names},
           "lease":lease,"broker_owner":"codex-track-b-inquiry-010","affinity":affinity,
           "broker_code":subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=BROKER_REPO).strip()}
        write_new(output/"manifest.json",m)
        with tempfile.TemporaryDirectory(prefix="i10-core-") as staging:
            stage=Path(staging)
            (stage/"core.py").write_bytes(source_bytes(HERE/"core.py"))
            for family,ids in c["families"].items():
                for ident in ids:
                    world=World.generate(ident,family,c["holdout_contexts"])
                    for mode in c["modes"]:
                        for arm in c["arms"]:
                            tag=f"{ident}.{mode}.{arm}"
                            roster[tag]=collect(world,arm,mode,c,output,stage)
                            write_new(output/f"{tag}.resource.json",roster[tag])
                            used=time.process_time()-start+sum(x["worker_cpu_seconds"] for x in roster.values())
                            if used>c["limits"]["total_cpu_seconds"]:
                                raise RuntimeError("CPU cap")
        write_new(output/"collection.json",{"status":"COLLECTED","completed_kst":kst(),
                  "manifest_sha256":sha256((output/"manifest.json").read_bytes()).hexdigest(),
                  "journey":{tag:x["journal_sha256"] for tag,x in roster.items()},
                  "collector_cpu_seconds":time.process_time()-start})
    except BaseException as error:
        if lease is not None and output.is_dir() and (output/"manifest.json").exists():
            write_new(output/"failure.json",{"message":str(error),"completed_arms":list(roster)})
        raise
    finally:
        if lease is not None:
            used=time.process_time()-start+sum(x["worker_cpu_seconds"] for x in roster.values())
            broker.release(lease,actual=used)
            if output.is_dir() and (output/"manifest.json").exists():
                write_new(output/"CPU_RELEASE.json",{"lease":lease,"actual_seconds":used,"state":"RELEASED","owner":"codex-track-b-inquiry-010"})
        broker.close()


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
