"""Prospective verification and strictly action-only evaluation in new 024 worlds."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from inquiry_010.run import BROKER_DB, BROKER_REPO, source_bytes
from world_discovery_b.record import Journal, digest
from world_discovery_b.run import kst, staged_worker, write_new
from world_discovery_b.worlds import stream

from inquiry_023 import run as prior
from inquiry_023.world import DynamicalWorld23, LiveChain


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN_CORE = "203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4"
PINS = prior.PINS + tuple(f"inquiry_024/{n}" for n in ("contract.json","CONTRACT_KO.md","run.py","policy.py","evaluate.py","test_contract.py"))


def load_contract():
    return {**json.loads((prior.HERE/"contract.json").read_bytes()),**json.loads((HERE/"contract.json").read_bytes())}


def stage_worker(path):
    for target,source in (("core.py",HERE/"policy.py"),("prior23.py",prior.HERE/"policy.py"),
                          ("dsl_rec.py",prior.HERE/"dsl_rec.py"),("baselines.py",prior.HERE/"baselines.py")):
        (path/target).write_bytes(source_bytes(source))


def collect_world(output, stage, ident, family, c):
    path = output/f"{ident}.jsonl"
    journal = Journal(path)
    world = DynamicalWorld23.generate(ident,family)
    with staged_worker(stage,output/f"{ident}.stderr",c["limits"]) as proc:
        keys = ("verify_steps","min_guard_mean_gain","log_iid_evidence_min","null_fallback_margin","action_only_steps")
        p = proc.ask("init",config=prior.policy_inputs(c),guard={k:c[k] for k in keys})
        journal.append("init",{"id":ident,"family":family,**p})
        assay = prior.Collect(proc,journal,world,c)
        try:
            assay.train()
            chain = LiveChain(world,"prospective")
            for _ in range(c["warmup"]):
                assay.step("prospective",chain,chain.action(),"warmup")
            proc.ask("start_guard")
            for _ in range(c["verify_steps"]):
                assay.step("prospective",chain,chain.action(),"verify")
            routes = journal.append("guard_lock",proc.ask("finish_guard"))
            state = proc.ask("checkpoint")
            cp = journal.append("checkpoint",state)
            actions = [chain.action("unseen_path",i) for i in range(c["action_only_steps"])]
            sealed = journal.append("action_only_lock",{"actions":actions,"checkpoint":cp,"routes":routes,
                                     "predictions":proc.ask("action_only",actions=actions)})
            eval_actions = actions + [chain.action() for _ in range(c["filter_steps"]-len(actions))]
            for a in eval_actions:
                assay.step("prospective",chain,a,"score",choice_lock=sealed)
            costs = proc.ask("tally")["cost"]
            journal.append("cost",{"physical":dict(assay.physical),"cost":costs})
            receipt = proc.finish()
        except BaseException:
            if proc.process.poll() is None:
                try:
                    proc.measure()
                except RuntimeError:
                    pass
            write_new(output/f"{ident}.partial.json",{"worker_cpu_seconds":proc.cpu,"worker_peak_rss_bytes":proc.peak_rss,
                      "physical_interactions":dict(assay.physical),"partial_tip":journal.previous})
            raise
    row = {**receipt,"physical_interactions":dict(assay.physical),"cpu_counts":costs,
           "sha256":sha256(path.read_bytes()).hexdigest(),"tip":journal.previous,"bytes":path.stat().st_size}
    write_new(output/f"{ident}.resource.json",row)
    return row


def run(output):
    c = load_contract()
    if c["stage"] != "DEVELOPMENT_ONLY" or c["confirmation"] != "HOLD" or c["official_confirmation_seeds_allowed"] != 0:
        raise ValueError("this collector only permits development")
    if output.exists() or not BROKER_DB.is_file():
        raise ValueError("new output and broker are required")
    head = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    hashes = {}
    for name in PINS:
        blob = subprocess.check_output(["git","show",f"{head}:{name}"],cwd=ROOT)
        hashes[name] = sha256(blob).hexdigest()
        if blob != source_bytes(ROOT/name):
            raise ValueError(f"dirty pinned path: {name}")
    if hashes["world_discovery_b/core.py"] != FROZEN_CORE:
        raise ValueError("protected baseline changed")
    sys.path.insert(0,str(BROKER_REPO))
    from pm_autonomous.adapters.windows import WindowsAdapter
    from pm_autonomous.broker import ResourceBroker
    adapter = WindowsAdapter()
    broker = ResourceBroker(BROKER_DB,adapter)
    lease, roster = None, {}
    started = time.process_time()
    try:
        lease = broker.acquire(resource="cpu",observation=adapter.observe_cpu().to_dict(),
                               estimate=c["limits"]["total_cpu_seconds"],agent_id="codex-track-b-inquiry-024",ttl=1200)
        output.mkdir()
        proc = psutil.Process()
        samples = psutil.cpu_percent(interval=.3,percpu=True)
        affinity = min(proc.cpu_affinity(),key=lambda x:(samples[x],x))
        proc.cpu_affinity([affinity])
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        write_new(output/"manifest.json",{"contract":c,"code_commit":head,"lease":lease,"processor":affinity,
                  "pinned_lf":hashes,"start_kst":kst(),"study_id":"H-B-INQUIRY-024","execution":output.name})
        with tempfile.TemporaryDirectory(prefix="di24-worker-") as temp:
            stage_worker(Path(temp))
            for family, ids in c["families"].items():
                for ident in ids:
                    roster[ident] = collect_world(output,Path(temp),ident,family,c)
                    used = time.process_time()-started+sum(x["worker_cpu_seconds"] for x in roster.values())
                    if used > c["limits"]["total_cpu_seconds"]:
                        raise RuntimeError("study CPU cap")
        write_new(output/"collection.json",{"status":"COLLECTED","done_kst":kst(),"roster":roster,
                  "manifest_sha256":sha256((output/"manifest.json").read_bytes()).hexdigest()})
    except BaseException as exc:
        if (output/"manifest.json").is_file():
            write_new(output/"failure.json",{"error":str(exc),"complete_chains":list(roster)})
        raise
    finally:
        if lease:
            partial = sum(json.loads(p.read_bytes())["worker_cpu_seconds"] for p in output.glob("*.partial.json"))
            used = time.process_time()-started+sum(x["worker_cpu_seconds"] for x in roster.values())+partial
            try:
                broker.release(lease,actual=used)
            finally:
                broker.close()
            if (output/"manifest.json").is_file():
                write_new(output/"CPU_RELEASE.json",{"lease":lease,"status":"RELEASED","cpu":used})
        else:
            broker.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
