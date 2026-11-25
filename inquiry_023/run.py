"""Harness for 023. Only public actions, observations and unlocked outcomes cross IPC."""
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

from .world import DynamicalWorld23, LiveChain


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN_CORE = "203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4"
PINS = tuple(f"inquiry_023/{n}" for n in (
    "__init__.py", "world.py", "dsl_rec.py", "baselines.py", "policy.py", "run.py", "evaluate.py",
    "test_contract.py", "contract.json", "CONTRACT_KO.md", "PRIOR_AUDIT_022_KO.md",
)) + ("inquiry_010/run.py", "world_discovery_b/worlds.py", "world_discovery_b/record.py",
      "world_discovery_b/run.py", "world_discovery_b/core.py")
ACTIVE, PASSIVE, BALANCED = "ACTIVE-STATE-IG", "PASSIVE-OBSERVE", "BALANCED-RANDOM-ACTION"
C_ARMS = (ACTIVE, PASSIVE, BALANCED)


def stage_worker(folder):
    for name, orig in (("core.py", "policy.py"), ("dsl_rec.py", "dsl_rec.py"), ("baselines.py", "baselines.py")):
        (folder/name).write_bytes(source_bytes(HERE/orig))


def policy_inputs(c):
    return {key:c[key] for key in ("train_steps","train_fit_steps","short_window_len","long_window_len",
           "synth_budget","window_selection_margin","latent_gate_cost","iv_min_point_shift","iv_min_changed_steps")}


def public(step):
    return {k:step[k] for k in ("o","a","y")}


class Collect:
    def __init__(self, core, journal, world, cfg):
        self.core = core
        self.log = journal
        self.w = world
        self.c = cfg
        self.physical = Counter()
        self.provenance = Counter()

    def train(self):
        chain = LiveChain(self.w,"train")
        path = chain.path([chain.action() for _ in range(self.c["train_steps"])])
        seal = self.log.append("train_settings_lock",{"path":path})
        observations = [chain.step(row["a"]) for row in path]
        seq = [public(step) for step in observations]
        self.log.append("training_observed",{"lock":seal,"observations":observations})
        self.physical["train"] += len(seq)
        self.provenance["train_wire_bytes"] = len(json.dumps(seq,separators=(",",":")).encode("ascii"))
        opaque_lottery = stream(self.w.ident,"di23-policy-lottery").getrandbits(64)
        learned = self.core.ask("train",seq=seq,lottery=opaque_lottery)
        if set(learned["storage_bytes"]) != set(self.c["policies"]):
            raise ValueError("training did not instantiate the full contract roster")
        self.log.append("learned",{"training_lock":seal,"lottery":opaque_lottery,**learned})

    def begin(self, scope, tag, active=False):
        p = self.core.ask("reset",active_only=active)
        self.log.append("episode",{"scope":scope,"tag":tag,**p})
        return LiveChain(self.w,tag)

    def step(self, scope, chain, action, split, choice_lock=None, panel_lock=None):
        p = self.core.ask("forecast",o=chain.observation,a=action)
        lock = self.log.append("prediction_lock",{"scope":scope,"split":split,"t":chain.time,"o":chain.observation,
                               "a":action,"choice_lock":choice_lock,"panel_lock":panel_lock,**p})
        row = chain.step(action)
        observed = self.log.append("observed",{"lock":lock,"row":row,"scope":scope,
                                   "split":split,"returned_to_core":True})
        self.core.ask("observe",y=row["y"])
        self.log.append("revealed",{"observed":observed,"scope":scope})
        self.physical[scope] += 1

    def warm(self, scope, chain):
        for _ in range(self.c["eval_warmup_steps"]):
            self.step(scope,chain,chain.action(),"warmup")
        checkpoint = self.core.ask("checkpoint")
        if digest(checkpoint["checkpoint"]) != checkpoint["sha256"]:
            raise ValueError("worker checkpoint is not self-consistent")
        return self.log.append("checkpoint",{"scope":scope,**checkpoint})

    def horizon(self, scope, chain, path, checkpoint, filtered=False, interventions=False):
        forecast = self.core.ask("open",path=path)
        lock = self.log.append("open_prediction_lock",{"scope":scope,"checkpoint":checkpoint,
                               "path":path,"predictions":forecast})
        if interventions:
            trial = self.core.ask("interventions",path=path)
            self.log.append("intervention_lock",{"scope":scope,"lock":lock,**trial})
        for index,row in enumerate(path):
            if row["o"] != chain.observation:
                raise ValueError("forecast context diverged from the exogenous sensor stream")
            if filtered:
                self.step(scope,chain,row["a"],"score",panel_lock=lock)
            else:
                result = chain.step(row["a"])
                self.log.append("sealed_observed",{"scope":scope,"lock":lock,"index":index,"row":result,
                                                   "returned_to_core":False})
                self.physical[scope] += 1

    def a_b(self):
        chain = self.begin("primary","primary")
        checkpoint = self.warm("primary",chain)
        path = chain.path([chain.action() for _ in range(self.c["eval_rollout_steps"])])
        self.horizon("primary",chain,path,checkpoint,filtered=True,interventions=True)
        chain = self.begin("unseen","unseen")
        checkpoint = self.warm("unseen",chain)
        path = chain.path([chain.action("unseen_path",i) for i in range(self.c["eval_unseen_path_steps"])])
        self.horizon("unseen",chain,path,checkpoint)
        if self.w.family in self.c["shift_families"]:
            chain = self.begin("shift","shift")
            checkpoint = self.warm("shift",chain)
            chain.world = DynamicalWorld23.generate(self.w.ident,self.c["shift_target"])
            self.log.append("mechanism_changed",{"scope":"shift","at":chain.time,"family":chain.world.family,"reset":False})
            path = chain.path([chain.action() for _ in range(self.c["eval_unseen_path_steps"])])
            self.horizon("shift",chain,path,checkpoint)

    def c_live(self):
        for arm in C_ARMS:
            chain = self.begin(arm,"active-shared",active=True)
            self.warm(arm,chain)
            rng = stream(self.w.ident,"di23-balanced")
            balance = []
            for _ in range(0,self.c["exp_c_probe_steps"],4):
                cycle = list(range(4))
                rng.shuffle(cycle)
                balance.extend(cycle)
            for t in range(self.c["exp_c_probe_steps"]):
                passive = chain.action()
                if arm == ACTIVE:
                    scores = self.core.ask("select",o=chain.observation,fallback=passive)
                    action = scores["choice"]
                else:
                    action = passive if arm == PASSIVE else balance[t]
                    scores = {"choice":action,"scores":None}
                lock = self.log.append("action_lock",{"scope":arm,"t":chain.time,"o":chain.observation,**scores})
                self.step(arm,chain,action,"probe",choice_lock=lock)
            self.log.append("post_probe_checkpoint",{"scope":arm,**self.core.ask("checkpoint")})
            for _ in range(self.c["exp_c_eval_steps"]):
                self.step(arm,chain,chain.action(),"score")


def collect_world(output, stage, ident, family, c):
    path = output/f"{ident}.jsonl"
    stderr = output/f"{ident}.stderr"
    journal = Journal(path)
    world = DynamicalWorld23.generate(ident,family)
    with staged_worker(stage,stderr,c["limits"]) as core:
        journal.append("init",{"id":ident,"family":family,**core.ask("init",config=policy_inputs(c))})
        run = Collect(core,journal,world,c)
        try:
            run.train()
            run.a_b()
            if family in c["exp_c_families"]:
                run.c_live()
            tallies = core.ask("tally")
            journal.append("cost",{"physical":dict(run.physical),"provenance":dict(run.provenance),**tallies})
            worker = core.finish()
        except BaseException:
            if core.process.poll() is None:
                try:
                    core.measure()
                except RuntimeError:
                    pass
            write_new(output/f"{ident}.partial.json",{"worker_cpu_seconds":core.cpu,"worker_peak_rss_bytes":core.peak_rss,
                      "physical_interactions":dict(run.physical),"partial_tip":journal.previous})
            raise
    row = {**worker,"physical_interactions":dict(run.physical),"cpu_counts":tallies["cost"],
           "sha256":sha256(path.read_bytes()).hexdigest(),"tip":journal.previous,"bytes":path.stat().st_size}
    write_new(output/f"{ident}.resource.json",row)
    return row


def run(output):
    c = json.loads((HERE/"contract.json").read_bytes())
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
                               estimate=c["limits"]["total_cpu_seconds"],agent_id="codex-track-b-inquiry-023",ttl=1200)
        output.mkdir()
        proc = psutil.Process()
        samples = psutil.cpu_percent(interval=.3,percpu=True)
        affinity = min(proc.cpu_affinity(),key=lambda x:(samples[x],x))
        proc.cpu_affinity([affinity])
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        write_new(output/"manifest.json",{"contract":c,"code_commit":head,"lease":lease,"processor":affinity,
                  "pinned_lf":hashes,"start_kst":kst(),"study_id":"H-B-INQUIRY-023","execution":output.name})
        with tempfile.TemporaryDirectory(prefix="di23-worker-") as temp:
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
