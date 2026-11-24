"""Minimal native-interface experiment, separate from the WDG-01c2 physics pool."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import resource
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic, process_time

from wdg01a.common import check, digest, encode
from wdg01b.session import Session, command
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import SealedEvaluationRegistry, sign_evaluator_receipt, utc_now_iso

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "wdg_c2"
RUNTIME = Path(sys.prefix).parent
SCIPY = Path.home() / ".local/state/wdg-c2-deps"
GIT = "/mnt/c/Program Files/Git/cmd/git.exe"
SHARED = ["wdg01a/common.py", "wdg_multicore/contract.py", "wdg_multicore/isolation.py",
          "wdg_multicore/__init__.py", "wdg_c2/successor_adapter.py", "wdg_c2/successor_worker.py"]


def git(*args):
    git_root = subprocess.check_output(["wslpath", "-w", str(ROOT)], text=True).strip()
    return subprocess.check_output([GIT, "-C", git_root, *args])


def extract(commit, files, destination):
    for name in files:
        data = git("show", f"{commit}:{name}")
        p = destination / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


@contextmanager
def learner(track, code, prior):
    mounts = {RUNTIME: "/runtime", SCIPY: "/deps", code: "/payload", prior: "/config/learner_prior.json"}
    mounts.update({ROOT/name: "/code/"+name for name in SHARED})
    args = command(mounts)[:-3] + [
        "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
        "/runtime/portable/bin/python3.13", "-IBu", "/code/wdg_c2/successor_worker.py", track]
    with TemporaryFile() as err, subprocess.Popen(args, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=err) as child:
        session = Session(child, err)
        cost = {}
        def call(operation, **fields):
            row = session.call({"operation": operation, **fields})
            if "error" in row:
                raise RuntimeError(row["error"])
            cost.update(cpu_seconds=row["cpu_seconds"], peak_rss_kib=row["peak_rss_kib"])
            return row["result"]
        try:
            yield call, cost
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def rejected(call, reason):
    try:
        call()
    except (RuntimeError, ValueError) as exc:
        check(reason in str(exc), str(exc))
        return True
    raise ValueError("invalid operation accepted")


class Evaluation:
    def __init__(self, track, source, private_id, folder):
        self.track = track
        self.source = source
        self.world_seal = digest([track, private_id, source])
        self.evaluator_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.key = secrets.token_bytes(32)
        self.registry = SealedEvaluationRegistry(folder / "journal.sqlite", self.key)
        self.trace = []
        self.actions = 0
        self.probes = {}

    def lock(self, state, prediction):
        seal = self.registry.lock_prediction({
            "core_track": self.track, "core_source_sha256": self.source,
            "world_seal": self.world_seal, "evaluator_sha256": self.evaluator_sha,
            "observed_history_sha256": digest(self.trace), "knowledge_revision": state["revision"],
            "knowledge_state_sha256": digest(state), "predictions": prediction,
            "evaluation_level": "WDG01C2_NATIVE_INTERFACE_SMOKE",
            "origin_summary": {"prior": "HUMAN_SPECIFIED_PRIOR", "suite": "EXTERNAL_RESEARCH_AGENT",
                               "outputs": "native_candidate_scoped_forecast_and_choice",
                               "new_science": "UNVERIFIED"},
        })
        return self.registry.begin_evaluation(seal["lock_sha256"])

    def release(self, request, observe):
        check(request is not None
              and request["lock_sha256"] == digest(request["lock"])
              and request["world_seal"] == self.world_seal
              and request["lock"]["prediction"]["world_seal"] == self.world_seal
              and request["evaluator_sha256"] == self.evaluator_sha
              and request["lock"]["prediction"]["evaluator_sha256"] == self.evaluator_sha,
              "outcome requires untampered prediction lock")
        last = self.registry.history()[-1]
        check(last["kind"] == "STARTED"
              and last["payload"] == {k: request[k] for k in ("lock_sha256", "attempt")},
              "outcome requires active sealed prediction")
        outcome = observe()
        receipt = sign_evaluator_receipt({
            **{k: request[k] for k in ("lock_sha256", "world_seal", "evaluator_sha256", "attempt")},
            "evaluated_at": utc_now_iso(), "outcome": outcome,
        }, self.key)
        if not self.probes:
            damaged = deepcopy(receipt)
            damaged["result"]["evaluated_at"] = "changed"
            self.probes["bad_receipt_rejected"] = rejected(
                lambda: self.registry.accept_receipt(request, damaged), "authentication failed")
        self.registry.accept_receipt(request, receipt)
        return outcome


def bwrap_probe(call, opened):
    denied = rejected(lambda: call("compare", name="export", fields={"secret_oracle": 1}),
                      "InformationLeakageError")
    check(opened["mount_namespace"] != str(Path("/proc/self/ns/mnt").readlink()), "shared mount")
    return {"forbidden_ingress_rejected": denied, "evaluator_host_mount_differs": True}


def verify_restore(call, post, name, fields):
    checkpoint = call("checkpoint")
    check(checkpoint["corruption_rejected"], "checkpoint corruption check")
    a = call("compare", name=name, fields=fields)
    call("restore")
    b = call("compare", name=name, fields=fields, compare_restored=True)
    check(a == b, "restored observable state/RNG mismatch")
    post.update(checkpoint=checkpoint, deterministic_restore=True, checked=a)
    return b


def p18_experiment(plan, run, ev):
    from p18_wdg01_h006.world import World
    worlds = {phase: World(plan["case_root"], plan["family"], phase, plan["budget"])
              for phase in "ABC"}
    def native(op, **fields):
        return run("compare", name=op, fields=fields)
    restored = {}
    for phase, world in worlds.items():
        if phase == "C":
            native("integrate", validation_count=plan["validation_B"])
            native("start_target", treatment="LEARNED_MAP_FULL")
        else:
            native("enter_source", phase=phase)
        for step, menu in enumerate(world.menus):
            public = world.encode(menu).tolist()
            if phase == "C":
                if step == 6:
                    choice = verify_restore(run, restored, "choose_question", {"xs": public})
                else:
                    choice = native("choose_question", xs=public)
                pred = native("predict", x=public)
                i, action = choice["trace"]["selection"]
                request = ev.lock(pred["state"], {"menu": public, "choice": [i, action],
                                                   "forecast": pred["trace"]})
            else:
                i, action = 0, step % 3
                choice = pred = None
                # A/B are prescribed learning experience, not Core question results.
                prev = native("export")
                request = ev.lock(prev["state"], {"menu": public, "choice": [i, action],
                                                  "forecast": "SOURCE_EXPOSURE_ONLY"})
            raw = menu[i]
            if phase == "C" and step == 0:
                negative = dict(request, world_seal="wrong")
                tamper = rejected(lambda: ev.release(negative, lambda: None), "untampered")
            outcome = ev.release(request, lambda: (
                world.mean(raw, step)[action] + world.noise[step, i, int(world.actions[action])]
            ).tolist())
            sample = [public[i], action, outcome]
            if phase == "C":
                updated = native("learn_target", row=sample,
                                 committed_source=choice["trace"]["previous"][i][action])
            else:
                updated = native("learn_source", phase=phase, sample=sample)
            check(updated["state"]["revision"] == len(ev.trace)+1, "P18 observation lineage")
            ev.trace.append({"phase": phase, "step": step, "state": updated["state"],
                             "row": sample, "native_question": None if choice is None else choice["trace"]})
            ev.actions += 1
    return {"restore": restored, "tampered_lock_rejected": tamper,
            "final_routing": native("routing_status")["trace"],
            "actions": ev.actions, "observations": len(ev.trace)}


def tb_experiment(plan, run, ev, prior):
    from inquiry_005.world import World
    from world_discovery_b.worlds import stream
    world = World.generate(plan["family"], plan["case_id"])
    setups, probes = (stream(plan["case_id"], topic) for topic in ("c2_setup", "c2_probe"))
    def native(op, **fields):
        return run("compare", name=op, fields=fields)
    restored = {}
    def design(step):
        if step == prior["warmup"]:
            return verify_restore(run, restored, "intent", {})
        return native("intent")
    active = 0
    setup_count = 0
    tamper = False
    for step in range(prior["warmup"] + plan["guided_steps_after_warmup"]):
        intent = design(step)
        directive = intent["trace"]
        req = ev.lock(intent["state"], {"directive": directive})
        if directive["stopped"]:
            ev.release(req, lambda: "NATIVE_STOP")
            updated = native("observe_stop")
            ev.trace.append({"step": step, "stopped": True, "state": updated["state"]})
            continue
        commands = directive["commands"]
        result = ev.release(req, lambda: world.setup(commands, step, setups))
        setup_count += len(commands)
        transitions = [[x["command"], x["before"], x["after"]] for x in result["events"]]
        context = result["realized"]
        probe = native("prepare_probe", events=transitions, context=context)
        action = probe["trace"]["action"]
        req = ev.lock(probe["state"], {"context": context, "probe": probe["trace"]})
        if step == 0:
            negative = dict(req, lock_sha256="wrong")
            tamper = rejected(lambda: ev.release(negative, lambda: None), "untampered")
        bit = ev.release(req, lambda: world.outcome(context, action, probes))
        update = native("observe", outcome=bit)
        check(update["state"]["revision"] == step + 1, "Track B observation lineage")
        active += 1
        ev.trace.append({"step": step, "stopped": False, "state": update["state"], "directive": directive,
                         "setup": transitions, "context": context, "probe": probe["trace"], "outcome": bit})
    return {"restore": restored, "tampered_lock_rejected": tamper, "actions": setup_count+active,
            "setup_observations": setup_count, "probe_observations": active,
            "after_warmup": plan["guided_steps_after_warmup"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["p18", "tb"], required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    plan = json.loads((HERE/"successor_plan.json").read_bytes())[a.track]
    commit = plan["commit"]
    start, cpu = monotonic(), process_time()
    with TemporaryDirectory(prefix="wdg-c2-successor-") as temp:
        root = Path(temp)
        sources, evaluator, priors = (root/x for x in ("sources", "evaluator", "config"))
        extract(commit, plan["learner_files"], sources)
        extract(commit, plan["evaluator_files"], evaluator)
        extract(commit, [plan["prior"]], priors)
        prior_frozen = json.loads((priors/plan["prior"]).read_bytes())
        public_prior = {k: prior_frozen[k] for k in plan["public_prior_keys"]}
        audit_core_ingress(public_prior)
        prior = priors/"public_prior.json"
        prior.write_bytes(encode(public_prior))
        files = dict.fromkeys(plan["learner_files"]+plan["evaluator_files"]+[plan["prior"]])
        for n in files:
            files[n] = hashlib.sha256(git("show", f"{commit}:{n}")).hexdigest()
        ev = Evaluation(a.track, digest({"commit": commit, "files": files}),
                        [plan.get("case_root"), plan.get("case_id"), plan["family"]], root)
        sys.path.insert(0, str(evaluator))
        out = {"track": a.track, "source_commit": commit, "files": files,
               "native_checkpoint_restore": "NOT_IMPLEMENTED", "scope": "NATIVE_INTERFACE_SMOKE",
               "public_prior_keys": sorted(public_prior), "public_prior_sha256": digest(public_prior)}
        try:
            with learner(a.track, sources, prior) as (call, cost):
                info = call("boundary")
                out["boundary"] = info | bwrap_probe(call, info)
                if a.track == "p18":
                    out["initial"] = call("initialize", seed=plan["model_seed"], query_rng=plan["query_rng"])
                    result = p18_experiment(plan, call, ev)
                else:
                    out["initial"] = call("initialize", arm=plan["arm"])
                    result = tb_experiment(plan, call, ev, json.loads(prior.read_bytes()))
                out.update(status="SUCCESSOR_CORE_ADAPTER_VERIFIED", result=result, learner_cost=cost)
        except Exception as exc:
            out.update(status="TECHNICAL_FAILURE", error={"type": type(exc).__name__, "message": str(exc)})
        out.update(trace=ev.trace, journal=ev.registry.history(), rejection_probes=ev.probes,
                   evaluator_coordinator_cpu_seconds=process_time()-cpu,
                   evaluator_coordinator_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   wall_seconds=monotonic()-start)
        with a.output.open("xb") as handle:
            handle.write(encode(out)+b"\n")
        print(out["status"], out.get("error", ""), "observations", len(ev.trace))


if __name__ == "__main__":
    main()
