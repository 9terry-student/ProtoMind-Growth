"""Over pinned c1 models, evaluate each c2 eligible root in its registered order."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import argparse
import json
import secrets
import subprocess
from tempfile import TemporaryFile
from time import monotonic

from wdg01a.common import check, digest, encode
from wdg01b.session import Session, command
from wdg_c0.run import mounts
from wdg_c1.run import seal, expect_error
from wdg_multicore.isolation import SealedEvaluationRegistry

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/"wdg_c3"


@contextmanager
def launch(role, key, physics):
    files = mounts(role, "tb", key)
    extra = ["wdg_c3/tb_worker.py"]
    if role == "learner":
        extra += ["wdg_c1/learner.py","wdg_c3/tb_learner.py"]
    else:
        extra += ["wdg_c1/evaluator.py","wdg_c1/worlds.py","wdg_c3/tb_eval.py"]
        files[physics] = "/private/physics.json"
    files.update({ROOT/p: "/repo/"+p for p in extra})
    args = command(files)[:-3] + [
        "--setenv","OPENBLAS_NUM_THREADS","1","--setenv","OMP_NUM_THREADS","1",
        "--setenv","USER","wdg","--setenv","LOGNAME","wdg","--setenv","HOME","/tmp",
        "--setenv","MKL_NUM_THREADS","1",
        "/runtime/portable/bin/python3.13","-IBu","/repo/wdg_c3/tb_worker.py",role]
    with TemporaryFile() as err, subprocess.Popen(args, stdin=subprocess.PIPE,
              stdout=subprocess.PIPE, stderr=err) as child:
        session, cost = Session(child,err), {}
        def call(operation, **kwargs):
            r = session.call({"operation":operation,**kwargs})
            if "error" in r:
                raise RuntimeError(r["error"])
            cost.update(cpu_seconds=r["cpu"], peak_rss_kib=r["rss"])
            return r["result"]
        try:
            yield call, cost
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def run(target, cfg, physics, seed, remap, code, diagnostic):
    start = monotonic()
    def elapsed():
        check(monotonic()-start <= cfg["wall_each_seconds"],"root wall budget")
    key = target/"key"
    key.write_bytes(b"WDG_C0_PRIVATE_VAULT_MARKER"+secrets.token_bytes(32))
    key.chmod(0o600)
    reg = SealedEvaluationRegistry(target/"journal.sqlite", key.read_bytes())
    with ExitStack() as stack:
        ev, ev_cost = stack.enter_context(launch("evaluator", key, physics))
        roles = {}
        costs = {"evaluator": ev_cost}
        opened=ev("init", seed=seed, spec_config=cfg, remap=remap, code_hash=digest(code))
        check(opened["key_available"],"missing private evaluator key")
        for role in ("native","fresh","strong"):
            worker,cost = stack.enter_context(launch("learner", key, physics))
            init = worker("init",track="tb",seed=cfg["seed"],
                          arm="STRONG_GENERAL_LEARNER" if role=="strong" else "SAME_CORE_REUSE")
            boundary = worker("boundary")
            check(boundary["mount_ns"]!=opened["mount_ns"] and not boundary["af_inet_routes"]
                  and boundary["guard_blocked"] and all(boundary[k] for k in
                  ("python_isolated","vault_denied","readonly","proc_vault_absent","env_key_absent")),
                  "learner isolation")
            roles[role] = (worker,init,boundary)
            costs[role] = cost
        native, initial, _ = roles["native"]
        training = ev("data",domain="A")
        check(len(training)==cfg["episodes"] and all(len(x["actions"])==cfg["steps"] for x in training),
              "unexpected source exposure")
        phases={"native": [],"strong": []}
        tests={}
        if diagnostic:
            tests["guard"] = expect_error(lambda: native(
                "measures",public={"true_spec":1}),"InformationLeakageError")
        for row in training:
            for arm in phases:
                phases[arm].append(roles[arm][0]("observe",payload=row))
            elapsed()
        public = opened["public"]["native"]
        pinned = native("pin_a",public=public)
        check(pinned["token"]==initial["token"],"model identity changed")
        direct = native("direct",public=public)
        records = {}
        for view,p in opened["public"].items():
            elapsed()
            predictions={k: roles[k][0]("measures", public=p) for k in roles}
            predictions.update({
                "no_slot":native("measures",public=p,component="relations"),
                "sham":native("measures",public=p,component="slot:-1"),
            })
            check(predictions["native"]==predictions["sham"],"sham changed output")
            predictions.update({f"slot:{slot}":native("measures",public=p,component=f"slot:{slot}")
                                for slot in pinned["checkpoint"]["slots"]})
            records[view]=seal(reg,ev,opened,"tb",view,"pre",predictions,{"code":code})
            if diagnostic and view=="native":
                r=reg.history()[0]["payload"]
                modified = {**r["lock"], "prediction": {}}
                tests["bad_lock"] = expect_error(lambda: ev("score",request={
                    "lock":modified,"lock_sha256":r["lock_sha256"],"attempt":"negative"}),"KeyError")
                datum=reg.history()[-1]["payload"]
                from copy import deepcopy
                damaged=deepcopy(datum["receipt"])
                damaged["result"]["evaluated_at"]="modified"
                tests["bad_receipt"]=expect_error(lambda: reg.accept_receipt(datum,damaged),
                                                   "authentication failed")
        private=ev("private_audit")
        check(private["physics"]["root"]==seed,"private result root mismatch")
        check(all(x["peak_rss_kib"]<=cfg["rss_limit_kib"] for x in costs.values()),"rss cap")
        elapsed()
        return {"seed":seed,"status":"COMPLETED","training":training,"learning_trace":phases,
                "checkpoint":pinned["checkpoint"],"native_direct_sha256":direct,
                "boundaries":{k:v[2] for k,v in roles.items()}, "planning":records,
                "public":opened["public"],"private":private,"journal":reg.history(),
                "tests":tests,"costs":costs,"seconds":monotonic()-start,
                "final":native("provenance_attestation")}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args()
    from .freeze import verified
    cfg, stamp=verified()
    a.output.mkdir(parents=True,exist_ok=False)
    cfg=cfg["tb"]
    src=ROOT/cfg["physics_path"]
    pool=json.loads(src.read_bytes())
    eligible=pool["summary"]["eligible"]
    check(len(eligible)==13 and pool["science_sha256"]==cfg["physics_digest"],"wrong physics pool")
    for index,seed in enumerate(eligible):
        folder=a.output/str(seed)
        folder.mkdir()
        try:
            row=run(folder,cfg,src,seed,index in cfg["remap_root_indices"],stamp["code"],index==0)
        except Exception as exc:
            row={"seed":seed,"status":"TECHNICAL_FAILURE","type":type(exc).__name__,"error":str(exc)}
        (folder/"result.json").write_bytes(encode(row)+b"\n")
        print(seed,row["status"],row.get("error",""),flush=True)


if __name__=="__main__":
    main()
