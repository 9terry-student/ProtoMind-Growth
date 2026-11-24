"""Run preregistered native causal diagnostics in distinct mount namespaces."""
import argparse
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
from time import monotonic

from wdg_c0.run import ROOT, RUNTIME, VENDOR, mounts, save, read
from wdg01a.common import check, digest
from wdg01b.session import Session
from wdg_multicore.isolation import SealedEvaluationRegistry

HERE=ROOT/"wdg_c1"


def freeze():
    import importlib.metadata as im
    native=[*VENDOR.glob("**/*.py"),*VENDOR.glob("**/protocol.json")]
    files=[*HERE.glob("*.py"),*HERE.glob("*.json"),ROOT/"wdg01a/common.py",ROOT/"wdg01b/session.py",
           ROOT/"wdg_c0/run.py",ROOT/"wdg_c0/learner.py",ROOT/"wdg_c0/provenance.py",
           *(ROOT/"wdg_multicore").glob("*.py"),*native,VENDOR/"VENDOR_MANIFEST.json"]
    return {"code":{p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                   for p in sorted(files) if p.name!="frozen.json"},
            "python":sys.version.split()[0],
            "runtime_files":{"coordinator_python":sha256(Path(sys.executable).resolve().read_bytes()).hexdigest(),
                             "sandbox_python":sha256((RUNTIME/"portable/bin/python3.13").read_bytes()).hexdigest(),
                             "bwrap":sha256(Path("/usr/bin/bwrap").read_bytes()).hexdigest()},
            "dependencies":{name:{"version":im.version(name),
                                  "record_sha256":sha256(im.distribution(name).read_text("RECORD").encode()).hexdigest()}
                            for name in ("numpy","torch","psutil","filelock","sympy","networkx","jinja2",
                                         "fsspec","typing-extensions","setuptools","MarkupSafe","mpmath")}}


@contextmanager
def launch(role,track,key):
    args=["bwrap","--unshare-all","--unshare-user","--disable-userns","--new-session",
          "--die-with-parent","--cap-drop","ALL","--clearenv","--ro-bind","/usr","/usr",
          "--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64","--dev","/dev","--proc","/proc",
          "--tmpfs","/tmp","--chdir","/tmp"]
    for path in ("/usr/lib/wsl","/usr/lib/modules"):
        if Path(path).is_dir():
            args+=["--tmpfs",path]
    for k,v in {"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                "USER":"wdg","LOGNAME":"wdg","HOME":"/tmp"}.items():
        args+=["--setenv",k,v]
    files=mounts(role,track,key)
    for name in (["rpc.py","learner.py"] if role=="learner" else ["rpc.py","evaluator.py","worlds.py"]):
        files[HERE/name]="/repo/wdg_c1/"+name
    for source,dest in files.items():
        args+=["--ro-bind",str(source.resolve(strict=True)),dest]
    args+=["/runtime/portable/bin/python3.13","-IBu","/repo/wdg_c1/rpc.py",role]
    with tempfile.TemporaryFile() as stderr, subprocess.Popen(args,stdin=subprocess.PIPE,
                   stdout=subprocess.PIPE,stderr=stderr) as proc:
        s=Session(proc,stderr)
        stats={}
        def call(op,**fields):
            r=s.call({"operation":op,**fields})
            if "error" in r:
                raise RuntimeError(r["error"])
            stats.update(cpu_seconds=r["cpu"],peak_rss_kib=r["rss"])
            return r["result"]
        try:
            yield call,stats
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def forecast(role,opened,domain,component="native"):
    return role("measures",public=opened["public"][domain],component=component)


def seal(reg,eval_role,opened,track,domain,phase,predictions,stamp):
    state={k:x["state"] for k,x in predictions.items()}
    bundle={"domain":domain,"phase":phase,"world_seal":opened["world_seal"],
            "core_track":track,"core_source_sha256":digest(stamp["code"]),
            "evaluator_sha256":opened["evaluator_sha256"],"public_sha256":digest(opened["public"][domain]),
            "observed_history_sha256":digest(state),"knowledge_revision":max(r["knowledge_revision"] for r in state.values()),
            "knowledge_state_sha256":digest(state),"states":state,
            "predictions":{k:x["prediction"] for k,x in predictions.items()},"evaluation_level":"LEVEL_1_NATIVE",
            "origin_summary":{"hypothesis":"EXTERNAL_RESEARCH_AGENT","interventions":"ADAPTER_EXTERNAL",
                              "outputs":"PINNED_CORE_FORECAST_OR_ACTION","theory":"NOT_IMPLEMENTED"}}
    locked=reg.lock_prediction(bundle)
    req=reg.begin_evaluation(locked["lock_sha256"])
    return reg.accept_receipt(req,eval_role("score",request=req))


def expect_error(call,needle):
    try:
        call()
    except (RuntimeError,ValueError) as exc:
        check(needle in str(exc),f"wrong rejection: {exc}")
        return True
    raise ValueError("invalid input accepted")


def experiment(folder,track,seed,design,stamp,probe):
    key=b"WDG_C0_PRIVATE_VAULT_MARKER"+secrets.token_bytes(32)
    key_path=folder/"key"
    key_path.write_bytes(key)
    key_path.chmod(0o600)
    reg=SealedEvaluationRegistry(folder/"journal.sqlite",key)
    with ExitStack() as pool:
        ev, ev_cost=pool.enter_context(launch("evaluator",track,key_path))
        opened=ev("init",track=track,seed=seed,design=design)
        check(opened["key_available"],"evaluator missing isolated key")
        models,cost,guards={}, {}, {}
        roles=("native","fresh","strong") if track=="p18" else ("native","fresh")
        for role in roles:
            worker,meter=pool.enter_context(launch("learner",track,key_path))
            token=worker("init",track=track,
                         arm="STRONG_GENERAL_LEARNER" if role=="strong" else "SAME_CORE_REUSE",
                         seed=design["learner_seed"])["token"]
            b=worker("boundary")
            checks=("python_isolated","vault_denied","readonly","evaluator_source_absent","proc_vault_absent","env_key_absent")
            check(all(b[k] for k in checks) and b["mount_ns"]!=opened["mount_ns"]
                  and b["af_inet_routes"]==0 and b["guard_blocked"],"sandbox boundary")
            guards[role]=b
            models[role]=worker
            cost[role]=meter
            if role=="native":
                native_token=token
        n=models["native"]
        training={"A":ev("data",domain="A")}
        invalid={}
        if probe:
            invalid["early_outcome_rejected"]=expect_error(lambda: ev("data",domain="native"),
                                                          "before all pre-predictions")
            invalid["illegal_ingress_rejected"]=expect_error(
                lambda: n("measures",public={"true_spec":[]} ),"InformationLeakageError")
        for row in training["A"]:
            n("observe",payload=row)
            if track=="p18":
                models["strong"]("observe",payload=row)
        pin=n("pin_a",public=opened["public"]["A"])
        check(pin["token"]==native_token,"instance replaced")
        direct=n("direct",public=opened["public"]["A"])
        def scored(domain,phase,answers):
            return seal(reg,ev,opened,track,domain,phase,answers,stamp)
        a_base=forecast(n,opened,"A")
        before={"A":scored("A","baseline",{"native":a_base})}
        names=[x for x in opened["public"] if x!="A"]
        variants={} if track=="p18" else {
            "mask:"+x:x for x in ("relations","base_lut","base_decay","cross","relations_cross","slot_gates",
                                   *[f"slot:{slot}" for slot in pin["checkpoint"]["slots"]])}
        for domain in names:
            arms={k:forecast(v,opened,domain) for k,v in models.items()}
            arms.update({k:forecast(n,opened,domain,v) for k,v in variants.items()})
            before[domain]=scored(domain,"pre",arms)
        if probe:
            lock=next(x["payload"] for x in reg.history() if x["kind"]=="LOCK")
            altered=deepcopy(lock["lock"])
            altered["prediction"]["predictions"]={}
            invalid["modified_prediction_rejected"]=expect_error(lambda:ev(
                "score",request={"lock":altered,"lock_sha256":lock["lock_sha256"],"attempt":"test"}),"lock verification")
            last=reg.history()[-1]["payload"]
            bad=deepcopy(last["receipt"])
            bad["result"]["evaluated_at"]="altered"
            invalid["corrupt_receipt_rejected"]=expect_error(lambda:reg.accept_receipt(last,bad),"receipt authentication failed")
        private=ev("private_audit")
        updates,post={},{}
        if track=="p18":
            for domain in names:
                rows=ev("data",domain=domain)
                training[domain]=rows
                arms=("native","reverse","reset_adam","balanced_replay","b_only") if domain in ("native","shift") else ("native",)
                after_a={"separate":a_base}
                after_b={}
                updates[domain]={}
                for arm in arms:
                    row=n("update_p18",rows=rows,mode=arm)
                    check(row["token"]==native_token and row["state"]["knowledge_revision"]==
                          pin["checkpoint"]["state"]["knowledge_revision"]+len(rows),"missing parent lineage")
                    row["lineage"]=row["lineage"][:]
                    updates[domain][arm]=row
                    after_a[arm]=forecast(n,opened,"A")
                    after_b[arm]=forecast(n,opened,domain)
                    if arm=="native" and domain in ("native","shift"):
                        for c in ("encoder","head","both"):
                            after_a["restore:"+c]=forecast(n,opened,"A",c)
                            after_b["restore:"+c]=forecast(n,opened,domain,c)
                if domain=="native":
                    models["fresh"]("update_p18",rows=rows,mode="fresh")
                    updates[domain]["strong"]=models["strong"]("update_p18",rows=rows,mode="fresh")
                    after_b["fresh"]=forecast(models["fresh"],opened,domain)
                    after_b["separate"]=after_b["fresh"]
                    after_b["strong"]=forecast(models["strong"],opened,domain)
                post[domain]={"A":scored("A","post:"+domain,after_a),
                              "B":scored(domain,"post",after_b)}
        else:
            rows=ev("data",domain="native")
            training["native"]=rows
            for row in rows:
                n("observe",payload=row)
                models["fresh"]("observe",payload=row)
            after=n("report")
            check(after["token"]==native_token and after["state"]["knowledge_revision"]==
                  pin["checkpoint"]["state"]["knowledge_revision"]+len(rows),"continuity failure")
            updates["native"]=after
            post["native"]={"A":scored("A","post",{"native":forecast(n,opened,"A")}),
                            "B":scored("native","post",{k:forecast(v,opened,"native") for k,v in models.items()})}
        check(all(x["peak_rss_kib"]<=design["rss_limit_kib"] for x in [ev_cost,*cost.values()]),"RSS cap")
        return {"track":track,"seed":seed,"a_checkpoint":pin,"direct_forecast":direct,"tests":invalid,
                "boundaries":guards,"public":opened["public"],"training":training,"private_audit":private,
                "before":before,"post":post,"updates":updates,"journal":reg.history(),
                "resources":{**cost,"evaluator":ev_cost}}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--freeze",action="store_true")
    ap.add_argument("--output",type=Path)
    a=ap.parse_args()
    stamp=freeze()
    if a.freeze:
        print(json.dumps(stamp,indent=2))
        return
    frozen=json.loads(subprocess.check_output(["/mnt/c/Program Files/Git/cmd/git.exe",
                                               "show","HEAD:wdg_c1/frozen.json"],cwd=ROOT))
    check(stamp==frozen,"frozen code/runtime drift")
    d=read(HERE/"design.json")
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"frozen.json",stamp)
    started=monotonic()
    ok=True
    for track,roots in d["worlds"].items():
        for i,seed in enumerate(roots):
            folder=a.output/f"{track}-{seed}"
            folder.mkdir()
            try:
                result=experiment(folder,track,seed,d,stamp,i==0)
                save(folder/"result.json",result)
            except Exception as exc:
                import traceback
                ok=False
                save(folder/"failure.json",{"error":str(exc),"traceback":traceback.format_exc()})
                print(track,seed,"FAILED",str(exc),flush=True)
            else:
                print(track,seed,"VERIFIED",flush=True)
    save(a.output/"runtime.json",{"wall_seconds":monotonic()-started,"finished":ok})
    if not ok:
        sys.exit(1)

if __name__=="__main__":
    main()
