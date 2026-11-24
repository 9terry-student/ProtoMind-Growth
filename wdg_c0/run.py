"""Local-only WDG-01c0 preregistration, native evaluation and custody."""
import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import os
import secrets
import subprocess
import sys
import tempfile
from time import monotonic

from wdg01a.common import check, digest, encode
from wdg01b.session import Session
from wdg_multicore.isolation import SealedEvaluationRegistry

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/"wdg_c0"
VENDOR = ROOT/"wdg_multicore/vendor"
RUNTIME = Path(sys.prefix).parent
REUSE,BLOCK,FRESH,SEPARATE,STRONG = ("SAME_CORE_REUSE","SAME_CORE_REUSE_BLOCKED",
    "FRESH_CORE","SEPARATE_MODELS","STRONG_GENERAL_LEARNER")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,value):
    with path.open("xb") as f:
        f.write(encode(value)+b"\n")
        f.flush()
        os.fsync(f.fileno())


def code():
    inputs = [*HERE.glob("*.py"), HERE/"design.json", ROOT/"wdg01a/common.py", ROOT/"wdg01b/session.py",
              VENDOR/"VENDOR_MANIFEST.json", *(ROOT/"wdg_multicore").glob("*.py")]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in inputs}


def mounts(role,track,custody):
    pkg=ROOT/"wdg_multicore"
    common=[ROOT/"wdg01a/common.py",pkg/"__init__.py",pkg/"contract.py",pkg/"isolation.py",HERE/"rpc.py"]
    if role=="learner":
        common.extend([HERE/"learner.py",HERE/"provenance.py",pkg/"p18_adapter.py",pkg/"track_b_adapter.py",
                       VENDOR/"VENDOR_MANIFEST.json",
                       VENDOR/("p18_h004" if track=="p18" else "track_b_v1010")])
    else:
        common.extend([HERE/"evaluator.py",VENDOR/("p18_h004_eval" if track=="p18" else "track_b_v1010_eval")])
    binds={p:"/repo/"+p.relative_to(ROOT).as_posix() for p in common}
    binds[RUNTIME]="/runtime"
    if role=="evaluator":
        binds[custody]="/vault/custody"
    return binds


@contextmanager
def launch(role,track,custody):
    args=["bwrap","--unshare-all","--unshare-user","--disable-userns","--new-session",
          "--die-with-parent","--cap-drop","ALL","--clearenv","--ro-bind","/usr","/usr",
          "--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64","--dev","/dev","--proc","/proc",
          "--tmpfs","/tmp","--chdir","/tmp"]
    for p in ("/usr/lib/wsl","/usr/lib/modules"):
        if Path(p).is_dir():
            args+=["--tmpfs",p]
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        args+=["--setenv",name,"1"]
    args+=["--setenv","USER","wdg","--setenv","LOGNAME","wdg","--setenv","HOME","/tmp"]
    for p,dest in mounts(role,track,custody).items():
        args+=["--ro-bind",str(p.resolve(strict=True)),dest]
    args+=["/runtime/portable/bin/python3.13","-IBu","/repo/wdg_c0/rpc.py",role]
    with tempfile.TemporaryFile() as stderr, subprocess.Popen(args,stdin=subprocess.PIPE,
               stdout=subprocess.PIPE,stderr=stderr) as proc:
        session=Session(proc,stderr)
        stat={"cpu_seconds":0,"peak_rss_kib":0}
        def call(operation,**fields):
            reply=session.call({"operation":operation,**fields})
            if "error_type" in reply:
                raise RuntimeError(reply["error_type"]+": "+reply["error"])
            stat.update({k:reply[k] for k in stat})
            return reply["result"]
        try:
            yield call,stat
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def lock(reg, opened, track, arm, phase, domain, history, forecasts, run_sha, public):
    return reg.lock_prediction({"domain":domain,"arm":arm,"phase":phase,"protocol_sha256":run_sha,
          "public_sha256":digest(public),"core_track":track,"core_source_sha256":run_sha,
          "world_seal":opened["world_seal"],"evaluator_sha256":opened["evaluator_sha256"],
          "observed_history_sha256":history["history_sha256"],"knowledge_revision":history["knowledge_revision"],
          "knowledge_state_sha256":history["knowledge_state_sha256"],"predictions":forecasts,
          "evaluation_level":"LEVEL_1_NATIVE","origin_summary":{"theory":"NOT_IMPLEMENTED",
              "predictions":"LEARNED_MODEL_OR_COLD_START_AS_RECORDED","design":"EXTERNAL_RESEARCH_AGENT"}})


def compare_forecasts(track, phase, arm, domain, learner, evaluator, reg, opened, protocol):
    public=opened["public"][domain]
    begin=learner("report")
    forecast=learner("forecast",public=public,blocked=arm==BLOCK)
    end=learner("report")
    check(begin["state"]==end["state"],"forecast altered learned state")
    sealed=lock(reg,opened,track,arm,phase,domain,begin["state"],forecast,protocol,public)
    request=reg.begin_evaluation(sealed["lock_sha256"])
    receipt=evaluator("score",request=request)
    return reg.accept_receipt(request,receipt)


def experiment(dest,design,stamp,track,scenario,verify_negative):
    folder=dest/f"{track}-{scenario}"
    folder.mkdir()
    custody=folder/"key"
    key=b"WDG_C0_PRIVATE_VAULT_MARKER"+secrets.token_bytes(32)
    custody.write_bytes(key)
    custody.chmod(0o600)
    reg=SealedEvaluationRegistry(folder/"journal.sqlite",key)
    with ExitStack() as stack:
        ev,e_stat=stack.enter_context(launch("evaluator",track,custody))
        opened=ev("init",track=track,scenario=scenario,design=design)
        check(opened["key_access"],"evaluation key inaccessible")
        learners, stats, boundaries = {},{},{}
        for arm in (REUSE,FRESH,STRONG):
            call,stat=stack.enter_context(launch("learner",track,custody))
            call("init",track=track,arm=arm,seed=design["learner_seed"])
            boundary=call("boundary")
            for flag in ("python_isolated","vault_denied","readonly","evaluator_source_absent",
                         "proc_vault_absent","env_key_absent"):
                check(boundary[flag],f"sandbox boundary: {flag}")
            check(boundary["mount_ns"]!=opened["mount_ns"] and boundary["af_inet_routes"]==0
                  and boundary["guard_blocked"],"role boundary or import guard")
            learners[arm],stats[arm],boundaries[arm]=call,stat,boundary
        reused=learners[REUSE]
        a_count=1 if track=="p18" else design["tb"]["a_episodes"]
        b_count=design["p18"]["menus"] if track=="p18" else design["tb"]["b_episodes"]
        samples={}
        for domain,count in (("A",a_count),("B",b_count)):
            if domain=="A":
                samples[domain]=[ev("data",domain=domain,index=i) for i in range(count)]
            else:
                break
        for row in samples["A"]:
            reused("observe",payload=row)
            learners[STRONG]("observe",payload=row)
        a=reused("checkpoint")
        check(not a["vault_marker_present"],"private marker in checkpoint")
        proof=reused("probe_restore", public=opened["public"]["A"])
        replay_eq=reused("forecast",public=opened["public"]["A"],blocked=False)==proof.get("forecast")
        check(proof["corrupt_rejected"],"adapter accepted corrupt checkpoint")
        results={}
        def score(phase,arm,domain):
            learner=learners[REUSE if arm==BLOCK else arm]
            return compare_forecasts(track,phase,arm,domain,learner,ev,reg,opened,digest(stamp))
        results["A_before"]={REUSE:score("A_before",REUSE,"A")}
        results["B_pre"]={arm:score("B_pre",arm,"B") for arm in (REUSE,BLOCK,FRESH,STRONG)}
        tests={}
        if verify_negative:
            locked=next(x["payload"] for x in reg.history() if x["kind"]=="LOCK")
            changed=deepcopy(locked["lock"])
            changed["prediction"]["predictions"]={}
            try:
                ev("score",request={"lock":changed,"lock_sha256":locked["lock_sha256"],"attempt":"bad"})
            except RuntimeError as exc:
                check("mismatched evaluator lock" in str(exc), "unexpected lock rejection")
                tests["changed_prediction_rejected"]=True
            last=reg.history()[-1]["payload"]
            bad=deepcopy(last["receipt"])
            bad["result"]["evaluated_at"]="fabricated"
            try:
                reg.accept_receipt(last,bad)
            except ValueError:
                tests["tampered_receipt_rejected"]=True
            check(all(tests.get(k) for k in ("changed_prediction_rejected","tampered_receipt_rejected")),
                  "negative boundary tests failed")
        samples["B"]=[ev("data",domain="B",index=i) for i in range(b_count)]
        for row in samples["B"]:
            for call in learners.values():
                call("observe",payload=row)
        results["B_post"]={arm:score("B_post",arm,"B") for arm in (REUSE,BLOCK,FRESH,STRONG)}
        results["A_after"]={REUSE:score("A_after",REUSE,"A"),SEPARATE:results["A_before"][REUSE]}
        for stage in ("B_pre","B_post"):
            results[stage][SEPARATE]=results[stage][FRESH]
        final={arm:call("report") for arm,call in learners.items()}
        a_revision=a["state"]["knowledge_revision"]
        check(final[REUSE]["token"]==a["token"] and final[REUSE]["lineage"][a_revision]==a["state"]
              and final[REUSE]["state"]["knowledge_revision"]==a_revision+b_count,"native instance continuity")
        check(all(v["peak_rss_kib"]<=design["resources"]["role_rss_mib"]*1024
                  for v in [*stats.values(),e_stat]),"role RSS limit")
        record={"track":track,"scenario":scenario,"public":opened["public"],"checkpoint":a,
                "restore":{"forecast_equal":replay_eq,"corruption_rejected":proof["corrupt_rejected"],"error":proof.get("error"),
                           "scope":"same-state adapter restore, predictions/plan only"},
                "roles":final,"results":results,"data":samples,
                "boundaries":boundaries,"negative_tests":tests,
                "resource":{"learners":stats,"evaluator":e_stat},
                "journal":reg.history(),"protected":{"official_seeds_used":0}}
        save(folder/"result.json",record)
        return record


def main():
    import numpy
    import torch
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--output",type=Path)
    opts=parser.parse_args()
    stamp={"hashes":code(),"versions":{"python":sys.version.split()[0],"numpy":numpy.__version__,
                                     "torch":torch.__version__}}
    if opts.freeze:
        print(json.dumps(stamp,indent=2))
        return
    committed=json.loads(subprocess.check_output(["/mnt/c/Program Files/Git/cmd/git.exe","show","HEAD:wdg_c0/frozen.json"],cwd=ROOT))
    check(committed==stamp,"code or runtime not frozen")
    run=opts.output
    run.mkdir(parents=True,exist_ok=False)
    save(run/"run.json",stamp)
    design=read(HERE/"design.json")
    fail=False
    started=monotonic()
    for track in design["tracks"]:
        for scenario in design["variants"]:
            try:
                experiment(run,design,stamp,track,scenario,scenario=="shared")
            except Exception as exc:
                fail=True
                save(run/f"{track}-{scenario}"/"failure.json",{"type":type(exc).__name__,"reason":str(exc)})
                print(track,scenario,type(exc).__name__,str(exc),flush=True)
            else:
                print(track,scenario,"VERIFIED",flush=True)
    duration=monotonic()-started
    save(run/"execution.json",{"wall_seconds":duration,"some_failed":fail,
        "wall_budget_met":duration<=design["resources"]["wall_seconds"]})
    if fail:
        sys.exit(1)


if __name__=="__main__":
    main()
