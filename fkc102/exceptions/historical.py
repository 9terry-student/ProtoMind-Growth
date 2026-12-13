"""No group adjudication. Optional functions operate only on sealed individually
verified rows. Do not call an aggregate decision or re-run any actor.
"""
import os,resource,time,sys,subprocess,json,hashlib
from datetime import datetime,timezone
from pathlib import Path
from fkc102.archive import put_atomic
from fkc102 import pack
from fkc102.escrow import require as need
from fkc102.retention import PROJECT,HOME
from fkc102.capacity import check
def run(key):
    check(HOME)
    data=json.loads((PROJECT/"results/confirmatory_verification.json").read_bytes())
    need(not data["complete"]and data["status"]=="INCOMPLETE","no alternate grade")
    rows=[r for r in data["lineages"]if r["status"]=="PASSED"]
    need([r["seed"]for r in rows]==[92113,92123,92131,92143,92153],"cohort identity")
    out=dict(descriptive_only=True,group_status="INCOMPLETE",excluded_92101="not coupled",
        scope="Post-hoc assessment of individually reconstructed cases only. No imputation for the interrupted case.")
    if key=="accounting":
        from fkc102.retrospective.accounting import one
        out["records"]=[one("confirmatory",r)for r in rows]
    elif key=="development":
        from fkc102.retrospective.development import interpret
        out["histories"]=[interpret(r)for r in rows]
    elif key=="profile":
        from bridge_profile import analyze
        out.update(analyze(rows))
    else:raise ValueError("wrong analysis")
    sys.stdout.buffer.write(pack.canon(out))
def bounded(key):
    check(HOME)
    start=time.perf_counter()
    def before():
        resource.setrlimit(resource.RLIMIT_AS,(1000*2**20,1000*2**20))
        resource.setrlimit(resource.RLIMIT_CPU,(180,182))
        os.nice(19)
    child=subprocess.run([sys.executable,"-B",__file__,key,"reader"],preexec_fn=before,capture_output=True)
    info=resource.getrusage(-1)
    measure=dict(analysis=key,utc=datetime.now(timezone.utc).isoformat(),cpu_s=info.ru_utime+info.ru_stime,
            peak_kib=info.ru_maxrss,wall_s=time.perf_counter()-start,exit=child.returncode,
            stdout=pack.card(child.stdout),stderr=pack.card(child.stderr),status="UNKNOWN"if child.returncode else "COMPLETE")
    if child.returncode:
        msg=child.stderr.decode(errors="replace").splitlines()
        q={"status":"UNKNOWN","exit":child.returncode,"group_status":"INCOMPLETE",
           "last_error_type":msg[-1].split(":")[0][:70]if msg else None}
        print(child.stderr[-400:])
        if msg:put_atomic(HOME/("side-"+key+"-failure.txt"),child.stderr)
    else:
        q=json.loads(child.stdout)
        need(q["group_status"]=="INCOMPLETE"and q["descriptive_only"],"not exploratory")
        if key=="profile":print(q["counts"])
    put_atomic(PROJECT/"retrospective"/(key+".json"),pack.canon(q))
    put_atomic(PROJECT/"retrospective"/(key+"-cost.json"),pack.canon(measure))
    print(measure,flush=True)
    check(HOME)
if __name__=="__main__":
    os.environ.update(GIT_CONFIG_COUNT="2",GIT_CONFIG_KEY_0="core.packedGitWindowSize",GIT_CONFIG_VALUE_0="8m",GIT_CONFIG_KEY_1="core.packedGitLimit",GIT_CONFIG_VALUE_1="96m")
    if len(sys.argv)==3:run(sys.argv[1])
    else:
        for a in ("development","profile","accounting"):
            need(not (PROJECT/"retrospective"/(a+".json")).exists(),"earlier optional work retained")
            bounded(a)
