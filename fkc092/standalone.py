"""An uninstrumented process: paths, configuration and exact local save/resume only."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time,perf_counter

# Invoked by path with an empty PYTHONPATH, -B -S and PYTHONHASHSEED=0.
# In a candidate run there is no repository root or research package on sys.path.
MODE = sys.argv[1]
if MODE in ("C", "resume"):
    from operational import ProtoMindCore, CoreConfig
    from operational.core import _strip_wall_clock
    from operational.formation import canonical, checksum
else:
    if MODE != "N": raise ValueError("unknown trial")
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from protomind_core import ProtoMindCore, CoreConfig
    from protomind_core.core import _strip_wall_clock
    from protomind_core.verifier import dumps_strict_json
    def canonical(x):
        return dumps_strict_json(x,sort_keys=True,separators=(",",":")).encode("utf8")
    def checksum(x):
        return sha256(canonical(x)).hexdigest()


def no_outside(core):
    names = sorted(k for k in sys.modules if k.startswith("fkc") or
                   (MODE != "N" and k.startswith("protomind_core")))
    cls = type(core)
    if (names or core.audit_sink is not None or sys.gettrace() is not None or sys.getprofile() is not None
            or any(k in vars(core) for k in ("revise_knowledge_state", "expand_equational_knowledge",
                                             "step_period", "checkpoint"))
            or any(sys.monitoring.get_events(tag) for tag in range(6))
            or any(getattr(core, k).__func__ is not getattr(cls, k) for k in
                   ("step_period", "revise_knowledge_state", "checkpoint"))):
        raise RuntimeError("not a standalone entry")


def comparison(cp):
    return {**{k:v for k,v in cp.items() if k!="joint_review"},"core_version":"1.9.0"}


def run(cfg):
    cpu,wall=process_time(),perf_counter()
    core=ProtoMindCore(CoreConfig.from_dict(cfg))
    no_outside(core)
    if core.cfg.to_dict()!=cfg:raise ValueError("config roundtrip")
    state0=checksum(_strip_wall_clock(comparison(core.checkpoint())))
    snapshots={};reviews={};restored=[];costs={};feedback={};ticks={}
    for t in range(1,cfg["periods"]+1):
        no_outside(core)
        c,w=process_time(),perf_counter()
        core.step_period()
        costs[t]={"cpu":process_time()-c,"wall":perf_counter()-w}
        no_outside(core)
        if MODE!="N" and core.last_feedback:feedback[t]=core.last_feedback
        if t%4==0 or (MODE=="resume" and t%4==2):
            cp=core.checkpoint();b=canonical(cp)
            if MODE=="resume":
                core=ProtoMindCore.from_checkpoint(json.loads(b))
                if canonical(core.checkpoint())!=b:raise ValueError("checkpoint is not lossless")
                restored.append(t);no_outside(core)
            if t%4==0:
                snapshots[t]=checksum(_strip_wall_clock(comparison(cp)))
                if MODE!="N":
                    rec=cp["joint_review"]
                    ticks[t]={"digest":checksum(_strip_wall_clock(cp)),"bytes":len(b),
                              "pages":len(canonical(rec["pages"])),"route":len(canonical(rec["routing"])),
                              "tip":rec["tip"]}
        if MODE!="N" and MODE!="resume" and t%4==0:
            reviews[t]=core.formation.new_record
    final=core.checkpoint()
    out={"initial":state0,"snapshots":snapshots,"ticks":ticks,"restored":restored,"mode":MODE,
         "last":checksum(_strip_wall_clock(final)),"feedback":feedback,"reviews":reviews,
         "costs":costs,"package_version":core.VERSION,"checkpoint_bytes":len(canonical(final))}
    if MODE=="C":out["state"]=final
    out["resource"]={"cpu_s":process_time()-cpu,"wall_s":perf_counter()-wall,
                     "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss,
                     "period_cpu_s":sum(d["cpu"] for d in costs.values())}
    return out


if __name__=="__main__":
    if (not __debug__ or sys.version_info[:2]!=(3,13) or not sys.flags.no_site
            or os.getenv("PYTHONHASHSEED")!="0" or os.getenv("PYTHONPATH")):
        raise RuntimeError("wrong research execution mode")
    cfg=json.load(sys.stdin)
    path=Path(sys.argv[2])
    if path.exists():raise FileExistsError(path)
    out=run(cfg)
    data=canonical(out)
    pending=path.with_suffix(".pending")
    pending.write_bytes(gzip.compress(data,compresslevel=4,mtime=0))
    pending.replace(path)
    print(MODE,cfg["seed"],len(out["snapshots"]),len(out["restored"]),out["resource"],flush=True)
