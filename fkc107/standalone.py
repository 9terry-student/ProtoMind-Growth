"""One live trajectory, two complete review-cut checkpoints. No hidden evaluator."""
import gzip,json,os,sys,gc
from hashlib import sha256
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time
from operational import ProtoMindCore
from operational.formation import checksum,canonical,exact
from operational.core import _strip_wall_clock

MODE="V"

def isolated(c):
    exact(not any(n.startswith(("protomind_core","fkc")) for n in sys.modules)
          and not c.audit_sink and not sys.gettrace() and not sys.getprofile()
          and not any(sys.monitoring.get_events(i) for i in range(6))
          and all(k not in vars(c) and getattr(c,k).__func__ is getattr(ProtoMindCore,k)
                  for k in ("revise_knowledge_state","step_period","expand_equational_knowledge","checkpoint")),
          "unexpected observer")
    exact(c.notebook.mode==MODE,"cross-study input")

def reference(cp):
    return {**{k:v for k,v in cp.items() if k not in ("joint_review","inquiry")},"core_version":"1.9.0"}

def put(path,body):
    temp=path.with_name(path.name+".writing")
    exact(not path.exists(),"already closed")
    with temp.open("xb") as f:
        f.write(body);f.flush();os.fsync(f.fileno())
    temp.replace(path)
    handle=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(handle)
    finally:os.close(handle)

def seal(dest,which,result):
    path=dest/(which+".json.gz")
    body=gzip.compress(canonical(result),compresslevel=5,mtime=0)
    put(path,body)
    pin=dict(bytes=len(body),sha256=sha256(body).hexdigest())
    exact(path.read_bytes()==body,"failed readback")
    put(dest/(which+".seal"),canonical(pin)+b"\n")
    print(which,result["seed"],result["end"],pin,result["resource"],flush=True)
    return pin

def execute(packet,dest):
    start=process_time();wall=perf_counter()
    exact(set(packet)=={"state","expected","end"},"unknown input channel")
    old=packet.pop("state");b=old["completed_periods"];last=packet["end"]
    exact(checksum(_strip_wall_clock(old))==packet["expected"] and b==old["config"]["periods"]
          and last==b+8 and b%4==0,"origin or schedule")
    c=ProtoMindCore.adopt(old,MODE)
    copied=c.checkpoint()
    exact(c.notebook.header["anchor"]==packet["expected"] and
          copied["joint_review"]["pages"]==old["joint_review"]["pages"] and
          copied["inquiry"]["prior"]==old["inquiry"],"response prior")
    del copied,old
    gc.collect()
    isolated(c)
    c.cfg.periods=last
    c.cfg.law_refresh_periods=list(range(4,last+1,4))
    initial=checksum(_strip_wall_clock(reference(c.checkpoint())))
    feedback={};ticks={};cost={};pairs={};periods={};attempts={};prior_pin=None
    for t in range(b+1,last+1):
        isolated(c)
        a,n=len(c.app_cache),len(c.id_key)
        step,real=process_time(),perf_counter()
        c.step_period()
        cost[t]=[process_time()-step,perf_counter()-real]
        periods[t]=[a,len(c.app_cache),n,len(c.id_key)]
        isolated(c)
        if c.last_feedback:feedback[t]=c.last_feedback
        if t%4:continue
        attempts[t]=c.scope_attempts
        cp=c.checkpoint()
        exact(cp["completed_periods"]==t and cp["config"]["periods"]==last,"boundary")
        x=cp["joint_review"]
        ticks[t]={"stable":checksum(_strip_wall_clock(reference(cp))),"joint":x["tip"],
                  "routing":checksum(x["routing"]),"bytes":len(canonical(cp)),
                  "inquiry_bytes":len(canonical(cp["inquiry"])),"full":checksum(_strip_wall_clock(cp))}
        pairs[t]=checksum(x["pages"][-1])
        which="M"if t<last else"V"
        result={"seed":cp["config"]["seed"],"arm":which,"trajectory":MODE,
                "begin":initial,"end":t,"original":packet["expected"],"state":cp,"ticks":ticks,
                "restores":[],"prior_checkpoint":prior_pin,"latest":ticks[t]["full"],
                "periods":periods,"pairing":pairs,"attempts":attempts,"feedback":feedback,
                "step_times":cost,"resource":dict(cpu_s=process_time()-start,wall_s=perf_counter()-wall,
                    peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,period_cpu_s=sum(p[0]for p in cost.values()))}
        prior_pin=seal(dest,which,result)
        del result,x,cp
        gc.collect()

if __name__=="__main__":
    exact(__debug__ and sys.flags.no_site and sys.version_info[:3]==(3,13,5) and
          os.environ.get("PYTHONHASHSEED")=="0" and not os.environ.get("PYTHONPATH"),"runtime")
    destination=Path(sys.argv[1])
    exact(destination.is_dir()and not any(destination.iterdir()),"original path not empty")
    execute(json.load(sys.stdin),destination)
