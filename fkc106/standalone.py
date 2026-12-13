"""Uninstrumented operational process. No observer can feed back into the model."""
import gzip,json,os,sys
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time

MODE=sys.argv[1]
if MODE=="Q":
    sys.path[0]=str(Path(__file__).resolve().parents[1]/"fkc105")
elif MODE not in ("S","L","C"):
    raise ValueError("arm")

from operational import ProtoMindCore
from operational.formation import checksum,canonical,exact
from operational.core import _strip_wall_clock

def isolated(c):
    exact(not any(n.startswith(("protomind_core","fkc")) for n in sys.modules)
          and not c.audit_sink and not sys.gettrace() and not sys.getprofile()
          and not any(sys.monitoring.get_events(i) for i in range(6))
          and all(k not in vars(c) and getattr(c,k).__func__ is getattr(ProtoMindCore,k)
                  for k in ("revise_knowledge_state","step_period","expand_equational_knowledge","checkpoint")),
          "unexpected observer")
    exact(c.notebook.mode==MODE,"cross-arm input")
    if MODE=="Q":exact("operational.carry" not in sys.modules,"reference contamination")

def reference(cp):
    return {**{k:v for k,v in cp.items() if k not in ("joint_review","inquiry")},"core_version":"1.9.0"}

def execute(packet):
    start=process_time();wall=perf_counter()
    exact(set(packet)=={"state","expected","end"},
          "unknown input channel")
    old=packet["state"];b=old["completed_periods"];last=packet["end"]
    exact(checksum(_strip_wall_clock(old))==packet["expected"] and b==old["config"]["periods"]<last
          and b%4==last%4==0,"origin or schedule")
    if MODE=="Q":
        c=ProtoMindCore.from_checkpoint(old)
        exact(c.checkpoint()==old,"prior Q checkpoint")
    else:
        c=ProtoMindCore.adopt(old,MODE)
        copied=c.checkpoint()
        exact(c.notebook.header["anchor"]==packet["expected"]
              and copied["joint_review"]["pages"]==old["joint_review"]["pages"] and
              copied["inquiry"]["prior"]==old["inquiry"],"carry prior")
        del copied
    isolated(c)
    c.cfg.periods=last
    c.cfg.law_refresh_periods=list(range(4,last+1,4))
    start_state=c.checkpoint()
    initial=checksum(_strip_wall_clock(reference(start_state)))
    feedback={};ticks={};cost={};pairs={};resumed=[];periods={};attempts={}
    for t in range(b+1,last+1):
        isolated(c)
        a,n=len(c.app_cache),len(c.id_key)
        step,real=process_time(),perf_counter()
        c.step_period()
        cost[t]=[process_time()-step,perf_counter()-real]
        periods[t]=[a,len(c.app_cache),n,len(c.id_key)]
        isolated(c)
        if t%4==0:
            attempts[t]=c.scope_attempts
        if c.last_feedback:feedback[t]=c.last_feedback
        if t%2==0:
            cp=c.checkpoint()
            encoded=canonical(cp)
            c=ProtoMindCore.from_checkpoint(json.loads(encoded));isolated(c)
            exact(canonical(c.checkpoint())==encoded,"noncanonical live restore")
            resumed.append(t)
            if t%4==0:
                x=cp["joint_review"]
                ticks[t]={"stable":checksum(_strip_wall_clock(reference(cp))),"joint":x["tip"],
                          "routing":checksum(x["routing"]),"bytes":len(encoded),
                          "inquiry_bytes":len(canonical(cp["inquiry"])),
                          "full":checksum(_strip_wall_clock(cp))}
                pairs[t]=checksum(x["pages"][-1])
    exact(last==resumed[-1] and cp["completed_periods"]==last,"missing final restored checkpoint")
    result={"seed":cp["config"]["seed"],"arm":MODE,"begin":initial,"end":last,
            "original":packet["expected"],"state":cp,"ticks":ticks,"restores":resumed,
            "latest":checksum(_strip_wall_clock(cp)),"periods":periods,
            "pairing":pairs,"attempts":attempts,"feedback":feedback,"step_times":cost}
    result["resource"]={"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,
                        "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss,"period_cpu_s":sum(p[0]for p in cost.values())}
    return result

if __name__=="__main__":
    exact(__debug__ and sys.flags.no_site and sys.version_info[:2]==(3,13) and
          os.environ.get("PYTHONHASHSEED")=="0" and not os.environ.get("PYTHONPATH"),"runtime")
    path=Path(sys.argv[2])
    exact(not path.exists(),"completed trial exists")
    result=execute(json.load(sys.stdin))
    work=path.with_suffix(".writing")
    work.write_bytes(gzip.compress(canonical(result),compresslevel=5,mtime=0));work.replace(path)
    print(MODE,result["seed"],result["end"],result["resource"],flush=True)
