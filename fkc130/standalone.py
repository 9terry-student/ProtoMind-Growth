"""One original D trajectory; plans within ordinary paid choices."""
import gzip,json,os,sys,gc
from hashlib import sha256
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time
from operational import ProtoMindCore
from operational.formation import checksum,canonical,exact
from operational.clock_view import omit as _strip_wall_clock
from operational.core import eq_key_str
from operational.ledger_link import reference as ledger_ref,frontier

MODE=sys.argv[1]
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


def execute(packet,dest):
    start=process_time();wall=perf_counter()
    from joint_volume import reduce_volume,LIMIT
    entry=packet.pop("archive")
    exact(set(packet)=={"state","expected","end"},"unknown input channel")
    old=packet.pop("state");b=old["completed_periods"];last=packet["end"]
    exact(checksum(_strip_wall_clock(old))==packet["expected"]and b==old["config"]["periods"]
          and last==b+8 and b%4==0,"origin or schedule")
    c=ProtoMindCore.adopt(old,MODE)
    joint_bytes=canonical(old["joint_review"]["pages"])
    exact(c.notebook.prior==canonical(ledger_ref(old["inquiry"])) and
          c.notebook.header["frontier"]==frontier(old["inquiry"]),"changed prior authority or projection")
    del old
    gc.collect()
    copied=c.checkpoint()
    exact(c.notebook.header["anchor"]==packet["expected"] and
          canonical(copied["joint_review"]["pages"])==joint_bytes and
          canonical(copied["inquiry"]["prior"])==c.notebook.prior,"altered incoming history")
    initial=checksum(_strip_wall_clock(reference(copied)))
    del copied,joint_bytes
    gc.collect()
    isolated(c)
    c.cfg.periods=last
    c.cfg.law_refresh_periods=list(range(4,last+1,4))
    feedback={};ticks={};cost={};periods={};snapshots={}
    original_actions=c.actions[:]
    cut=c.online_law_snapshot
    exact(cut["period"]==b and list(cut["tool_eids"])==original_actions[2:],"initial active snapshot")
    inherited=[eq_key_str(r["lhs"],r["rhs"])for r in cut["laws"]]
    snap_start=c.online_law_snapshot_count-1
    for t in range(b+1,last+1):
        isolated(c)
        a,n=len(c.app_cache),len(c.id_key)
        step,real=process_time(),perf_counter()
        c.step_period()
        cost[t]=[process_time()-step,perf_counter()-real]
        periods[t]=[a,len(c.app_cache),n,len(c.id_key)]
        isolated(c)
        exact(c.actions==original_actions,"unexpected new handle")
        if c.last_feedback:feedback[t]=c.last_feedback
        if t%4:continue
        exact(not c.scope_attempts and c.online_law_snapshot["period"]==t,
              "outside docket or missing ordinary review")
        snapshots[t]=[eq_key_str(r["lhs"],r["rhs"]) for r in c.online_law_snapshot["laws"]]
        ticks[t]=dict(joint=c.formation._tip,notebook=c.notebook.tip,rows=len(c.app_cache),
                      bank=len(c.id_key),snapshot=checksum(snapshots[t]),rng=checksum(c.rng.getstate()))
        print("REVIEW",MODE,c.cfg.seed,t,ticks[t]["rows"],ticks[t]["joint"],flush=True)
    cp=c.checkpoint()
    exact(c.completed_periods==last and cp["joint_review"]["tip"]==ticks[last]["joint"] and
          cp["inquiry"]["tip"]==ticks[last]["notebook"],"incorrect terminal")
    result=dict(seed=cp["config"]["seed"],arm=MODE,begin=initial,end=last,original=packet["expected"],
        state=cp,ticks=ticks,snapshots=snapshots,restores=[],latest=checksum(_strip_wall_clock(cp)),
        initial_snapshot=inherited,initial_snapshot_idx=snap_start,periods=periods,feedback=feedback,step_times=cost,
        resource=dict(cpu_s=process_time()-start,wall_s=perf_counter()-wall,
                    address_build_cpu_s=c.notebook.access_cpu,fit_cpu_s=c.notebook.fit_cpu,predict_cpu_s=c.notebook.predict_cpu,policy_cpu_s=c.notebook.policy_cpu,
                    shadow_cpu_s=c.notebook.shadow_cpu,family_fit_cpu_s=c.notebook.family_fit_cpu,
                    family_emit_cpu_s=c.notebook.family_emit_cpu,begin_index_cpu_s=c.notebook.family_index_cpu,
                    carry_cpu_s=c.notebook.carry_cpu,forward_cpu_s=c.notebook.forward_cpu,intent_cpu_s=c.notebook.intent_cpu,bridge_cpu_s=c.notebook.bridge_cpu,question_cpu_s=c.notebook.question_cpu,
                    edit_fit_cpu_s=c.notebook.edit_fit_cpu,edit_emit_cpu_s=c.notebook.edit_emit_cpu,
                    peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,period_cpu_s=sum(p[0]for p in cost.values())))
    del c
    gc.collect()
    full=reduce_volume(entry,cp)
    print("JOINT_VOLUME",full,flush=True)
    encoded=canonical(result)
    exact(len(encoded)<=LIMIT,"oversize current volume")
    data=gzip.compress(encoded,compresslevel=5,mtime=0)
    del encoded
    put(dest,data)
    exact(dest.read_bytes()==data,"terminal byte drift")
    print("ORIGINAL",MODE,result["seed"],last,len(data),result["resource"],flush=True)

if __name__=="__main__":
    exact(__debug__ and sys.flags.no_site and sys.version_info[:3]==(3,13,5)and
          os.environ.get("PYTHONHASHSEED")=="0" and not os.environ.get("PYTHONPATH"),"runtime")
    destination=Path(sys.argv[2])
    exact(destination.name==MODE+".json.gz"and not destination.exists(),"unexpected destination")
    execute(json.load(sys.stdin),destination)
