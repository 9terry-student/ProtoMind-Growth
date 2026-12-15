"""One empty K/S learner. Only a scalar configuration and the new seed enter."""
import gzip,json,os,sys,gc
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time
from operational import ProtoMindCore,CoreConfig,scope,reconsider
from operational.genesis import Genesis
from operational.core import eq_key_str,K_KEY,S_KEY
from operational.formation import checksum,canonical,exact
from operational.clock_view import omit

MODE=sys.argv[1]
LIMIT=256<<20
def deny(event,args):
    if event in ("open","exec","compile","import","os.system","os.listdir","os.scandir","subprocess.Popen") or event.startswith(("socket.","ctypes.")):
        raise PermissionError("unregistered external channel")
def isolated(c):
    exact(not any(n.startswith(("protomind_core","fkc"))for n in sys.modules)
          and c.audit_sink is None and not sys.gettrace() and not sys.getprofile()
          and not any(sys.monitoring.get_events(i) for i in range(6))
          and all(k not in vars(c) and getattr(c,k).__func__ is getattr(ProtoMindCore,k)
                  for k in ("revise_knowledge_state","step_period","expand_equational_knowledge","checkpoint"))
          and type(c.notebook)is Genesis and c.notebook.mode==MODE=="D","observer/state")
    exact(c.cfg.periods==32 and c.cfg.law_refresh_periods==list(range(4,33,4)) and c.cfg.horizon==9
          and c.cfg.allocs_per_period==22500 and c.cfg.policy_mode=="survival","protocol drift")

def execute(cfg,output):
    start=process_time();wall=perf_counter()
    cc=CoreConfig(**cfg)
    exact(cc.to_dict()==cfg and type(cc.seed)is int,"unexpected config channel")
    # All modules are preloaded. Output is an exclusive temporary handle;
    # all observation, training, physical choice and serialization follow
    # the hook. This is an audit guard for the pinned code, not a claim of
    # isolation from arbitrary hostile native code or ambient OS timing.
    sys.addaudithook(deny)
    try:
        open("dummy-must-not-open")
    except PermissionError as e:
        exact(str(e)=="unregistered external channel","audit guard")
    else:raise ValueError("unexpected file access")
    c=ProtoMindCore(cc)
    exact(c.id_key==[K_KEY,S_KEY] and c.actions==[0,1] and not c.app_cache
          and c.exec_allocs==c.theory_allocs==c.total_steps==c.total_episodes==c.completed_periods==0
          and not c._pol_stk and c._pol_marg is None and c.notebook is None
          and c._online_endo_state is c.online_law_snapshot is None
          and not c.promoted_meta and not c.formation.history() and not c.period_logs,
          "nonempty starting state")
    zero=c._operational_state()
    initial=checksum(omit(zero))
    c.notebook=Genesis(c.cfg.seed,initial)
    p0=c.checkpoint()
    exact(p0["joint_review"]["origin"]==dict(kind="FRESH",period=0,seed=c.cfg.seed,prior_projection=[])
          and not p0["inquiry"]["pages"] and p0["inquiry"]["prior"]is None
          and len(canonical(p0))<=1048576 and c.notebook.tip==checksum(p0["inquiry"]["header"])
          and p0["joint_review"]["state"]==initial,"incomplete origin")
    genesis=dict(seed=c.cfg.seed,bank=2,actions=[0,1],cache=0,period=0,state_digest=initial)
    del zero,p0
    feedback={};ticks={};cost={};periods={};snapshots={}
    for t in range(1,33):
        isolated(c)
        a,n=len(c.app_cache),len(c.id_key)
        old=c.actions[:]
        step,real=process_time(),perf_counter()
        c.step_period()
        cost[t]=[process_time()-step,perf_counter()-real]
        periods[t]=[a,len(c.app_cache),n,len(c.id_key)]
        isolated(c)
        exact(c.actions[:len(old)]==old and 0<=len(c.actions)-len(old)<=(4 if t<=9 else 0),
              "unexpected promotion")
        if c.last_feedback:feedback[t]=c.last_feedback
        if t%4:continue
        exact(not getattr(c,"scope_attempts",[]) and c.online_law_snapshot is not None
              and c.online_law_snapshot["period"]==t and c.formation.due==t+4
              and c.notebook.review==t,"unreceipted review or outside docket")
        snapshots[t]=[eq_key_str(r["lhs"],r["rhs"]) for r in c.online_law_snapshot["laws"]]
        ticks[t]=dict(joint=c.formation._tip,notebook=c.notebook.tip,rows=len(c.app_cache),
                      bank=len(c.id_key),snapshot=checksum(snapshots[t]),rng=checksum(c.rng.getstate()))
        print("REVIEW",MODE,c.cfg.seed,t,ticks[t]["rows"],ticks[t]["joint"],flush=True)
    cp=c.checkpoint()
    exact(c.completed_periods==32 and cp["joint_review"]["tip"]==ticks[32]["joint"] and
          cp["inquiry"]["tip"]==ticks[32]["notebook"] and len(cp["joint_review"]["pages"])==8
          and len(cp["inquiry"]["pages"])==32 and cp["inquiry"]["prior"]is None,"terminal")
    j=len(canonical(cp["joint_review"]))
    exact(j<=LIMIT,"joint bound")
    result=dict(seed=cc.seed,arm=MODE,begin=initial,end=32,original=initial,genesis=genesis,
        state=cp,ticks=ticks,snapshots=snapshots,restores=[],latest=checksum(omit(cp)),
        initial_snapshot=[],initial_snapshot_idx=-1,periods=periods,feedback=feedback,step_times=cost,
        resource=dict(cpu_s=process_time()-start,wall_s=perf_counter()-wall,
          fit_cpu_s=c.notebook.fit_cpu,predict_cpu_s=c.notebook.predict_cpu,
          choice_bytes=c.notebook.choice_bytes,domain_bytes=c.notebook.domain_bytes,head_bytes=c.notebook.head_bytes,
          peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,period_cpu_s=sum(p[0]for p in cost.values())))
    for k in ("ticks","periods","snapshots","step_times","feedback"):
        # JSON names are textual; make their lexical order explicit before encoding.
        exact(all(type(i)is int and 1<=i<=32 for i in result[k]),"noninteger period")
        result[k]={str(i):v for i,v in result[k].items()}
    del c
    gc.collect()
    encoded=canonical(result)
    exact(len(encoded)<=LIMIT,"oversize current volume")
    data=gzip.compress(encoded,compresslevel=5,mtime=0)
    exact(len(data)<=64<<20,"gzip bound")
    output.write(data);output.flush();os.fsync(output.fileno())
    print("ORIGINAL",MODE,cc.seed,32,len(encoded),j,len(data),result["resource"],flush=True)

if __name__=="__main__":
    exact(__debug__ and sys.flags.no_site and sys.version_info[:3]==(3,13,5) and
          os.environ.get("PYTHONHASHSEED")=="0" and not os.environ.get("PYTHONPATH"),"runtime")
    packet=json.load(sys.stdin)
    sys.stdin.close()
    destination=Path(sys.argv[2])
    exact(destination==Path.cwd()/"D.json.gz" and not destination.exists(),"unexpected destination")
    temp=destination.with_suffix(".gz.writing")
    with temp.open("xb") as out:execute(packet,out)
    temp.replace(destination)
