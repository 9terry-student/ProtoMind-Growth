"""External resource ceilings and read-only process counters; no actor interaction."""
import json,os,sys,time,resource,subprocess
from datetime import datetime,timezone
from pathlib import Path

def now():return datetime.now(timezone.utc).isoformat()
def memory():
    data={}
    for f,k in (("/proc/meminfo","MemAvailable:"),("/proc/vmstat","oom_kill ")):
        data[k.strip(" :")]=next(int(x.split()[1]) for x in Path(f).read_text().splitlines()if x.startswith(k))
    for f in ("memory.current","memory.events"):
        p=Path("/sys/fs/cgroup")/f
        if p.is_file():data[f]=p.read_text().strip()
    return data

def usage(pid,seen):
    if pid in seen:return 0
    seen.add(pid)
    root=Path("/proc")/str(pid)
    try:
        fields=(root/"status").read_text().splitlines()
        mem=next((int(l.split()[1])for l in fields if l.startswith("VmRSS:")),0)
        kids=(root/"task"/str(pid)/"children").read_text().split()
        return mem+sum(usage(int(z),seen)for z in kids)
    except OSError:return 0

def run(module,args):
    valid=("run","replay","verify","collect","control")
    assert module in valid and len(args)>0
    cap=3200*1024**2;cpu=1500
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap));resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu+2))
    opened=memory();low=opened["MemAvailable"]
    start=time.perf_counter()
    print("OPEN",json.dumps(dict(utc=now(),module=module,args=args,limits=[cap,cpu],system=opened)),flush=True)
    p=subprocess.Popen([sys.executable,"-B","-m","fkc100."+module,*args])
    peak=0;period=0.75
    while p.poll()is None:
        peak=max(peak,usage(p.pid,set()))
        low=min(low,memory()["MemAvailable"])
        try:p.wait(timeout=period)
        except subprocess.TimeoutExpired:pass
    ru=resource.getrusage(resource.RUSAGE_CHILDREN)
    print("CLOSE",json.dumps(dict(utc=now(),exit=p.returncode,
          cpu_s=ru.ru_utime+ru.ru_stime,wall_s=time.perf_counter()-start,peak_kib=ru.ru_maxrss,
          sampling_period_s=period,sampled_tree_kib=peak,minimum_available_kib=low,system=memory())),flush=True)
    return int(bool(p.returncode))

if __name__=="__main__":sys.exit(run(sys.argv[1],sys.argv[2:]))
