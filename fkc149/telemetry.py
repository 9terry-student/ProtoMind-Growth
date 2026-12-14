"""Read-only external sampling for hosts without /proc/pid/task/pid/children.

No query, instruction, law, host command line or environment variable is read.
The original meter still applies the resource caps and writes OPEN/CLOSE.
This separate observer sums only the descendants of that spawned meter and
publishes totals; no names or process IDs leave the observer.
"""
from pathlib import Path
from time import perf_counter,process_time
from datetime import datetime,timezone
from resource import getrusage,RUSAGE_SELF
import sys,subprocess,json

def sample(root):
    rss={};children={}
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():continue
        try:
            data=(process/"status").read_text().splitlines()
        except (FileNotFoundError,ProcessLookupError):continue
        pp=next(int(a.split()[1]) for a in data if a.startswith("PPid:"))
        val=next((int(a.split()[1]) for a in data if a.startswith("VmRSS:")),0)
        pid=int(process.name)
        children.setdefault(pp,[]).append(pid)
        rss[pid]=val
    total=0;level=[root];depth=0;seen=set()
    while level:
        assert not seen.intersection(level),"non-tree reading"
        seen.update(level)
        if any(rss.get(p,0)>0 for p in level):depth+=1
        total+=sum(rss.get(p,0)for p in level)
        level=[k for p in level for k in children.get(p,())]
    return total,depth

def observe(args):
    stage=args[0]
    assert stage in ("run","report","collect")
    tic=perf_counter();start=process_time()
    worker=subprocess.Popen([sys.executable,"-B",str(Path(__file__).with_name("meter.py")),*args])
    period=0.02 if stage=='collect' else 0.10;peaks={};samples={};faults=0;prev=0;maxgap=0.0
    while worker.poll()is None:
        now=perf_counter()
        if prev:maxgap=max(maxgap,now-prev)
        prev=now
        try:
            total,levels=sample(worker.pid)
        except (OSError,AssertionError,ValueError,StopIteration):
            faults+=1
        else:
            peaks[levels]=max(peaks.get(levels,0),total)
            samples[levels]=samples.get(levels,0)+1
        try:worker.wait(timeout=period)
        except subprocess.TimeoutExpired:pass
    target=3 if stage=="run" else 2
    count=sum(v for k,v in samples.items()if k>=target)
    detail=dict(utc=datetime.now(timezone.utc).isoformat(),unit=stage,exit=worker.returncode,
                seconds=perf_counter()-tic,observer_cpu_s=process_time()-start,
                observer_peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                sampling_period_s=period,maximum_gap_s=maxgap,peaks_by_depth_kib=peaks,
                sampled_tree_kib=max(peaks.values(),default=0),counts_by_depth=samples,
                faults=faults,expected_depth=target,usable_samples=count,
                coverage=bool(count>=2 and not faults and maxgap<2))
    print("TELEMETRY",json.dumps(detail,sort_keys=True),flush=True)
    return int(worker.returncode!=0)

if __name__=="__main__":sys.exit(observe(sys.argv[1:]))
