"""Check the shared host and launch exactly two guarded post-sentinel jobs or stop.
No authorization consequences: quiet clearance and the external private lock remain required.
"""
from fkc153.resource_appendix import detail,aggregate
from fkc153.capacity import check
from fkc153.retention import HOME
from fkc153.meter import memory
from fkc153.source import plan_for
from datetime import datetime,timezone
import json
import sys,subprocess,fcntl
from .archive import put_atomic
from .source import ARMS
if __name__!="__main__":raise RuntimeError("invoke as a module")
tag,op,a1,a2=sys.argv[1:]
assert tag=="quiet-confirmed" and op=="run" and (a1,a2)in (("1530003","1530004"),("1530005","1530006"))
unit=op
group="pair-"+op+"-"+a1+"-"+a2
# Exclusive launch guard. An externally confirmed quiet interval remains necessary.
lock=(HOME/'pair.guard').open("ab")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
files=sorted((HOME/'logs').glob('*-confirmatory-*.log'))
data=[detail(f) for f in files]
s=1530002
p=plan_for("confirmatory")
first=[r for r in data if r['open']['args'][2]==str(s)]
assert len(first)==2 and sorted(x['open']['module'] for x in first)==['report','run']
assert json.loads((HOME/'confirmatory-reports'/(str(s)+'.json')).read_bytes())['status']=='ORIGINAL_LOG_CHECKED'
for r in data:
 assert r['close'] and r['tree']['coverage'] and r['close']['exit']==r['tree']['exit']==0
a=aggregate(data)
assert not a['fault_or_incomplete'] and not a['unavailable_tree'] and len(a['kill_counts'])==1
assert a['external_peak_component_kib']<2700000 and a['external_peak_observed_tree_with_observer_kib']<2700000
assert a['min_sampled_availability_kib']>5300000
space=check(HOME)
m=memory()
assert m['MemAvailable']>8250000 and a['kill_counts']==[m['oom_kill']]==[0]
def specs(seed):
    args=[unit,"confirmatory","../fkc153-machine",seed]
    log=HOME/"logs"/("-".join(args[:2]+args[3:])+".log")
    assert not log.exists()
    raw=HOME/"confirmatory-pack"/(seed+"_D.json")
    assert not raw.exists() and not (HOME/"confirmatory"/seed).exists()
    return args,log
units=[specs(a1),specs(a2)]
doc=dict(utc=datetime.now(timezone.utc).isoformat(),space=space,memory=m,summary=a,units=[log.name for _,log in units])
put_atomic(HOME/"admission"/(group+".json"),(json.dumps(doc,sort_keys=True)+"\n").encode())
print("ADMITTED",group,doc["utc"],space["free"],m["MemAvailable"],flush=True)
children=[]
try:
    for args,log in units:
        with log.open("xb") as f:
            children.append(subprocess.Popen([sys.executable,"-B","-u","-m","fkc153.telemetry",*args],
                                             stdout=f,stderr=subprocess.STDOUT))
finally:
    codes=[w.wait() for w in children]
for (_,log),code in zip(units,codes):
    print(log.name,"exit",code,"\n".join(log.read_text().splitlines()[-(12 if code else 4):]),flush=True)
if codes!=[0,0]:sys.exit(1)
