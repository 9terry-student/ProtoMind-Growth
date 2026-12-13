"""Check the shared host and launch exactly two guarded post-sentinel jobs or stop.
No authorization consequences: quiet clearance and the external private lock remain required.
"""
from fkc103.resource_appendix import detail,aggregate
from fkc103.capacity import check
from fkc103.retention import HOME
from fkc103.meter import memory
from fkc103.source import plan_for
from datetime import datetime,timezone
import json
import sys,subprocess,fcntl
from .archive import put_atomic
from .source import ARMS
if __name__!="__main__":raise RuntimeError("invoke as a module")
tag,op,a1,a2=sys.argv[1:]
assert tag=="quiet-confirmed" and op in ("run","verify",*ARMS) and (a1,a2)in (("92113","92123"),("92131","92153"))
unit="replay" if op in ARMS else op
group="pair-"+op+"-"+a1+"-"+a2
# Exclusive launch guard. An externally confirmed quiet interval remains necessary.
lock=(HOME/'pair.guard').open("ab")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
files=sorted((HOME/'logs').glob('*-confirmatory-*.log'))
data=[detail(f) for f in files]
s=92143
p=plan_for("confirmatory")
first=[r for r in data if r['open']['args'][2]==str(s)]
assert len(first)==5 and sorted(x['open']['module'] for x in first)==['replay','replay','replay','run','verify']
assert sorted(x['open']['args'][-1]for x in first if x['open']['module']=='replay')==['B','E','W']
assert json.loads((HOME/'confirmatory-reports'/(str(s)+'.json')).read_bytes())['status']=='PASSED'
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
    args=[unit,"confirmatory","../fkc103-machine",seed]+([op] if unit=="replay" else [])
    log=HOME/"logs"/("-".join(args[:2]+args[3:])+".log")
    assert not log.exists()
    raw=HOME/"confirmatory-pack"/(seed+".json")
    if unit=="run":assert not raw.exists() and not (HOME/"confirmatory"/seed).exists()
    else:
        assert raw.is_file()
        if unit=="replay":assert not (HOME/"confirmatory-replay"/seed/(op+".json")).exists()
        if unit=="verify":
            assert not (HOME/"confirmatory-reports"/(seed+".json")).exists()
            assert all((HOME/"confirmatory-replay"/seed/(arm+".json")).is_file() for arm in ARMS)
    return args,log
units=[specs(a1),specs(a2)]
doc=dict(utc=datetime.now(timezone.utc).isoformat(),space=space,memory=m,summary=a,units=[log.name for _,log in units])
put_atomic(HOME/"admission"/(group+".json"),(json.dumps(doc,sort_keys=True)+"\n").encode())
print("ADMITTED",group,doc["utc"],space["free"],m["MemAvailable"],flush=True)
children=[]
try:
    for args,log in units:
        with log.open("xb") as f:
            children.append(subprocess.Popen([sys.executable,"-B","-u","-m","fkc103.telemetry",*args],
                                             stdout=f,stderr=subprocess.STDOUT))
finally:
    codes=[w.wait() for w in children]
for (_,log),code in zip(units,codes):
    print(log.name,"exit",code,"\n".join(log.read_text().splitlines()[-(12 if code else 4):]),flush=True)
if codes!=[0,0]:sys.exit(1)
