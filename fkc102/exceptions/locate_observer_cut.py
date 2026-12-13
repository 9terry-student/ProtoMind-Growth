"""Nonvoting. Only find the first point of the already failed audit.
No controls, no actor, no change to any condition or observer, no output in an official path.
"""
import hashlib,json,sys,time,os,resource
from datetime import datetime,timezone
from pathlib import Path
os.environ.update(GIT_CONFIG_COUNT="2",GIT_CONFIG_KEY_0="core.packedGitWindowSize",GIT_CONFIG_VALUE_0="8m",GIT_CONFIG_KEY_1="core.packedGitLimit",GIT_CONFIG_VALUE_1="96m")
resource.setrlimit(resource.RLIMIT_AS,(1000*2**20,1000*2**20));resource.setrlimit(resource.RLIMIT_CPU,(180,182))
os.nice(17)
from fkc102 import replay as R
from fkc102.source import source,plan_for,git,ROOT
from fkc102.retention import HOME
from fkc102.archive import read,pack
from fkc102.choice_audit import Independent
from fkc102.capacity import check
tic=time.monotonic()
seed=92101;arm=sys.argv[1];cohort="confirmatory"
assert arm in ("W","M","J") and git("rev-parse","HEAD").decode().strip()=="680aa76d9fd94906a65e3265f652f6f581f60abe"
q=check(HOME)
log=(HOME/"logs"/f"{cohort}-replay-{seed}-{arm}").read_bytes()
assert b'ValueError: inquiry reconstruction disagreed\n'in log and b'"exit": 1'in log
p=plan_for(cohort);a,h,origin=source(p,seed);d,seal=read(p,HOME,seed,focus=arm)
assert d[arm]["original"]==origin
def changes(actual,expected,k=""):
 if type(actual)!=type(expected):yield [k,"type",str(type(actual)),str(type(expected))];return
 if isinstance(actual,dict):
  for name in sorted(set(actual)|set(expected)):
   if name not in actual or name not in expected:yield [k+"/"+name,"missing",name in actual,name in expected]
   else:yield from changes(actual[name],expected[name],k+"/"+name)
 elif isinstance(actual,list):
  if len(actual)!=len(expected):yield [k,"length",len(actual),len(expected)]
  for j,(x,y)in enumerate(zip(actual,expected)):yield from changes(x,y,k+"/"+str(j))
 elif actual!=expected:yield [k,"value",actual,expected]
R.ProtoMindCore.expand_equational_knowledge=R.alternate
try:R.replay(p,seed,arm,a,d[arm])
except ValueError as er:
 assert str(er)=="inquiry reconstruction disagreed"
 tb=er.__traceback__
 while tb and tb.tb_frame.f_code!=Independent.step.__code__:tb=tb.tb_next
 assert tb and tb.tb_lineno==640
 scope=tb.tb_frame.f_locals
 pg=scope["page"];actual={k:pg[k] for k in ("plans","search")}
 expected={k:scope[k] for k in actual}
 delta=list(changes(actual,expected))
 tick=scope["t"]
 print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),source_hash=h,
  seed=seed,arm=arm,member=seal["members"][f"{seed}/{arm}.json.gz"],official_stop=pack.card(log),period=tick,
  rows0=pg["rows_before"],ids0=pg["bank_before"],plans_equal=actual["plans"]==expected["plans"],
  frozen=pack.card(pack.canon(actual)),reconstruction=pack.card(pack.canon(expected)),
  divergent_fields=len(delta),first_changes=delta[:35],cpu_s=time.process_time(),
  wall_s=time.monotonic()-tic,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  label="FAILURE_REPRODUCED_NOT_A_VERDICT"),separators=(",",":"),sort_keys=True))
else:raise RuntimeError("initial mismatch not located")
finally:R.ProtoMindCore.expand_equational_knowledge=R.original
