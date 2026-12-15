"""Pin current code and exact historical source identities, not ancestor reruns."""
if __name__!="__main__":raise RuntimeError("use -m only")
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
import json,sys
from fkc159.source import ROOT,BASE,BRANCH,PARENT,schedule,git
from fkc159.retention import HOME
from fkc159.capacity import check

def sha(path):return sha256(path.read_bytes()).hexdigest()
def add(path):
    rel=str(path.relative_to(ROOT.parent))
    assert path.is_file()and not path.is_symlink()and not rel.startswith("..")
    pins[rel]=sha(path)

c,=sys.argv[1:]
assert c in ("pilot","confirmatory")and __debug__
p=schedule(c);check(HOME);target=ROOT/"registry"/("PILOT.json"if c=="pilot"else"CONFIRMATORY.json")
assert not target.exists() and not (HOME/(c+"-pack")).exists()
assert not (HOME/c).exists()
assert 92003 not in p["seeds"]
p.update(calibration_complete_eligible=[1590001])
assert git("branch","--show-current").decode().strip()==BRANCH
assert not git("diff","--name-only",BASE,"--",".",":(exclude)fkc159")
assert git("rev-parse","HEAD:protomind_core").decode().strip()=="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
assert set(schedule("pilot")["seeds"]).isdisjoint(schedule("confirmatory")["seeds"])
pins={}
if c=="confirmatory":
    assert not git("status","--porcelain")
    assert not list((ROOT/"results").glob("confirmatory*"))
    pilot=json.loads((ROOT/"results/pilot_verification.json").read_bytes())
    assert pilot["status"]=="ORIGINAL_LOG_CHECKED"and not pilot["reproduced"]
    claims=json.loads((ROOT/"registry/ENDPOINTS.json").read_bytes())
    assert claims and len(claims)==len(set(claims))
    p.update(claims=claims,status="PREREGISTERED_CONFIRMATORY",disjoint_pilot_seeds=[1590001])
else:
    p.update(status="PILOT_ONLY",claims={})
for f in sorted(ROOT.rglob("*")):
    if f.is_file():add(f)
# Pin the identity of the earlier Git calibration/evidence without ingesting
# any earlier trajectory at registration or acting time.
for rel in ('SHA256SUMS.txt','RESULTS.md','registry/PILOT.json','registry/SCOPE.md',
            'registry/ENDPOINTS.json','registry/CONFIRMATORY.json','results/confirmatory_observed_cost.json',
            'results/confirmatory_resource_and_scope.json','frame_links.py','frame_tokens.py','shell.py','forks.py','joint_build.py','joint_link.py','fragment_birth.py','selector_trace.py','evidence_log.py','operational/evidence_masks.py','registry/INTERFACE.md',
            'reference_log.py','flip_cells.py','cache_words.py','operational/reentry.py','reentry_log.py','outcomes.py','report.py','operational/h7.py',
            'operational/head_read.py','head_log.py','use_log.py','operational/core.py','operational/formation.py',
            'operational/construction.py','operational/domain.py','operational/transduction.py','operational/forward.py',
            'operational/genesis.py','domain_log.py','syntax.py'):
    add(PARENT/rel)
    if rel.endswith('.py') and rel not in ('outcomes.py','operational/reentry.py','reentry_log.py','operational/genesis.py'):
        assert (PARENT/rel).read_bytes()==(ROOT/rel).read_bytes()
for path,prior,current in [
        ('operational/reentry.py', '53775076c5920b8f7848a46b7c528bdefba8a636d54e9eb877d8129e913da92f', '9a2c3f168be33d8cd5582e3e20084dd9d668fceadbbb8544a160f01e6dda16f1'),
        ('reentry_log.py', 'd4df5bb140e951d1f04119d3d0a136454048942f9e2866c3f9039ac37d1f12c1', 'a59b740d8c4493618ce8cfc30636fdd68184b4c6bbbce072cb89c344be22b461'),
        ('operational/genesis.py', 'eb52b6b3804f9696d7e7d7e5585ac7bc8ee868724f3db8d304a42e4d993c93b0', 'e42881c3452c6fa1e95b6b4238ee36f7a70f77c5b6e85ca06611b7ba2f1a9091'),
]:
    assert sha(PARENT/path)==prior and sha(ROOT/path)==current and current!=prior
def same_prefix(folder):
    text=(folder/'operational/reentry.py').read_bytes()
    assert text.count(b"def offer(")==1 and text.count(b"from .formation import")==1
    return text[text.index(b"from .formation import"):text.index(b"def offer(")]
assert same_prefix(ROOT)==same_prefix(PARENT) and len(same_prefix(ROOT))==1667
for f in (PARENT/"operational").glob("*.py"):
    if f.name in ("reentry.py","genesis.py"):continue
    assert f.read_bytes()==(ROOT/"operational"/f.name).read_bytes()
assert sorted([x.name for x in (PARENT/"operational").glob("*.py")])==sorted(x.name for x in (ROOT/"operational").glob("*.py"))
assert (PARENT/'registry/ENDPOINTS.json').read_bytes()!=(ROOT/'registry/ENDPOINTS.json').read_bytes()
assert (PARENT/'registry/CONFIRMATORY.json').is_file()
blocked_158=PARENT.parent/("fkc"+"158")
assert not (blocked_158/'registry/CONFIRMATORY.json').exists() and not (blocked_158/'registry/PILOT.json').exists()
assert git("rev-parse","HEAD:fkc158")==git("rev-parse",BASE+":fkc158")
for path in ('results/UNASSESSED.json','results/STOP.json','results/READER_MOCK.log','SHA256SUMS.txt'):
    add(blocked_158/path)
stop=json.loads((blocked_158/'results/STOP.json').read_bytes())
held=json.loads((blocked_158/'results/UNASSESSED.json').read_bytes())
assert stop['status']=='PRE_ACTOR_MOCK_STOP' and stop['scientific_sampling_started'] is False
assert stop['scientific_tasks_started']==dict(actor=0,report=0,collect=0) and stop['pilot_registration'] is None
assert stop['reader_synthetic']['exit']==1 and stop['reader_synthetic']['audit_calls']==0
assert len(held['decisions'])==12 and held['votes']=={} and set(held['decisions'].values())=={'INCOMPLETE'}
assert not held['started'] and not held['pilot_registered'] and not held['confirmatory_registered']
blocked=PARENT.parent/("fkc"+"154")
assert not (blocked/'registry/CONFIRMATORY.json').exists()
for path in ('results/UNASSESSED.json','results/STOP.json','results/READINESS.log','registry/PILOT.json','SHA256SUMS.txt'):
    add(blocked/path)
stop=json.loads((blocked/'results/STOP.json').read_bytes())
absent=json.loads((blocked/'results/UNASSESSED.json').read_bytes())
assert stop['status']=='PRE_ACTOR_READINESS_STOP' and stop['scientific_sampling_started'] is False
assert stop['scientific_tasks_started']==dict(actor=0,report=0,collect=0)
assert len(absent['decisions'])==12 and absent['votes']=={} and set(absent['decisions'].values())=={'INCOMPLETE'}
incomplete=PARENT.parent/'fkc148'
assert not (incomplete/'registry/CONFIRMATORY.json').exists()
for path in ('results/UNASSESSED.json','results/STOP.json','registry/PILOT.json','SHA256SUMS.txt'):
    add(incomplete/path)
stop=json.loads((incomplete/'results/STOP.json').read_bytes())
assert stop['status']=='PILOT_CUSTODY_STOP' and stop['independent']['pass'] is False
pending=json.loads((incomplete/'results/UNASSESSED.json').read_bytes())
assert pending['stage']==148 and not pending['votes'] and not pending['started'] and set(pending['decisions'].values())=={'INCOMPLETE'}
for extra in ('registry/CONFIRMATORY.json','results/confirmatory_observed_cost.json','results/confirmatory_resource_and_scope.json','SHA256SUMS.txt'):
    add(PARENT.parent/'fkc147'/extra)
for path in ('results/UNASSESSED.json','results/STOP.json','registry/PILOT.json'):
    add(PARENT.parent/'fkc145'/path)
prior=json.loads((PARENT.parent/'fkc145/results/UNASSESSED.json').read_bytes())
assert prior['stage']==145 and not prior['votes'] and not prior['started'] and set(prior['decisions'].values())=={'INCOMPLETE'}
assert 't == 0:' in (ROOT/'operational/genesis.py').read_text()
assert 'later.append((t,ep,cursor,bank))' in (ROOT/'report.py').read_text()
assert {x.name for x in (ROOT/'results/gate-proof').iterdir()}=={"MOCK_ONLY.json","mock_17_D.zip","mock_18_D.zip","mock_19_D.zip","mock_archive_receipts.json","mock_resource_and_scope.json","mock_verification.json"}
add(PARENT.parent/'fkc139/results/UNASSESSED.json')
add(PARENT.parent/'fkc132/results/UNASSESSED.json')
assert git("rev-parse","HEAD:fkc157")==git("rev-parse",BASE+":fkc157")
p.update(locked_utc=datetime.now(timezone.utc).isoformat(),prelock_commit=git("rev-parse","HEAD").decode().strip(),
         pins=dict(sorted(pins.items())),
         limits=dict(heavy_address_mib=3200,heavy_cpu_s=1500,first_serial=1590002,max_after_thresholds=2,
                     protected_reserve_bytes=180000000,required_free_bytes=4380000000))
with target.open("x")as f:json.dump(p,f,indent=2,sort_keys=True);f.write("\n")
print(target.name,sha(target),len(pins),p["locked_utc"])
