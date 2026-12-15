"""Pin current code and exact historical source identities, not ancestor reruns."""
if __name__!="__main__":raise RuntimeError("use -m only")
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
import json,sys
from fkc155.source import ROOT,BASE,BRANCH,PARENT,schedule,git
from fkc155.retention import HOME
from fkc155.capacity import check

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
p.update(calibration_complete_eligible=[1550001])
assert git("branch","--show-current").decode().strip()==BRANCH
assert not git("diff","--name-only",BASE,"--",".",":(exclude)fkc155")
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
    p.update(claims=claims,status="PREREGISTERED_CONFIRMATORY",disjoint_pilot_seeds=[1550001])
else:
    p.update(status="PILOT_ONLY",claims={})
for f in sorted(ROOT.rglob("*")):
    if f.is_file():add(f)
# Pin the identity of the earlier Git calibration/evidence without ingesting
# any earlier trajectory at registration or acting time.
for rel in ('SHA256SUMS.txt','RESULTS.md','registry/PILOT.json','registry/SCOPE.md',
            'registry/ENDPOINTS.json','results/READINESS.log','results/STOP.json',
            'results/UNASSESSED.json','frame_links.py','frame_tokens.py','shell.py','forks.py','joint_build.py','joint_link.py','fragment_birth.py','selector_trace.py','evidence_log.py','operational/evidence_masks.py','registry/INTERFACE.md',
            'reference_log.py','flip_cells.py','cache_words.py','operational/reentry.py','reentry_log.py','outcomes.py','report.py','operational/h7.py',
            'operational/head_read.py','head_log.py','use_log.py','operational/core.py','operational/formation.py',
            'operational/construction.py','operational/domain.py','operational/transduction.py','operational/forward.py',
            'operational/genesis.py','domain_log.py','syntax.py'):
    add(PARENT/rel)
    if rel.endswith('.py') and rel not in ('outcomes.py','operational/reentry.py','reentry_log.py','operational/genesis.py'):
        assert (PARENT/rel).read_bytes()==(ROOT/rel).read_bytes()
for path,prior,current in [
        ('operational/reentry.py', 'e242e53ede16386c3c6b940e4928d8f1a226c8cce037d7f29c50f2600f7aec8b', 'ad5845cf509765e43172a7c7029c22ddba52fedd2eae6a3ce1a14cc599d2f38a'),
        ('reentry_log.py', '6c0844f89ec7daf3480f4bc6048816c03c1c0c3978b7acc592d9ebcea4fef62f', 'c18d1cb0ca4eeb2868015b2173e2bf4370d5d4d7a308969c15d636fd2d20dead'),
        ('operational/genesis.py', 'c96d9018755aa41491f4d3ffc04040c12cda65f872af99b4695334aad41ab5e3', '9b3ccf7ba77d9b9080b0867a77da72de67b9e1f5ee3aa9039342a407dc14ea8d'),
]:
    assert sha(PARENT/path)==prior and sha(ROOT/path)==current and current!=prior
def same_prefix(folder):
    text=(folder/'operational/reentry.py').read_bytes()
    if folder in (PARENT,ROOT):
        assert text.count(b"known, cost, cues):")==1
        text=text.replace(b"known, cost, cues):",b"known, cost):")
    return text[text.index(b"from .formation import"):text.index(b"y = best[2]")+11]
assert same_prefix(ROOT)==same_prefix(PARENT) and len(same_prefix(ROOT))==5012
for f in (PARENT/"operational").glob("*.py"):
    if f.name in ("reentry.py","genesis.py"):continue
    assert f.read_bytes()==(ROOT/"operational"/f.name).read_bytes()
assert sorted([x.name for x in (PARENT/"operational").glob("*.py")])==sorted(x.name for x in (ROOT/"operational").glob("*.py"))
assert (PARENT/'registry/ENDPOINTS.json').read_bytes()!=(ROOT/'registry/ENDPOINTS.json').read_bytes()
assert not (PARENT/'registry/CONFIRMATORY.json').exists()
stop=json.loads((PARENT/'results/STOP.json').read_bytes())
absent=json.loads((PARENT/'results/UNASSESSED.json').read_bytes())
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
assert git("rev-parse","HEAD:fkc154")==git("rev-parse",BASE+":fkc154")
p.update(locked_utc=datetime.now(timezone.utc).isoformat(),prelock_commit=git("rev-parse","HEAD").decode().strip(),
         pins=dict(sorted(pins.items())),
         limits=dict(heavy_address_mib=3200,heavy_cpu_s=1500,first_serial=1550002,max_after_thresholds=2,
                     protected_reserve_bytes=180000000,required_free_bytes=4380000000))
with target.open("x")as f:json.dump(p,f,indent=2,sort_keys=True);f.write("\n")
print(target.name,sha(target),len(pins),p["locked_utc"])
