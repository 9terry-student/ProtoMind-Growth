"""Pin current code and exact historical source identities, not ancestor reruns."""
if __name__!="__main__":raise RuntimeError("use -m only")
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
import json,sys
from fkc131.source import ROOT,BASE,BRANCH,PARENT,schedule,input_info,git
from fkc131.retention import HOME
from fkc131.capacity import check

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
p.update(previously_stopped_calibration=[92003],calibration_complete_eligible=[92009])
assert git("branch","--show-current").decode().strip()==BRANCH
assert not git("diff","--name-only",BASE,"--",".",":(exclude)fkc131")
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
    p.update(claims=claims,status="PREREGISTERED_CONFIRMATORY",disjoint_pilot_seeds=[92009])
else:
    p.update(status="PILOT_ONLY",claims={})
for f in sorted(ROOT.rglob("*")):
    if f.is_file():add(f)
for f in sorted((PARENT/"operational").glob("*.py")):add(f)
add(PARENT/"SHA256SUMS.txt")
for group in ("pilot","confirmatory"):
    for n in ("archive_receipts","resource_and_scope"):add(PARENT/"results"/(group+"_"+n+".json"))
    roster=schedule(group)
    for seed in roster["seeds"]:
        path,seal,terminal=input_info(roster,seed)
        assert path.stat().st_size==seal["bytes"]and sha(path)==seal["sha256"]
        assert terminal["seed"]==seed and terminal["period"]==roster["boundary"]
        assert seal["members"][f"{seed}/D.json.gz"]==roster["source_sha256"][str(seed)]
        add(path)
add(PARENT.parent/"fkc111/results/observed_stop_92113/STOP.json")
# Linked observations never replace an authorized volume. Pin all six originals
# at every depth in addition to the immediate prior's operational hashes.
for prev in range(120,131):
    stage=PARENT.parent/f"fkc{prev}"
    add(stage/"SHA256SUMS.txt")
    add(stage/"registry/CONFIRMATORY.json")
    add(stage/"registry/INPUTS.json")
    if prev>=121:add(stage/"registry/PARENT_FRONTIERS.json")
    if prev>=127:
        for n in ("source.py","pack.py","joint_volume.py","registry/PARENT_JOINT.json","registry/PILOT.json"):add(stage/n)
    if prev>=128:
        add(stage/"registry/PARENT_VOLUMES.json")
    if prev==130:continue
    for group in ("pilot","confirmatory"):
        root=json.loads((PARENT.parent/f"fkc{prev+1}/registry/INPUTS.json").read_bytes())[group]["inputs"]
        assert sorted(root)==sorted(str(s)for s in schedule(group)["seeds"])
        for k,v in root.items():
            authority=stage/"results"/v["seal"]
            assert v["seal"]==f"{group}_{k}_D.zip"and sha(authority)==v["container"]
            add(authority)
add(PARENT.parent/"fkc123/results/observed_stop_92131/STOP.json")
add(PARENT.parent/"fkc123/results/observed_stop_92131/REPORT_STOP.txt")
add(PARENT.parent/"fkc123/results/confirmatory_verification.json")
add(PARENT/"results/confirmatory_verification.json")
p.update(locked_utc=datetime.now(timezone.utc).isoformat(),prelock_commit=git("rev-parse","HEAD").decode().strip(),
         pins=dict(sorted(pins.items())),
         limits=dict(heavy_address_mib=3200,heavy_cpu_s=1500,first_serial=92143,max_after_thresholds=2,
                     protected_reserve_bytes=180000000,required_free_bytes=4380000000))
with target.open("x")as f:json.dump(p,f,indent=2,sort_keys=True);f.write("\n")
print(target.name,sha(target),len(pins),p["locked_utc"])
