"""Prospectively seal the cohort after signing the scope against a prelock commit."""
if __name__!="__main__":raise RuntimeError("use -m only to register an unstarted investigation")
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
from zipfile import ZipFile
import subprocess,os,json
from fkc101.source import ROOT,BASE,BRANCH,PARENT,schedule,input_info
def git(*args):return subprocess.check_output(["git",*args])
def sha(path):return sha256(path.read_bytes()).hexdigest()
def add(path):
    rel=str(path.relative_to(ROOT.parent))
    assert path.is_file() and not path.is_symlink() and not rel.startswith("..")
    pins[rel]=sha(path)
p=schedule("confirmatory");pilot=schedule("pilot")
current=git("rev-parse","HEAD").decode().strip()
assert git("branch","--show-current").decode().strip()==BRANCH
assert not git("diff","--name-only",BASE,"--",".",":(exclude)fkc101")
assert git("rev-parse","HEAD:protomind_core").decode().strip()=="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
assert set(p["seeds"]).isdisjoint(pilot["seeds"])
assert not (ROOT/"registry/CONFIRMATORY.json").exists()
assert not list((ROOT/"results").glob("confirmatory*"))
assert not (ROOT.parent.parent/"fkc101-machine/confirmatory").exists()
assert not (ROOT.parent.parent/"fkc101-machine/confirmatory-pack").exists()
assert (ROOT/"registry/SCOPE.md").read_text().startswith((ROOT/"registry/DESIGN.md").read_text().strip())
pins={}
old=json.loads((PARENT/"registry/CONFIRMATORY.json").read_bytes())
for rel,value in old["pins"].items():
    if rel.split("/")[0] in {"fkc099","fkc100"}:continue
    path=ROOT.parent/rel
    assert sha(path)==value
    add(path)
for f in sorted(ROOT.rglob("*")):
    if f.is_file():add(f)
for f in sorted((PARENT/"operational").glob("*.py")):add(f)
add(PARENT/"SHA256SUMS.txt")
for c in ("pilot","confirmatory"):
    for name in ("archive_receipts","resource_and_scope"):
        add(PARENT/"results"/(c+"_"+name+".json"))
inputs={}
for s in p["seeds"]:
    path,seal,rec=input_info(p,s)
    assert path.stat().st_size==seal["bytes"] and sha(path)==seal["sha256"]
    k=str(s)+"/R.json.gz";add(path)
    with ZipFile(path)as z:
        assert sha256(z.read(k)).hexdigest()==seal["members"][k]
    assert rec["seed"]==s and rec["period"]==p["boundary"]
    inputs[str(s)]=seal["members"][k]
p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
         prelock_commit=current,pins=dict(sorted(pins.items())),source_sha256=inputs,disjoint_pilot_seeds=pilot["seeds"],
         limits=dict(heavy_address_mib=3200,heavy_cpu_s=1500,first_serial=92143,max_after_thresholds=2,
           direct_visits=5000000,alternative_visits=150000,direct_beta=6000,secondary_address_mib=1000,secondary_cpu_s=180),
         claims=dict(nested="J first proof after measured outer rejection, two signed matched outputs",
          both="J first and both different constituents have measured counterexamples",
          paired="J first vs available C formal refutation, same first docket",
          beyond_single="J first, all 36 direct single specializations mathematically false",
          varied="J first with distinct prior observed correct answers",
          later="J first, retained to later first child or online successful use, no intervening rebirth"))
target=ROOT/"registry/CONFIRMATORY.json"
with target.open("x")as f:json.dump(p,f,indent=2);f.write("\n")
print(p["prelock_commit"],p["locked_utc"],len(pins))
for a in ("CONFIRMATORY.json","SCOPE.md"):
 f=ROOT/"registry"/a;print(f.name,f.stat().st_size,sha(f))
