"""Prospectively freeze all evidence gates before any mature acquisition."""
if __name__!="__main__":raise RuntimeError("use -m only")
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
from zipfile import ZipFile
import subprocess,os,json
from fkc103.source import ROOT,BASE,BRANCH,PARENT,schedule,input_info
def git(*args):return subprocess.check_output(["git",*args])
def sha(path):return sha256(path.read_bytes()).hexdigest()
def add(path):
    rel=str(path.relative_to(ROOT.parent))
    assert path.is_file() and not path.is_symlink() and not rel.startswith("..")
    pins[rel]=sha(path)
p=schedule("confirmatory");pilot=schedule("pilot")
current=git("rev-parse","HEAD").decode().strip()
assert not git("status","--porcelain") and git("branch","--show-current").decode().strip()==BRANCH
assert not git("diff","--name-only",BASE,"--",".",":(exclude)fkc103")
assert git("rev-parse","HEAD:protomind_core").decode().strip()=="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
assert set(p["seeds"]).isdisjoint(pilot["seeds"])
assert not (ROOT/"registry/CONFIRMATORY.json").exists()
assert not list((ROOT/"results").glob("confirmatory*"))
assert not (ROOT.parent.parent/"fkc103-machine/confirmatory").exists()
assert not (ROOT.parent.parent/"fkc103-machine/confirmatory-pack").exists()
assert (ROOT/"registry/SCOPE.md").read_text().startswith((ROOT/"registry/DESIGN.md").read_text().strip())
pins={}
old=json.loads((PARENT/"registry/CONFIRMATORY.json").read_bytes())
for rel,value in old["pins"].items():
    if rel.split("/")[0] in {"fkc101","fkc102"}:continue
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
    k=str(s)+"/W.json.gz";add(path)
    from fkc103.pack import restore,card
    from io import BytesIO
    logical=restore(path.read_bytes(),{k:seal[k]for k in("bytes","sha256")},"raw","confirmatory",s,("W","M","J"))
    assert card(logical)==seal["logical_zip"]
    with ZipFile(BytesIO(logical))as z:
        assert sha256(z.read(k)).hexdigest()==seal["members"][k]
    assert rec["seed"]==s and rec["period"]==p["boundary"]
    inputs[str(s)]=seal["members"][k]
p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
         prelock_commit=current,pins=dict(sorted(pins.items())),source_sha256=inputs,disjoint_pilot_seeds=pilot["seeds"],
         limits=dict(heavy_address_mib=3200,heavy_cpu_s=1500,first_serial=92143,max_after_thresholds=2,
           direct_visits=5000000,alternative_visits=150000,direct_beta=6000,secondary_address_mib=1000,secondary_cpu_s=180),
         five_verified_histories_only=True,
         claims=dict(prediction="first common block: one held condition correct for both signs, more strict successes on its literal than base",
          advantage="at least four paired strict observations in first block with both signs and more hits for E than B and unconditional",
          review="strict early miss corrected at refit; removing that one training input from this literal alone restores old erroneous sign",
          steering="matched first actual fork contains strict E-only root selected on an E-vs-B sign difference and E departure",
          formation="strict E physical test rows jointly marginal for support of a new extracted certification",
          use="such marginal first law used in later genuine first proof or successful online result"))
target=ROOT/"registry/CONFIRMATORY.json"
with target.open("x")as f:json.dump(p,f,indent=2);f.write("\n")
