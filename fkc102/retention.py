"""One durable Git blob per new envelope, before any release or assessment.

No scientific control resides in this module. A full clone can read ordinary
tracked paths without this output store. A live acquisition reads the same
bytes by immutable Git ID and small external receipt.
"""
from pathlib import Path
from .source import ROOT,BRANCH,SETS,git
from .escrow import Journal,require,oid
from . import pack
import json,os,sys

HOME=ROOT.parents[1]/"fkc102-machine"
PROJECT=HOME/"outputs"/"fkc102"
NAMES={z for s in SETS["confirmatory"][0] for z in
       (f"confirmatory_{s}.zip",f"FKC-102_confirmatory_{s}_reproof.zip")}
def parent():return git("rev-parse","HEAD").decode().strip()
def alternate():
    return Path(git("rev-parse","--path-format=absolute","--git-path","objects").decode().strip()).resolve(strict=True)
def journal(home=HOME):
    require(home.resolve(strict=True)==HOME,"unexpected location")
    return Journal(HOME/"retention.git",BRANCH)
def setup(expected):
    from .capacity import check
    require(parent()==expected and not git("status","--porcelain") and not (HOME/"confirmatory-pack").exists(),"not clean")
    require(git("show",expected+":fkc102/registry/CONFIRMATORY.json")==
            (ROOT/"registry/CONFIRMATORY.json").read_bytes(),"no official lock")
    check(HOME)
    j=journal()
    j.create(alternate(),expected)
    require(j.dir.stat().st_dev==HOME.stat().st_dev,"not durable")
    for target in (PROJECT/"results",PROJECT/"retrospective"):target.mkdir(parents=True,exist_ok=False)
    require(not git("status","--porcelain") and parent()==expected,"source checkout changed")
    print("PREPARED",expected,check(HOME))
def results(cohort):
    if cohort=="pilot"or(ROOT/"results/confirmatory_verification.json").is_file():return ROOT/"results"
    require(cohort=="confirmatory","invalid cohort")
    return PROJECT/"results"
def physical(path):
    if path.exists():
        require(path.is_file()and not path.is_symlink(),"expected an ordinary file")
        return path.read_bytes()
    require(path.name in NAMES and path.parent.resolve()in
            (HOME/"confirmatory-pack",HOME,PROJECT/"results",ROOT/"results"),"unknown absent path")
    return journal().read(path.name)
def protect(home,path,data):
    j=journal(home)
    require(path.name in NAMES and not path.is_symlink() and not path.exists(),"new envelope only")
    j.verify(alternate(),parent())
    obj=j.seal(path.name,data)
    require(physical(path)==data and oid(data)==obj,"misbound durable seal")
def check_pair(source,target):
    require(source.name==target.name and source.name in NAMES
            and target.parent==PROJECT/"results" and not target.exists(),"unexpected final path")
    j=journal()
    require(j.inspect(j.ref(source.name))==oid(physical(source)),"unsealed transfer")
def pairs():
    for s in SETS["confirmatory"][0]:
        for kind,f in (("raw",HOME/"confirmatory-pack"/f"{s}.json"),("proof",HOME/f"FKC-102_confirmatory_{s}_reproof.json")):
            if f.is_file():yield s,kind,f,json.loads(f.read_bytes())
if __name__=="__main__":setup(sys.argv[1])
