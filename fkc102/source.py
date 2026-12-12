"""Exact fresh continuation boundaries. No earlier outcomes or analyst tape enter a learner."""
from hashlib import sha256
import gzip,json,os,subprocess,sys
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"fkc101"
BASE="0b934f5f001b516b47b25449eb69ddbdceb6c4f2"
BRANCH="research/protomind-fkc-102-law-guided-inquiry"
ARMS=("W","M","J")
SETS={"pilot":([92003,92009],96,104),"confirmatory":([92101,92113,92123,92131,92143,92153],176,184)}

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT.parent)

def schedule(c):
    s,b,t=SETS[c]
    return dict(cohort=c,seeds=s,boundary=b,periods=t,blocks=list(range(b+4,t+1,4)),minimum=2,
                parent=BASE,review_stride=4,visits=96,allocs_per_period=22500,horizon=9,
                questions_per_period=4,max_menu=64,scope_slots_per_review=36,nested_slots_per_review=36,ranking=384,bindings=48,arms=list(ARMS),fork_period=b,probe_periods=[])

def plan_for(c):
    if (not __debug__ or sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0"
            or git("branch","--show-current").decode().strip()!=BRANCH
            or git("diff","--name-only",BASE,"--",".",":(exclude)fkc102")
            or git("rev-parse","HEAD:protomind_core").decode().strip()!="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
            or git("rev-parse","HEAD:fkc101")!=git("rev-parse",BASE+":fkc101")):
        raise ValueError("branch, runtime or stable reference changed")
    file=ROOT/"registry"/(c.upper()+".json");p=json.loads(file.read_bytes())
    if any(p[k]!=v for k,v in schedule(c).items()):raise ValueError("unexpected plan")
    if c=="confirmatory":
        if (p["status"]!="PREREGISTERED_CONFIRMATORY" or not p["pins"]
                or git("show","HEAD:fkc102/registry/CONFIRMATORY.json")!=file.read_bytes()
                or set(p["seeds"])&set(SETS["pilot"][0])):raise ValueError("unregistered")
        for n,h in p["pins"].items():
            if sha256((ROOT.parent/n).read_bytes()).hexdigest()!=h:raise ValueError("changed source "+n)
    return p

def input_info(p,s):
    if s not in p["seeds"]:raise ValueError("unregistered lineage")
    c=p["cohort"];r=PARENT/"results"
    a=next(x for x in json.loads((r/(c+"_archive_receipts.json")).read_bytes()) if x["seeds"]==[s])
    b=next(x["J"] for x in json.loads((r/(c+"_resource_and_scope.json")).read_bytes())["all_verified_boundaries"] if x["J"]["seed"]==s)
    return r/a["name"],a,b

def source(p,s):
    path,a,b=input_info(p,s)
    if sha256(path.read_bytes()).hexdigest()!=a["sha256"]:raise ValueError("capsule")
    name=f"{s}/J.json.gz"
    with ZipFile(path) as f:body=f.read(name)
    h=sha256(body).hexdigest()
    if h!=a["members"][name] or (p["cohort"]=="confirmatory" and p["source_sha256"][str(s)]!=h):
        raise ValueError("candidate identity")
    doc=json.loads(gzip.decompress(body));cp=doc["state"]
    if (doc["arm"]!="J" or cp["completed_periods"]!=p["boundary"] or cp["config"]["seed"]!=s
            or cp["joint_review"]["tip"]!=b["formation_head"] or doc["latest"]!=b["state_digest"]
            or cp["inquiry"]["tip"]!=b["notebook_head"] or cp["inquiry"]["header"]["mode"]!="J"
            or cp["config"]["horizon"]!=p["horizon"] or cp["config"]["allocs_per_period"]!=p["allocs_per_period"]):
        raise ValueError("mature continuation source")
    return cp,h,b["state_digest"]
