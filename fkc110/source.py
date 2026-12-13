"""Prospectively stratified original inputs. No analyst-supplied data in an actor."""
from hashlib import sha256
import gzip,json,os,subprocess,sys
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"fkc109"
BASE="f59c1b2ecf49d888287fc210320557126b152ca5"
BRANCH="research/protomind-fkc-110-unprompted-development"
ARMS=("O","N","L","F")
SETS={"pilot":([92009],164,176),"confirmatory":([92113,92123,92131,92143,92153],244,256)}
INPUT_SHA="da8cf79a9a30ea37201fff062746b20a31213a9815776d32a377a81fd0df711c"

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT.parent)

def inputs(c):
    raw=(ROOT/"registry/INPUTS.json").read_bytes()
    assert sha256(raw).hexdigest()==INPUT_SHA
    d=json.loads(raw)
    assert d["parent"]==BASE and d["from_arm"]=="Z"and d["excluded"]==[92101]
    return d[c]["inputs"]

def schedule(c):
    s,b,t=SETS[c];z={str(i):inputs(c)[str(i)]for i in s}
    return dict(cohort=c,seeds=s,boundary=b,periods=t,blocks=[b+4,b+8,t],minimum=2,
                parent=BASE,review_stride=4,visits=96,allocs_per_period=22500,horizon=9,
                members=list(ARMS),arms=list(ARMS),trajectories_per_seed=4,
                member_roles=["ordinary","withheld","latest","frequency"],reserved_inquiry_slots=0,
                primary="O",exclusion=[92101],additional_promotions=0,extra_tasks=0,
                evidence_scope="ORIGINAL_RUN_ONLY",experimental_reproduction=False,
                source_sha256={k:v["member"]for k,v in z.items()},history105={k:v["previous"]for k,v in z.items()})

def plan_for(c):
    if (not __debug__ or sys.version_info[:3]!=(3,13,5) or os.getenv("PYTHONHASHSEED")!="0"
            or git("branch","--show-current").decode().strip()!=BRANCH
            or git("diff","--name-only",BASE,"--",".",":(exclude)fkc110")
            or git("rev-parse","HEAD:protomind_core").decode().strip()!="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
            or git("rev-parse","HEAD:fkc109")!=git("rev-parse",BASE+":fkc109")):
        raise ValueError("branch, runtime or stable reference changed")
    file=ROOT/"registry"/("PILOT_REMAINDER.json"if c=="pilot"else "CONFIRMATORY.json");p=json.loads(file.read_bytes())
    if any(p[k]!=v for k,v in schedule(c).items()):raise ValueError("unexpected plan")
    if git("show","HEAD:fkc110/registry/"+file.name)!=file.read_bytes():raise ValueError("uncommitted plan")
    if c=="confirmatory" and (p["status"]!="PREREGISTERED_CONFIRMATORY" or
                              set(p["seeds"])&set(SETS["pilot"][0])):raise ValueError("unregistered")
    assert p["pins"]
    for n,h in p["pins"].items():
        if sha256((ROOT.parent/n).read_bytes()).hexdigest()!=h:raise ValueError("changed source "+n)
    return p

def input_info(p,s):
    if s not in p["seeds"]:raise ValueError("unregistered lineage")
    c=p["cohort"];r=PARENT/"results";card=inputs(c)[str(s)]
    a=next(x for x in json.loads((r/(c+"_archive_receipts.json")).read_bytes()) if x["seeds"]==[s])
    history=json.loads((r/(c+"_resource_and_scope.json")).read_bytes())
    b=next(x["Z"]for x in history["all_original_boundaries"]if x["Z"]["seed"]==s)
    assert (a["name"],a["sha256"],a["logical_zip"],a["members"][f"{s}/Z.json.gz"],b)==(
        card["seal"],card["container"],card["logical_zip"],card["member"],card["terminal"])
    assert card["previous"]==history["history105"][str(s)] and history["reproduced"] is False
    assert b in history["original_continuations"] and a["evidence_status"]=="ORIGINAL_LOG_CHECKED"
    return r/a["name"],a,b

def source(p,s):
    path,a,b=input_info(p,s)
    if sha256(path.read_bytes()).hexdigest()!=a["sha256"]:raise ValueError("capsule")
    name=f"{s}/Z.json.gz"
    from .pack import restore,card
    from io import BytesIO
    logical=restore(path.read_bytes(),{k:a[k]for k in ("bytes","sha256")},"raw",p["cohort"],s,("M","Z"))
    if card(logical)!=a["logical_zip"]:raise ValueError("changed historical ZIP")
    with ZipFile(BytesIO(logical))as f:body=f.read(name)
    h=sha256(body).hexdigest()
    if h!=a["members"][name] or (p["source_sha256"][str(s)]!=h):
        raise ValueError("candidate identity")
    doc=json.loads(gzip.decompress(body));cp=doc["state"]
    if (doc["arm"]!="Z" or cp["completed_periods"]!=p["boundary"] or cp["config"]["seed"]!=s
            or cp["joint_review"]["tip"]!=b["formation_head"] or doc["latest"]!=b["state_digest"]
            or cp["inquiry"]["tip"]!=b["notebook_head"] or cp["inquiry"]["header"]["mode"]!="Z"
            or cp["config"]["horizon"]!=p["horizon"] or cp["config"]["allocs_per_period"]!=p["allocs_per_period"]):
        raise ValueError("mature continuation source")
    return cp,h,b["state_digest"]
