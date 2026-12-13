"""Prospectively stratified original inputs. No analyst-supplied data in an actor."""
from hashlib import sha256
import gzip,json,os,subprocess,sys
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"fkc108"
BASE="651470fb041e1cb58a57fd7626fdb1eb853bf244"
BRANCH="research/protomind-fkc-109-qualified-responses"
ARMS=("M","Z")  # checkpoint order: one continuous run, not separate conditions
SETS={"pilot":([92003,92009],156,164),"confirmatory":([92113,92123,92131,92143,92153],236,244)}
INPUT_SHA="7ac5f36df06fd1a2e39d056edd5178812d1defa4de2eca72949e8df4ce25ae31"

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT.parent)

def inputs(c):
    raw=(ROOT/"registry/INPUTS.json").read_bytes()
    assert sha256(raw).hexdigest()==INPUT_SHA
    d=json.loads(raw)
    assert d["parent"]==BASE and d["from_arm"]=="U"and d["excluded"]==[92101]
    return d[c]["inputs"]

def schedule(c):
    s,b,t=SETS[c];z=inputs(c)
    return dict(cohort=c,seeds=s,boundary=b,periods=t,blocks=[b+4,t],minimum=2,
                parent=BASE,review_stride=4,visits=96,allocs_per_period=22500,horizon=9,
                questions_per_period=4,eligibility_limit=384,issues_per_cut=4,probe_days=[1,2],target_day=3,matched_action_count=True,
                members=list(ARMS),trajectory="Z",midpoint=b+4,name_budget=0,role_docket_limit=24,role_review=b+4,role_slots_per_side=1,role_basis="H_and_C",exclusion=[92101],
                evidence_scope="ORIGINAL_RUN_ONLY",experimental_reproduction=False,
                source_sha256={k:v["member"]for k,v in z.items()},history105={k:v["previous"]for k,v in z.items()})

def plan_for(c):
    if (not __debug__ or sys.version_info[:3]!=(3,13,5) or os.getenv("PYTHONHASHSEED")!="0"
            or git("branch","--show-current").decode().strip()!=BRANCH
            or git("diff","--name-only",BASE,"--",".",":(exclude)fkc109")
            or git("rev-parse","HEAD:protomind_core").decode().strip()!="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
            or git("rev-parse","HEAD:fkc108")!=git("rev-parse",BASE+":fkc108")):
        raise ValueError("branch, runtime or stable reference changed")
    file=ROOT/"registry"/(c.upper()+".json");p=json.loads(file.read_bytes())
    if any(p[k]!=v for k,v in schedule(c).items()):raise ValueError("unexpected plan")
    if git("show","HEAD:fkc109/registry/"+file.name)!=file.read_bytes():raise ValueError("uncommitted plan")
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
    b=next(x["U"]for x in history["all_original_boundaries"]if x["U"]["seed"]==s)
    assert (a["name"],a["sha256"],a["logical_zip"],a["members"][f"{s}/U.json.gz"],b)==(
        card["seal"],card["container"],card["logical_zip"],card["member"],card["terminal"])
    assert card["previous"]==history["history105"][str(s)] and history["reproduced"] is False
    assert b in history["original_continuations"] and a["evidence_status"]=="ORIGINAL_LOG_CHECKED"
    return r/a["name"],a,b

def source(p,s):
    path,a,b=input_info(p,s)
    if sha256(path.read_bytes()).hexdigest()!=a["sha256"]:raise ValueError("capsule")
    name=f"{s}/U.json.gz"
    from .pack import restore,card
    from io import BytesIO
    logical=restore(path.read_bytes(),{k:a[k]for k in ("bytes","sha256")},"raw",p["cohort"],s,("M","U"))
    if card(logical)!=a["logical_zip"]:raise ValueError("changed historical ZIP")
    with ZipFile(BytesIO(logical))as f:body=f.read(name)
    h=sha256(body).hexdigest()
    if h!=a["members"][name] or (p["source_sha256"][str(s)]!=h):
        raise ValueError("candidate identity")
    doc=json.loads(gzip.decompress(body));cp=doc["state"]
    if (doc["arm"]!="U" or cp["completed_periods"]!=p["boundary"] or cp["config"]["seed"]!=s
            or cp["joint_review"]["tip"]!=b["formation_head"] or doc["latest"]!=b["state_digest"]
            or cp["inquiry"]["tip"]!=b["notebook_head"] or cp["inquiry"]["header"]["mode"]!="U"
            or cp["config"]["horizon"]!=p["horizon"] or cp["config"]["allocs_per_period"]!=p["allocs_per_period"]):
        raise ValueError("mature continuation source")
    return cp,h,b["state_digest"]
