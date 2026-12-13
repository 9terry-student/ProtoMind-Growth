"""Prospectively stratified original inputs. No analyst-supplied data in an actor."""
from hashlib import sha256
import gzip,json,os,subprocess,sys
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"fkc111"
BASE="8e2b0ec2f645213f7c1e3acc7cd6ebfc7eede42f"
BRANCH="research/protomind-fkc-112-calculation-led-action"
ARMS=("D","H","E","N")
SETS={"pilot":([92009],188,196),"confirmatory":([92113,92123,92131,92143,92153],268,276)}
INPUT_SHA="2eea021b186f9ec0e0b2f0ff5cd4e92d0e6810b6377ac70a03faf1d5223dc408"

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT.parent)

def inputs(c):
    raw=(ROOT/"registry/INPUTS.json").read_bytes()
    assert sha256(raw).hexdigest()==INPUT_SHA
    d=json.loads(raw)
    assert d["parent"]==BASE and d["from_arm"]=="T"and d["history111"]=="INCOMPLETE"and d["excluded"]==[92101]
    assert d["history110"]=="INCOMPLETE" and d["stopped_calibration"]==[92003]
    return d[c]["inputs"]

def schedule(c):
    s,b,t=SETS[c];z={str(i):inputs(c)[str(i)]for i in s}
    return dict(cohort=c,seeds=s,boundary=b,periods=t,blocks=[b+4,t],minimum=2,
                parent=BASE,review_stride=4,visits=96,allocs_per_period=22500,horizon=9,
                members=list(ARMS),arms=list(ARMS),trajectories_per_seed=4,
                member_roles=["learned","permuted","earliest_pair","neutral"],envelope_policy="PER_ARM",reserved_inquiry_slots=0,
                primary="D",exclusion=[92101],additional_promotions=0,extra_tasks=0,
                evidence_scope="ORIGINAL_RUN_ONLY",experimental_reproduction=False,
                history110="INCOMPLETE",source_transport={k:v["transport"]for k,v in z.items()},
                single_trajectory=False,learn_after=b+4,carry_at=b,same_draw_readouts=True,postfork_trajectories_diverge=True,
                history111="INCOMPLETE",source_110={k:v["source110"]for k,v in z.items()},
                reports111={k:v["source111"]for k,v in z.items()},
                source_sha256={k:v["member"]for k,v in z.items()},history105={k:v["previous"]for k,v in z.items()})

def plan_for(c):
    if (not __debug__ or sys.version_info[:3]!=(3,13,5) or os.getenv("PYTHONHASHSEED")!="0"
            or git("branch","--show-current").decode().strip()!=BRANCH
            or git("diff","--name-only",BASE,"--",".",":(exclude)fkc112")
            or git("rev-parse","HEAD:protomind_core").decode().strip()!="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
            or git("rev-parse","HEAD:fkc111")!=git("rev-parse",BASE+":fkc111")):
        raise ValueError("branch, runtime or stable reference changed")
    file=ROOT/"registry"/("PILOT.json"if c=="pilot"else "CONFIRMATORY.json");p=json.loads(file.read_bytes())
    if any(p[k]!=v for k,v in schedule(c).items()):raise ValueError("unexpected plan")
    if git("show","HEAD:fkc112/registry/"+file.name)!=file.read_bytes():raise ValueError("uncommitted plan")
    if c=="confirmatory" and (p["status"]!="PREREGISTERED_CONFIRMATORY" or
                              set(p["seeds"])&set(SETS["pilot"][0])):raise ValueError("unregistered")
    assert p["pins"]
    for n,h in p["pins"].items():
        if sha256((ROOT.parent/n).read_bytes()).hexdigest()!=h:raise ValueError("changed source "+n)
    return p

def input_info(p,s):
    if s not in p["seeds"]:raise ValueError("unregistered lineage")
    c=p["cohort"];r=PARENT/"results";card=inputs(c)[str(s)]
    cohort=json.loads((r/(c+"_archive_receipts.json")).read_bytes())
    history=json.loads((r/(c+"_resource_and_scope.json")).read_bytes())
    b=next(x["T"]for x in history["all_original_boundaries"]if x["T"]["seed"]==s)
    assert card["previous"]==history["history105"][str(s)] and history["reproduced"] is False
    assert card["terminal"]==b and b in history["original_continuations"]
    assert history["source_transport"][str(s)]==card["source110"]==p["source_110"][str(s)]
    assert card["transport"]=="ORDERED_CAPSULE"
    a=next(x for x in cohort if x["seeds"]==[s])
    assert (a["name"],a["sha256"],a["logical_zip"],a["members"][f"{s}/T.json.gz"])==(
        card["seal"],card["container"],card["logical_zip"],card["member"])
    assert a["evidence_status"]==card["source111"]==p["reports111"][str(s)]
    assert a["evidence_status"]==("ORIGINAL_ONLY_LOG_STOP"if s==92113 else"ORIGINAL_LOG_CHECKED")
    return r/a["name"],a,b

def source(p,s):
    from .pack import restore,card
    from io import BytesIO
    path,a,b=input_info(p,s)
    blob=path.read_bytes()
    if card(blob)!={k:a[k]for k in ("bytes","sha256")}:raise ValueError("source")
    name=f"{s}/T.json.gz"
    logical=restore(blob,card(blob),"raw",p["cohort"],s,("T",))
    if card(logical)!=a["logical_zip"]:raise ValueError("changed historical ZIP")
    with ZipFile(BytesIO(logical))as f:body=f.read(name)
    if sha256(body).hexdigest()!=a["members"][name]:raise ValueError("member drift")
    data=gzip.decompress(body)
    del logical
    h=sha256(body).hexdigest()
    if p["source_sha256"][str(s)]!=h:raise ValueError("candidate identity")
    doc=json.loads(data);cp=doc["state"]
    if (doc["arm"]!="T" or cp["completed_periods"]!=p["boundary"] or cp["config"]["seed"]!=s
            or cp["joint_review"]["tip"]!=b["formation_head"] or doc["latest"]!=b["state_digest"]
            or cp["inquiry"]["tip"]!=b["notebook_head"] or cp["inquiry"]["header"]["mode"]!="T"
            or cp["config"]["horizon"]!=p["horizon"] or cp["config"]["allocs_per_period"]!=p["allocs_per_period"]):
        raise ValueError("mature continuation source")
    return cp,h,b["state_digest"]
