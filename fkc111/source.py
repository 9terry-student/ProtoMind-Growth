"""Prospectively stratified original inputs. No analyst-supplied data in an actor."""
from hashlib import sha256
import gzip,json,os,subprocess,sys
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"fkc110"
BASE="d06168f9e9811300902955c85b29fc55cf1e1533"
BRANCH="research/protomind-fkc-111-learned-constructions"
ARMS=("T",)
SETS={"pilot":([92009],176,188),"confirmatory":([92113,92123,92131,92143,92153],256,268)}
INPUT_SHA="df8e941311116ea5fe302fe147a4f5b983f97c9c801717375af38f172efb366b"

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT.parent)

def inputs(c):
    raw=(ROOT/"registry/INPUTS.json").read_bytes()
    assert sha256(raw).hexdigest()==INPUT_SHA
    d=json.loads(raw)
    assert d["parent"]==BASE and d["from_arm"]=="O"and d["excluded"]==[92101]
    assert d["history110"]=="INCOMPLETE" and d["stopped_calibration"]==[92003]
    return d[c]["inputs"]

def schedule(c):
    s,b,t=SETS[c];z={str(i):inputs(c)[str(i)]for i in s}
    return dict(cohort=c,seeds=s,boundary=b,periods=t,blocks=[b+4,b+8,t],minimum=2,
                parent=BASE,review_stride=4,visits=96,allocs_per_period=22500,horizon=9,
                members=list(ARMS),arms=list(ARMS),trajectories_per_seed=1,
                member_roles=["terminal"],reserved_inquiry_slots=0,
                primary="T",exclusion=[92101],additional_promotions=0,extra_tasks=0,
                evidence_scope="ORIGINAL_RUN_ONLY",experimental_reproduction=False,
                history110="INCOMPLETE",source_transport={k:v["transport"]for k,v in z.items()},
                single_trajectory=True,learn_after=b+4,parallel_predictions_on_shared_exposure=True,
                source_sha256={k:v["member"]for k,v in z.items()},history105={k:v["previous"]for k,v in z.items()})

def plan_for(c):
    if (not __debug__ or sys.version_info[:3]!=(3,13,5) or os.getenv("PYTHONHASHSEED")!="0"
            or git("branch","--show-current").decode().strip()!=BRANCH
            or git("diff","--name-only",BASE,"--",".",":(exclude)fkc111")
            or git("rev-parse","HEAD:protomind_core").decode().strip()!="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
            or git("rev-parse","HEAD:fkc110")!=git("rev-parse",BASE+":fkc110")):
        raise ValueError("branch, runtime or stable reference changed")
    file=ROOT/"registry"/("PILOT.json"if c=="pilot"else "CONFIRMATORY.json");p=json.loads(file.read_bytes())
    if any(p[k]!=v for k,v in schedule(c).items()):raise ValueError("unexpected plan")
    if git("show","HEAD:fkc111/registry/"+file.name)!=file.read_bytes():raise ValueError("uncommitted plan")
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
    b=next(x["O"]for x in history["all_original_boundaries"]if x["O"]["seed"]==s)
    assert card["previous"]==history["history105"][str(s)] and history["reproduced"] is False
    assert card["terminal"]==b and b in history["original_continuations"]
    if s==92153:
        path=r/card["seal"];raw=path.read_bytes()
        assert c=="confirmatory"and all(a["seeds"]!=[s]for a in cohort)
        assert sha256(raw).hexdigest()==card["manifest"]
        issue=json.loads(raw)
        assert issue["status"]=="INCOMPLETE" and issue["seed"]==92153 and not issue["standard_envelope"]
        assert issue["state"]==card["transport"]=="ORIGINAL_MEMBERS_ONLY_NO_COMBINED_CAPSULE"
        seals=issue["checked_seals"]
        assert [i["arm"] for i in seals]==issue["arms"]==["O","N","L","F"]
        assert seals[0]["expanded_bytes"]==card["expanded_bytes"]==71338116
        orig,seal=seals[0]["files"]
        file=path.with_name("O.json.gz");cert=path.with_name("O.seal")
        assert (ROOT.parent/orig["stage_path"],ROOT.parent/seal["stage_path"])==(file,cert)
        assert (orig["bytes"],orig["sha256"])==(card["member_bytes"],card["member"])
        assert cert.stat().st_size==seal["bytes"]and sha256(cert.read_bytes()).hexdigest()==seal["sha256"]
        pin=json.loads(cert.read_bytes())
        assert pin=={k:orig[k]for k in ("bytes","sha256")}
        return file,pin,b
    assert card["transport"]=="ORDERED_CAPSULE"
    a=next(x for x in cohort if x["seeds"]==[s])
    assert (a["name"],a["sha256"],a["logical_zip"],a["members"][f"{s}/O.json.gz"])==(
        card["seal"],card["container"],card["logical_zip"],card["member"])
    assert a["evidence_status"]=="ORIGINAL_LOG_CHECKED"
    return r/a["name"],a,b

def source(p,s):
    from .pack import restore,card
    from io import BytesIO
    path,a,b=input_info(p,s)
    blob=path.read_bytes()
    if card(blob)!={k:a[k]for k in ("bytes","sha256")}:raise ValueError("source")
    if s==92153:
        body=blob
        with gzip.GzipFile(fileobj=BytesIO(body))as f:data=f.read(71338117)
        assert len(data)==71338116
    else:
        name=f"{s}/O.json.gz"
        logical=restore(blob,card(blob),"raw",p["cohort"],s,("O","N","L","F"))
        if card(logical)!=a["logical_zip"]:raise ValueError("changed historical ZIP")
        with ZipFile(BytesIO(logical))as f:body=f.read(name)
        if sha256(body).hexdigest()!=a["members"][name]:raise ValueError("member drift")
        data=gzip.decompress(body)
        del logical
    h=sha256(body).hexdigest()
    if p["source_sha256"][str(s)]!=h:raise ValueError("candidate identity")
    doc=json.loads(data);cp=doc["state"]
    if (doc["arm"]!="O" or cp["completed_periods"]!=p["boundary"] or cp["config"]["seed"]!=s
            or cp["joint_review"]["tip"]!=b["formation_head"] or doc["latest"]!=b["state_digest"]
            or cp["inquiry"]["tip"]!=b["notebook_head"] or cp["inquiry"]["header"]["mode"]!="O"
            or cp["config"]["horizon"]!=p["horizon"] or cp["config"]["allocs_per_period"]!=p["allocs_per_period"]):
        raise ValueError("mature continuation source")
    return cp,h,b["state_digest"]
