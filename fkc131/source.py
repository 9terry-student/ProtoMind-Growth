"""Prospectively stratified original inputs. No analyst-supplied data in an actor."""
from hashlib import sha256
import gzip,json,os,subprocess,sys
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"fkc130"
BASE="f1e8cc70dcc2a16f2bf4dd3cfb901974dd8a86ad"
BRANCH="research/protomind-fkc-131-forecast-composition"
ARMS=("D",)
SETS={"pilot":([92009],380,388),"confirmatory":([92113,92123,92131,92143,92153],460,468)}
INPUT_SHA="fc26457180e47e55a82822e6c4a65a1293aefdaf4b1db4aff82c4cf16aded8ba"

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT.parent)

def inputs(c):
    raw=(ROOT/"registry/INPUTS.json").read_bytes()
    assert sha256(raw).hexdigest()==INPUT_SHA
    d=json.loads(raw)
    assert d["parent"]==BASE and d["from_arm"]=="D"and d["history130"]=="ORIGINAL_LOG_CHECKED" and d["history129"]=="ORIGINAL_LOG_CHECKED" and d["history128"]=="ORIGINAL_LOG_CHECKED" and d["history127"]=="ORIGINAL_LOG_CHECKED" and d["history126"]=="ORIGINAL_LOG_CHECKED" and d["history125"]=="ORIGINAL_LOG_CHECKED" and d["history124"]=="ORIGINAL_LOG_CHECKED" and d["history123"]=="INCOMPLETE" and d["history122"]=="ORIGINAL_LOG_CHECKED" and d["history121"]=="ORIGINAL_LOG_CHECKED" and d["history120"]=="ORIGINAL_LOG_CHECKED"and d["history119"]=="ORIGINAL_LOG_CHECKED"and d["history118"]=="ORIGINAL_LOG_CHECKED"and d["history117"]=="ORIGINAL_LOG_CHECKED" and d["history116"]=="ORIGINAL_LOG_CHECKED" and d["history115"]=="ORIGINAL_LOG_CHECKED"and d["history114"]=="ORIGINAL_LOG_CHECKED" and d["history113"]=="ORIGINAL_LOG_CHECKED"and d["history112"]=="ORIGINAL_LOG_CHECKED" and not d["prior_reproduced"] and d["history111"]=="INCOMPLETE"and d["excluded"]==[92101]
    assert d["history110"]=="INCOMPLETE" and d["stopped_calibration"]==[92003]
    return d[c]["inputs"]

def schedule(c):
    s,b,t=SETS[c];z={str(i):inputs(c)[str(i)]for i in s}
    return dict(cohort=c,seeds=s,boundary=b,periods=t,blocks=list(range(b+4,t+1,4)),minimum=2,
                parent=BASE,review_stride=4,visits=96,allocs_per_period=22500,horizon=9,
                members=list(ARMS),arms=list(ARMS),trajectories_per_seed=1,
                member_roles=["continuing_learned"],envelope_policy="PER_ARM",reserved_inquiry_slots=0,
                primary="D",exclusion=[92101],additional_promotions=0,extra_tasks=0,
                evidence_scope="ORIGINAL_RUN_ONLY",experimental_reproduction=False,
                history110="INCOMPLETE",source_transport={k:v["transport"]for k,v in z.items()},
                single_trajectory=True,learn_after=b+4,carry_at=b,same_draw_readouts=True,postfork_trajectories_diverge=False,
                developmental_shadows=["previous","initial","local","focal"],history112="ORIGINAL_LOG_CHECKED",history113="ORIGINAL_LOG_CHECKED",history114="ORIGINAL_LOG_CHECKED",history115="ORIGINAL_LOG_CHECKED",history116="ORIGINAL_LOG_CHECKED",history117="ORIGINAL_LOG_CHECKED",history118="ORIGINAL_LOG_CHECKED",history119="ORIGINAL_LOG_CHECKED",history120="ORIGINAL_LOG_CHECKED",history121="ORIGINAL_LOG_CHECKED",history122="ORIGINAL_LOG_CHECKED",
                history130="ORIGINAL_LOG_CHECKED",history129="ORIGINAL_LOG_CHECKED",history128="ORIGINAL_LOG_CHECKED",history127="ORIGINAL_LOG_CHECKED",history126="ORIGINAL_LOG_CHECKED",history125="ORIGINAL_LOG_CHECKED",history124="ORIGINAL_LOG_CHECKED",history123="INCOMPLETE",reports123={k:v["source123"] for k,v in z.items()},
                acting_twice=False,twice_volume_limit=4000000,twice_labels=["G1","E1","P1","X1","G2","E2","P2","X2","SKIP","HEAD"],
                endorsement_lots=["scope","novelty","ordinary"],endorsement_volume_limit=4000000,
                first_assignment_only=True,earned_mass=1,standardized_min=2,acting_domain=True,
                domain_comparisons=["G","E","B","U","P","X"],domain_volume_limit=4000000,domain_sample=8,panel_limit=80,domain_prefix=[9,5],qualification_max=1024,domain_buckets=[[7,4],[5,3],[3,2],[0,0]],qualification_min=4,donor_min=2,joint_reference="joint-pages.JREF1",contrasting=["curr","old","early","single","rival"],origins=[b-4,b,b+4,b+8],
                observation_only=["texture","revision","fragments","preimages","material","bottom","first_slot","contrast","sustain","progress","domain_log","transfer_readout","endorsement_log","earned_readout","twice_log","twice_readout"],echo=["before","early","single","rival"],required_stages=[120,121,122,123,124,125,126,127,128,129,130],
                working_lots=["A","C","N","U"],bottom_lots=["U","N"],first_slot_only=True,minimum_slots=5,
                passive_question_signature="separate-locals",carry_limit=8192,register_cost=1,working_code=-1,register_lifetime="immediate_next_episode_same_period",
                parent_reference="prior-inquiry.v1",maximum_body=268435456,
                forward_lots=["T","P","B"],first_forward_cut=b,reference=b-8,forward_limit=1<<23,
                intent_lots=["Q","P","B"],first_plan_cut=b,intent_limit=1<<23,
                first_rival_cut=b+4,local_assignments=['Q','P','B'],first_family_cut=b,first_bridge_cut=b,bridge_views=["learner","single","early","unguarded","previous","initial"],acting_bridge=False,acting_transfer=False,family_inputs=["parameter","argument"],
                family_readouts=["joint","parameter","argument","early","previous","unrestricted","latest","mode"],
                edit_views=["structure","history","head","operand","earliest","bare","preceding"],
                bucket_count=2,edit_window=512,edit_path=2,edit_max_codes=16,acting_edit=False,
                retrieval=["R","C","N"],maximum_address=7,three_way_randomized=True,
                simultaneous_views=["D","H","E","N"],actual_arms=["D"],
                history111="INCOMPLETE",source_110={k:v["source110"]for k,v in z.items()},
                reports111={k:v["source111"]for k,v in z.items()},
                source_sha256={k:v["member"]for k,v in z.items()},history105={k:v["previous"]for k,v in z.items()})

def plan_for(c):
    if (not __debug__ or sys.version_info[:3]!=(3,13,5) or os.getenv("PYTHONHASHSEED")!="0"
            or git("branch","--show-current").decode().strip()!=BRANCH
            or git("diff","--name-only",BASE,"--",".",":(exclude)fkc131")
            or git("rev-parse","HEAD:protomind_core").decode().strip()!="dd1e3f572f408dff9a76d6fb5723de435820b9b5"
            or git("rev-parse","HEAD:fkc130")!=git("rev-parse",BASE+":fkc130")):
        raise ValueError("branch, runtime or stable reference changed")
    file=ROOT/"registry"/("PILOT.json"if c=="pilot"else "CONFIRMATORY.json");p=json.loads(file.read_bytes())
    if any(p[k]!=v for k,v in schedule(c).items()):raise ValueError("unexpected plan")
    if git("show","HEAD:fkc131/registry/"+file.name)!=file.read_bytes():raise ValueError("uncommitted plan")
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
    b=next(x["D"]for x in history["all_original_boundaries"]if x["D"]["seed"]==s)
    assert card["previous"]==history["history105"][str(s)] and history["reproduced"] is False
    assert card["terminal"]==b and b in history["original_continuations"]
    assert history["source_110"][str(s)]==card["source110"]==p["source_110"][str(s)]
    assert card["transport"]=="PER_ARM" and history["research_witness"]=="D"
    a=next(x for x in cohort if x["seeds"]==[s]and x["arm"]=="D"and x["ordinal"]==1)
    assert (a["name"],a["sha256"],a["logical_zip"],a["members"][f"{s}/D.json.gz"])==(
        card["seal"],card["container"],card["logical_zip"],card["member"])
    assert history["reports111"][str(s)]==card["source111"]==p["reports111"][str(s)]
    assert card["source111"]==("ORIGINAL_ONLY_LOG_STOP"if s==92113 else"ORIGINAL_LOG_CHECKED")
    assert not a["reproduced"] and a["evidence_status"]==card["source130"]==p["history130"]
    assert history["history129"]==card["source129"]==p["history129"]
    assert history["history128"]==card["source128"]==p["history128"]
    assert history["history127"]==card["source127"]==p["history127"]
    assert history["history126"]==card["source126"]==p["history126"]
    assert history["history125"]==card["source125"]==p["history125"]
    assert history["history124"]==card["source124"]==p["history124"]
    assert history["reports123"][str(s)]==card["source123"]==p["reports123"][str(s)]
    assert card["source123"]==("ORIGINAL_ONLY_LOG_STOP" if s==92131 else "ORIGINAL_LOG_CHECKED")
    assert p["history123"]=="INCOMPLETE" and history["history122"]==card["source122"]==p["history122"]
    assert history["history123"]=="INCOMPLETE"
    assert history["history121"]==card["source121"]==p["history121"]
    assert history["history120"]==card["source120"]==p["history120"]
    assert history["history119"]==card["source119"]==p["history119"]
    assert history["history118"]==card["source118"]==p["history118"]
    assert history["history117"]==card["source117"]==p["history117"]
    assert history["history116"]==card["source116"]==p["history116"]
    assert history["history115"]==card["source115"]==p["history115"]
    assert history["history114"]==card["source114"]==p["history114"]
    assert history["history113"]==card["source113"]==p["history113"]
    assert history["history112"]==card["source112"]==p["history112"]
    return r/a["name"],a,b

def archive_entry(s):
    raw=(ROOT/"registry/PARENT_JOINT.json").read_bytes()
    assert sha256(raw).hexdigest()=="71f19ec7d4908dd5ebaf21226ada6b98ac4673a6fa4e90321577d2acc0bf91c1"
    vol=(ROOT/"registry/PARENT_VOLUMES.json").read_bytes()
    assert sha256(vol).hexdigest()=="120c5bd7dc78b064a78ddafce5273e5854ad54dbd2891f532b6309ce6b261bce"
    return dict(json.loads(raw)[str(s)],previous=json.loads(vol)["cases"][str(s)])

def source(p,s):
    from .pack import restore,card
    from io import BytesIO
    path,a,b=input_info(p,s)
    blob=path.read_bytes()
    if card(blob)!={k:a[k]for k in ("bytes","sha256")}:raise ValueError("source")
    name=f"{s}/D.json.gz"
    logical=restore(blob,card(blob),"raw",p["cohort"],s,("D",))
    if card(logical)!=a["logical_zip"]:raise ValueError("changed historical ZIP")
    with ZipFile(BytesIO(logical))as f:body=f.read(name)
    if sha256(body).hexdigest()!=a["members"][name]:raise ValueError("member drift")
    pin=inputs(p["cohort"])[str(s)]
    assert card(body)==pin["parent_gzip"]
    data=gzip.decompress(body)
    assert len(data)==pin["parent_decoded"]<=p["maximum_body"] and sha256(data).hexdigest()==pin["parent_decoded_sha"]
    del logical
    h=sha256(body).hexdigest()
    if p["source_sha256"][str(s)]!=h:raise ValueError("candidate identity")
    doc=json.loads(data);cp=doc["state"]
    if (doc["arm"]!="D" or cp["completed_periods"]!=p["boundary"] or cp["config"]["seed"]!=s
            or cp["joint_review"]["tip"]!=b["formation_head"] or doc["latest"]!=b["state_digest"]
            or cp["inquiry"]["tip"]!=b["notebook_head"] or cp["inquiry"]["header"]["mode"]!="D"
            or cp["inquiry"]["header"]["scheme"]!="pure-sk/earned-choice/1"
            or cp["config"]["horizon"]!=p["horizon"] or cp["config"]["allocs_per_period"]!=p["allocs_per_period"]):
        raise ValueError("mature continuation source")
    ref=pin["parent_ledger_ref"];inq=cp["inquiry"]
    assert ref["bytes"]==pin["parent_ledger_bytes"] and ref["sha256"]==pin["parent_ledger_sha"]
    off=pin["parent_ledger_offset"]
    assert data[off-10:off]==b'"inquiry":'
    def raw(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    obj=raw(inq)
    assert data[off:off+len(obj)]==obj and ref==dict(type=p["parent_reference"],**card(obj),
                                               seal=inq["seal"],tip=inq["tip"])
    assert sha256(raw({k:v for k,v in inq.items()if k!="seal"})).hexdigest()==ref["seal"]
    review=inq["pages"][-1]["review"]
    assert review["period"]==p["boundary"]==inq["pages"][-1]["period"]
    projection=dict(period=review["period"],through=review["through"],procedures={
        k:{"learner":{label:rec["learner"][label] for label in ("n","code","guard")}}
        for k,rec in review["procedures"].items() if rec["learner"]})
    anchors=json.loads((ROOT/"registry/PARENT_FRONTIERS.json").read_bytes())
    assert card(raw(projection))==anchors[str(s)]
    # The entering notebook carries a pointer to a separately authenticated
    # complete 129 notebook, 128, 127, 126 volume, 125, 124, 123, 122, 121 and the 120 root. A historical shortcut is not the parent authority.
    assert p["required_stages"]==[120,121,122,123,124,125,126,127,128,129,130] and pin["terminal"]==b
    root=json.loads((PARENT/"registry/INPUTS.json").read_bytes())[p["cohort"]]["inputs"][str(s)]
    assert inq["prior"]==root["parent_ledger_ref"] and inq["header"]["prior_seal"]==inq["prior"]["seal"]
    assert inq["header"]["start"]==root["terminal"]["period"]==p["boundary"]-8
    assert inq["header"]["anchor"]==root["terminal"]["state_digest"]
    assert inq["prior"]["tip"]==root["terminal"]["notebook_head"]
    old_front=json.loads((PARENT/"registry/PARENT_FRONTIERS.json").read_bytes())[str(s)]
    assert card(raw(inq["header"]["frontier"]))==old_front
    for j in range(120,130):
        dep=json.loads((ROOT.parent/f"fkc{j+1}/registry/INPUTS.json").read_bytes())[p["cohort"]]["inputs"][str(s)]
        authority=ROOT.parent/f"fkc{j}/results"/dep["seal"]
        assert authority.is_file()and not authority.is_symlink()and sha256(authority.read_bytes()).hexdigest()==dep["container"]
        assert dep["terminal"]["seed"]==s and dep["terminal"]["period"]==p["boundary"]-8*(130-j)
    # This uses ONLY the pinned predecessor's archive/material access code.
    # No earlier actor, fit, forecast, or experimental outcome is re-executed.
    from fkc127.source import source as archive126
    from .joint_volume import rejoin_input
    entry=archive_entry(s)
    assert entry["reference"]["type"]==p["joint_reference"]
    base126=ROOT.parent/"fkc127"
    root=json.loads((base126/"registry/INPUTS.json").read_bytes())[p["cohort"]]["inputs"][str(s)]
    who=entry["reference"]["authority"]
    assert who["commit"]=="a96234b45643db7ba083d1720830f0e102e8ad6f" and who["tree"]=="8e0abf1f35ca486358995417343114e0ab789c7e"
    assert who["cohort"]==p["cohort"] and who["terminal"]==root["terminal"]
    assert who["logical_zip"]==root["logical_zip"] and who["physical"]["sha256"]==root["container"]
    assert who["member"]==root["parent_gzip"] and who["raw"]==dict(bytes=root["parent_decoded"],sha256=root["parent_decoded_sha"])
    previous=entry["previous"]
    j=cp["joint_review"];wire=raw(j)
    assert card(wire)==previous["wire"] and data[previous["offset"]:previous["offset"]+len(wire)]==wire
    assert data[previous["offset"]-15:previous["offset"]]==b'"joint_review":'
    assert len(data)-len(wire)+previous["full"]["bytes"]+65536<=p["maximum_body"]
    for i,frame in enumerate(j["pages"]):
        offset=previous["frame_offsets"][i];size=previous["frames"][i]["bytes"]
        assert data[offset:offset+size]==raw(frame)
    del data,body,wire,doc,blob,obj
    oldplan=json.loads((base126/"registry"/("PILOT.json" if p["cohort"]=="pilot" else "CONFIRMATORY.json")).read_bytes())
    assert oldplan["boundary"]==p["boundary"]-32 and oldplan["periods"]==p["boundary"]-24 and oldplan["cohort"]==p["cohort"]
    pre,prevh,anchor=archive126(oldplan,s)
    assert prevh==who["member"]["sha256"] and anchor==who["terminal"]["state_digest"]
    assert rejoin_input(entry,pre["joint_review"],cp)==previous["full"]
    return cp,h,b["state_digest"]
