"""Seal after calibration and before any new mature continuation."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,sys
from fkc053.verify import need
from fkc097 import archive,run,verify,replay,shadow_period,control,collect,choice_audit,score,preserve
from fkc097.operational import core,formation,inquiry,reconsider,gap,answer,agenda,contrast
from fkc097.source import ROOT,BASE,BRANCH,PARENT,git,plan_for,schedule,input_info
from fkc097.archive import put_atomic

def seal(home):
    cal=plan_for("pilot")
    p=schedule("confirmatory");reg=ROOT/"registry";out=ROOT/"results"
    need(not any(home.glob("confirmatory*")) and not (reg/"CONFIRMATORY.json").exists() and
         not any(out.glob("confirmatory*")) and not set(cal["seeds"])&set(p["seeds"]),"cohort or exposure")
    need(git("rev-parse","HEAD^").decode().strip()=="025a8d343575551c515310a1f8fbe44d8f98b860" and
         not git("status","--porcelain") and
         not git("diff","--name-only","HEAD^","--","fkc097/operational","fkc097/standalone.py",
                 "fkc097/run.py","fkc097/registry/DESIGN.md","fkc097/shadow_period.py","fkc097/source.py"),
         "operational, schedule, replay or initial design changed after calibration")
    check=json.loads((out/"controls.json").read_bytes())
    need(len(check["tamper_cases"])==30 and check["wrong_channels"]==4 and check["rehashed_evidence_rejected"] and
         check["missing_operand_rejected"] and check["static"]==control.static(),
         "missing controls")
    sample=json.loads((out/"pilot_verification.json").read_bytes())
    decisions=collect.collect_decisions(cal,sample["lineages"])
    need(set(decisions["decisions"].values())=={"CALIBRATION_ONLY"} and
         all(sample[k]==v for k,v in decisions.items()),"pilot assessment")
    base=ROOT.parent
    files={Path(m.__file__).resolve() for m in tuple(sys.modules.values())if getattr(m,"__file__",None)
           and str(m.__file__).endswith(".py") and Path(m.__file__).resolve().is_relative_to(base)}
    files.update(x for x in ROOT.rglob("*")if x.is_file())
    files.update((PARENT/"operational").glob("*.py"))
    files.update((base/"protomind_core").glob("*.py"))
    files.update([base/"fkc045/registry/PROTOCOL.json",PARENT/"SHA256SUMS.txt"])
    for c in ("pilot","confirmatory"):
        for k in ("archive_receipts","resource_and_scope"):files.add(PARENT/"results"/(c+"_"+k+".json"))
    inputs={}
    for s in p["seeds"]:
        path,receipt,binding=input_info(p,s)
        files.add(path);inputs[str(s)]=receipt["members"][f"{s}/T.json.gz"]
    pins={str(q.relative_to(base)):sha256(q.read_bytes()).hexdigest()for q in sorted(files)}
    need({"fkc097/operational/contrast.py","fkc097/operational/agenda.py","fkc097/operational/answer.py","fkc097/operational/gap.py","fkc097/operational/inquiry.py","fkc097/operational/core.py","fkc097/standalone.py",
          "fkc097/registry/SCOPE.md","fkc097/registry/DESIGN.md","fkc097/choice_audit.py",
          "fkc097/shadow_period.py","fkc097/replay.py","fkc097/verify.py","fkc097/score.py",
          "fkc096/operational/core.py","fkc054/verify.py","fkc072/assay.py","fkc057/review.py"}<=set(pins),"pins")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             prelock_commit=git("rev-parse","HEAD").decode().strip(),pins=pins,source_sha256=inputs,
             disjoint_pilot_seeds=cal["seeds"],
             limits={"normal_form_operations":5000000,"forward_states":4096,"forward_term_limit":80,
                     "cohort_thresholds":{"exposure":2,"choice":2,"gain":4,
                     "paired_F":2,"paired_X":2,"joint_F":2,"joint_X":2,"use_F":2,"use_X":2}},
             claims={"exposure":"correct strict different outcome from earlier witness for F, absent in T locally and not achieved there by horizon",
                     "choice":"correct strict contrast in X absent in F at same state under identical computed envelope and number of commitments",
                     "gain":"X strictly ahead of both controls in distinct successfully contrasted propositions",
                     "paired_F":"two different prospective answers on the same F literal",
                     "paired_X":"two different prospective answers on the same X literal",
                     "joint_F":"ordinary first formation needing the strict differing F observations as a group at the source threshold",
                     "joint_X":"ordinary first formation needing the strict differing X observations as a group at the source threshold",
                     "use_F":"actual later use or ordered parent participation of such an F item",
                     "use_X":"actual later use or ordered parent participation of such an X item"})
    put_atomic(reg/"CONFIRMATORY.json",(json.dumps(p,indent=2)+"\n").encode())
    print("LOCKED",len(pins),p["locked_utc"],flush=True)

if __name__=="__main__":seal(Path(sys.argv[1]))
