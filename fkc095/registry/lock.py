"""Seal after calibration and before any new mature continuation."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,sys
from fkc053.verify import need
from fkc095 import archive,run,verify,replay,shadow_period,control,collect,choice_audit,score,preserve
from fkc095.operational import core,formation,inquiry,reconsider,gap,answer
from fkc095.source import ROOT,BASE,BRANCH,PARENT,git,plan_for,schedule,input_info
from fkc095.archive import put_atomic

def seal(home):
    cal=plan_for("pilot")
    p=schedule("confirmatory");reg=ROOT/"registry";out=ROOT/"results"
    need(not any(home.glob("confirmatory*")) and not (reg/"CONFIRMATORY.json").exists() and
         not any(out.glob("confirmatory*")) and not set(cal["seeds"])&set(p["seeds"]),"cohort or exposure")
    need(git("rev-parse","HEAD^").decode().strip()=="5b4e833139e1a7d6935765254719f2faf74d266d" and
         not git("status","--porcelain") and
         not git("diff","--name-only","HEAD^","--","fkc095/operational","fkc095/standalone.py",
                 "fkc095/run.py","fkc095/registry/DESIGN.md","fkc095/shadow_period.py","fkc095/source.py"),
         "operational, schedule, replay or initial design changed after calibration")
    check=json.loads((out/"controls.json").read_bytes())
    need(len(check["tamper_cases"])==24 and check["wrong_channels"]==4 and check["rehashed_answer_rejected"] and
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
        files.add(path);inputs[str(s)]=receipt["members"][f"{s}/G.json.gz"]
    pins={str(q.relative_to(base)):sha256(q.read_bytes()).hexdigest()for q in sorted(files)}
    need({"fkc095/operational/answer.py","fkc095/operational/gap.py","fkc095/operational/inquiry.py","fkc095/operational/core.py","fkc095/standalone.py",
          "fkc095/registry/SCOPE.md","fkc095/registry/DESIGN.md","fkc095/choice_audit.py",
          "fkc095/shadow_period.py","fkc095/replay.py","fkc095/verify.py","fkc095/score.py",
          "fkc094/operational/core.py","fkc054/verify.py","fkc072/assay.py","fkc057/review.py"}<=set(pins),"pins")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             prelock_commit=git("rev-parse","HEAD").decode().strip(),pins=pins,source_sha256=inputs,
             disjoint_pilot_seeds=cal["seeds"],
             limits={"normal_form_operations":5000000,"forward_states":4096,"forward_term_limit":80,
                     "cohort_thresholds":dict.fromkeys(("one_input","open_reuse","additional_reach",
                                                        "changed_investigation","consequential"),2)},
             claims={"one_input":"actual closed answer not reached on the original presentation",
                     "open_reuse":"operational instantiation of an earlier mixed open proof on a different assignment and missing pair",
                     "additional_reach":"actual open reuse beyond the closed-only policy on this state",
                     "changed_investigation":"single-response ablation displaces a genuinely newly answered question",
                     "consequential":"only these displaced observations are jointly decisive at initial natural extraction"})
    put_atomic(reg/"CONFIRMATORY.json",(json.dumps(p,indent=2)+"\n").encode())
    print("LOCKED",len(pins),p["locked_utc"],flush=True)

if __name__=="__main__":seal(Path(sys.argv[1]))
