"""Seal after calibration and before any new mature continuation."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,sys
from fkc053.verify import need
from fkc094 import archive,run,verify,replay,shadow_period,control,collect,choice_audit,score,preserve
from fkc094.operational import core,formation,inquiry,reconsider,gap
from fkc094.source import ROOT,BASE,BRANCH,PARENT,git,plan_for,schedule,input_info
from fkc094.archive import put_atomic

def seal(home):
    cal=plan_for("pilot")
    p=schedule("confirmatory");reg=ROOT/"registry";out=ROOT/"results"
    need(not any(home.glob("confirmatory*")) and not (reg/"CONFIRMATORY.json").exists() and
         not any(out.glob("confirmatory*")) and not set(cal["seeds"])&set(p["seeds"]),"cohort or exposure")
    need(git("rev-parse","HEAD^").decode().strip()=="2e1340d5ad476b385a64ee2987b0d2e26509d57b" and
         not git("status","--porcelain") and
         not git("diff","--name-only","HEAD^","--","fkc094/operational","fkc094/standalone.py",
                 "fkc094/run.py","fkc094/registry/DESIGN.md","fkc094/shadow_period.py","fkc094/source.py"),
         "operational, schedule, replay or initial design changed after calibration")
    check=json.loads((out/"controls.json").read_bytes())
    need(len(check["tamper_cases"])==18 and check["wrong_channels"]==4 and check["static"]==control.static(),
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
        files.add(path);inputs[str(s)]=receipt["members"][f"{s}/I.json.gz"]
    pins={str(q.relative_to(base)):sha256(q.read_bytes()).hexdigest()for q in sorted(files)}
    need({"fkc094/operational/gap.py","fkc094/operational/inquiry.py","fkc094/operational/core.py","fkc094/standalone.py",
          "fkc094/registry/SCOPE.md","fkc094/registry/DESIGN.md","fkc094/choice_audit.py",
          "fkc094/shadow_period.py","fkc094/replay.py","fkc094/verify.py","fkc094/score.py",
          "fkc093/operational/core.py","fkc054/verify.py","fkc072/assay.py","fkc057/review.py"}<=set(pins),"pins")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             prelock_commit=git("rev-parse","HEAD").decode().strip(),pins=pins,source_sha256=inputs,
             disjoint_pilot_seeds=cal["seeds"],
             limits={"normal_form_operations":5000000,"forward_states":4096,"forward_term_limit":80,
                     "cohort_thresholds":{"comparison":4,"decision":2,"construction":2,"downstream":2}},
             claims={"comparison":"strictly more distinct resolved bounded-gap hypotheses than each control",
                     "decision":"genuinely new contrary row displaces a different later resolved gap trial",
                     "construction":"first ordinary open certification above prior active forward reach and collectively marginal genuine supports",
                     "downstream":"strictly later real use of that law before reconstruction"})
    put_atomic(reg/"CONFIRMATORY.json",(json.dumps(p,indent=2)+"\n").encode())
    print("LOCKED",len(pins),p["locked_utc"],flush=True)

if __name__=="__main__":seal(Path(sys.argv[1]))
