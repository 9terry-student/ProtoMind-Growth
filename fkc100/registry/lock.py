"""Seal after calibration and before any new mature continuation."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,sys
from fkc053.verify import need
from fkc100 import archive,run,verify,replay,shadow_period,shadow_expansion,scope_audit,control,collect,choice_audit,score,preserve
from fkc100.operational import core,formation,inquiry,reconsider,gap,answer,agenda,contrast,paired,history,scope
from fkc100.retrospective import witness,availability
from fkc100.source import ROOT,BASE,BRANCH,PARENT,git,plan_for,schedule,input_info
from fkc100.archive import put_atomic

def seal(home):
    cal=plan_for("pilot")
    p=schedule("confirmatory");reg=ROOT/"registry";out=ROOT/"results"
    need(not any(home.glob("confirmatory*")) and not (reg/"CONFIRMATORY.json").exists() and
         not any(out.glob("confirmatory*")) and not set(cal["seeds"])&set(p["seeds"]),"cohort or exposure")
    need(git("rev-parse","HEAD^").decode().strip()=="d7735db05f45e5a7195e1f2d5d20cc7d9cb00cbb" and
         not git("status","--porcelain") and
         not git("diff","--name-only","HEAD^","--","fkc100/operational","fkc100/standalone.py",
                 "fkc100/run.py","fkc100/registry/DESIGN.md","fkc100/shadow_period.py","fkc100/shadow_expansion.py","fkc100/source.py","fkc100/meter.py"),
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
        files.add(path);inputs[str(s)]=receipt["members"][f"{s}/A.json.gz"]
    pins={str(q.relative_to(base)):sha256(q.read_bytes()).hexdigest()for q in sorted(files)}
    need({"fkc100/operational/history.py","fkc100/operational/scope.py","fkc100/meter.py","fkc100/shadow_expansion.py","fkc100/scope_audit.py","fkc100/operational/paired.py","fkc097/retrospective/content.py","fkc100/operational/contrast.py","fkc100/operational/agenda.py","fkc100/operational/answer.py","fkc100/operational/gap.py","fkc100/operational/inquiry.py","fkc100/operational/core.py","fkc100/standalone.py",
          "fkc100/registry/SCOPE.md","fkc100/registry/DESIGN.md","fkc100/choice_audit.py",
          "fkc100/shadow_period.py","fkc100/replay.py","fkc100/verify.py","fkc100/score.py",
          "fkc099/operational/core.py","fkc054/verify.py","fkc072/assay.py","fkc057/review.py"}<=set(pins),"pins")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             prelock_commit=git("rev-parse","HEAD").decode().strip(),pins=pins,source_sha256=inputs,
             disjoint_pilot_seeds=cal["seeds"],
             limits={"normal_form_operations":5000000,"first_direct_bound":6000,"primary_max_arity":6,
                     "cohort_thresholds":{"qualification":2,"selection":2,"breadth":4,"nonconstant":2,
                                          "retained":2,"later":2},
                     "scope_slots_per_review":36,"max_new_nodes_per_side":11,
                     "address_mib_cap":3200,"cpu_s_cap":1500,"serial_initial":True,
                     "rejection_monotonic":True,"four_period_revision":True},
             claims={"qualification":"first R restriction from a real empirical disagreement",
                     "selection":"first common review: R first restriction vs distinct B head, directly refuted",
                     "breadth":"more R first scoped certificates than B before deadline",
                     "nonconstant":"R first restriction with distinct observed common answers under its selected head",
                     "retained":"R first restriction active reducing or balanced at terminal review",
                     "later":"R first restriction in continuous active use by a new joint child or online resolution"})
    put_atomic(reg/"CONFIRMATORY.json",(json.dumps(p,indent=2)+"\n").encode())
    print("LOCKED",len(pins),p["locked_utc"],flush=True)

if __name__=="__main__":seal(Path(sys.argv[1]))
