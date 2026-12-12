"""Seal after calibration and before any new mature continuation."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,sys
from fkc053.verify import need
from fkc099 import archive,run,verify,replay,shadow_period,control,collect,choice_audit,score,preserve
from fkc099.operational import core,formation,inquiry,reconsider,gap,answer,agenda,contrast,paired,history
from fkc099.source import ROOT,BASE,BRANCH,PARENT,git,plan_for,schedule,input_info
from fkc099.archive import put_atomic

def seal(home):
    cal=plan_for("pilot")
    p=schedule("confirmatory");reg=ROOT/"registry";out=ROOT/"results"
    need(not any(home.glob("confirmatory*")) and not (reg/"CONFIRMATORY.json").exists() and
         not any(out.glob("confirmatory*")) and not set(cal["seeds"])&set(p["seeds"]),"cohort or exposure")
    need(git("rev-parse","HEAD^").decode().strip()=="4245acad39c4791cb05bb62f9ff8148705e85532" and
         not git("status","--porcelain") and
         not git("diff","--name-only","HEAD^","--","fkc099/operational","fkc099/standalone.py",
                 "fkc099/run.py","fkc099/registry/DESIGN.md","fkc099/shadow_period.py","fkc099/source.py"),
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
        files.add(path);inputs[str(s)]=receipt["members"][f"{s}/P.json.gz"]
    pins={str(q.relative_to(base)):sha256(q.read_bytes()).hexdigest()for q in sorted(files)}
    need({"fkc099/operational/history.py","fkc099/operational/paired.py","fkc097/retrospective/content.py","fkc099/operational/contrast.py","fkc099/operational/agenda.py","fkc099/operational/answer.py","fkc099/operational/gap.py","fkc099/operational/inquiry.py","fkc099/operational/core.py","fkc099/standalone.py",
          "fkc099/registry/SCOPE.md","fkc099/registry/DESIGN.md","fkc099/choice_audit.py",
          "fkc099/shadow_period.py","fkc099/replay.py","fkc099/verify.py","fkc099/score.py",
          "fkc098/operational/core.py","fkc054/verify.py","fkc072/assay.py","fkc057/review.py"}<=set(pins),"pins")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             prelock_commit=git("rev-parse","HEAD").decode().strip(),pins=pins,source_sha256=inputs,
             disjoint_pilot_seeds=cal["seeds"],
             limits={"normal_form_operations":5000000,"first_direct_bound":6000,
                     "forward_states":4096,"forward_term_limit":80,
                     "cohort_thresholds":{"access":2,"refutation":2,"beyond":2,"contrast":2,"qualification":2},
                     "per_class":36,"unchanged_max_arity":6},
             claims={"access":"direct complete A probe on a previously unnamed result in a depth-matched opportunity",
                     "refutation":"confirmed named anchor, contradicted unnamed challenge and newly excluded proposal",
                     "beyond":"same refutation with independently verified equality on all promoted inputs",
                     "contrast":"A refutation vs N double confirmation at the first matched opportunity from the common state",
                     "qualification":"a strict refutation whose new positive anchor underwrites a marginal first restricted open claim"})
    put_atomic(reg/"CONFIRMATORY.json",(json.dumps(p,indent=2)+"\n").encode())
    print("LOCKED",len(pins),p["locked_utc"],flush=True)

if __name__=="__main__":seal(Path(sys.argv[1]))
