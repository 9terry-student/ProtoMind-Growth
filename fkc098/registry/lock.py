"""Seal after calibration and before any new mature continuation."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,sys
from fkc053.verify import need
from fkc098 import archive,run,verify,replay,shadow_period,control,collect,choice_audit,score,preserve
from fkc098.operational import core,formation,inquiry,reconsider,gap,answer,agenda,contrast,paired
from fkc098.source import ROOT,BASE,BRANCH,PARENT,git,plan_for,schedule,input_info
from fkc098.archive import put_atomic

def seal(home):
    cal=plan_for("pilot")
    p=schedule("confirmatory");reg=ROOT/"registry";out=ROOT/"results"
    need(not any(home.glob("confirmatory*")) and not (reg/"CONFIRMATORY.json").exists() and
         not any(out.glob("confirmatory*")) and not set(cal["seeds"])&set(p["seeds"]),"cohort or exposure")
    need(git("rev-parse","HEAD^").decode().strip()=="6c5987612da6aec04c6f2330a76c90c75ea62977" and
         not git("status","--porcelain") and
         not git("diff","--name-only","HEAD^","--","fkc098/operational","fkc098/standalone.py",
                 "fkc098/run.py","fkc098/registry/DESIGN.md","fkc098/shadow_period.py","fkc098/source.py"),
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
        files.add(path);inputs[str(s)]=receipt["members"][f"{s}/F.json.gz"]
    pins={str(q.relative_to(base)):sha256(q.read_bytes()).hexdigest()for q in sorted(files)}
    need({"fkc098/operational/paired.py","fkc097/retrospective/content.py","fkc098/operational/contrast.py","fkc098/operational/agenda.py","fkc098/operational/answer.py","fkc098/operational/gap.py","fkc098/operational/inquiry.py","fkc098/operational/core.py","fkc098/standalone.py",
          "fkc098/registry/SCOPE.md","fkc098/registry/DESIGN.md","fkc098/choice_audit.py",
          "fkc098/shadow_period.py","fkc098/replay.py","fkc098/verify.py","fkc098/score.py",
          "fkc097/operational/core.py","fkc054/verify.py","fkc072/assay.py","fkc057/review.py"}<=set(pins),"pins")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             prelock_commit=git("rev-parse","HEAD").decode().strip(),pins=pins,source_sha256=inputs,
             disjoint_pilot_seeds=cal["seeds"],
             limits={"normal_form_operations":5000000,"first_direct_bound":6000,
                     "forward_states":4096,"forward_term_limit":80,
                     "cohort_thresholds":{"paired":2,"new":2,"alignment":2,"breadth":4,"formation":2,"use":2}},
             claims={"paired":"two true prior relational commitments on distinct operands with both within-quartet crosses false",
                     "new":"a paired P success actually creates an absent canonical answer by the first-leg call",
                     "alignment":"P new and D eligible but no positional new coincidence at their very first shared opportunity",
                     "breadth":"more distinct P new literals than equivalent D positional coincidences",
                     "formation":"such new paired evidence jointly marginal for native first extraction of the same proposition",
                     "use":"subsequent actual use of a resulting formation online or as ordered participant in a later first claim"})
    put_atomic(reg/"CONFIRMATORY.json",(json.dumps(p,indent=2)+"\n").encode())
    print("LOCKED",len(pins),p["locked_utc"],flush=True)

if __name__=="__main__":seal(Path(sys.argv[1]))
