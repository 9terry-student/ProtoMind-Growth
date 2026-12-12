"""The preregistered finite transfer computation precedes all P301–P304 acquisition."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from time import process_time
from collections import Counter
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from . import index
from .evidence import focus,G
from .run import plan_for
from .source import ROOT,operational,preserve_guard

BANK=ROOT/"results"/"prospective_access.json"


def tracked(path):
    file=str(path.relative_to(ROOT.parent))
    return subprocess.check_output(["git","show","HEAD:"+file],cwd=ROOT.parent)==path.read_bytes()


def sealed_bank(p):
    need(p["cohort"]=="confirmatory" and tracked(BANK),"uncommitted prospective comparison")
    x=json.loads(BANK.read_bytes());u=x["result"];rows=u["candidates"]
    need(x["phase"]=="ACCESS_BEFORE_FUTURE" and x["plan_digest"]==digest(p)
         and x["source_sha256"]==p["source_sha256"][str(p["focus"])] and x["result_digest"]==digest(u)
         and u["seed"]==p["focus"] and u["period"]==p["boundary"] and u["law"]==G
         and Counter(k["status"] for k in rows)==u["counts"] and len(rows)==u["scope"]["screened_roots"]<=p["root_cap"]
         and len({tuple(k["target"][:2]) for k in rows})==len(rows)
         and all(k["ordinal"]==i for i,k in enumerate(rows,1)),"invalid forecast binding")
    for z in rows:
        if z["status"]=="UNIQUE_DIRECT_ROOT":
            need(z["calculation"]["separation"]=="DISTINCT" and z["without_G"]["status"]=="NO_ALTERNATIVE"
                 and z["sham_keeps_direct_witness"] and z["G"]["assignment"]=={"0":z["x"],"1":z["y"]}
                 and z["without_G"]["checked_orientations"]==u["scope"]["directed_other_applications"],
                 "partial challenge must not count")
    return x


def register(dest):
    p=plan_for("confirmatory");preserve_guard()
    need(not BANK.exists() and not dest.exists() and not (ROOT/"results"/"confirmatory_verification.json").exists()
         and not any((ROOT/"results").glob("confirmatory_*.zip")) and tracked(ROOT/"registry"/"CONFIRMATORY.json"),
         "exposure already opened, not committed, or already computed")
    s=p["focus"];start=process_time();origin,h=operational(p,s);history=index.read(p,s)
    result=focus(origin["final_checkpoint"],history,p)
    x={"phase":"ACCESS_BEFORE_FUTURE","plan_digest":digest(p),"source_sha256":h,
       "result":result,"result_digest":digest(result),"assessment_cpu_s":process_time()-start}
    write(BANK,x);print("access",result["scope"],result["counts"],digest(result),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen environment")
    register(x.unopened)
