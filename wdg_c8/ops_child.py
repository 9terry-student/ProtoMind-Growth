
"""Actual child timeout and lap receipt for a disposable workload only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic
from tempfile import TemporaryDirectory

from wdg01a.common import check,digest,encode

WORK="import sys,time; time.sleep(float(sys.argv[1])); print(int(sys.argv[2])**2, flush=True)"


def execute(path,timeout,slow):
    started=monotonic()
    path=Path(path)
    path.mkdir(exist_ok=True)
    frozen={"schema":"wdg-c8-synthetic-child-v1","units":[2,3],"operation_sha":digest(WORK)}
    job=digest(frozen)
    rows=[]
    for unit in frozen["units"]:
        file=path/f"unit-{unit}.json"
        if file.exists():
            raw=json.loads(file.read_bytes())
            expect={"job":job,"unit":unit,"result":unit**2}
            check(raw=={"body":expect,"sha256":digest(expect)},"corrupt prior checkpoint")
            rows.append({"unit":unit,"status":"REUSED","checkpoint_sha256":sha256(file.read_bytes()).hexdigest()})
            continue
        remaining=timeout-(monotonic()-started)-.10
        if remaining<=0:
            return {"status":"WAIT_TOTAL_BEFORE_CHILD","records":rows}
        t0=monotonic()
        with subprocess.Popen([sys.executable,"-IB","-c",WORK,str(slow if unit==3 else .015),str(unit)],
                              stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                              cwd=path) as child:
            try:
                out,err=child.communicate(timeout=remaining)
            except subprocess.TimeoutExpired:
                child.kill()
                out,err=child.communicate(timeout=2)
                check(child.returncode is not None,"terminated child not reaped")
                return {"status":"WAIT_TERMINATED_CHILD","records":rows,"terminated_unit":unit,
                        "exit_code":child.returncode,"evidence_written_for_timed_out":file.exists(),
                        "reaped":True,"elapsed":monotonic()-started,
                        "failed_stdout_sha256":sha256(out).hexdigest(),
                        "failed_stderr_sha256":sha256(err).hexdigest()}
            check(child.returncode==0 and int(out.strip())==unit**2,"child output mismatch")
        check(monotonic()-started<timeout,"completed child over total budget")
        row={"job":job,"unit":unit,"result":int(out.strip())}
        with file.open("xb") as f:
            f.write(encode({"body":row,"sha256":digest(row)}))
        rows.append({"unit":unit,"status":"NEW_VERIFIED","child_wall":monotonic()-t0,
                     "checkpoint_sha256":sha256(file.read_bytes()).hexdigest()})
    return {"status":"COMPLETE_SYNTHETIC","records":rows,"elapsed":monotonic()-started}


def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);a=p.parse_args()
    with TemporaryDirectory(prefix="wdg8-child-") as d:
        path=Path(d)
        fail=execute(path/"resume",.90,4.)
        check(fail["status"]=="WAIT_TERMINATED_CHILD" and not fail["evidence_written_for_timed_out"],"timeout fixture")
        retry=execute(path/"resume",2.,.02)
        clean=execute(path/"clean",2.,.02)
        check([x["status"] for x in retry["records"]]==["REUSED","NEW_VERIFIED"],"duplicate verified child")
        get=lambda r:[x["checkpoint_sha256"] for x in r["records"]]
        check(get(retry)==get(clean),"resume changed scientific outputs")
        result={"first":fail,"resume":retry,"uninterrupted":clean,"identical_checkpoint_bytes":True,
                "operation_dispatch_events":0,"operational_override":False}
    with a.output.open("xb") as out:
        out.write(encode(result)+b"\n")


if __name__=="__main__":
    main()
