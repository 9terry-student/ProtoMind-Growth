"""Unregistered adjudication after the final post-replay mathematical scorer exhausted its cap.
The trajectory, the registered nonvote and every original score/trace remain immutable."""
from pathlib import Path
from hashlib import sha256
import json,gzip,sys
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from collections import Counter
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc055.coverage import rebind
from fkc076.retrospective.bounded_beta import Referee,Censored
from .. import score,verify
from ..archive import put_atomic
from ..source import ROOT,plan_for

S=92143
EXTRA=5000000
RAW="2bc43f728710313721153653ad46b9b154fbf3e0fc877f725300ed6a77275e2e"
TRIAL_ROOT=ROOT/"retrospective"
C="confirmatory"
def read_failure(home):
    path=home/"logs"/"worker-92143"
    if path.exists():
        log=path.read_bytes()
        need(sha256(log).hexdigest()==RAW,"failure record modified")
        redacted=log.replace(str(ROOT.parent).encode(),b"<CHECKOUT>")
        put_atomic(TRIAL_ROOT/"locked_failure_92143.log",redacted)
    log=(TRIAL_ROOT/"locked_failure_92143.log").read_bytes()
    need(b"term traversal limit" in log and b"score.py" in log and b"Referee(100000)" in log,"wrong error")
    return sha256(log).hexdigest()

def supplement(home):
    p=plan_for(C)
    need(not (home/(C+"-reports")/f"{S}.json").exists(),"do not replace an existing decision")
    public_log=read_failure(home)
    hits=[];totals=Counter();group=None
    class ExposureOnly(Referee):
        def run(self,term):
            need(self.left==100000,"unexpected cap")
            totals[group]+=1
            try:return super().run(term)
            except Censored as why:
                need(str(why)=="term traversal limit","different censoring")
                # The original and limit stay recorded; resolving a longer evaluation is NOT a new vote.
                new=Referee(EXTRA)
                try:
                    result=new.run(term)
                except Censored:
                    print("STILL CENSORED",group,totals[group],digest(term));raise
                need(result==L.norm(term),"different independent mathematical answer")
                hits.append({"arm":group,"operation_ordinal":totals[group],"term":term,"normal":result,
                             "work":EXTRA-new.left,"strict":str(why)})
                return result
    def use(old,d,aux):
        nonlocal group
        group=d["arm"]
        return rebind(score.used,Referee=ExposureOnly)(old,d,aux)
    def classify(path,data):
        z=json.loads(data)
        need(z["status"]=="PASSED" and z["seed"]==S and hits,"not the censored case")
        z["status"]="LOCKED_SCORER_CENSORED"
        z["withheld"]={"reason":"Extra scorer of the online evidence hit the fixed 100,000 traversal cap after all 3 successful replays. No votes for any confirmatory endpoint.",
             "raw_log_sha256":RAW,"redacted_sha256":public_log,
             "initial_failure_resource_note":"Between final replay summary close and worker log close: 6.188798357 wall seconds (mtime delta including handoff; no process timer survived exception).",
             "posthoc_only":"The outcome fields for this row are supplemental only under a separate term-traversal budget after an original censor.",
             "posthoc_per_term_limit":EXTRA,"operations":dict(totals),"censored":hits}
        put_atomic(TRIAL_ROOT/"92143_supplement.json",blob(z)+b"\n")
    extra=rebind(verify.coupled,assess=rebind(score.assess,used=use),put_atomic=classify)
    x=extra(p,home,S)
    print("NO VOTES. SUPPLEMENTAL ONLY:",[(v["arm"],v["operation_ordinal"],v["work"]) for v in hits],flush=True)
    return x

def proof(home):
    folder=TRIAL_ROOT;summary=folder/"92143_supplement.json"
    z=json.loads(summary.read_bytes())
    need(z["status"]=="LOCKED_SCORER_CENSORED" and z["seed"]==S and z["withheld"]["censored"],"bad record")
    seal=home/(C+"-pack")/f"{S}.json";need(json.loads(seal.read_bytes())==z["binding"],"wrong input")
    files={str(seal.relative_to(home)):seal.read_bytes(),"retrospective/"+summary.name:summary.read_bytes(),
           "retrospective/locked_failure_92143.log":(folder/"locked_failure_92143.log").read_bytes()}
    for arm in ("I","N","B"):
        for key,ext in (("summary",".json"),("chronology",".trace.json.gz")):
            a=home/(C+"-replay")/str(S)/(arm+ext)
            raw=a.read_bytes();need(sha256(raw).hexdigest()==z["replay_binding"][arm][key],"trace changed")
            files[str(a.relative_to(home))]=raw
    out=home/f"FKC-093_{C}_{S}_reproof.zip"
    if not out.exists():
        tmp=out.with_suffix(".preparing")
        with ZipFile(tmp,"w") as archive:
            for key,data in files.items():
                archive.writestr(ZipInfo(key,date_time=(2026,12,12,0,0,0)),data,compress_type=ZIP_DEFLATED)
        tmp.replace(out)
    with ZipFile(out) as archive:
        need(set(archive.namelist())==set(files) and all(archive.read(k)==v for k,v in files.items()),"evidence drift")
    return out

if __name__=="__main__":
    h=Path(sys.argv[1])
    if not (TRIAL_ROOT/"92143_supplement.json").exists():supplement(h)
    print(proof(h))
