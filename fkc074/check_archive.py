"""Post-lock read-only packaging audit. Never called by the native learner or scoring gate."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc053.verify import need
from fkc054.run import validate_checkpoint,checksum
from fkc055.source import extend
from .run import identity,plan_for
from .source import ROOT,previous,member
from .verify import summary


def verify(c,dest=None):
    p=plan_for(c);base=ROOT/"results";seeds=p["seeds"]
    read=lambda name:json.loads((base/f"{c}_{name}.json").read_bytes())
    report=read("verification");receipts=read("archive_receipts")
    counts=read("resource_and_scope");frame=read("prior_frame")
    ref,echo=read("reference"),read("birth_children")
    need([x["seed"] for x in report["lineages"]]==seeds==[x["seed"] for x in frame["lineages"]] and
         [x["seeds"] for x in receipts]==[[s] for s in seeds] and summary(p,report["lineages"])==report,
         "stage scope, verdict or raw identity")
    need(sum(r["bytes"] for r in receipts)==counts["raw_archives_bytes"],"archive total")
    for q in (ref,echo):
        total=Counter()
        for x in q["lineages"]:total.update(x["counts"])
        need(dict(total)==q["counts"] and q["cohort"]==c and q["complete"]
             and [x["seed"] for x in q["lineages"]]==seeds,"secondary scope mismatch")
    need(ref["counts"]["new_cross_review_expansion_anchor_slots"]==report["scope"]["anchor_premise_slots_expand"]
         and sum(len(x["links"]) for row in echo["lineages"] for x in row["birth_children"])==
            frame["previous_uses"]["birth_review"]["anchor_proof_incidences"],"role count mismatch")
    boundaries=counts["native_verified_boundaries"]
    scanned=0
    for s,row,r,b,original in zip(seeds,report["lineages"],receipts,boundaries,frame["lineages"],strict=True):
        old,old_zip,old_receipt,old_state=previous(p,s)
        old_report=json.loads((ROOT.parent/f"fkc073/results/{c}_verification.json").read_bytes())
        baseline,=(q for q in old_report["lineages"] if q["seed"]==s)
        with ZipFile(old_zip) as z:
            origin,h=member(z,old_receipt,f"{s}/shared-P{p['boundary']:02d}.checkpoint.json.gz")
        old_ident={"cohort":c,"seed":s,"plan_digest":digest(old),
                   "fkc072_checkpoint_sha256":baseline["initial_checkpoint_sha256"]}
        validate_checkpoint(origin,old_ident,"shared",old["blocks"][-2],p["boundary"])
        need(old_report["status"]=="PASSED" and old_report["complete"]
             and origin["state_digest"]==old_state==baseline["end_state_digest"],"prior handoff identity")
        need(h==row["initial_checkpoint_sha256"]==original["entry_checkpoint_sha256"]
             and origin["state_digest"]==original["entry_state"],"wrong inherited state")
        ident=identity(p,s,h);prev=extend(origin,p)["state_digest"];t0=p["boundary"];del origin
        f=base/f"{c}_{s}.zip"
        need(r["name"]==f.name and r["cohort"]==c and f.stat().st_size==r["bytes"]
             and checksum(f)==r["sha256"],"archive signature")
        expected={f"{s}/shared-P{t:02d}.{k}.json.gz" for t in p["blocks"] for k in ("checkpoint","trace")}
        with ZipFile(f) as z:
            need(set(r["members"])==expected==set(z.namelist()) and len(z.namelist())==len(expected),
                 "duplicate, absent or unexpected tape")
            for t,v in zip(p["blocks"],row["verified_replays"],strict=True):
                stem=f"{s}/shared-P{t:02d}"
                cp,_=member(z,r,stem+".checkpoint.json.gz")
                validate_checkpoint(cp,ident,"shared",t0,t)
                log,sha=member(z,r,stem+".trace.json.gz")
                need(log["begin"]==prev and log["engine"]=="shared" and all(log[k]==x for k,x in ident.items())
                     and v["period"]==t and cp["trace_sha256"]==sha
                     and log["state_digest"]==v["actual_state"]==cp["state_digest"],"unbound verifier endpoint")
                t0=t;prev=cp["state_digest"];scanned+=1;del cp,log
            need(prev==row["end_state_digest"] and t0==row["verified_end"]==p["periods"]
                 and b=={"seed":s,"period":t0,"state_digest":prev},"incorrect handoff")
            if dest is not None:
                pack=dest/(c+"-pack");tapes=dest/c
                for where in (pack,tapes/str(s)):where.mkdir(parents=True,exist_ok=True)
                with (pack/f.name).open("xb") as out:out.write(f.read_bytes())
                with (pack/f"{s}.json").open("x") as out:json.dump(r,out,sort_keys=True)
                for n in sorted(expected):
                    blob=z.read(n);need(sha256(blob).hexdigest()==r["members"][n],"member changed during export")
                    with (tapes/n).open("xb") as out:out.write(blob)
        print("archive, native state and paired trace read back",s,t0,flush=True)
    return {"cohort":c,"verified_native_blocks":scanned,"verified_paired_members":2*scanned,
            "raw_bytes":counts["raw_archives_bytes"],"H1":report["H1_status"]}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort",choices=["pilot","confirmatory"]);a.add_argument("export",type=Path,nargs="?")
    x=a.parse_args();print(verify(x.cohort,x.export),flush=True)
