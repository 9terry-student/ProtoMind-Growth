"""Separate untouched native source data from prior scoped proof evidence."""
import gzip,json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc062.run import plan_for as prior_plan
from fkc062.source import operational as to_061,histories as history_to_061

ROOT=Path(__file__).resolve().parent
BASE="7fa78e0de67dfa30e45f6245b8ef4772adadcb28"
BRANCH="research/protomind-fkc-063-unassisted-generational-growth"


def previous(p,s):
    cohort=p["cohort"];q=ROOT.parent/"fkc062/results"
    rec,=(x for x in json.loads((q/f"{cohort}_archive_receipts.json").read_bytes()) if x["seeds"]==[s])
    boundary,=(x for x in json.loads((q/f"{cohort}_resource_and_scope.json").read_bytes())["native_verified_boundaries"] if x["seed"]==s)
    old=prior_plan(cohort)
    f=q/rec["name"]
    if checksum(f)!=rec["sha256"] or old["periods"]!=p["boundary"] or p["boundary"]!=boundary["period"]:
        raise ValueError("unverified native parent")
    return old,f,rec,boundary["state_digest"]


def member(z,rec,n):
    b=z.read(n);h=sha256(b).hexdigest()
    if h!=rec["members"][n]:
        raise ValueError("changed previous exact member")
    return json.loads(gzip.decompress(b)),h


def operational(p,s):
    old,f,rec,w=previous(p,s);t=p["boundary"]
    with ZipFile(f) as z:
        cp,h=member(z,rec,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
    _,prev_h=to_061(old,s)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(old),"fkc061_checkpoint_sha256":prev_h}
    validate_checkpoint(cp,ident,"shared",old["boundary"],t)
    if cp["state_digest"]!=w or p.get("source_sha256",{}).get(str(s),h)!=h:
        raise ValueError("incorrect earlier native checkpoint")
    return cp,h


def histories(p,s):
    old,f,rec,_=previous(p,s);t=p["boundary"]
    with ZipFile(f) as z:
        trace,_=member(z,rec,f"{s}/shared-P{t:02d}.trace.json.gz")
    return [*history_to_061(old,s),trace]
