"""Separate untouched native source data from the prior detached guarded knowledge."""
import gzip,json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc059.run import plan_for as prior_plan
from fkc059.source import operational as to_058,receipts as history_to_058

ROOT=Path(__file__).resolve().parent
BASE="587e1d654f440b535356e3ec4c8c396bbdddecab"
BRANCH="research/protomind-fkc-060-shared-scope-theory"


def previous(p,s):
    cohort=p["cohort"];q=ROOT.parent/"fkc059/results"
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
    _,prev_h=to_058(old,s)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(old),"fkc058_checkpoint_sha256":prev_h}
    validate_checkpoint(cp,ident,"shared",old["boundary"],t)
    if cp["state_digest"]!=w or p.get("source_sha256",{}).get(str(s),h)!=h:
        raise ValueError("incorrect earlier native checkpoint")
    return cp,h


def histories(p,s):
    old,f,rec,_=previous(p,s);t=p["boundary"]
    with ZipFile(f) as z:
        trace,_=member(z,rec,f"{s}/shared-P{t:02d}.trace.json.gz")
    return [*history_to_058(old,s),trace]


def learned(p,s):
    """Independent proof process only; the actual Core runner never calls this function."""
    f=ROOT.parent/"fkc059/results"/f"{p['cohort']}_verification.json"
    raw=f.read_bytes();h=sha256(raw).hexdigest()
    if p.get("learned_certificates_sha256",h)!=h:
        raise ValueError("changed prior exact scoped-knowledge certificates")
    r=json.loads(raw);row,=(x for x in r["lineages"] if x["seed"]==s)
    if r["status"]!="PASSED" or not r["complete"] or row["verified_end"]!=p["boundary"]:
        raise ValueError("unverified detached parent evidence")
    return row["detached_search"]["sources"],h
