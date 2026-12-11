"""Separate untouched native source data from prior scoped proof evidence."""
import gzip,json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc060.run import plan_for as prior_plan
from fkc060.source import operational as to_059,histories as history_to_059

ROOT=Path(__file__).resolve().parent
BASE="ebc9bdc9534873a7be6264767aa1b6adade92614"
BRANCH="research/protomind-fkc-061-factored-scope-inclusion"


def previous(p,s):
    cohort=p["cohort"];q=ROOT.parent/"fkc060/results"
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
    _,prev_h=to_059(old,s)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(old),"fkc059_checkpoint_sha256":prev_h}
    validate_checkpoint(cp,ident,"shared",old["boundary"],t)
    if cp["state_digest"]!=w or p.get("source_sha256",{}).get(str(s),h)!=h:
        raise ValueError("incorrect earlier native checkpoint")
    return cp,h


def histories(p,s):
    old,f,rec,_=previous(p,s);t=p["boundary"]
    with ZipFile(f) as z:
        trace,_=member(z,rec,f"{s}/shared-P{t:02d}.trace.json.gz")
    return [*history_to_059(old,s),trace]


def learned(p,s):
    """Scientific procedure only; untouched native acquisition never calls it."""
    docs=[];digests={}
    for label,period in (("fkc060",p["boundary"]),("fkc059",p["boundary"]-4)):
        f=ROOT.parent/label/"results"/f"{p['cohort']}_verification.json"
        data=f.read_bytes();h=sha256(data).hexdigest()
        digests[label]=h
        if p.get("learned_certificates_sha256",{}).get(label,h)!=h:
            raise ValueError("old construction evidence changed")
        report=json.loads(data)
        r,=(v for v in report["lineages"] if v["seed"]==s)
        if report["status"]!="PASSED" or not report["complete"] or r["verified_end"]!=period:
            raise ValueError("prior detached evidence was not independently verified")
        docs.append(r)
    return docs[0]["detached"]["group_results"],docs[1]["detached_search"]["sources"],digests
