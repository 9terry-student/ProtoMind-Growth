"""Untouched FKC-058 native control as the only operational predecessor."""
import json
import gzip
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc058.run import plan_for as old_plan
from fkc058.source import receipts as history_to_057

ROOT=Path(__file__).resolve().parent
BASE="044266e8957440d3b34ed85f9638ae986808ad0f"
BRANCH="research/protomind-fkc-059-composite-correction-scopes"


def previous(p,s):
    cohort=p["cohort"];d=ROOT.parent/"fkc058/results"
    rec,=(x for x in json.loads((d/f"{cohort}_archive_receipts.json").read_bytes()) if x["seed"]==s)
    ver=json.loads((d/f"{cohort}_verification.json").read_bytes())
    row,=(x for x in ver["lineages"] if x["seed"]==s)
    old=old_plan(cohort);cp_path=d/rec["name"]
    if ver["status"]!="PASSED" or not ver["complete"] or not row["verified"] or checksum(cp_path)!=rec["sha256"]:
        raise ValueError("inexact or unverified source")
    return old,cp_path,rec,row["outcomes"]["native"]["end_digest"]


def data(z,r,name,compressed):
    b=z.read(name);h=sha256(b).hexdigest()
    if h!=r["members"][name]:
        raise ValueError("source member has changed")
    return json.loads(gzip.decompress(b) if compressed else b),h


def operational(p,s):
    old,path,m,expected=previous(p,s);t=p["boundary"]
    if old["periods"]!=t:
        raise ValueError("not the exact completed FKC-058 untreated boundary")
    with ZipFile(path) as z:
        cp,h=data(z,m,f"{s}/native/shared-P{t:02d}.checkpoint.json.gz",True)
        mr,_=data(z,m,f"{s}/input_receipt.json",False)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(old),"fkc057_anchor_sha256":mr["anchor_sha256"],
           "input_digest":digest(mr),"condition":"native"}
    validate_checkpoint(cp,ident,"shared",old["blocks"][-2],t)
    if cp["state_digest"]!=expected or p.get("source_sha256",{}).get(str(s),h)!=h:
        raise ValueError("archived source identity differs")
    return cp,h


def receipts(p,s):
    old,path,m,_=previous(p,s)
    with ZipFile(path) as z:
        ticks=[data(z,m,f"{s}/native/shared-P{t:02d}.trace.json.gz",True)[0] for t in old["blocks"]]
    return [*history_to_057(old,s),*ticks]
