"""Authenticate exact prior native histories and checkpoints; no scope is an input."""
import gzip
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc072.run import plan_for as previous_plan
from fkc072.source import operational as to_071,histories as history_to_071

ROOT=Path(__file__).resolve().parent
BASE="bf1713d347a4e79849de6457bcb99bd641f932b2"
BRANCH="research/protomind-fkc-073-induced-abstraction-threshold"


def previous(p,s):
    c=p["cohort"]; root=ROOT.parent/"fkc072/results"
    old=previous_plan(c)
    r,=(x for x in json.loads((root/f"{c}_archive_receipts.json").read_bytes()) if x["seeds"]==[s])
    b,=(x for x in json.loads((root/f"{c}_resource_and_scope.json").read_bytes())["native_verified_boundaries"] if x["seed"]==s)
    f=root/r["name"]
    if checksum(f)!=r["sha256"] or f.stat().st_size!=r["bytes"] or b["period"]!=old["periods"] or b["period"]!=p["boundary"]:
        raise ValueError("incorrect prior native archive or handoff")
    return old,f,r,b["state_digest"]


def member(z,r,n):
    data=z.read(n); h=sha256(data).hexdigest()
    if h!=r["members"][n]:
        raise ValueError("incorrect authenticated native archive member")
    return json.loads(gzip.decompress(data)),h


def operational(p,s):
    old,f,r,state=previous(p,s); t=p["boundary"]
    with ZipFile(f) as z:
        cp,h=member(z,r,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
    _,old_h=to_071(old,s)
    i={"cohort":old["cohort"],"seed":s,"plan_digest":digest(old),"fkc071_checkpoint_sha256":old_h}
    validate_checkpoint(cp,i,"shared",old["blocks"][-2],t)
    if cp["state_digest"]!=state or p.get("source_sha256",{}).get(str(s),h)!=h:
        raise ValueError("incorrect actual prior state")
    return cp,h


def histories(p,s):
    old,f,r,_=previous(p,s)
    with ZipFile(f) as z:
        q=[member(z,r,f"{s}/shared-P{t:02d}.trace.json.gz")[0] for t in old["blocks"]]
    return [*history_to_071(old,s),*q]


def preserve_guard():
    import subprocess
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc073"],cwd=ROOT.parent):
        raise ValueError("immutable earlier phases or stable Core changed")
