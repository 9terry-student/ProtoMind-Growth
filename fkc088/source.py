"""Load the latest verified operational seam, not the previous experiments."""
import gzip,json
from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import ZipFile
from fkc053.verify import need

ROOT=Path(__file__).resolve().parent
BASE="5f6c2d5389ff7e31c7b9bee65acca32808ca82b4"
BRANCH="research/protomind-fkc-088-recovering-computation-from-acquired-equations"
PREVIOUS=ROOT.parent/"fkc087/results"


def receipt(c,s):
    receipts=json.loads((PREVIOUS/f"{c}_archive_receipts.json").read_bytes())
    r,=(x for x in receipts if x["seeds"]==[s])
    b,=(x for x in json.loads((PREVIOUS/f"{c}_resource_and_scope.json").read_bytes())["native_verified_boundaries"] if x["seed"]==s)
    need(r["name"]==f"{c}_{s}.zip" and r["cohort"]==c,"unexpected prior archive identifier")
    return PREVIOUS/r["name"],r,b


def member(z,r,n):
    data=z.read(n);sha=sha256(data).hexdigest()
    need(sha==r["members"][n],"changed archived native member")
    return json.loads(gzip.decompress(data)),sha


def operational(p,s):
    c=p["cohort"];t=p["boundary"];f,r,b=receipt(c,s)
    path=f"{s}/shared-P{t:02d}.checkpoint.json.gz"
    with ZipFile(f) as z:cp,h=member(z,r,path)
    need(h==p["source_sha256"][str(s)] and b["period"]==cp["end_period"]==t and
         cp["identity"]["seed"]==s and cp["identity"]["cohort"]==c and cp["arm"]=="shared" and
         cp["state_digest"]==b["state_digest"] and cp["final_checkpoint"]["completed_periods"]==t,"wrong prior seam")
    return cp,h


def preserve_guard():
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc088"],cwd=ROOT.parent):
        raise ValueError("older branch or Core change")
