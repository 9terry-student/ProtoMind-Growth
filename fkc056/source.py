"""Read exact FKC-055 operational checkpoints; optional prior proof tape is offline only."""
import json,gzip
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc055.run import plan_for as prior_plan
from fkc055.source import operational as old_operational,previous_science as older_science,extend

ROOT=Path(__file__).resolve().parent
BASE="c21a503ee998142d904fd18631e91e26ba86ab43"
BRANCH="research/protomind-fkc-056-mixed-age-accessibility"


def manifest(cohort,seed):
    p=ROOT.parent/"fkc055/results"
    if cohort=="pilot":
        a=[json.loads((p/"pilot_archive.json").read_bytes())]
    else:
        a=json.loads((p/"confirmatory_archive_receipts.json").read_bytes())
    x,=[j for j in a if seed in j["seeds"]]
    return p/x["name"],x


def raw(z,entry,m):
    b=z.read(entry)
    h=sha256(b).hexdigest()
    if h!=m["members"][entry]:
        raise ValueError("changed sealed FKC-055 source")
    return json.loads(gzip.decompress(b)),h


def operational(plan,seed):
    fn,m=manifest(plan["cohort"],seed)
    if checksum(fn)!=m["sha256"]:
        raise ValueError("prior complete ZIP integrity failed")
    p=prior_plan(plan["cohort"]);old,old_sha=old_operational(p,seed)
    end=plan["boundary"]
    with ZipFile(fn) as z:
        cp,h=raw(z,f"{seed}/shared-P{end:02d}.checkpoint.json.gz",m)
    ident={"cohort":plan["cohort"],"seed":seed,"plan_digest":digest(p),"fkc054_checkpoint_sha256":old_sha}
    validate_checkpoint(cp,ident,"shared",p["blocks"][-2],end)
    if plan.get("source_sha256",{}).get(str(seed),h)!=h or end!=p["periods"]:
        raise ValueError("wrong locked FKC-055 state")
    return cp,h


def previous_science(plan,seed):
    p=prior_plan(plan["cohort"]); fn,m=manifest(plan["cohort"],seed)
    with ZipFile(fn) as z:
        later=[raw(z,f"{seed}/shared-P{n:02d}.trace.json.gz",m)[0] for n in p["blocks"]]
    return [*older_science(p,seed),*later]
