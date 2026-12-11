"""Exact independently verified FKC-056 anchors (including its explicitly failed seed)."""
import gzip,json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc055.source import extend
from fkc056.run import plan_for as p56
from fkc056.source import operational as op55,previous_science as shared_history

BASE="068648790d2ce4e8d61ed0b6f52d1659d056959b"
BRANCH="research/protomind-fkc-057-cross-lineage-pure-sk-transfer"
ROOT=Path(__file__).resolve().parent


def manifest(cohort,seed):
    out=ROOT.parent/"fkc056/results"
    if cohort=="pilot":
        rows=[json.loads((out/"pilot_archive.json").read_bytes())]
    else:
        rows=json.loads((out/"confirmatory_archive_receipts.json").read_bytes())
    m,=[x for x in rows if seed in x["seeds"]]
    return out/m["name"],m


def member(z,m,n):
    data=z.read(n)
    d=sha256(data).hexdigest()
    if m["members"][n]!=d:raise ValueError("archived FKC-056 member differs")
    return json.loads(gzip.decompress(data)),d


def operational(plan,seed):
    cohort=plan["cohort"];i=plan["anchor"][str(seed)]
    prior=p56(cohort)
    fn,meta=manifest(cohort,seed)
    if checksum(fn)!=meta["sha256"]:raise ValueError("FKC-056 ZIP changed")
    _,h55=op55(prior,seed)
    with ZipFile(fn) as z:
        cp,h=member(z,meta,f"{seed}/shared-P{i:02d}.checkpoint.json.gz")
    ident={"cohort":cohort,"seed":seed,"plan_digest":digest(prior),"fkc055_checkpoint_sha256":h55}
    k=prior["blocks"].index(i)
    validate_checkpoint(cp,ident,"shared",prior["blocks"][k-1] if k else prior["boundary"],i)
    if cohort=="confirmatory":
        status=json.loads((ROOT.parent/"fkc056/results/confirmatory_status.json").read_bytes())
        if status["latest_valid_continuation_per_seed"][str(seed)]!=i:
            raise ValueError("invalid earlier verification scope")
        if seed!=status["failed_seed"]:
            want=status["acquisition_digests_for_fully_passed_lineages"][str(seed)]
        else:
            want=json.loads((ROOT.parent/"fkc056/results/postlock_isolated_requeue_diagnosis.json").read_bytes())["last_verified_state_digest"]
        if want!=cp["state_digest"]:raise ValueError("anchor does not match verified digest")
    if plan.get("source_sha256",{}).get(str(seed),h)!=h:raise ValueError("changed registered anchor source")
    return cp,h


def previous_science(plan,seed):
    prior=p56(plan["cohort"]);a=p56(plan["cohort"])["blocks"]
    p=plan["anchor"][str(seed)]
    fn,meta=manifest(plan["cohort"],seed)
    with ZipFile(fn) as z:
        aut=[member(z,meta,f"{seed}/shared-P{t:02d}.trace.json.gz")[0] for t in a if t<=p]
    return [*shared_history(prior,seed),*aut]
