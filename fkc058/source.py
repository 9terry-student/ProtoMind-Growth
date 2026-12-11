"""Own checkpoints and real prior receipts only; no FKC-057 shadow outcomes as seeds."""
import json
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc056.counterfactual import row_key
from fkc057.run import plan_for as prior_plan
from fkc057.source import operational as prior_operational,previous_science as history_before_057,member
from fkc057.transfer import history,select,tools

ROOT=Path(__file__).resolve().parent
BASE="f79a069506bfc23acab74567dfdfaade50a91db5"
BRANCH="research/protomind-fkc-058-durable-transfer-descendants"


def metadata(cohort,seed):
    d=ROOT.parent/"fkc057/results"
    if cohort=="pilot":
        receipts=[json.loads((d/"pilot_archive.json").read_bytes())]
        verified=json.loads((d/"pilot_verification.json").read_bytes())
    else:
        receipts=json.loads((d/"confirmatory_archive_receipts.json").read_bytes())
        verified=json.loads((d/"confirmatory_verification.json").read_bytes())
    r,=(x for x in receipts if seed in x["seeds"])
    s,=(x for x in verified["lineages"] if x["seed"]==seed)
    if verified["status"]!="PASSED" or not verified["complete"]:
        raise ValueError("source cohort did not pass independent verification")
    return d/r["name"],r,s["end_state_digest"],s["verified_end"]


def operational(p,seed):
    cohort=p["cohort"];old=prior_plan(cohort)
    path,rec,want,period=metadata(cohort,seed)
    if period!=p["boundary"] or checksum(path)!=rec["sha256"]:
        raise ValueError("incorrect exact terminal source archive")
    with ZipFile(path) as z:
        cp,sha=member(z,rec,f"{seed}/shared-P{period:02d}.checkpoint.json.gz")
    h=old.get("source_sha256",{}).get(str(seed))
    if h is None:
        _,h=prior_operational(old,seed)
    ident={"cohort":cohort,"seed":seed,"plan_digest":digest(old),"fkc056_checkpoint_sha256":h}
    validate_checkpoint(cp,ident,"shared",old["blocks"][-2],period)
    if cp["state_digest"]!=want or p.get("source_sha256",{}).get(str(seed),sha)!=sha:
        raise ValueError("changed source checkpoint")
    return cp,sha


def receipts(p,seed):
    cohort=p["cohort"];old=prior_plan(cohort)
    path,r,_,period=metadata(cohort,seed)
    if period!=p["boundary"] or checksum(path)!=r["sha256"]:
        raise ValueError("changed history archive")
    with ZipFile(path) as z:
        tick=[member(z,r,f"{seed}/shared-P{t:02d}.trace.json.gz")[0] for t in old["blocks"]]
    return [*history_before_057(old,seed),*tick]


def compare(anchor,donor,prior,p):
    cp=anchor["final_checkpoint"];th=cp["online_theory"]
    ids=th["teids"]
    if cp["online_endo_state"]["tool_eids"]!=ids or cp["online_law_snapshot"]["tool_eids"]!=ids:
        raise ValueError("tool snapshot not synchronized")
    obs={"tools":ids,"red":th["active_red"],"bal":th["active_bal"],
         "kw":{"admission_gate_cfg":{"dormant_keys":list(map(row_key,th["dormant_red"]+th["dormant_bal"]))}}}
    seen=history(prior,tools(cp,ids))
    return select(anchor,donor,cp,obs,seen,p["maximum_matched_laws"])
