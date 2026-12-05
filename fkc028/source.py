"""Authenticated native open contexts and their complete literal source banks."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from fkc027.schemas import variables
from fkc027.terms import freeze, shape, sites

HERE = Path(__file__).parent
SPEC = json.loads((HERE / "registry/E1_GENERALIZATION_OPPORTUNITY.json").read_bytes())


def histories():
    raw = (HERE.parent / "fkc027/results/run.zip").read_bytes()
    if sha256(raw).hexdigest() != SPEC["native_archive_sha256"]:
        raise ValueError("The source native archive is not the registered version")
    with ZipFile(BytesIO(raw)) as prior:
        return json.loads(prior.read("live.json"))["records"]


def sources():
    for history in histories():
        seed = history["seed"]
        cases, terms = {}, set(range(SPEC["rank"]))
        for event in history["evidence"]:
            if event["window"] >= SPEC["prefix_windows"]:
                break
            for label in ("term", "anchor", "alternate"):
                if label in event:
                    terms.update(t for _, t in sites(freeze(event[label])))
            if "pair" in event:
                pair = freeze(event["pair"])
                terms.update(t for root in pair for _, t in sites(root))
            lift = event.get("lift")
            if lift is None or lift["counterexample"] is None:
                continue
            proposal = freeze(lift["proposal"])
            actual_vars = variables(pair[0]) | variables(pair[1])
            hole, = (variables(proposal[0]) | variables(proposal[1])) - actual_vars
            key = (*proposal, hole)
            cases.setdefault(key, {"event": event["event"], "proposal": proposal, "hole": hole,
                                   "concrete": pair, "refutation": lift["counterexample"]})
        rng = Random(seed + SPEC["sample_seed"])
        picked = sorted(rng.sample(list(cases.values()), min(SPEC["cases_per_lineage"], len(cases))),
                        key=lambda r: r["event"])
        yield {"seed": seed, "roles_available": len(cases), "terms": sorted(terms, key=shape), "cases": picked}
