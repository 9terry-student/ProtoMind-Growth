"""Read authenticated native FKC-020 outputs and earlier native foundations."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc020.source import ancestors


PHASE = Path(__file__).parent
PARENT_SHA = "8826f5f273d842903c4d4870d12f2c407d3b1eec71b1753df28614e538918741"
USE = json.loads((PHASE/"registry/E1_CONTEXTUAL_USE.json").read_bytes())
PARAMS = json.loads((PHASE/"registry/E2_ACQUIRED_EXPERIENCE.json").read_bytes())["parameters"]
POLICIES = ("first","upper_gap","knowledge")


def inherited():
    data = (ROOT/"fkc020/results/run.zip").read_bytes()
    if sha256(data).hexdigest() != PARENT_SHA:
        raise ValueError("FKC-020 archive did not authenticate")
    with ZipFile(BytesIO(data)) as archive:
        parent = json.loads(archive.read("learner.json"))
    origin, formulas, previous = ancestors()
    old_contexts = [c for line in parent["lines"].values() for row in line["schedule"] for c in row["alternatives"]]
    prior = previous + parent["pilot"] + parent["reserved"] + old_contexts
    return origin, formulas, prior, parent["inherited"]
