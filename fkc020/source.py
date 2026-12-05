"""Authenticated native ancestors and the registered FKC-020 configuration."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc018.source import inherited as recipes
from fkc019.source import inherited as parent_theories


PHASE = Path(__file__).parent
PROTOCOL = json.loads((PHASE/"registry/E1_CUMULATIVE_RECIPES.json").read_bytes())
PARAMS = PROTOCOL["parameters"]
ARMS = ("empty_reset", "empty_retain", "inherited_frozen", "inherited_retain")


def ancestors():
    data = (ROOT/"fkc019/results/run.zip").read_bytes()
    if sha256(data).hexdigest() != PROTOCOL["source_zip_sha256"]:
        raise ValueError("FKC-019 archive does not authenticate")
    with ZipFile(BytesIO(data)) as archive:
        current = json.loads(archive.read("learner.json"))
    origin = recipes()
    raw, previous = parent_theories()
    contexts = [*raw["cases"], *previous["cases"], *current["cases"]]
    return origin, raw["theory"]["formulas"], contexts
