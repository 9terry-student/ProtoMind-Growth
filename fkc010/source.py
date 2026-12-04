"""Authenticated snapshots for the utility studies."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc008.trajectory import warm_starts
from fkc007.experiment import WORLD


PHASE = Path(__file__).parent
ARCHIVE_SHA = "c7d379c403f3cdaF2e3e02dd51025ed62c6c39842B3674C25488732C283F65B6".lower()
CONTEXTS = ("BASE", "COMPOSE", "GUIDED")
STAGES = ("EARLY", "LATE")
REGISTRY = PHASE / "registry/E1_PREDICTION.json"


def states():
    data = (ROOT / "fkc009/results/e1_learner_raw.zip").read_bytes()
    if sha256(data).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Wrong FKC-009 learner archive")
    with ZipFile(BytesIO(data)) as z:
        for i, early, paid in warm_starts():
            a = json.loads(z.read(f"learner/s{i}.json"))
            if a["seed_id"] != i:
                raise ValueError("Wrong anchor lineage")
            cycles = a["arms"]["BASE"]
            late = cycles[-1]["final"]
            prefix = early["concepts"]
            if late["concepts"][:len(prefix)] != prefix:
                raise ValueError("The later state cannot receive earlier candidates")
            yield i, {"EARLY": early, "LATE": late}, {
                "EARLY": paid,
                "LATE": a["parent_cpu_ns"] + sum(r["actual_cpu_ns"] for r in cycles),
            }
