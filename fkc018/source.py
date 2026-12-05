"""Access the frozen, authenticated learner-native FKC-017 inputs."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc016.source import WORLD


PHASE = Path(__file__).parent
E1 = json.loads((PHASE/"registry/E1_SHARED_CLAUSES.json").read_bytes())
E2 = json.loads((PHASE/"registry/E2_FRESH_BASES.json").read_bytes())
def inherited():
    data = (ROOT/"fkc017/results/run.zip").read_bytes()
    if sha256(data).hexdigest() != E1["source_zip_sha256"]:
        raise ValueError("FKC-017 archive does not authenticate")
    with ZipFile(BytesIO(data)) as file:
        raw = json.loads(file.read("learner.json"))
    joint = raw["active"]["raw"]
    factor = raw["factor"]["raw"]
    return {"context": joint["context"], "rules": factor["rules"],
            "anchor": int(factor["rules"][factor["selected"][0]]["observations"], 16),
            "proofs": joint["closure"]["proofs"]}
