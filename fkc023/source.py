"""Authenticated native inputs for the generative study."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT

PHASE = Path(__file__).parent
E1 = json.loads((PHASE/"registry/E1_SECOND_STRUCTURE.json").read_bytes())
P = json.loads((PHASE/"registry/E2_GENERATIVE_MEMBERSHIP.json").read_bytes())["parameters"]


def source():
    data = (ROOT/"fkc022/results/run.zip").read_bytes()
    if sha256(data).hexdigest()!=E1["native_source_sha256"]:
        raise ValueError("Unauthenticated FKC-022 source")
    with ZipFile(BytesIO(data)) as f:
        return json.loads(f.read("learning.json"))
