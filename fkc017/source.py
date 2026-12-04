"""Authenticated learner-only input and prospective FKC-017 settings."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fkc016.source import WORLD


PHASE = Path(__file__).parent
E1 = json.loads((PHASE/"registry/E1_SYNCHRONIZED_CONTEXT.json").read_bytes())
E2 = json.loads((PHASE/"registry/E2_FACTORIZATION.json").read_bytes())


def hypotheses():
    archive = PHASE.parent/"fkc016/results/run.zip"
    data = archive.read_bytes()
    if sha256(data).hexdigest() != E1["source_zip_sha256"]:
        raise ValueError("FKC-016 archive digest changed")
    with ZipFile(BytesIO(data)) as file:
        raw = json.loads(file.read("learner.json"))["e1"]
    if not raw["complete"]:
        raise ValueError("The candidate family is incomplete")
    return np.asarray(sorted(row["table"] for row in raw["candidates"]), dtype=np.uint8)
