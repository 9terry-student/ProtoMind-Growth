"""Authenticate FKC-018 and read only the two native learner members."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT


PHASE = Path(__file__).parent
E1 = json.loads((PHASE/"registry/E1_RECURSIVE_CONSTRUCTION.json").read_bytes())
E2 = json.loads((PHASE/"registry/E2_FRESH_THEORY_USE.json").read_bytes())


def inherited():
    data = (ROOT/"fkc018/results/run.zip").read_bytes()
    if sha256(data).hexdigest() != E1["source_zip_sha256"]:
        raise ValueError("The inherited FKC-018 archive did not authenticate")
    with ZipFile(BytesIO(data)) as archive:
        return (json.loads(archive.read("learner.json"))["raw"],
                json.loads(archive.read("compound.json")))
