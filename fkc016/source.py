"""Authenticated learner-native domain and repair certificates from FKC-015."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc015.source import WORLD


PHASE = Path(__file__).parent
E1 = PHASE / "registry/E1_MINOR_STRUCTURE.json"
E2 = PHASE / "registry/E2_INVARIANTS.json"
NATIVE_SHA = "2e15c034eba10e33c410a0f4ec02f332bee179827c2faf1d79439a77ae1afa7b"


def inherited():
    data=(ROOT/"fkc015/results/e2_learner_raw.zip").read_bytes()
    if sha256(data).hexdigest()!=NATIVE_SHA:
        raise ValueError("The FKC-015 learner archive does not authenticate")
    with ZipFile(BytesIO(data)) as z:
        rows=json.loads(z.read("e2.json"))["rows"]
    scopes=[r["universe"] for r in rows]
    if any(not s["stable"] or s["arity"] != 3 for s in scopes):
        raise ValueError("Incomplete source certificate")
    if any(s!=scopes[0] for s in scopes[1:]):
        raise ValueError("The source scopes differ")
    # These are the same mathematical universe, not independent replicates.
    return scopes[0],rows
