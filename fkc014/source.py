"""Authenticate FKC-013 live histories, with no access to its evaluator results."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc013.source import WORLD, ancestors


PHASE = Path(__file__).parent
SOURCE_SHA = "ca81187205c14be29ffb6c04bd32c8cb6ca6c6e3b496543d68e5d0c66a7b3ef8"
E1 = PHASE / "registry/E1_RECOVERY.json"
E2 = PHASE / "registry/E2_RELATIONS.json"


def precedents():
    data = (ROOT / "fkc013/results/e1_learner_raw.zip").read_bytes()
    if sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("Wrong FKC-013 raw learner trace")
    with ZipFile(BytesIO(data)) as z:
        entries = json.loads(z.read("e1.json"))["rows"]
    for i, parent, _, acquisition in ancestors():
        raw = entries[i]
        if raw["seed_id"] != i or raw["source_cpu_ns"] != acquisition:
            raise ValueError("Wrong inherited conceptual lineage")
        yield i, parent, raw


def evidence(raw):
    ops = {int(s): op for s, op in raw["operators"].items()}
    expanded = [[] for _ in raw["sources"]]
    branches = raw["downstream"]
    a = {(t["family_index"], tuple(t["binding"])): t["valid"] for t in branches["CONDITIONAL"]["trials"]}
    b = {(t["family_index"], tuple(t["binding"])): t["valid"] for t in branches["FREQUENCY"]["trials"]}
    if a != b:
        raise ValueError("Expected complete and matching learner evidence")
    for (i, binding), v in sorted(a.items()):
        expanded[i].append((binding, v))
    histories = []
    for old, new in zip(raw["sources"], expanded, strict=True):
        previous = [(tuple(b), y) for b, y in old["bindings"]]
        histories.append(dict(old, bindings=previous + new))
    return ops, histories
