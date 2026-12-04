"""Enroll only FKC-014 learner traces and known operator constructions."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc014.source import WORLD, precedents


PHASE = Path(__file__).parent
E1 = PHASE / "registry/E1_PROBES.json"
E2 = PHASE / "registry/E2_CLOSURE.json"
SOURCES = {"e1": "1f9a7e55194e65e65a62929b09498b78d54e7f1fbdd1ff92607ebb5450aacd72",
           "e2": "81b66e50b8214f4abb4a52e454775bc7807d5e0f7208b4bcc92472b8f867fb2c"}


def read(tag):
    raw = (ROOT / f"fkc014/results/{tag}_learner_raw.zip").read_bytes()
    if sha256(raw).hexdigest() != SOURCES[tag]:
        raise ValueError("Unregistered FKC-014 native evidence")
    with ZipFile(BytesIO(raw)) as z:
        return json.loads(z.read(f"{tag}.json"))["rows"]


def histories():
    claims, learning = read("e2"), read("e1")
    for i, snapshot, _ in precedents():
        if claims[i]["seed_id"] != i or learning[i]["seed_id"] != i:
            raise ValueError("Mismatched lineage")
        yield i, snapshot, learning[i], claims[i]["arms"]["RECOVER"]


def clauses(rec):
    """Use only premises actually involved in an archived two-step proof."""
    keys = {}
    for chain in rec["chains"]:
        for name, i in (("binary", chain["binary_rule"]), ("unary", chain["unary_rule"])):
            r = rec[name][i]
            key = tuple(tuple(a) for a in r["premises"]), tuple(r["consequent"])
            keys.setdefault(key, r)
    return [{"premises": a, "consequent": b, "support": r["support"]} for (a,b),r in keys.items()]
