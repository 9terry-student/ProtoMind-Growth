"""Learner-only FKC-012 provenance and native operator construction."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fkc004.lineage import ROOT
from fkc006.observations import slots
from fkc012.source import WORLD, parents


PHASE = Path(__file__).parent
REGISTRY = PHASE / "registry/E1_CONDITIONS.json"
SOURCE_SHA256 = "575132fd58e7bb5766f9a79ef39958df28c590791faccd1c1c775030166533b5"


def ancestors():
    raw = (ROOT / "fkc012/results/e2_r1_learner_raw.zip").read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Wrong FKC-012 raw learner archive")
    with ZipFile(BytesIO(raw)) as z:
        segments = json.loads(z.read("e2_r1.json"))["rows"]
    for i, parent, _, paid, _ in parents():
        if segments[i]["seed_id"] != i or segments[i]["inherited_cpu_ns"] != paid:
            raise ValueError("Mismatched inherited lineage")
        episode = segments[i]["arms"]["BALANCED"]
        yield i, parent, episode, paid + episode["actual_cpu_ns"]


def frozen_shape(value):
    return tuple(map(frozen_shape, value)) if isinstance(value, list) else value


def history(episode, role_arity):
    past = defaultdict(dict)
    for r in episode["observations"] + episode["trials"]:
        shape = frozen_shape(r["family"])
        types = slots(shape)
        if role_arity not in types:
            continue
        binding = tuple(r["binding"])
        label = r.get("result", True)
        if label is None:
            continue
        ledger = past[shape]
        if binding in ledger and ledger[binding] != label:
            raise ValueError("Contradictory archived substitution")
        ledger[binding] = label
    return past


def orbit(k, arity, table):
    array = np.asarray(table, dtype=np.uint8).reshape((k,) * arity)
    return min(np.transpose(array, p).tobytes() for p in permutations(range(arity)))


def inventory(agent):
    result = {}
    for sym in agent.syms():
        r, table = agent.world.ops[sym]
        result[sym] = {"sym": sym, "arity": r, "table": [int(x) for x in table],
                       "body": [sym, *range(r)], "stage": "INHERITED",
                       "orbit": orbit(agent.k, r, table).hex()}
    return result


def generate(agent, arity, draws, max_size, existing, count=None, essential=False):
    """Discover one oriented construction per previously unseen permutation orbit."""
    ev = agent.evaluator(arity)
    novel = {}
    used = set(existing)
    b = agent.bank
    for _ in range(draws):
        term = agent.random_term(int(agent.rng.integers(1, max_size+1)), arity)
        tab = ev.ev(term)
        shaped = tab.reshape((agent.k,) * arity)
        if essential and any(np.all(shaped == np.take(shaped, [0], axis=j)) for j in range(arity)):
            continue
        sig = orbit(agent.k, arity, tab).hex()
        if sig in used:
            continue
        used.add(sig)
        novel[sig] = {"arity": arity, "body": b.to_nested(term),
                      "table": [int(x) for x in tab], "orbit": sig}
        if count and len(novel) >= count:
            break
    return list(novel.values())
