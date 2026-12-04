"""Authenticated mature and successor learner states from the live FKC-011 study."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT
from fkc010.source import WORLD, states


PHASE = Path(__file__).parent
ARCHIVE = "61f8b44945dc6f89fffd84ae37e801ef82728e874712ab31eccd336fee671e8b"


def parents():
    data = (ROOT / "fkc011/results/e1_learner_raw.zip").read_bytes()
    if sha256(data).hexdigest() != ARCHIVE:
        raise ValueError("Wrong FKC-011 learner archive")
    with ZipFile(BytesIO(data)) as z:
        for i, s, paid in states():
            row = json.loads(z.read(f"learner/s{i}.json"))
            if row["seed_id"] != i or row["inherited_cpu_ns"] != paid["LATE"]:
                raise ValueError("Invalid historical source")
            cycles = row["arms"]["REUSE_FULL"]
            child = cycles[-1]["final"]
            old = s["LATE"]["concepts"]
            if child["concepts"][:len(old)] != old:
                raise ValueError("Incompatible successor vocabulary")
            acquired = paid["LATE"] + sum(c["actual_cpu_ns"] for c in cycles)
            acquired += sum(c["cpu_ns"] for c in row["blind_work"])
            yield i, s["LATE"], child, paid["LATE"], acquired
