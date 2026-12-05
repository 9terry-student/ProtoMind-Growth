"""Authenticated native sources for the uniform completion study."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT


PHASE = Path(__file__).parent
E1 = json.loads((PHASE/"registry/E1_GENERIC_COMPLETION.json").read_bytes())
P = json.loads((PHASE/"registry/E2_THEORY_COMPARISON.json").read_bytes())["parameters"]


def read(path,digest,name):
    data = (ROOT/path).read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError("Native source archive has changed")
    with ZipFile(BytesIO(data)) as z:
        return json.loads(z.read(name))


def generative():
    return read("fkc023/results/run.zip",E1["fkc023_sha"],"native.json")


def extensional():
    return read("fkc017/results/run.zip",E1["fkc017_sha"],"learner.json")["factor"]["raw"]
