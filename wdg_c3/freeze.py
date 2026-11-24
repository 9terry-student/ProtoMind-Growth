"""Freeze this experiment's source, evidence inputs and tested runtime."""
from hashlib import sha256
import importlib.metadata as meta
import json
from pathlib import Path
import sys

from wdg01a.common import check
from wdg_c2.run_successor import git

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"wdg_c3"
PYTHON=Path(sys.prefix).parent
SCIPY=Path.home()/".local/state/wdg-c2-deps"


def freeze(design):
    files=[ROOT/n for n in (
        "wdg01a/common.py","wdg01b/session.py","wdg_c0/run.py","wdg_c0/learner.py",
        "wdg_c0/provenance.py","wdg_c1/run.py","wdg_c1/learner.py","wdg_c1/evaluator.py",
        "wdg_c1/worlds.py","wdg_c2/run_successor.py",design["tb"]["physics_path"],
        "wdg_c3/PREREGISTRATION_KO.md","wdg_c3/design.json","wdg_c3/freeze.py",
        "wdg_c3/run_tb.py","wdg_c3/tb_worker.py","wdg_c3/tb_eval.py","wdg_c3/tb_learner.py",
        "wdg_c3/run_p18.py","wdg_c3/p18_worker.py",
    )]
    vendor=ROOT/"wdg_multicore/vendor"
    for p in ("track_b_v1010","track_b_v1010_eval"):
        files.extend((vendor/p).rglob("*.py"))
        files.extend((vendor/p).rglob("protocol.json"))
    files.extend((ROOT/"wdg_multicore").glob("*.py"))
    files.append(vendor/"VENDOR_MANIFEST.json")
    digest=lambda b: sha256(b).hexdigest()
    p18files=["p18_wdg01_h006/core.py","p18_wdg01_h006/neural.py","p18_wdg01_h006/world.py",
              "p18_open_concept_h004/wire.py",design["p18"]["prior_source"]]
    scipy,=list(meta.distributions(path=[str(SCIPY)]))
    depends={n:meta.distribution(n) for n in ("numpy","torch","psutil","filelock","sympy","networkx",
                                           "jinja2","fsspec","typing-extensions","setuptools","MarkupSafe","mpmath")}
    depends["scipy"]=scipy
    return {"code":{p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in sorted(files)},
            "external":{"p18":{p:digest(git("show",design["p18"]["core"]+":"+p)) for p in p18files},
                        "tb_core":design["tb"]["core"]},
            "runtime":{"version":sys.version.split()[0],
                       "files":{p.name:digest(p.read_bytes()) for p in (
                           Path(sys.executable).resolve(),PYTHON/"portable/bin/python3.13",Path("/usr/bin/bwrap"))},
                       "deps":{n:{"version":d.version,"record":digest(d.read_text("RECORD").encode())}
                               for n,d in depends.items()}}}


def verified():
    design=json.loads((HERE/"design.json").read_bytes())
    frozen=json.loads((HERE/"frozen.json").read_bytes())
    check(freeze(design)==frozen,"frozen contract drift")
    return design,frozen


if __name__=="__main__":
    print(json.dumps(freeze(json.loads((HERE/"design.json").read_bytes())),indent=2))
