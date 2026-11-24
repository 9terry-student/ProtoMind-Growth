"""Seal prior tested runtime, current sources and exact native source versions."""
import json
from pathlib import Path
from hashlib import sha256

from wdg01a.common import check
from wdg_c3.freeze import freeze as previous

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"wdg_c4"
def freeze():
    base=ROOT/"wdg_c3"
    result=previous(json.loads((base/"design.json").read_bytes()))
    check(result==json.loads((base/"frozen.json").read_bytes()),"prior computation environment changed")
    paths=[*HERE.glob("*.py"),HERE/"design.json",HERE/"PREREGISTRATION_KO.md"]
    result["c4"]={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
                  if p.name not in ("verify.py",)}
    return result

def verified():
    actual=freeze()
    check(actual==json.loads((HERE/"frozen.json").read_bytes()),"c4 execution contract changed")
    return json.loads((HERE/"design.json").read_bytes()),actual

if __name__=="__main__":
    print(json.dumps(freeze(),indent=2))
