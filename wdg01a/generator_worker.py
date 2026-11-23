"""One-way generation worker with no access to evaluator or learner state."""
import json
from pathlib import Path
import sys

sys.path.insert(0, "/")
from wdg.generator import suite

if json.load(sys.stdin) != {"generate": True}:
    raise ValueError("unsupported generator request")
if Path("/vault").exists() or Path("/wdg/validation.py").exists():
    raise RuntimeError("generator has access to evaluator files")
print(json.dumps(suite(), allow_nan=False))
