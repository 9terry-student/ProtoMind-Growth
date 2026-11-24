"""Run only Track B physics on a disjoint generator development panel."""
import json
from pathlib import Path
import sys
from .worlds import find_tasks

sys.path.insert(0,str(Path("wdg_multicore/vendor/track_b_v1010_eval").resolve()))
config=json.loads(Path("wdg_c1/qualification.json").read_bytes())
print(json.dumps([find_tasks(seed,config)[2] for seed in config["physics_development_seeds"]],indent=2))
