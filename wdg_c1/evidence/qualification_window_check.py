"""Posthoc physics audit of the reset window. Never scores a trained Core."""
import json
from pathlib import Path
import sys

from wdg_c1.worlds import find_tasks

sys.path.insert(0, str(Path("wdg_multicore/vendor/track_b_v1010_eval").resolve()))
design = json.loads(Path("wdg_c1/design.json").read_bytes())
config = {**design["qualification"], "false_context_control": False}
outputs = [find_tasks(root, config)[2] for root in design["worlds"]["tb"]]
print(json.dumps(outputs, indent=2))
