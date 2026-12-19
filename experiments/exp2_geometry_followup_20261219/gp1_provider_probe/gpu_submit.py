import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"G:\내 드라이브\LatentCoT-SFT-001\experiments\exp2_geometry_followup_20261219\pilot")
from ledger import Ledger

DB = Path.home() / "EXP2_TRAINING_FREE_LATENT/gp1.sqlite3"
SLUG = "terryterry9/gp1-timeout-probe-gpu"
ledger = Ledger(DB)
a = ledger.reserve("gp1-gpu-timeout-probe", "timing", 300, 2, {"provider_timeout_probe": ["t120"]})
ledger.begin(a)
t0 = time.time()
p = subprocess.run(["kaggle", "kernels", "push", "-p", str(Path(__file__).parent), "-t", "120",
                    "--accelerator", "NvidiaTeslaT4"], capture_output=True, text=True, timeout=120)
m = re.search(r"Kernel version (\d+) successfully pushed", p.stdout)
ledger.receipt(a, f"kaggle:{SLUG}:v{m.group(1)}" if m and p.returncode == 0 else None)
print("attempt", a, "push_epoch", t0, "rc", p.returncode, p.stdout.strip(), p.stderr.strip()[-300:])
