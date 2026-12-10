"""Compare equiv_digest.py output of Core v1.8.0 and the working Core for every FKC-044 arm.

usage: python -B -u fkc045/diagnostics/run_equiv.py <v180_root> <out_dir> <seeds comma-separated> <scale> [arms] [workers]
<v180_root> is an extraction of `git -c core.autocrlf=false archive 325dfea`.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
V18 = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
seeds = [int(x) for x in sys.argv[3].split(",")]
scale = sys.argv[4]
ARMS_ALL = ["RAW", "REVISE_V17", "COHERENT", "COHERENT_NO_GATE", "COHERENT_NO_DELTA", "COHERENT_NO_SCHEDULE"]
arms = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else ARMS_ALL
workers = int(sys.argv[6]) if len(sys.argv) > 6 else 4
script = REPO / "fkc045" / "diagnostics" / "equiv_digest.py"


def one(job):
    tag, root, arm, seed = job
    out = OUT / f"equiv_{tag}_{arm}_{seed}_{scale}.json"
    r = subprocess.run([sys.executable, "-B", str(script), str(root), arm, str(seed), scale, str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{tag} {arm} {seed} FAILED\n{r.stderr[-3000:]}")
    return job, json.loads(out.read_text(encoding="utf-8"))


jobs = [(tag, root, arm, seed) for seed in seeds for arm in arms for tag, root in (("v18", V18), ("v19", REPO))]
res = {}
with ThreadPoolExecutor(max_workers=workers) as ex:
    for job, d in ex.map(one, jobs):
        res[job] = d
ok_all = True
for seed in seeds:
    for arm in arms:
        a, b = res[("v18", V18, arm, seed)], res[("v19", REPO, arm, seed)]
        diffs = [k for k in a if k not in ("core_version", "process_sec") and a[k] != b.get(k)]
        ok_all = ok_all and not diffs
        print(f"seed={seed} arm={arm} disc={a['discovered_unique']}/{b['discovered_unique']} "
              f"cycles={len(a['cycle_sha'])}/{len(b['cycle_sha'])} diffs={diffs}", flush=True)
print("EQUIV_ALL_OK" if ok_all else "EQUIV_MISMATCH", flush=True)
sys.exit(0 if ok_all else 1)
