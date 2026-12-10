"""Compare equiv_digest.py output of Core v1.7.0 and the working Core for the non-coherent modes.

usage: python -B -u fkc044/diagnostics/run_equiv.py <v170_root> <out_dir> <seeds comma-separated> <scale> [arms]
<v170_root> is an extraction of `git -c core.autocrlf=false archive 6a45e11`.
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
V17 = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
seeds = [int(x) for x in sys.argv[3].split(",")]
scale = sys.argv[4]
arms = sys.argv[5].split(",") if len(sys.argv) > 5 else ["FRESH", "RAW", "REVISE"]
script = REPO / "fkc044" / "diagnostics" / "equiv_digest.py"
ok_all = True
for seed in seeds:
    for arm in arms:
        outs = {}
        for tag, root in (("v17", V17), ("v18", REPO)):
            out = OUT / f"equiv_{tag}_{arm}_{seed}_{scale}.json"
            r = subprocess.run([sys.executable, "-B", str(script), str(root), arm, str(seed), scale, str(out)], capture_output=True, text=True)
            if r.returncode != 0:
                print(tag, arm, seed, "FAILED", r.stderr[-3000:], flush=True)
                sys.exit(1)
            outs[tag] = json.loads(out.read_text(encoding="utf-8"))
        a, b = outs["v17"], outs["v18"]
        diffs = [k for k in a if k not in ("core_version",) and a[k] != b[k]]
        ok_all = ok_all and not diffs
        print(f"seed={seed} arm={arm} disc={a['discovered_unique']}/{b['discovered_unique']} cycles={len(a['revision_cycles'])}/{len(b['revision_cycles'])} diffs={diffs}", flush=True)
print("EQUIV_ALL_OK" if ok_all else "EQUIV_MISMATCH", flush=True)
sys.exit(0 if ok_all else 1)
