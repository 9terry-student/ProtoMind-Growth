"""R006 P0 checks: (1) R005 P0 suite on this platform, (2) information boundary of hcd Core modules,
(3) Mixer(hedge, eta=1) on log-loss equals the exact Bayes posterior, (4) fixed-share / MPP keep weights normalised.
Usage: p0_r006.py OUT_JSON"""
import ast, os, sys, json, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [CODE]
from hcd.pool import Mixer
from hcd.common6 import jdump, run_meta

out = {}
r5 = os.path.join(os.path.dirname(sys.argv[1]), "P0_R005_suite_on_R006_platform.json")
p = subprocess.run([sys.executable, os.path.join(CODE, "scripts_r005", "p0_r005.py"), r5], capture_output=True, text=True, cwd=CODE)
out["R005_suite"] = dict(returncode=p.returncode, tail=p.stdout[-1500:], stderr=p.stderr[-800:])
bad = []
for fn in sorted(os.listdir(os.path.join(CODE, "hcd"))):
    if not fn.endswith(".py") or fn == "worlds.py":
        continue
    tree = ast.parse(open(os.path.join(CODE, "hcd", fn), encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            for mname in mods:
                if any(x in (mname or "") for x in ("worlds", "evaluate", "envs")) or (isinstance(node, ast.ImportFrom) and node.level and (node.module or "") == "worlds"):
                    bad.append((fn, mname))
out["information_boundary"] = dict(violations=bad, PASS=not bad)
rng = np.random.default_rng(954001)
ll = rng.normal(size=(30, 4)); mx = Mixer("hedge", eta=1.0)
for k in range(4):
    mx.add(f"e{k}")
prior = mx.w().copy()
for t in range(30):
    mx.update({f"e{k}": -ll[t, k] for k in range(4)})
post = prior * np.exp(ll.sum(0)); post /= post.sum()
out["hedge_is_bayes"] = dict(max_abs_diff=float(np.abs(post - mx.w()).max()), PASS=bool(np.abs(post - mx.w()).max() < 1e-12))
ok = True
for rule in ("fs", "mpp", "recent"):
    m2 = Mixer(rule)
    for k in range(5):
        m2.add(f"e{k}")
    for t in range(50):
        m2.update({f"e{k}": float(rng.normal()) for k in range(5)})
        ok &= abs(m2.w().sum() - 1) < 1e-9 and m2.w().min() > 0
out["weights_normalised"] = dict(PASS=bool(ok))
out["ALL_PASS"] = bool(out["R005_suite"]["returncode"] == 0 and all(v["PASS"] for k, v in out.items() if isinstance(v, dict) and "PASS" in v))
jdump(dict(meta=run_meta(dict(exp="P0")), result=out), sys.argv[1])
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "tail"}) for k, v in out.items()}, indent=1)[:3000])
