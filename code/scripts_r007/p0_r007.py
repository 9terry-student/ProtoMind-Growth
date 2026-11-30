"""R007 P0 machine checks (deterministic). usage: python scripts_r007/p0_r007.py OUT.json
1. evaluator boundary (static): Core modules (kcd/*.py except worlds7.py) never import evaluator modules
   (kcd.worlds7, hcd.worlds, kcloom.worlds, loom0.envs world classes are allowed only in scripts).
2. seeds: every registered job root lies inside its experiment's allocation (SEED_ALLOCATION_R007.json), P1 jobs
   inside P1, no root shared between experiments, nothing outside 957001-959999.
3. registry files unchanged since registration (sha256 files)."""
import ast, glob, hashlib, importlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..")); REPO = os.path.dirname(CODE)
sys.path[:0] = [CODE, HERE]
EVAL = ("kcd.worlds7", "hcd.worlds", "kcloom.worlds", "worlds7")
out = dict(boundary={}, seeds={}, registry={})
for f in sorted(glob.glob(os.path.join(CODE, "kcd", "*.py"))):
    if f.endswith("worlds7.py"):
        continue
    t = ast.parse(open(f, encoding="utf-8").read()); bad = []
    for n in ast.walk(t):
        if isinstance(n, ast.ImportFrom) and n.module and (n.module in EVAL or (n.level and n.module == "worlds7")):
            bad.append(n.module)
        if isinstance(n, ast.Import):
            bad += [a.name for a in n.names if a.name in EVAL]
    out["boundary"][os.path.basename(f)] = "PASS" if not bad else f"FAIL {bad}"
alloc = json.load(open(os.path.join(REPO, "registry_r007", "SEED_ALLOCATION_R007.json"), encoding="utf-8"))
rng = {k.split("_")[0]: tuple(v) for k, v in alloc["allocation"].items()}
out["seeds"]["allocation_parsed"] = {k: list(v) for k, v in rng.items()}
used = {}
for exp in ("e1", "e2a", "e2b", "e3", "e4", "e5", "e6", "e7", "gc"):
    m = importlib.import_module("exp_" + exp)
    roots = sorted({j["root"] for j in m.jobs()}); p1 = sorted({j["root"] for j in m.p1_jobs()})
    key = exp.upper().replace("E2A", "E2a").replace("E2B", "E2b")
    r = rng.get(key) or rng.get(exp.upper()) or next((v for k, v in rng.items() if k.lower().startswith(exp)), None)
    ok = r is not None and all(r[0] <= x <= r[1] for x in roots)
    pr = rng.get("P1") or next((v for k, v in rng.items() if k.upper().startswith("P1")), None)
    ok1 = pr is not None and all(pr[0] <= x <= pr[1] for x in p1)
    used[exp] = roots
    out["seeds"][exp] = dict(roots=[roots[0], roots[-1], len(roots)], in_allocation="PASS" if ok else f"FAIL {r}", p1=p1, p1_in_P1="PASS" if ok1 else f"FAIL {pr}")
allr = [x for v in used.values() for x in v]
out["seeds"]["no_shared_roots"] = "PASS" if len(allr) == len(set(allr)) else "FAIL"
out["seeds"]["inside_957001_959999"] = "PASS" if all(957001 <= x <= 959999 for x in allr) else "FAIL"
for f in sorted(glob.glob(os.path.join(REPO, "registry_r007", "*.sha256"))):
    target = f[:-7] + ".json"; want = open(f).read().split()[0]
    got = hashlib.sha256(open(target, "rb").read()).hexdigest() if os.path.exists(target) else None
    out["registry"][os.path.basename(target)] = "PASS" if got == want else f"FAIL {got}"
flat = json.dumps(out)
out["overall"] = "PASS" if "FAIL" not in flat else "FAIL"
os.makedirs(os.path.dirname(os.path.abspath(sys.argv[1])), exist_ok=True)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
print(out["overall"]); print(json.dumps({k: v for k, v in out.items() if k != "seeds"}, indent=0)[:1500]); print({k: v for k, v in out["seeds"].items() if k != "allocation_parsed"})
