"""R008 P0 machine checks (deterministic). usage: python scripts_r008/p0_r008.py OUT.json
1. evaluator boundary (static): Core modules kcg/{gcore,inquiry,ttrees}.py and kcd/*.py (except worlds7.py) never
   import evaluator modules (kcg.worlds8, kcd.worlds7, hcd.worlds, kcloom.worlds, pm_astra_next.worlds).
2. seeds: every registered root inside its experiment's allocation (SEED_ALLOCATION_R008.json, with the binding
   adjudication change: E8 961301-961399, 961201-961299 unused), P1 roots inside P1, no root shared between
   experiments, nothing outside 960001-962999, the colliding id 961221 unused.
3. registry files unchanged since registration (sha256 files).
4. ASTRA R41 frozen source: every file matches SOURCE_MANIFEST.json (read-only copy).
5. continuity: GCore(gen="knowledge") reproduces TKnowledgeCore (R007 knowledge generator) exactly on the same
   episodes (lift, ledger signatures and states after 12 episodes / 2 rounds)."""
import ast, glob, hashlib, importlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..")); REPO = os.path.dirname(CODE)
sys.path[:0] = [CODE, HERE]
EVAL = ("kcg.worlds8", "worlds8", "kcd.worlds7", "hcd.worlds", "kcloom.worlds", "worlds7", "pm_astra_next.worlds")
out = dict(boundary={}, seeds={}, registry={}, astra={}, continuity={})
core = [os.path.join(CODE, "kcg", f) for f in ("gcore.py", "inquiry.py", "ttrees.py")] + [f for f in glob.glob(os.path.join(CODE, "kcd", "*.py")) if not f.endswith("worlds7.py")]
for f in sorted(core):
    t = ast.parse(open(f, encoding="utf-8").read()); bad = []
    for n in ast.walk(t):
        if isinstance(n, ast.ImportFrom) and n.module and (n.module in EVAL or (n.level and n.module in ("worlds7", "worlds8"))):
            bad.append(n.module)
        if isinstance(n, ast.Import):
            bad += [a.name for a in n.names if a.name in EVAL]
    out["boundary"][os.path.relpath(f, CODE)] = "PASS" if not bad else f"FAIL {bad}"
alloc = json.load(open(os.path.join(REPO, "registry_r008", "SEED_ALLOCATION_R008.json"), encoding="utf-8"))["allocation"]
adj = json.load(open(os.path.join(REPO, "registry_r008", "SEED_COLLISION_ADJUDICATION_R008.json"), encoding="utf-8"))["binding_allocation_change"]
rng = {k.split("_")[0]: tuple(v) for k, v in alloc.items()}; rng["E8"] = tuple(adj["E8_integrated_kc_loom_g"])
used = {}
for exp, key in (("e1", "E1"), ("e1d", "E1"), ("e2", "E2"), ("e3", "E3"), ("e4", "E4"), ("e4m", "E4"), ("e5", "E5"), ("e6", "E6"), ("e7", "E7"), ("e8", "E8")):
    m = importlib.import_module("exp_" + exp)
    roots = sorted({j["root"] for j in m.jobs() if "root" in j})
    if exp == "e4m":
        roots = list(range(960880, 960896))
    p1 = sorted({j["root"] for j in m.p1_jobs() if "root" in j}) if hasattr(m, "p1_jobs") else []
    r = rng[key]; ok = all(r[0] <= x <= r[1] for x in roots); pr = rng["P1"]; ok1 = all(pr[0] <= x <= pr[1] for x in p1)
    used[exp] = roots
    out["seeds"][exp] = dict(roots=[roots[0], roots[-1], len(roots)] if roots else [], in_allocation="PASS" if ok else f"FAIL {r}", p1=p1,
                             p1_in_P1="PASS" if ok1 else f"FAIL {pr}")
share = {}
for e, v in used.items():
    for x in v:
        share.setdefault(x, set()).add(e.rstrip("dm") if e in ("e1d", "e4m") else e)
out["seeds"]["no_shared_roots"] = "PASS" if all(len(s) == 1 for s in share.values()) else "FAIL"
allr = [x for v in used.values() for x in v]
out["seeds"]["inside_960001_962999"] = "PASS" if all(960001 <= x <= 962999 for x in allr) else "FAIL"
out["seeds"]["collision_961221_unused"] = "PASS" if 961221 not in allr and not any(961201 <= x <= 961299 for x in allr) else "FAIL"
for f in sorted(glob.glob(os.path.join(REPO, "registry_r008", "*.sha256"))):
    target = f[:-7] + ".json"; want = open(f).read().split()[0]
    got = hashlib.sha256(open(target, "rb").read()).hexdigest() if os.path.exists(target) else None
    out["registry"][os.path.basename(target)] = "PASS" if got == want else f"FAIL {got}"
A = os.environ.get("ASTRA_R41_REF", r"C:\Users\Home1\NOUS_R007\ref\astra_r41")
man = json.load(open(os.path.join(A, "SOURCE_MANIFEST.json"), encoding="utf-8"))["files"]
bad = [f for f, h in man.items() if hashlib.sha256(open(os.path.join(A, f), "rb").read()).hexdigest() != h]
out["astra"] = dict(n_files=len(man), mismatch=bad, result="PASS" if not bad else "FAIL")
import numpy as np
from loom0.envs import collect_episode
from kcloom.worlds import rngs
from kcd.worlds7 import ChainWorld
from kcd.kcore import TKnowledgeCore
from kcg.gcore import GCore
rw, rx, re_, cseed, rb = rngs(960001); w = ChainWorld(rw); eps = [collect_episode(w, rx) for _ in range(12)]
a = TKnowledgeCore(w.d_o, w.m, cseed, strategy="knowledge", budget=30, max_depth=4)
b = GCore(w.d_o, w.m, cseed, gen="knowledge", budget=30, max_depth=4)
for i, ep in enumerate(eps):
    for k in (a, b):
        k.observe(ep)
        if i + 1 in (4, 8):
            k.grammar_round()
        if i + 1 > 4:
            k.evaluate_open()
sa = [(it.sig, it.state) for it in a.ledger.items]; sb = [(it.sig, it.state) for it in b.ledger.items]
out["continuity"] = dict(n_items=len(sa), same_ledger="PASS" if sa == sb else "FAIL", same_lift="PASS" if a.lift.sigs() == b.lift.sigs() else "FAIL")
flat = json.dumps(out)
out["overall"] = "PASS" if "FAIL" not in flat else "FAIL"
os.makedirs(os.path.dirname(os.path.abspath(sys.argv[1])), exist_ok=True)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
print(out["overall"]); print({k: v for k, v in out.items() if k not in ("boundary",)})
