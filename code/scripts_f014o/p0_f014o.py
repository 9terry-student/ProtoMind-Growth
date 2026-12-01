"""F014 Track O P0 machine checks -> registry_f014o/P0_F014O.json
  1 Core isolation: code/lcn0 imports no worlds* / scripts_* / evaluator module
  2 DEV data replay identity: worlds regenerated for R013 roots equal the tasks and universe recorded in runs_r013
  3 determinism: one LCN-0 life run twice gives identical structures, values and NMSE
  4 seed usage: every experiment root is an R013 replay root or inside 988001-989999
  5 R013 results untouched: sha256 of runs_r013 json files unchanged vs the manifest taken now (re-checked at close)"""
import os, sys, json, glob, re, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); REPO = os.path.dirname(CODE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import numpy as np
out = {}
# 1
bad = []
for f in glob.glob(os.path.join(CODE, "lcn0", "*.py")):
    s = open(f, encoding="utf-8").read()
    for m in re.finditer(r"^\s*(?:from|import)\s+([\w.]+)", s, re.M):
        if any(k in m.group(1) for k in ("worlds", "scripts_", "chainf", "exp_")):
            bad.append((os.path.basename(f), m.group(1)))
out["core_isolation"] = dict(ok=not bad, violations=bad)
# 2
from worlds_f014o import Universe13, hidden_tree
R13 = r"C:/Users/Home1/NOUS_R013/repo/runs_r013"
chk = []
for exp, root in (("m", 984101), ("m", 984112), ("r", 984401), ("n", 984301)):
    r = json.load(open(os.path.join(R13, exp, f"{exp}_kal_{root}.json"), encoding="utf-8"))
    for g, l in enumerate(r["lives"]):
        rng = np.random.default_rng([root, 20, g]); tasks = [repr(hidden_tree(rng)) for _ in range(4)]
        if exp == "n":
            u = Universe13(root, phys_root=root * 100 + 50 + g)
        elif exp == "r":
            u = Universe13(root, delta_shift=2 if g in (3, 4) else 0)
        else:
            u = Universe13(root)
        chk.append(tasks == l["tasks"] and u.delta == l["universe"]["delta"] and abs(u.p - l["universe"]["p"]) < 1e-12)
out["replay_identity"] = dict(ok=all(chk), n=len(chk))
# 3
from worlds_f014o import Life
from lcn0.learner import LCN0, Config
rng = np.random.default_rng([988099, 20, 0]); tasks = [hidden_tree(rng) for _ in range(4)]
L = Life(Universe13(988099), tasks, 988099 * 100); O, A, Z = L.collect(2, 0); Ot, At, _ = L.collect(4, 1)
res = []
for _ in range(2):
    c = LCN0(Config()); c.learn(O, A, 0); res.append((json.dumps(c.structures(), sort_keys=True), json.dumps(c.predict_nmse(O, A, Ot, At), sort_keys=True)))
out["determinism"] = dict(ok=res[0] == res[1])
# 4
import importlib
roots = {}
for f in glob.glob(os.path.join(HERE, "exp_*.py")):
    name = os.path.basename(f)[:-3]; mod = importlib.import_module(name)
    roots[name] = sorted({j["root"] for j in mod.jobs()})
replay = set(range(984101, 984113)) | set(range(984401, 984411)) | set(range(984301, 984309)) | set(range(984501, 984513)) | set(range(984611, 984623))
viol = {k: [r for r in v if r not in replay and not (988001 <= r <= 989999)] for k, v in roots.items()}
out["seed_usage"] = dict(ok=not any(viol.values()), violations=viol, n_roots={k: len(v) for k, v in roots.items()})
# 5
man = {}
for f in sorted(glob.glob(os.path.join(R13, "*", "*.json"))):
    man[os.path.relpath(f, R13).replace("\\", "/")] = hashlib.sha256(open(f, "rb").read()).hexdigest()
mp = os.path.join(REPO, "registry_f014o", "R013_RUNS_MANIFEST.json")
if os.path.exists(mp):
    old = json.load(open(mp)); out["r013_untouched"] = dict(ok=old == man, n=len(man))
else:
    json.dump(man, open(mp, "w"), indent=0); out["r013_untouched"] = dict(ok=True, n=len(man), note="manifest created")
out["verdict"] = "PASS" if all(v["ok"] for v in out.values() if isinstance(v, dict)) else "FAIL"
json.dump(out, open(os.path.join(REPO, "registry_f014o", "P0_F014O.json"), "w"), indent=1)
print(out["verdict"], {k: v["ok"] for k, v in out.items() if isinstance(v, dict)})
