"""F015 Track O P0 machine checks -> registry_f015o/P0_F015O.json
  1 Core isolation: code/lcn1 and code/lcn0 import no worlds* / scripts_* / exp_* / evaluator module
  2 Gradient lock: torch optimisers live only in lcn1/nkc.py (G-PR3-1) and lcn1/ncell.py (G-PR3-2); only exp_g1*/exp_g2*
    experiments import them (static import scan)
  3 Determinism: the G-PR3-1 model trained twice with the same seed gives identical losses; a Study A search twice gives the
    same choice
  4 Seed usage: every experiment root lies in 990101-991999 or in the registered reserve seeds (988901-988912, 988921-988930)
  5 F014-O untouched: F014-O workspace HEAD is 6120655 and its runs_f014o JSON sha256 manifest is recorded (re-checked at close)
  6 Optimizer-step caps: G-PR3-1 models <= 3000 steps, G-PR3-2 neural cells <= 2000 (from run files)"""
import os, sys, json, glob, re, hashlib, subprocess, importlib
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); REPO = os.path.dirname(CODE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import numpy as np
out = {}
bad = []
for pkg in ("lcn1", "lcn0"):
    for f in glob.glob(os.path.join(CODE, pkg, "*.py")):
        s = open(f, encoding="utf-8").read()
        for m in re.finditer(r"^\s*(?:from|import)\s+([\w.]+)", s, re.M):
            if any(k in m.group(1) for k in ("worlds", "scripts_", "exp_", "chainf")):
                bad.append((pkg, os.path.basename(f), m.group(1)))
out["core_isolation"] = dict(ok=not bad, violations=bad)
opt_files = []
for f in glob.glob(os.path.join(CODE, "lcn1", "*.py")):
    if "torch.optim" in open(f, encoding="utf-8").read():
        opt_files.append(os.path.basename(f))
users = {}
for f in glob.glob(os.path.join(HERE, "exp_*.py")):
    s = open(f, encoding="utf-8").read(); users[os.path.basename(f)] = bool(re.search(r"lcn1\.(nkc|ncell)|from lcn1 import ncell|from lcn1\.nkc", s))
out["gradient_lock"] = dict(ok=set(opt_files) <= {"nkc.py", "ncell.py"} and all((not u) or k.startswith(("exp_g1", "exp_g2")) for k, u in users.items()),
                            optimizer_modules=opt_files, importers=[k for k, u in users.items() if u])
from lcn1.nkc import Model  # noqa: E402
rng = np.random.default_rng(0); O = rng.normal(0, 1, (4, 65, 8)); A = rng.integers(3, size=(4, 64)); losses = []
for _ in range(2):
    m = Model(O, A, 3, [dict(p=0.6)], seed=5); m.train(20); losses.append(m.log[-1]["K"])
import exp_a  # noqa: E402
from worlds_a import AUniverse, Life  # noqa: E402
from lcn0 import fitting as F  # noqa: E402
from lcn1 import relax as RX  # noqa: E402
ch = []
for _ in range(2):
    U = AUniverse(990199, "s1", 0.1); L = Life(U, U.tasks(), 7); O2, A2, _ = L.collect(2, 0); lds = [F.LifeData(O2, A2)]
    g = exp_a.core_init(exp_a.core_graph("s1", U), lds); ch.append(RX.search(g, lds)["choice"])
out["determinism"] = dict(ok=losses[0] == losses[1] and ch[0] == ch[1], losses=losses, choices=ch)
viol = {}
allowed = lambda r: 990101 <= r <= 991999 or 988901 <= r <= 988912 or 988921 <= r <= 988930
for f in glob.glob(os.path.join(HERE, "exp_*.py")):
    name = os.path.basename(f)[:-3]
    try:
        js = importlib.import_module(name).jobs()
    except Exception as ex:
        viol[name] = f"import error {ex}"; continue
    v = [j["root"] for j in js if "root" in j and not allowed(j["root"])]
    if v:
        viol[name] = v
seed_cmd = {"d2 trial seeds": "990851 + cond index, t (numpy SeedSequence lists)", "d3": "990871 (+7)", "b": "roots 990401-990580"}
out["seed_usage"] = dict(ok=not viol, violations=viol, notes=seed_cmd)
F14 = r"C:/Users/Home1/NOUS_F014_TRACK_O/repo"
head = subprocess.run(["git", "-C", F14, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
man = {os.path.relpath(f, F14).replace("\\", "/"): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in sorted(glob.glob(os.path.join(F14, "runs_f014o", "*", "*.json")))}
mp = os.path.join(REPO, "registry_f015o", "F014O_RUNS_MANIFEST.json")
if os.path.exists(mp):
    old = json.load(open(mp)); out["f014o_untouched"] = dict(ok=head.startswith("6120655") and old == man, head=head, n=len(man))
else:
    json.dump(man, open(mp, "w"), indent=0); out["f014o_untouched"] = dict(ok=head.startswith("6120655"), head=head, n=len(man), note="manifest created")
mx1 = []; mx2 = []
for f in glob.glob(os.path.join(REPO, "runs_f015o", "g1", "g1_*.json")):
    r = json.load(open(f, encoding="utf-8"))
    for part in ("round1", "round2"):
        for a, x in r[part].items():
            mx1.append(x["revision"]["grad"]["steps"] if "revision" in x else x["grad"]["steps"])     # cumulative per model
for f in glob.glob(os.path.join(REPO, "runs_f015o", "g2", "g2_*.json")):
    r = json.load(open(f, encoding="utf-8")); mx2 += [r["era1"]["cell"]["steps"], r["era1"]["contam"]["steps"], r["era1"]["prod"]["steps"]]
out["step_caps"] = dict(ok=(max(mx1) <= 3000 if mx1 else True) and (max(mx2) <= 2000 if mx2 else True), g1_max=max(mx1) if mx1 else None, g2_cell_max=max(mx2) if mx2 else None,
                        g1_total_steps=int(sum(mx1)) if mx1 else 0)
out["verdict"] = "PASS" if all(v["ok"] for v in out.values() if isinstance(v, dict)) else "FAIL"
json.dump(out, open(os.path.join(REPO, "registry_f015o", "P0_F015O.json"), "w"), indent=1, default=str)
print(out["verdict"], {k: v["ok"] for k, v in out.items() if isinstance(v, dict)})
