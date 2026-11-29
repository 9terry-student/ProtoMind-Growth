"""R005 P0 machine checks (registered before any R005 training). Seeds 951001-951099.
  C1 OperatorStats: online rank-1 RLS == batch posterior; exact coordinate transform; K_scaled == torch cf solve
  C2 torch.autograd.gradcheck of the KC-LOOM loss (float64, fixed windows, af and gru recurrences, with lift)
  C3 information boundary: static scan of Core modules for evaluator/world access
  C4 inherited R003/R004 modules (loom0, nous_h) byte-identical to R004 commit 4cc114a
usage: python scripts_r005/p0_r005.py OUT_JSON"""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, CODE)
import numpy as np
import torch
from kcloom.common import jdump, run_meta
from kcloom.opstats import OperatorStats, cf_solve_torch
from kcloom.model import KCModel
from kcloom.grammar import Lift, Coord

out = dict(meta=run_meta(dict(check="P0_R005")), checks={})
rng = np.random.default_rng(951001)

# ---------------- C1
d, q, m, N = 7, 3, 3, 600
psi = np.c_[np.ones(N), rng.normal(size=(N, d - 1))]; y = rng.normal(size=(N, q)); a = rng.integers(m, size=N)
st = OperatorStats(d, q, m, prior_prec=0.1)
for t in range(N):
    st.update_rank1(psi[t], y[t], a[t])
Kb = st.K(); rel = float(np.max(np.abs(st.Kon - Kb)) / np.max(np.abs(Kb)))
Pdiff = max(float(np.max(np.abs(st.P[b] - st.Pinv(b)))) for b in range(m))
T = rng.normal(size=(d, d)) + 3 * np.eye(d)
st2 = st.transform(T, version=1)
Kt = st2.K(); rel_tr = float(np.max(np.abs(np.einsum("ij,ajq->aiq", T, Kt) - Kb)) / np.max(np.abs(Kb)))
st3 = OperatorStats(d, q, m); st3.update(psi, y, a)
Kts = cf_solve_torch(torch.as_tensor(psi), torch.as_tensor(y), torch.as_tensor(a), m, 1e-3).numpy()
rel_cf = float(np.max(np.abs(Kts - st3.K_scaled(1e-3))) / np.max(np.abs(Kts)))
out["checks"]["C1_opstats"] = dict(online_vs_batch_rel=rel, P_inverse_absdiff=Pdiff, transform_rel=rel_tr,
                                   scaled_vs_torch_rel=rel_cf, pass_=bool(rel < 1e-9 and rel_tr < 1e-9 and rel_cf < 1e-9 and Pdiff < 1e-8),
                                   note="fixed prior precision: exact; R004 data-scaled ridge is batch-only (K_scaled)")

# ---------------- C2
res = {}
for rec in ("af", "gru"):
    lift = Lift([Coord("prod", (0, 1), "prod(0,1)"), Coord("amem", (0.78, 1), "amem0.78(a1)"), Coord("mem", (0.91, 0), "mem0.91(0)")])
    mdl = KCModel(2, 3, 951002, kz=2, kh=3, rec=rec, hid=4, lift=lift, H=4, warm=3, lam_ind=0.5)
    X = torch.as_tensor(rng.normal(size=(3, 16, 2))); A = torch.as_tensor(rng.integers(3, size=(3, 15)))
    mdl.Lmu = np.zeros(lift.k); mdl.Lsd = np.ones(lift.k)
    ii = torch.tensor([0, 1, 2, 1]); ss = torch.tensor([3, 5, 7, 4])
    keys = list(mdl.p.keys()); shapes = [mdl.p[k].shape for k in keys]
    flat0 = torch.cat([mdl.p[k].detach().reshape(-1) for k in keys]).clone().requires_grad_(True)

    def f(flat):
        o = 0
        for k, s in zip(keys, shapes):
            n = int(np.prod(s)); mdl.p[k] = flat[o:o + n].reshape(s); o += n
        return mdl.loss(X, A, ii, ss)[0]
    ok = torch.autograd.gradcheck(f, (flat0,), eps=1e-6, atol=1e-5, rtol=1e-4, raise_exception=False)
    res[rec] = dict(pass_=bool(ok), n_params=int(flat0.numel()))
out["checks"]["C2_gradcheck"] = res

# ---------------- C3
core_mods = ["model.py", "grammar.py", "ledger.py", "knowledge.py", "opstats.py", "inquiry.py", "core.py", "laws.py", "reuse.py"]
bad = re.compile(r"\b(worlds|envs|evaluate|make_eval|futO|true_invariant|conserving_actions)\b|(?<!lift)(?<!self)\.init_state|\._w\b|\._s\b|regime\(")
hits = {}
for fn in core_mods:
    p = os.path.join(CODE, "kcloom", fn)
    if not os.path.exists(p):
        continue
    src = open(p, encoding="utf-8").read()
    src = re.sub(r'"""[\s\S]*?"""', lambda mm: "\n" * mm.group(0).count("\n"), src)   # docstrings are prose
    for i, line in enumerate(src.splitlines()):
        code = line.split("#")[0]
        if bad.search(code) and not code.strip().startswith(('"', "'")):
            hits.setdefault(fn, []).append((i + 1, line.strip()[:120]))
# docstrings mention words; only import/attribute lines count
viol = hits
out["checks"]["C3_information_boundary"] = dict(scanned=core_mods, raw_hits=hits, violations=viol, pass_=not viol)

# ---------------- C4
try:
    diff = subprocess.run(["git", "diff", "--stat", "4cc114ad3be59360a920745d2a675912e0647467", "--", "code/loom0", "code/nous_h"],
                          cwd=os.path.join(CODE, ".."), capture_output=True, text=True).stdout
    out["checks"]["C4_inherited_unchanged"] = dict(diff_stat=diff, pass_=diff.strip() == "",
                                                   note="R003 LOOM_full regression on this platform was run in R004 recovery (R004_RECOVERY_R003_REGRESSION.json); loom0 unchanged since")
except Exception as e:
    out["checks"]["C4_inherited_unchanged"] = dict(error=str(e), pass_=False)

def _ok(v):
    return v["pass_"] if "pass_" in v else all(x["pass_"] for x in v.values())
out["all_pass"] = all(_ok(v) for v in out["checks"].values())
jdump(out, sys.argv[1])
print({k: _ok(v) for k, v in out["checks"].items()}, "ALL", out["all_pass"]); print(out["checks"]["C1_opstats"]); print(out["checks"]["C3_information_boundary"]["violations"])
