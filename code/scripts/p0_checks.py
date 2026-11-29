"""P0 machine checks L-1..L-10 for LOOM-0 stage A (R002-03 §7). Seeds 941001-941099."""
import ast, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import new_run_dir, jdump, utc
from loom0 import core as C
from loom0.core import LiftSet, Coord, LoomCore, Predictor, fit_ops, stack_transitions
from loom0.envs import PolyWorld, ConserveWorld, NoncommWorld, collect_episode, SensorWrap
from loom0.align import intertwiner_linear
from loom0.evaluate import run_root

HERE = os.path.dirname(os.path.abspath(__file__))
res = {}

# L-1 information boundary (static): Core/baseline modules import nothing from envs/evaluate; Core ingests O, A, prop only
def imports(path):
    t = ast.parse(open(path, encoding="utf-8").read())
    out = []
    for n in ast.walk(t):
        if isinstance(n, ast.ImportFrom):
            out.append(n.module or "")
        elif isinstance(n, ast.Import):
            out += [a.name for a in n.names]
    return out
mods = {m: imports(os.path.join(HERE, "..", "loom0", f"{m}.py")) for m in ("core", "baselines", "align")}
bad = {m: [i for i in v if i and ("envs" in i or "evaluate" in i)] for m, v in mods.items()}
src = open(os.path.join(HERE, "..", "loom0", "core.py"), encoding="utf-8").read()
ingest_ok = 'e = dict(O=ep["O"], A=ep["A"], prop=ep["prop"])' in src
forbidden_names = [w for w in ("futO", "ctxO_true", ".lam", ".mu", ".c[", "init_state", "world.") if w in src and w not in ("ctxO_true",)]
# 'ctxO' appears in Core.predict (evaluator passes context observations only); futO must not appear in core
res["L1_information_boundary"] = dict(imports=bad, ingest_only_O_A_prop=ingest_ok, futO_in_core=("futO" in src),
                                      PASS=all(not v for v in bad.values()) and ingest_ok and ("futO" not in src))

# L-2 closure theorem L1: noise-free closed world, oracle lift, unseen (alternating) action orders
rng = np.random.default_rng(941001)
w = PolyWorld(rng); w.sig_p = 0.0; w.sig_o = 0.0
L = LiftSet(2, 3); L.coords.append(Coord("prod", (1, 1), "prod(o0,o0)"))
eps = []
for _ in range(20):
    ep = collect_episode(w, rng, policy="blocked"); ep["Psi"] = L.eval_episode(ep["O"], ep["A"]); eps.append(ep)
X, Y, A = stack_transitions(eps)
p = Predictor(L, fit_ops(X, Y[:, L.tgt_idx()], A, 3, 1e-14), "linear", np.ones(2))
errs = []
for _ in range(50):
    s = w.init_state(rng); o = w.h(s)
    P0 = L.eval_episode(o[None, :], np.zeros(0, int))
    seq = np.array([[0, 1, 2, 1, 0, 2, 2, 1, 0, 1]])
    pr = p.rollout(P0, seq, "linear")[0]
    tr = []
    for a in seq[0]:
        s = w.f(s, int(a), rng, noise=False); tr.append(w.h(s))
    errs.append(np.max(np.abs(pr - np.array(tr))))
res["L2_closure_unseen_orders"] = dict(max_abs_err=float(np.max(errs)), PASS=bool(np.max(errs) < 1e-6))

# L-3 gauge invariance: S T S^-1 keeps spectra and word traces
Ts = p.transition_matrices()
S = np.eye(4); S[1:, 1:] = rng.normal(size=(3, 3)); S[1:, 0] = rng.normal(size=3)
Si = np.linalg.inv(S)
Tg = [S @ T @ Si for T in Ts]
spec = max(np.max(np.abs(np.sort_complex(np.linalg.eigvals(a)) - np.sort_complex(np.linalg.eigvals(b)))) for a, b in zip(Ts, Tg))
words = [(0,), (1,), (0, 1), (1, 0), (0, 1, 2), (2, 1, 0), (0, 0, 1)]
def chi(Tl, wd):
    M = np.eye(4)
    for a in wd:
        M = Tl[a] @ M
    return np.trace(M)
tr_err = max(abs(chi(Ts, wd) - chi(Tg, wd)) for wd in words)
nonc = abs(chi(Ts, (0, 1, 2)) - chi(Ts, (2, 1, 0)))
res["L3_gauge_invariants"] = dict(spectrum_err=float(spec), word_trace_err=float(tr_err), noncommutative_trace_gap=float(nonc),
                                  PASS=bool(spec < 1e-8 and tr_err < 1e-8))

# L-4 intertwiner: noise-free linear world, unknown non-orthogonal sensor, no anchors
rel = []
for r in range(20):
    rr = np.random.default_rng(941010 + r)
    base = NoncommWorld(rr); base.sig_p = 1e-9; base.sig_o = 1e-9
    L0 = LiftSet(3, 3)
    eps = []
    for _ in range(20):
        ep = collect_episode(base, rr); ep["Psi"] = L0.eval_episode(ep["O"], ep["A"]); eps.append(ep)
    X, Y, A = stack_transitions(eps)
    p0 = Predictor(L0, fit_ops(X, Y[:, L0.tgt_idx()], A, 3, 1e-12), "linear", np.ones(3))
    Kf = p0.transition_matrices()
    sw = SensorWrap(base, rr)
    ep = collect_episode(sw, rr, T=20)
    Pn = np.hstack([np.ones((21, 1)), ep["O"]])
    M, rank = intertwiner_linear(Kf, Pn[:-1], ep["A"], Pn[1:])
    Mt = np.eye(4); Mt[1:, 1:] = np.linalg.inv(sw.Q); Mt[1:, 0] = -np.linalg.inv(sw.Q) @ sw.q
    rel.append(np.linalg.norm(M - Mt) / np.linalg.norm(Mt))
res["L4_intertwiner_noise_free"] = dict(median_rel_err=float(np.median(rel)), max_rel_err=float(np.max(rel)), PASS=bool(np.median(rel) < 1e-5))

# L-5 law extraction: noise-free conserving world, LAW-LIFT recovers ||s||^2
coss = []
for r in range(10):
    rr = np.random.default_rng(941030 + r)
    wc = ConserveWorld(rr); wc.sig_p = 0.0; wc.sig_o = 0.0
    core = LoomCore(3, 4, 941030 + r, cfg=dict(families=()))
    for _ in range(20):
        core.observe_episode(collect_episode(wc, rr))
    laws = core.extract_laws()
    Lw = [l for l in laws if l["source"] == "LAW_LIFT_deg2"][0]
    wv = Lw["w"]; sig = Lw["sigs"]
    target = np.array([1.0 if s in ("prod(o0,o0)", "prod(o1,o1)", "prod(o2,o2)") else 0.0 for s in sig])
    coss.append(abs(wv @ target) / (np.linalg.norm(wv) * np.linalg.norm(target)))
res["L5_law_extraction_noise_free"] = dict(min_cos=float(min(coss)), PASS=bool(min(coss) > 0.999))

# L-6 prospective admission: every PROMOTE/REJECT used pre = episodes before birth, post = episodes after birth
out = run_root("poly", 941050, variants={"LOOM_full": {}}, baselines=(), checkpoints=(10, 20, 40), do_laws=False)
viol = 0; n_ev = 0
for ev in out["loom_trace"]["LOOM_full"]:
    if ev["ev"] in ("PROMOTE", "REJECT"):
        n_ev += 1
        a = ev["audit"]
        if a["n_pre"] != a["born_ep"] or a["n_post"] < 1:
            viol += 1
res["L6_prospective_admission"] = dict(decisions=n_ev, violations=viol, PASS=bool(viol == 0 and n_ev > 0))

# L-7 propensity logging
rr = np.random.default_rng(941060)
ep_u = collect_episode(PolyWorld(rr), rr, policy="uniform"); ep_b = collect_episode(PolyWorld(rr), rr, policy="blocked")
res["L7_propensity"] = dict(uniform=sorted(set(np.round(ep_u["prop"], 6))), blocked_min=float(ep_b["prop"].min()),
                            blocked_values=sorted(set(np.round(ep_b["prop"], 6))),
                            PASS=bool(np.allclose(ep_u["prop"], 1 / 3) and ep_b["prop"].min() > 0))

# L-8 operator solution satisfies the ridge normal equations
Xb = X[A == 0]; Yb = Y[A == 0][:, L0.tgt_idx()]
K0 = fit_ops(Xb, Yb, np.zeros(len(Xb), int), 1, 1e-4)[0]
mu = Xb[:, 1:].mean(0); sd = Xb[:, 1:].std(0) + 1e-8; Z = (Xb[:, 1:] - mu) / sd
Wz = K0[1:] * sd[:, None]
ne = np.max(np.abs((Z.T @ Z + 1e-4 * len(Z) * np.eye(Z.shape[1])) @ Wz - Z.T @ (Yb - Yb.mean(0))))
res["L8_normal_equations"] = dict(max_abs=float(ne), PASS=bool(ne < 1e-8))

# L-9 deterministic replay
def h(o):
    return hashlib.sha256(json.dumps({k: v for k, v in o["results"]["LOOM_full"][20].items() if k != "cpu"}, sort_keys=True, default=float).encode()).hexdigest()
o1 = run_root("poly", 941070, variants={"LOOM_full": {}}, baselines=(), checkpoints=(20,), do_laws=False)
o2 = run_root("poly", 941070, variants={"LOOM_full": {}}, baselines=(), checkpoints=(20,), do_laws=False)
res["L9_determinism"] = dict(h1=h(o1), h2=h(o2), PASS=h(o1) == h(o2))

# L-10 budget accounting fields present and measured
r = out["results"]["LOOM_full"][40]
res["L10_budget_fields"] = dict(cpu_measured_s=r["cpu"], floats=r["floats"], n_full=r["n_full"], n_screen=r["n_screen"],
                                PASS=all(k in r for k in ("cpu", "floats", "n_full", "n_screen")))

res["ALL_PASS"] = all(v["PASS"] for v in res.values() if isinstance(v, dict))
rid, path = new_run_dir("P0_checks")
jdump(dict(run_id=rid, utc=utc(), seeds="941001-941099", results=res), os.path.join(path, "P0_RESULTS.json"))
print(rid)
print(json.dumps({k: (v["PASS"] if isinstance(v, dict) else v) for k, v in res.items()}, indent=0))
for k, v in res.items():
    if isinstance(v, dict) and not v["PASS"]:
        print("FAIL", k, v)
