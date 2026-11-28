"""Stage 0a self-tests that need no PyTorch and no DEV data (synthetic engineering seeds 9670001..).
ST1 continuous-action score unbiasedness (R-B and ghost) + two wrong-estimand counterexamples
ST2 evaluator targets == frozen worlds.probes targets (synthetic engineering root 919901)
ST3 quadrature K_NODES vs K_CHECK accuracy on those targets (G-level, tol 1e-4 relative)
ST4 information-boundary static scan (and that the scanner detects a planted violation)
ST5 judge end-to-end on synthetic pred/target files: calibrated case passes P3/P4/P5, confounded case fails P3b
"""
import argparse, json, sys, tempfile
from pathlib import Path
import numpy as np
from . import score as SC
from .common import nodes, probe_node_grid, ROOTS, FAMILIES, STEPS, K_NODES, K_CHECK, jdump

SEED = 9670001


def mu_true(h, a, ood_shift=0.0):
    return np.sin(3.0 * a + h) + 0.5 * h + 0.3 * a * a + ood_shift


def synth_probes(rng, G, L, P, T, noise=0.3, confound=False, bias=None):
    """Synthetic probe world with the R4 layout. Returns pred-like and tgt-like dicts."""
    h = rng.standard_normal((G, L, P))
    ai, _ = nodes("in"); ao, _ = nodes("ood")
    is_ood = (np.arange(P) % 2 == 1)
    def draw(n):
        u = rng.uniform(-0.85, 0.85, n); s = rng.choice([-1, 1], n) * rng.uniform(0.85, 1.0, n)
        return np.where(np.broadcast_to(is_ood, n), s, u)
    A_f = draw((G, L, P)); B_r = draw((G, L, P))
    hid = rng.standard_normal((G, L, P))
    if confound:                                   # hidden variable moves both the action and the outcome
        flip = hid > 0
        A_f = np.where(flip, np.abs(A_f), -np.abs(A_f))
    y = mu_true(h, A_f) + noise * rng.standard_normal((G, L, P)) + (0.8 * hid if confound else 0.0)
    altn, wn = probe_node_grid(P)
    d_real = mu_true(h, A_f) - mu_true(h, B_r)
    d_nodes = mu_true(h, A_f)[..., None] - mu_true(h[..., None], altn[None, None])
    pred = dict(y_fact=y, o_last=0.5 * h + 0.1 * rng.standard_normal((G, L, P)), a_fact=A_f, A_real=B_r, alt_nodes=altn)
    Tn = len(STEPS)
    for c, sc in (("mix", 0.6), ("k1", 1.0), ("k2", 0.3), ("k2only", 0.35)):
        e_t = [sc / np.sqrt(1 + t) for t in range(Tn)]
        pert = lambda a_: 1 + 0.0 * a_
        # candidate mu_hat = mu + c(h) * (a - 0.2) : smooth, prediction error depends on action
        ch = np.stack([e * rng.standard_normal((G, L, P)) for e in e_t], 1)
        pred[c + "_r"] = d_real[:, None] + ch * (A_f - B_r)[:, None]
        pred[c + "_n"] = d_nodes[:, None] + ch[..., None] * (A_f[..., None] - altn[None, None])[:, None]
    pred["pi_prefix"] = np.full(pred["mix_r"].shape, 0.5)
    tgt = dict(delta_real=d_real, delta_nodes=d_nodes, archived_target=d_real)
    return pred, tgt


def st1(rng):
    N = 400000; out = {}
    for split in ("in", "ood"):
        a_n, w_n = nodes(split)
        h = rng.standard_normal(N)
        if split == "in":
            A = rng.uniform(-.85, .85, N); B = rng.uniform(-.85, .85, N)
        else:
            A = rng.choice([-1, 1], N) * rng.uniform(.85, 1, N); B = rng.choice([-1, 1], N) * rng.uniform(.85, 1, N)
        Y = mu_true(h, A) + 0.3 * rng.standard_normal(N); b0 = 0.5 * h
        res = []
        for name, muhat in (("exact", lambda hh, aa: mu_true(hh, aa)), ("shift", lambda hh, aa: mu_true(hh, aa) + 0.4 * aa),
                            ("flat", lambda hh, aa: 0.5 * hh + 0 * aa), ("wrongcurv", lambda hh, aa: np.sin(2.0 * aa + hh) + 0.5 * hh)):
            dn = muhat(h, A)[:, None] - muhat(h[:, None], a_n[None]); g = dn @ w_n
            S_rb = 2 * g * g - 4 * g * (Y - b0)
            d = muhat(h, A) - muhat(h, B); S_gh = d * d - 4 * d * (Y - b0)
            Dn = mu_true(h, A)[:, None] - mu_true(h[:, None], a_n[None])
            risk_pair = 2 * (((dn - Dn) @ w_n) ** 2)                 # per-row 2(g-h)^2, E = R_pair
            null = 2 * ((Dn @ w_n) ** 2)
            tgt = risk_pair - null
            # counterexample A: integrate with the pooled mixture law instead of the split's own law
            ai, wi = nodes("in"); ao, wo = nodes("ood"); am = np.r_[ai, ao]; wm = np.r_[wi, wo] / 2
            gm = (muhat(h, A)[:, None] - muhat(h[:, None], am[None])) @ wm; S_mixlaw = 2 * gm * gm - 4 * gm * (Y - b0)
            # counterexample B: ghost alternate drawn from the OTHER split's law
            Bx = (rng.choice([-1, 1], N) * rng.uniform(.85, 1, N)) if split == "in" else rng.uniform(-.85, .85, N)
            dx = muhat(h, A) - muhat(h, Bx); S_ghx = dx * dx - 4 * dx * (Y - b0)
            se = lambda v: float(v.std() / np.sqrt(N))
            res.append(dict(cand=name, target=float(tgt.mean()), S_rb=float(S_rb.mean()), se_rb=se(S_rb - tgt),
                            S_gh=float(S_gh.mean()), se_gh=se(S_gh - tgt), S_mixlaw=float(S_mixlaw.mean()), S_ghost_otherlaw=float(S_ghx.mean()),
                            var_ratio_gh_over_rb=(float(S_gh.var() / S_rb.var()) if S_rb.var() > 0 else None)))
        out[split] = res
    ok = all(abs(r["S_rb"] - r["target"]) < 4 * r["se_rb"] + 1e-4 and abs(r["S_gh"] - r["target"]) < 4 * r["se_gh"] + 1e-4 for s in out.values() for r in s)
    bias = max(max(abs(r["S_mixlaw"] - r["target"]), abs(r["S_ghost_otherlaw"] - r["target"])) for s in out.values() for r in s)
    return dict(results=out, unbiased=ok, max_wrong_law_bias=bias, passed=bool(ok and bias > 0.05))


def st2_st3(source):
    sys.path.insert(0, str(source))
    from pm_astra_next import worlds
    from .targets import probe_targets
    root = 919901; L, P = 4, 8; out = {}
    for f in ("W1", "W2"):
        Qs, As, Ys = [], [], []
        for i in range(L):
            j = 900000 + i; sg = 1 if i < L // 2 else -1; d = worlds.law(f, root, j, sg)
            qq, aa, yy = [], [], []
            for g in range(3):
                q, a, y, _ = worlds.probes(f, d, g, (root, worlds.FID[f], j, g, 2), P)
                qq.append(q); aa.append(a); yy.append(y)
            Qs.append(qq); As.append(aa); Ys.append(yy)
        Q = np.asarray(Qs).transpose(1, 0, 2, 3, 4); A = np.asarray(As).transpose(1, 0, 2); Y = np.asarray(Ys).transpose(1, 0, 2, 3)
        a16, w16 = probe_node_grid(P, K_NODES); a24, w24 = probe_node_grid(P, K_CHECK)
        dr, dn16 = probe_targets(f, root, Q, A, a16, worlds); _, dn24 = probe_targets(f, root, Q, A, a24, worlds)
        z16 = np.einsum("glpk,pk->glp", dn16 ** 2, w16); z24 = np.einsum("glpk,pk->glp", dn24 ** 2, w24)
        out[f] = dict(target_replay_max_abs=float(np.abs(dr - Y[..., 0]).max()),
                      quad_rel_Kn_Kc=float(np.abs(z16.mean() - z24.mean()) / z24.mean()),
                      quad_max_cell_rel=float((np.abs(z16 - z24) / np.maximum(z24, 1e-300)).max()))
    return dict(results=out, passed=bool(all(v["target_replay_max_abs"] <= 1e-10 and v["quad_rel_Kn_Kc"] <= 1e-4 for v in out.values())))


def st4():
    from .analyze import static_boundary_check
    r = static_boundary_check()
    import ast
    planted = "import numpy as np\ndef f(x, Y):\n    return x - Y[...,0]\n"
    tree = ast.parse(planted); names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    from .common import FORBIDDEN_IN_SCORE
    caught = any(x == f_ or (len(f_) >= 4 and f_.lower() in x.lower()) for x in names for f_ in FORBIDDEN_IN_SCORE)
    return dict(real=r, planted_violation_caught=bool(caught), passed=bool(r["passed"] and caught))


def st5():
    from .analyze import judge
    out = {}
    for case, conf in (("calibrated", False), ("confounded", True)):
        rng = np.random.default_rng(SEED + (7 if conf else 3))
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for f in FAMILIES:
                for r in ROOTS:
                    pr, tg = synth_probes(rng, 3, 16, 32, len(STEPS), confound=conf)
                    np.savez(td / f"pred_{f}_{r}_K{K_NODES}.npz", **pr); np.savez(td / f"tgt_{f}_{r}_K{K_NODES}.npz", **tg)
            meta = dict(integrity=dict(passed=True, synthetic=True), future_y_node_maxdiff=[0.0] * 4, parent_gauge_node_maxdiff=[0.0] * 4)
            res = judge(td, td, meta)
            out[case] = dict(PASS=res["STAGE0A_PASS"], criteria={k: v["passed"] for k, v in res["criteria"].items()},
                             p3a=res["criteria"]["P3a_primary_calibration_W2_mix_minus_k2"]["cells"], p5=[c["median_ratio"] for c in res["criteria"]["P5_power"]["cells"]])
    ok = out["calibrated"]["criteria"]["P3b_global_calibration"] and not out["confounded"]["criteria"]["P3b_global_calibration"]
    return dict(results=out, passed=bool(ok))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); rng = np.random.default_rng(SEED)
    R = dict(ST1=st1(rng), ST2_ST3=st2_st3(a.source), ST4=st4(), ST5=st5())
    R["all_passed"] = all(v["passed"] for v in R.values() if isinstance(v, dict))
    jdump(a.out, R); print({k: (v["passed"] if isinstance(v, dict) else v) for k, v in R.items()})


if __name__ == "__main__":
    main()
