"""P1ST-004 H-AF post-hoc mechanism check (reviewer-authored, EVALUATOR_ONLY oracle condition).

Separates chart-estimation failure from absence of useful exact Koenigs candidates.
Seeds 2409001-2409024 (reviewer range), disjoint from H-AF. Not a rerun of H-AF.
"""

from unittest.mock import patch

import kill_af_anchor_removal as af  # sets thread counts before importing NumPy
import numpy as np
import probe_v2_operational_coords as oc


def exact_ruler(c, h, hinv, lo, hi):
    a0, a1, a2 = c
    disc = (1 - a1)**2 - 4*a2*a0
    if disc <= 0:
        return None
    p = 2*a0 / (1 - a1 + np.sqrt(disc))
    mu = a1 + 2*a2*p
    if not (lo < h(p) < hi and 0.05 < mu < 0.96):
        return None

    def k(u):
        v = np.asarray(u, dtype=float) - p
        if a2 == 0:
            return v
        # Centered dynamics v' = mu*v + a2*v². Work on the increasing
        # branch between the critical point and the other fixed point.
        ok = (a2*v > -mu/2) & (a2*v < 1-mu)
        v = np.where(ok, v, 0.)
        w = v.copy()
        while np.any(np.abs(a2*v) > 2e-16*mu*(1-mu)):
            w = w*(1 + a2*v/mu)
            v = v*(mu + a2*v)
        return np.where(ok, w, np.nan)

    def kinv(z):
        z = np.asarray(z, dtype=float)
        if a2 == 0:
            return p + z
        finite = np.isfinite(z)
        z = np.where(finite, z, 0.)
        size = max(1., float(np.max(np.abs(a2*z))))
        n = int(np.ceil(np.log(1e-16*mu*(1-mu)/size)/np.log(mu)))
        v = z*mu**n
        with np.errstate(invalid="ignore"):
            for _ in range(n):
                v = 2*v/(mu + np.sqrt(mu*mu + 4*a2*v))
        return np.where(finite, p + v, np.nan)

    left, right = k(hinv(np.array([lo, hi])))
    if not np.isfinite([left, right]).all() or not left < right:
        return None

    def phi(s):
        return (k(hinv(s)) - left)/(right - left)

    def inv(z):
        return h(kinv(left + (right - left)*z))

    grid = np.linspace(lo, hi, 81)
    u = hinv(grid)
    np.testing.assert_allclose(inv(phi(grid)), grid, atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(k(a0 + a1*u + a2*u*u), mu*k(u),
                               atol=2e-10, rtol=2e-10)
    return {"kind": "exact_K", "phi": phi, "phi_inv": inv}


def run(seed, warped, anchored):
    train, safe, acts, new, meta = af.make_world(seed, warped, anchored)
    h, hinv, _ = af.make_warp(np.random.default_rng(seed), warped)
    lo, hi = train
    width, span = hi-lo, safe[1]-safe[0]
    oracle = af.ExactToolOracle(acts, train, new)
    xs, ys = af.collect_matched_data(oracle, 24)
    xn = np.linspace(lo+.1*width, hi-.1*width, 5)
    yn = oracle.step_new(xn)
    assert (oracle.q_used, oracle.q_new_used) == (120, 5)
    grids = [np.linspace(lo+.03*width, hi-.03*width, 60),
             np.r_[np.linspace(safe[0], lo-.02*span, 20),
                   np.linspace(hi+.02*span, safe[1], 20)]]
    truths = [new(s) for s in grids]

    def measure(m):
        f = oc.fit_new_action_oc(m, xn, yn)
        return np.array([af.norm_err(f(s), y, span)
                         for s, y in zip(grids, truths)])

    def score(m):
        return m["val_err"] + 2e-4*m["mean_deg"]

    ident = oc.fit_oc_jepa(xs, ys, lo, hi, identity_only=True)
    learned = oc.fit_oc_jepa(xs, ys, lo, hi)
    baseline = measure(ident)
    def ratios(m):
        return (measure(m) + af.ERR_FLOOR)/(baseline + af.ERR_FLOOR)

    candidates = [("identity", ident)]
    built = {(v["kind"], v["source_action"]) for v in learned["candidates"]}
    print(seed, "learned", learned["ruler"]["kind"], ratios(learned),
          "identity_score", score(ident))
    ul, ur = hinv(np.array(train))
    hidden = {"kind": "hidden_u", "phi": lambda s: (hinv(s)-ul)/(ur-ul),
              "phi_inv": lambda z: h(ul+(ur-ul)*z)}
    rulers = [("hidden_u", hidden)]
    for i, g in enumerate(meta["generators"]):
        r = exact_ruler(g["c"], h, hinv, lo, hi)
        if r is not None:
            rulers.append((i, r))
        else:
            print(seed, i, "no eligible full-training-interval Koenigs chart")
    for label, r in rulers:
        # Force one ruler through the unchanged base CV and MDL code.
        with patch.object(oc, "identity_ruler", return_value=r):
            try:
                m = oc.fit_oc_jepa(xs, ys, lo, hi, identity_only=True)
            except AssertionError:
                print(seed, label, "no valid base model")
                continue
        print(seed, label, "built_by_learner", ("koenigs", label) in built,
              "base_score", score(m), "forced_R_in_ext", ratios(m))
        if label != "hidden_u":
            candidates.append((label, m))
    label, m = min(candidates, key=lambda pair: score(pair[1]))
    print(seed, "identity_or_exact_K_selected_by_base", label, ratios(m))


if __name__ == "__main__":
    for j in range(24):
        run(2409001+j, j < 12 or j >= 18, j >= 18)
