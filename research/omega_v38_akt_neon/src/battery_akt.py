"""Phases A1/A3/B/C2: controlled problem battery. For each root and problem type the Core has a bank of
5 naturally fitted past contexts (shuffled order, opaque ids), experiences a preceding context, then a new
law. Identical new experience is given to every arm; arms differ only in the parent (or none), the
boundary (true / autonomous) and the selection rule.  Usage: python battery_akt.py <stage> <run>"""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

from common_akt import STUDY, dump, roots, run_path, seed, sha
import numpy as np

from core_mdi import WindowDirect, features, pred, ridge
from world_akt import D, Laws, PANEL, POLICY, Stream, block, panel_mse
from learn_akt import (Cusum, centred, eb_lambda, log_evidence, prequential, residual_probe, LAM)

PROBLEMS = ("recurrence", "variantCommon", "variantRare", "decoy", "noRelated", "outOfScope")
BUDGETS = (8, 16, 24, 32, 48, 64, 96, 128, 192)
SOURCE_N = 240
PRE_N = 96
NEW_N = 192
SEL_N = 16
POLICIES = ("Pred", "Evidence", "Probe", "Residual", "Recency", "Similarity")


def fit_context(w, key):
    s = Stream(key, SOURCE_N)
    rows, y = s.rows(w, 0, SOURCE_N)
    x = features(rows)
    return ridge(x, y), x, y


def construct(laws, problem, g):
    """Return new law, list of (role, true law) for bank entries (role is evaluator-only), preceding law."""
    others = [laws.member(f, [(int(g.integers(5)), float(g.choice([-.3, .3])))]) for f in (1, 2, 3)]
    if problem == "recurrence":
        old = laws.member(0, [(1, .30)])
        new, rel = old.copy(), [("parent", old)]
    elif problem == "variantCommon":
        sib = laws.member(0, [(0, .30)])
        new, rel = sib.copy(), [("parent", sib)]
        new[block(2)] += [-.30, 0, 0]
    elif problem == "variantRare":
        sib = laws.member(0, [(0, .30)])
        new, rel = sib.copy(), [("parent", sib)]
        new[block(4)] += [-.35, 0, 0]
    elif problem == "decoy":
        new = laws.member(0, [(1, .30)])
        sib = laws.member(0, [])
        dec = laws.alias(new, np.array([float(g.choice([-.35, .35])), 0, 0]))
        rel = [("parent", sib), ("decoy", dec)]
    elif problem == "noRelated":
        new, rel = laws.member(0, [(2, .30)]), []
        others.append(laws.member(1, [(3, -.30)]))
        others.append(laws.member(2, [(4, .30)]))
    elif problem == "outOfScope":
        sib = laws.member(0, [(0, .30)])
        new, rel = sib.copy(), [("parent", sib)]
        for a in range(5):
            new[3 * a + 1] += .18 * (-1) ** a
    entries = rel + [("unrelated", w) for w in others]
    entries = entries[:5]
    return new, entries, others[0]


def job(stage, root, out):
    laws = Laws(root)
    res = {"root": root, "stage": stage, "problems": {}}
    arrays = {}
    for problem in PROBLEMS:
        g = np.random.default_rng(seed("akt-construct", root, problem))
        new, entries, pre_law = construct(laws, problem, g)
        assert laws.check(new) and all(laws.check(w) for _, w in entries)
        # natural knowledge: each entry fitted on its own passive source context
        bank = []
        for j, (role, w) in enumerate(entries):
            fit, _, _ = fit_context(w, ("src", root, problem, j))
            bank.append({"role": role, "law": w, "fit": fit, "available": 240 * (j + 1)})
        # the preceding context is the most recent unrelated entry (the Core is in it at the change)
        pre_idx = next(j for j, e in enumerate(bank) if e["role"] == "unrelated" and np.array_equal(e["law"], pre_law))
        bank[pre_idx]["available"] = 240 * (len(bank) + 1)
        order = np.random.default_rng(seed("akt-bank-order", root, problem)).permutation(len(bank))
        bank = [bank[i] for i in order]
        for j, e in enumerate(bank):
            e["id"] = sha(repr(("opaque", root, problem, j)).encode())[:10]
        fits = [e["fit"] for e in bank]
        pre_fit = next(e["fit"] for e in bank if np.array_equal(e["law"], pre_law))
        # experience: preceding context then the new law (common random numbers for every arm)
        st = Stream(("life", root, problem), PRE_N + NEW_N)
        r0, y0 = st.rows(pre_law, 0, PRE_N)
        r1, y1 = st.rows(new, PRE_N, PRE_N + NEW_N)
        X = features(np.vstack((r0, r1))); Y = np.r_[y0, y1]
        xn, yn = X[PRE_N:], Y[PRE_N:]
        # autonomous change estimate from the Core's own residuals of its current context model
        hx, hy = fit_context(pre_law, ("src", root, problem, int(np.flatnonzero([np.array_equal(e["law"], pre_law) for e in bank])[0])))[1:]
        tr = ridge(hx[:160], hy[:160]); scale = float(np.mean((hy[160:] - hx[160:] @ tr) ** 2))
        det = Cusum(pre_fit, scale)
        alarm = None
        for t in range(0, PRE_N + NEW_N, 8):
            if alarm is None:
                a = det.update(X[t:t + 8], Y[t:t + 8])
                if a is not None:
                    alarm = a
        rel_idx = [j for j, e in enumerate(bank) if e["role"] == "parent"]
        unrel_idx = [j for j, e in enumerate(bank) if e["role"] == "unrelated" and not np.array_equal(e["law"], pre_law)]
        true_parent = fits[rel_idx[0]] if rel_idx else None
        rng = np.random.default_rng(seed("akt-random-parent", root, problem))
        dist = np.linalg.norm((true_parent if true_parent is not None else fits[unrel_idx[0]]) - new)
        u = rng.normal(size=D); rand_parent = new + dist * u / np.linalg.norm(u)  # evaluator: same distance from truth
        v = rng.normal(size=D)
        ref_norm = np.linalg.norm(true_parent if true_parent is not None else fits[unrel_idx[0]])
        rand_norm = ref_norm * v / np.linalg.norm(v)                                 # not truth-centred, same norm
        P = features(PANEL)
        mse = lambda w: float(np.mean((np.clip(P @ w, -1, 1) - P @ new) ** 2))

        def window(b, auto):
            if not auto:
                return xn[:b], yn[:b], True
            t = PRE_N + b
            if alarm is None or alarm[0] > t:
                return None, None, False
            s = max(alarm[1], t - 192)
            return X[s:t], Y[s:t], True

        def select(policy, x, y):
            cands = [None] + fits
            if policy == "Pred":
                sc = [np.mean((y - np.clip(x @ f, -1, 1)) ** 2) for f in fits]
                return 1 + int(np.argmin(sc))
            if policy == "Evidence":
                return int(np.argmax([log_evidence(x, y, c, LAM) for c in cands]))
            if policy == "Probe":
                return int(np.argmin([prequential(x, y, c, start=2) for c in cands]))
            if policy == "Residual":
                return int(np.argmin([residual_probe(x, y, np.zeros(D) if c is None else c) for c in cands]))
            if policy == "Recency":
                return 1 + int(np.argmax([e["available"] for e in bank]))
            if policy == "Similarity":
                z = centred(x, y, None)
                return 1 + int(np.argmin([np.linalg.norm(f - z) for f in fits]))
            raise ValueError(policy)

        cpu = {}
        for pol in POLICIES:  # selection cost on the 16-row selection set, repeated for timer resolution
            t0 = time.process_time_ns()
            for _ in range(20):
                select(pol, xn[:SEL_N], yn[:SEL_N])
            cpu[pol] = (time.process_time_ns() - t0) / 20
        # oracle (evaluator hindsight): best centre among none + bank, true boundary, mean of 16/32/64
        cands = [None] + fits
        realised = {}
        for j, c in enumerate(cands):
            realised[j] = {b: mse(centred(xn[:b], yn[:b], c)) for b in BUDGETS}
        oracle = min(realised, key=lambda j: np.mean([realised[j][b] for b in (16, 32, 64)]))
        # learning value vs prediction value per candidate (evaluator diagnostics)
        zero16 = mse(centred(xn[:16], yn[:16], None))
        diag = []
        for j, f in enumerate(fits):
            diag.append({"role": bank[j]["role"], "V_pred_panel": zero16 - mse(f),
                         "V_pred_observed": float(np.mean((yn[:16] - xn[:16] @ np.zeros(D)) ** 2) - np.mean((yn[:16] - np.clip(xn[:16] @ f, -1, 1)) ** 2)),
                         "V_learn": {b: realised[0][b] - realised[j + 1][b] for b in (16, 32, 64)},
                         "distance_common": float(np.linalg.norm((f - new)[:12])), "distance_rare": float(np.linalg.norm((f - new)[12:]))})
        rows = {}
        wd = WindowDirect(D)
        wd_pred = {}
        Xall = X
        for t in range(0, PRE_N + NEW_N, 8):
            if t - PRE_N + 8 in BUDGETS and False:
                pass
            wd.observe(Xall[t:t + 8], Y[t:t + 8], Xall[:t + 8], Y[:t + 8])
            b = t + 8 - PRE_N
            if b in BUDGETS:
                wd_pred[b] = float(np.mean((wd.predict(P) - P @ new) ** 2))
        for b in BUDGETS:
            m = {"WindowDirect": wd_pred[b]}
            for auto in (False, True):
                tag = "auto" if auto else "true"
                x, y, ok = window(b, auto)
                if not ok:  # before an alarm the Core keeps refining its current (preceding) context model
                    cont = centred(X[:PRE_N + b], Y[:PRE_N + b], None)
                    for k in ["NoParent", "TrueParent", "Unrelated", "RandomMatched", "RandomNorm", "Oracle", "VerifiedProbe", "ProbeEB", "BMA", "ContinuousProbe"] + list(POLICIES):
                        m[f"{k}_{tag}"] = mse(cont)
                    continue
                ns = min(len(y), SEL_N)
                m[f"NoParent_{tag}"] = mse(centred(x, y, None))
                m[f"TrueParent_{tag}"] = mse(centred(x, y, true_parent)) if true_parent is not None else None
                m[f"Unrelated_{tag}"] = mse(centred(x, y, fits[unrel_idx[0]]))
                m[f"RandomMatched_{tag}"] = mse(centred(x, y, rand_parent))
                m[f"RandomNorm_{tag}"] = mse(centred(x, y, rand_norm))
                m[f"Oracle_{tag}"] = mse(centred(x, y, cands[oracle]))
                for pol in POLICIES:
                    j = select(pol, x[:ns], y[:ns])
                    m[f"{pol}_{tag}"] = mse(centred(x, y, cands[j]))
                    m[f"{pol}_{tag}_choice"] = (bank[j - 1]["role"] if j > 0 else "none")
                jp = select("Probe", x[:ns], y[:ns])
                lam, _ = eb_lambda(x, y, cands[jp])
                # scope-limited parent: keep the parent only on action blocks that the selection data touched
                if jp > 0:
                    cnt = np.bincount((np.argmax(x[:ns].reshape(ns, 5, 3)[:, :, 0], axis=1)), minlength=5)
                    vc = cands[jp].copy()
                    for a in range(5):
                        if cnt[a] < 3:
                            vc[block(a)] = 0.
                    m[f"VerifiedProbe_{tag}"] = mse(centred(x, y, vc))
                else:
                    m[f"VerifiedProbe_{tag}"] = m[f"Probe_{tag}"]
                m[f"ProbeEB_{tag}"] = mse(centred(x, y, cands[jp], lam))
                ev = np.array([log_evidence(x, y, c, LAM) for c in cands])
                wts = np.exp(ev - ev.max()); wts /= wts.sum()
                m[f"BMA_{tag}"] = float(np.mean((np.clip(np.stack([P @ centred(x, y, c) for c in cands]).T @ wts, -1, 1) - P @ new) ** 2))
                jc = int(np.argmin([prequential(x, y, c, start=2) for c in cands]))
                m[f"ContinuousProbe_{tag}"] = mse(centred(x, y, cands[jc]))
                m[f"ContinuousProbe_{tag}_choice"] = bank[jc - 1]["role"] if jc > 0 else "none"
            # minimal parent-discriminating inquiry (true boundary). Total observations equal b.
            if b >= SEL_N + 4:
                c16 = [prequential(xn[:SEL_N], yn[:SEL_N], c, start=2) for c in cands]
                top = np.argsort(c16)[:2]
                Pz = features(PANEL)
                pa = [np.clip(Pz @ (np.zeros(D) if cands[j] is None else cands[j]), -1, 1) for j in top]
                gap = np.abs(pa[0] - pa[1]).reshape(5, 4).mean(axis=1)
                act = int(np.argmax(gap))
                rq, yq = st.rows(new, PRE_N + SEL_N, PRE_N + SEL_N + 4, policy=np.eye(5)[act])
                asked = bool(gap.max() > .05)
                xq = features(rq) if asked else xn[SEL_N:SEL_N + 4]
                yq = yq if asked else yn[SEL_N:SEL_N + 4]
                xi = np.vstack((xn[:SEL_N], xq, xn[SEL_N + 4:b])); yi = np.r_[yn[:SEL_N], yq, yn[SEL_N + 4:b]]
                ji = int(np.argmin([prequential(xi[:SEL_N + 4], yi[:SEL_N + 4], c, start=2) for c in cands]))
                m["InquiryProbe_true"] = mse(centred(xi, yi, cands[ji]))
                m["InquiryProbe_true_choice"] = bank[ji - 1]["role"] if ji > 0 else "none"
                m["InquiryProbe_true_asked"] = asked
                jq = int(np.argmin([prequential(xn[:SEL_N + 4], yn[:SEL_N + 4], c, start=2) for c in cands]))
                m["Probe20_true"] = mse(centred(xn[:b], yn[:b], cands[jq]))
                m["Probe20_true_choice"] = bank[jq - 1]["role"] if jq > 0 else "none"
            else:  # before the inquiry slot both arms equal the 16-row Probe choice
                m["InquiryProbe_true"] = m["Probe20_true"] = m["Probe_true"]
                m["InquiryProbe_true_choice"] = m["Probe20_true_choice"] = m["Probe_true_choice"]
                m["InquiryProbe_true_asked"] = False
            # replay / pooled comparators (true boundary)
            if true_parent is not None:
                k = rel_idx[0]
                _, sx, sy = fit_context(bank[k]["law"], ("src", root, problem, [j for j, (role, w) in enumerate(entries) if np.array_equal(w, bank[k]["law"])][0]))
                m["ReplayParent_true"] = mse(ridge(np.vstack((sx, xn[:b])), np.r_[sy, yn[:b]]))
            m["PooledPrior_true"] = mse(centred(xn[:b], yn[:b], np.mean(fits, axis=0)))
            # C2 functional intervention: remove the parent then restore the same frozen parent
            if true_parent is not None:
                restored = np.array(true_parent, copy=True)
                m["RemovedRestored_true"] = mse(centred(xn[:b], yn[:b], restored))
                assert m["RemovedRestored_true"] == m["TrueParent_true"]
            rows[b] = m
        res["problems"][problem] = {"alarm": alarm, "true_change": PRE_N, "oracle_role": bank[oracle - 1]["role"] if oracle > 0 else "none",
                                    "bank_roles": [e["role"] for e in bank], "bank_ids": [e["id"] for e in bank],
                                    "bank_available": [e["available"] for e in bank], "budgets": rows, "diagnostics": diag,
                                    "selection_cpu_ns": cpu, "parent_distance": float(dist)}
        for j, e in enumerate(bank):
            arrays[f"{problem}/bank{j}"] = e["fit"]
        arrays[f"{problem}/new_law"] = new
    ck = out / f"root_{root}.npz"
    np.savez_compressed(ck, **arrays)
    res["checkpoint"] = {"file": ck.name, "sha256": sha(ck.read_bytes())}
    dump(out / f"root_{root}.json", res)
    return root


if __name__ == "__main__":
    stage, run = sys.argv[1], sys.argv[2]
    rr = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(roots(stage))
    out = run_path(run, f"Phase A/B battery ({stage})", ["common_akt.py", "learn_akt.py", "world_akt.py", "battery_akt.py"])
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        done = list(ex.map(job, [stage] * len(rr), rr, [out] * len(rr)))
    dump(out / "completion.json", {"roots": done, "elapsed": time.perf_counter() - t})
