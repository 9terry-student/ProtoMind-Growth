"""Phases C4/D/G: one operational life per root. Knowledge forms naturally (a context's own fitted model
is stored when the Core detects the next change), new contexts retrieve a parent autonomously, learn from
it, and the learned child is stored for later reuse. A hidden chain L1 -> L2 -> L3 -> L4 -> L5 (each a
local change of the previous law) is interleaved with unrelated contexts and recurrences.
Usage: python life_akt.py <stage> <run> [roots]"""
from concurrent.futures import ProcessPoolExecutor
import sys
import time

from common_akt import STUDY, dump, roots, run_path, seed, sha
import numpy as np

from core_mdi import WindowDirect, features, ridge
from world_akt import D, Laws, PANEL, Stream, block
from learn_akt import centred, log_evidence, prequential, LAM

CTX = 160
POLICIES = ("NoParent", "Probe", "Similarity", "BMA", "FixedFirst", "FlatBank", "Flat", "OracleParent", "WindowDirect")
TARGET_OWN = .0045      # operational target on the Core's own prequential squared error (last 16 rows)
TARGET_PANEL = .004     # evaluator check of the operational stop


def schedule(laws, g):
    L1 = laws.member(0, [(1, .25)])
    L2 = L1.copy(); L2[3 * 2] += -.30                # common action 2
    L3 = L2.copy(); L3[3 * 4] += .30                 # rare action 4
    L4 = L3.copy(); L4[3 * 0] += -.25                # common action 0
    L5 = L4.copy(); L5[3 * 4 + 1] += .20             # rare action slope
    U = [laws.member(f, [(int(g.integers(5)), float(g.choice([-.3, .3])))]) for f in (1, 2, 3)]
    seq = [("U1", U[0]), ("L1", L1), ("U2", U[1]), ("L2", L2), ("U3", U[2]), ("L3", L3),
           ("L1r", L1), ("L4", L4), ("U2r", U[1]), ("L5", L5)]
    parent_of = {"L2": "L1", "L3": "L2", "L4": "L3", "L5": "L4", "L1r": "L1", "U2r": "U2"}
    return seq, parent_of


class Life:
    def __init__(self, policy):
        self.policy = policy
        self.bank = []           # list of dicts: fit, available, label(evaluator only)
        self.ctx_start = 0
        self.parent = None
        self.selected = False
        self.S = 0.; self.last_zero = 0
        self.solves = 0
        self.cpu = {"detect": 0, "retrieve": 0, "learn": 0, "store": 0}
        self.events = []
        self.frozen_bank = None

    def model(self, X, Y, t):
        x, y = X[self.ctx_start:t], Y[self.ctx_start:t]
        self.solves += 1
        return centred(x, y, self.parent)

    def retrieve(self, X, Y, t):
        x, y = X[self.ctx_start:t], Y[self.ctx_start:t]
        bank = self.bank if self.policy != "FixedFirst" else (self.frozen_bank or [])
        cands = [None] + [b["fit"] for b in bank]
        if self.policy in ("Probe", "FixedFirst", "FlatBank"):
            sc = [prequential(x, y, c, start=2) for c in cands]
            self.solves += len(cands) * len(y)
            j = int(np.argmin(sc))
        elif self.policy == "Similarity":
            z = centred(x, y, None)
            sc = [np.inf] + [np.linalg.norm(c - z) for c in cands[1:]]
            self.solves += 1
            j = int(np.argmin(sc)) if len(cands) > 1 else 0
        elif self.policy == "Flat":
            return None
        else:
            j = 0
        return j, cands[j], (bank[j - 1]["label"] if j > 0 else "none")


def run(policy, laws, seq, parent_of, root, boundary="auto"):
    n = CTX * len(seq)
    st = Stream(("akt-life", root), n)
    rows_all, Y = [], []
    for i, (_, w) in enumerate(seq):
        r, y = st.rows(w, i * CTX, (i + 1) * CTX)
        rows_all.append(r); Y.append(y)
    X = features(np.vstack(rows_all)); Y = np.concatenate(Y)
    truth = {i: w for i, (_, w) in enumerate(seq)}
    P = features(PANEL)
    life = Life(policy)
    wd = WindowDirect(D) if policy == "WindowDirect" else None
    ctx_true = lambda t: t // CTX
    rec = {i: {"label": seq[i][0], "panel": [], "own_stop": None, "panel_at_stop": None, "parent_label": None,
               "detected_at": None} for i in range(len(seq))}
    prequential_err = []
    s2 = .004
    t = 0
    tick_all = time.process_time_ns()
    while t < n:
        if wd is not None:
            tk = time.process_time_ns()
            if t:
                wd.observe(X[t - 8:t], Y[t - 8:t], X[:t], Y[:t])
            pw = wd.predict(P)
            pr = wd.predict(X[t:t + 8])
            life.cpu["learn"] += time.process_time_ns() - tk
            kk = ctx_true(t)
            rec[kk]["panel"].append(float(np.mean((pw - P @ truth[kk]) ** 2)))
            prequential_err.extend(((Y[t:t + 8] - pr) ** 2).tolist())
            if rec[kk]["own_stop"] is None and t + 8 - kk * CTX >= 16 and np.mean(prequential_err[-16:]) <= TARGET_OWN:
                rec[kk]["own_stop"] = t + 8 - kk * CTX
                rec[kk]["panel_at_stop"] = rec[kk]["panel"][-1]
            t += 8
            continue
        tk = time.process_time_ns()
        if policy == "Flat":       # non-modular: prior centre = ridge on all past data before this context
            life.parent = ridge(X[:life.ctx_start], Y[:life.ctx_start]) if life.ctx_start else None
        if policy == "OracleParent" and not life.selected and t - life.ctx_start >= 1:
            k = ctx_true(t); lab = parent_of.get(seq[k][0])
            match = [b for b in life.bank if b["label"] == lab]
            life.parent = match[-1]["fit"] if match else None
            life.selected = True
        w = life.model(X, Y, t) if t > life.ctx_start else (life.parent if life.parent is not None else np.zeros(D))
        life.cpu["learn"] += time.process_time_ns() - tk
        k = ctx_true(t)
        rec[k]["panel"].append(float(np.mean((np.clip(P @ w, -1, 1) - P @ truth[k]) ** 2)))
        # predict the next packet before seeing it (prequential), then detect
        xb, yb = X[t:t + 8], Y[t:t + 8]
        r = yb - np.clip(xb @ w, -1, 1)
        prequential_err.extend((r ** 2).tolist())
        tk = time.process_time_ns()
        nctx = t - life.ctx_start
        true_cut = boundary == "true" and (t + 8) % CTX == 0 and t + 8 < n
        if boundary == "true":
            life.S = 25. if true_cut else 0.
            life.last_zero = t + 8
        elif nctx >= 32:
            # noise scale of the current context: residual sum of squares over (n - effective df)
            xc, yc = X[life.ctx_start:t], Y[life.ctx_start:t]
            A = xc.T @ xc
            dfe = float(np.trace(np.linalg.solve(A + LAM * np.eye(D), A)))
            rss = float(np.sum((yc - xc @ w) ** 2))
            s2 = max(.0025, rss / max(1., len(yc) - dfe))
            for ri in r:
                life.S = max(0., life.S + ri * ri / s2 - 3.)
                if life.S == 0.:
                    life.last_zero = t + 1
        if life.S >= 25.:
                cut = (t + 8) if boundary == "true" else max(life.last_zero, life.ctx_start + 24)
                # store the finished context's knowledge (natural, possibly inherited from its parent)
                ts = time.process_time_ns()
                xs, ys = X[life.ctx_start:cut], Y[life.ctx_start:cut]
                fit = centred(xs, ys, None) if policy == "FlatBank" else centred(xs, ys, life.parent)
                lab = seq[ctx_true(max(cut - 1, life.ctx_start))][0]   # evaluator-only label
                life.bank.append({"fit": fit, "available": t + 8, "label": lab})
                if policy == "FixedFirst" and life.frozen_bank is None and len(life.bank) >= 2:
                    life.frozen_bank = list(life.bank)
                life.cpu["store"] += time.process_time_ns() - ts
                life.events.append({"alarm": t + 8, "cut": cut, "stored": lab})
                rec[ctx_true(min(cut, n - 1))]["detected_at"] = t + 8
                life.ctx_start, life.parent, life.selected, life.S = cut, None, False, 0.
        life.cpu["detect"] += time.process_time_ns() - tk
        # retrieval after 16 rows of a new context
        if not life.selected and policy not in ("Flat", "OracleParent") and t + 8 - life.ctx_start >= 16 and life.ctx_start > 0:
            tk = time.process_time_ns()
            if policy == "BMA":
                pass
            else:
                out = life.retrieve(X, Y, t + 8)
                if out is not None:
                    j, c, lab = out
                    life.parent = c
                    rec[ctx_true(t)]["parent_label"] = lab
            life.selected = True
            life.cpu["retrieve"] += time.process_time_ns() - tk
        if policy == "BMA" and life.ctx_start > 0 and t + 8 - life.ctx_start >= 16:
            tk = time.process_time_ns()
            x, y = X[life.ctx_start:t + 8], Y[life.ctx_start:t + 8]
            cands = [None] + [b["fit"] for b in life.bank]
            ev = np.array([log_evidence(x, y, c, LAM) for c in cands])
            wts = np.exp(ev - ev.max()); wts /= wts.sum()
            life.parent = sum(wi * (np.zeros(D) if c is None else c) for wi, c in zip(wts, cands))
            life.solves += len(cands)
            life.cpu["retrieve"] += time.process_time_ns() - tk
        # operational target: own prequential error over the last 16 rows of this context
        kk = ctx_true(t)
        if rec[kk]["own_stop"] is None and t + 8 - kk * CTX >= 16:
            last = prequential_err[-16:]
            if np.mean(last) <= TARGET_OWN:
                rec[kk]["own_stop"] = t + 8 - kk * CTX
                rec[kk]["panel_at_stop"] = rec[kk]["panel"][-1]
        t += 8
    total = time.process_time_ns() - tick_all
    for k in rec:
        p = rec[k]["panel"]
        rec[k]["panel_mean"] = float(np.mean(p))
        rec[k]["panel_first64"] = float(np.mean(p[:8]))
        rec[k]["panel_to_target"] = next((8 * i for i, v in enumerate(p) if v <= TARGET_PANEL), None)
    return {"policy": policy, "contexts": rec, "events": life.events, "cpu_ns": life.cpu, "cpu_total_ns": total,
            "solves": life.solves, "bank_size": len(life.bank)}


def job(stage, root, out):
    laws = Laws(root, tag="akt-laws-life")
    g = np.random.default_rng(seed("akt-life-schedule", root))
    seq, parent_of = schedule(laws, g)
    assert all(laws.check(w) for _, w in seq)
    res = {"root": root, "stage": stage, "schedule": [s for s, _ in seq], "parent_of": parent_of, "policies": {}, "policies_true": {}}
    for pol in POLICIES:
        res["policies"][pol] = run(pol, laws, seq, parent_of, root)
        if pol != "WindowDirect":   # evaluator-provided true boundaries (OracleBoundary condition)
            res["policies_true"][pol] = run(pol, laws, seq, parent_of, root, "true")
    arrays = {f"law_{i}": w for i, (_, w) in enumerate(seq)}
    ck = out / f"root_{root}.npz"
    np.savez_compressed(ck, **arrays)
    res["checkpoint"] = {"file": ck.name, "sha256": sha(ck.read_bytes())}
    dump(out / f"root_{root}.json", res)
    return root


if __name__ == "__main__":
    stage, run_id = sys.argv[1], sys.argv[2]
    rr = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(roots(stage))
    out = run_path(run_id, f"Phase C4/D/G natural life ({stage})", ["common_akt.py", "learn_akt.py", "world_akt.py", "life_akt.py"])
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        done = list(ex.map(job, [stage] * len(rr), rr, [out] * len(rr)))
    dump(out / "completion.json", {"roots": done, "elapsed": time.perf_counter() - t})
