"""S3 knowledge-conditioned JEPA with CORE-DISCOVERED knowledge (pre-registered in HYPOTHESES_PREREGISTERED_F014O_S3.json).
Roots 988201-988260. Phase A: instrumented context (2 episodes) -> the Core forms a state cell (AR pole of the
instrumented cause). Phase B: NEW sensor mixing, no instrument, n_B in {1, 2, 4} episodes -> representation -> downstream
target that depends only on the passive cause. Linear and nonlinear mixing (nonlinear: closed-form quadratic lift; the
gradient path G-PR3-1 is registered, not run)."""
import numpy as np
from worlds_s3 import S3World, M_S
from lcn0.cells import Library
from lcn0 import kcjepa as KJ

ROOTS = list(range(988201, 988261)); NB = (1, 2, 4); L = 16


def fir(z, L):
    E, T = z.shape; P = np.zeros((E, T, L))
    for k in range(L):
        P[:, k:, k] = z[:, :T - k]
    return P


def design(F, Y):
    """y(t+1) on [1, y(t), FIR features at t]; F: (E, T+1, f)."""
    E, T1, f = F.shape; T = T1 - 1
    X = np.concatenate([np.ones((E, T, 1)), Y[:, :T, None], F[:, :T]], 2).reshape(E * T, -1); return X, Y[:, 1:].reshape(-1)


def ridge_gcv(X, y, lams=(1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5)):
    mu, sd = X.mean(0), X.std(0) + 1e-9; sd[0] = 1; mu[0] = 0; Xs = (X - mu) / sd; best = None
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False); uy = U.T @ y
    for lam in lams:
        d = s / (s ** 2 + lam); b = Vt.T @ (d * uy); r = y - Xs @ b; df = float(np.sum(s ** 2 / (s ** 2 + lam)))
        g = float(r @ r) / max((len(y) - df) ** 2, 1e-9)
        if best is None or g < best[0]:
            best = (g, b)
    return lambda Xn: ((Xn - mu) / sd) @ best[1]


def feats(kind, O, w=None):
    if kind == "raw":
        return np.concatenate([fir(O[:, :, i], L) for i in range(O.shape[2])], 2)
    if kind == "multi":                                  # several directions (w: d x k)
        return np.concatenate([fir(O @ w[:, i], L) for i in range(w.shape[1])], 2)
    z = O @ w; return fir(z, L)


def free_reps(O, A):
    """knowledge-free representation competitors the Core can form itself (no evaluator information)."""
    C = np.cov(O.reshape(-1, O.shape[2]).T); ev, V = np.linalg.eigh(C)
    return dict(raw=("raw", None), pca3=("multi", V[:, -3:]), passive=("z", KJ.passive_direction(O)), action_excess=("z", KJ.action_excess_direction(O, A, M_S)))


def cv_score(kind, w, O, Y):
    E = O.shape[0]
    if E >= 2:
        sp = [(slice(0, E // 2), slice(E // 2, E)), (slice(E // 2, E), slice(0, E // 2))]
        return float(sum(np.log(nmse(feats(kind, O[tr], w), Y[tr], feats(kind, O[te], w), Y[te])) for tr, te in sp))
    h = O.shape[1] // 2
    return float(np.log(nmse(feats(kind, O[:, :h + 1], w), Y[:, :h + 1], feats(kind, O[:, h:], w), Y[:, h:])))


def nmse(Ftr, Ytr, Fte, Yte):
    X, y = design(Ftr, Ytr); Xt, yt = design(Fte, Yte); f = ridge_gcv(X, y); return float(((f(Xt) - yt) ** 2).mean() / yt.var())


def r2(z, s):
    z = z.reshape(-1); s = s.reshape(-1); c = np.corrcoef(z, s)[0, 1]; return float(c ** 2)


def cv_prefers_z(O, Y, w):
    """function-level forward check (Core side): episode-split (or time-split) CV of the z model vs the raw-sensor model."""
    E = O.shape[0]
    if E >= 2:
        sp = [(slice(0, E // 2), slice(E // 2, E)), (slice(E // 2, E), slice(0, E // 2))]
        tot = 0.0
        for tr, te in sp:
            tot += np.log(nmse(feats("z", O[tr], w), Y[tr], feats("z", O[te], w), Y[te])) - np.log(nmse(feats("raw", O[tr]), Y[tr], feats("raw", O[te]), Y[te]))
        return tot < 0
    h = O.shape[1] // 2
    a = nmse(feats("z", O[:, :h + 1], w), Y[:, :h + 1], feats("z", O[:, h:], w), Y[:, h:]); b = nmse(feats("raw", O[:, :h + 1]), Y[:, :h + 1], feats("raw", O[:, h:]), Y[:, h:])
    return a < b


def one(world, nonlinear, nB, cell_p, tag, Ob, Ab, Sb, Yb, Ot, At, St, Yt):
    """representation arms for one context: returns per-arm R2(s1) and downstream NMSE."""
    out = {}
    lift = (lambda O: np.concatenate([O, O ** 2], 2)) if nonlinear else (lambda O: O)
    Ob2, Ot2 = lift(Ob), lift(Ot)
    fr = free_reps(Ob2, Ab); fcv = {k: cv_score(kd, w, Ob2, Yb) for k, (kd, w) in fr.items()}
    fbest = min(fcv.items(), key=lambda kv: kv[1])
    free_nmse = {k: nmse(feats(kd, Ob2, w), Yb, feats(kd, Ot2, w), Yt) for k, (kd, w) in fr.items()}
    out["free"] = dict(cv=fcv, nmse=free_nmse, chosen=fbest[0], chosen_nmse=free_nmse[fbest[0]])
    for arm, p in cell_p.items():
        lib = Library(); cid = lib.new_cell("pole", [p[0]], 0, how=arm); lib.commit(cid, 0, 0, [p[0]], np.array([[p[1]]]), ["state"], dict(ctx=0), own=True)
        res = KJ.kc_loop(Ob2, Ab, M_S, lib, cid)
        w_once, _ = KJ.kc_direction(Ob2, Ab, M_S, p[0])
        rec = dict(p_cell=p[0], p_hat=res["p_hat"], log_e=res["log_e"], fired=res["fired"])
        for v, w in (("once", w_once), ("loop", res.get("w"))):
            if w is None:
                rec[f"{v}_r2"] = None; rec[f"{v}_nmse"] = None; continue
            rec[f"{v}_r2"] = r2(Ot2 @ w, St[:, :, 1]); rec[f"{v}_nmse"] = nmse(feats("z", Ob2, w), Yb, feats("z", Ot2, w), Yt)
        # LCN policy: use the cell only if tension did not fire AND the function-level forward check (episode / time
        # split CV) prefers the cell's representation over the best knowledge-free representation
        cz = cv_score("z", res["w"], Ob2, Yb) if res.get("w") is not None else np.inf
        rec["cv_cell"] = cz; rec["cv_free_best"] = fbest[1]; rec["free_best"] = fbest[0]
        use = (not res["fired"]) and cz < fbest[1]
        rec["used"] = bool(use); rec["policy_nmse"] = rec["loop_nmse"] if use else free_nmse[fbest[0]]
        out[arm] = rec
    for name, w in (("passive", KJ.passive_direction(Ob2)), ("action_excess", KJ.action_excess_direction(Ob2, Ab, M_S))):
        out[name] = dict(r2=r2(Ot2 @ w, St[:, :, 1]), nmse=nmse(feats("z", Ob2, w), Yb, feats("z", Ot2, w), Yt))
    C = np.cov(Ob2.reshape(-1, Ob2.shape[2]).T); ev, V = np.linalg.eigh(C); w = V[:, -1]
    out["pca1"] = dict(r2=r2(Ot2 @ w, St[:, :, 1]), nmse=nmse(feats("z", Ob2, w), Yb, feats("z", Ot2, w), Yt))
    out["raw"] = dict(nmse=free_nmse["raw"])
    out["oracle_s1"] = dict(nmse=nmse(fir(Sb[:, :, 1], L), Yb, fir(St[:, :, 1], L), Yt))
    return out


def run(job):
    root = job["root"]; W = S3World(root); res = dict(id=job["id"], root=root, world=dict(poles=W.poles.tolist(), pk=W.pk, k=W.k), cond={})
    for nonlinear in (False, True):
        # phase A: instrumented context -> Core-discovered state cell
        OA, AA, SA, YA = W.collect(2, 1, 0, instrumented=True, nonlinear=nonlinear)
        lib = Library(); cid, p_core, J_core = KJ.form_state_cell(lib, OA[:, :, 0], 0)
        p1, p2 = W.poles[1], W.poles[2]
        cell_p = dict(kc_core=(p_core, J_core), kc_oracle=(p1, 1e6), kc_wrong_competitor=(p2, J_core), kc_wrong_mid=((p1 + p2) / 2, J_core),
                      kc_wrong_off=(min(p_core + 0.15, 0.97), J_core))
        cres = dict(p_core=p_core, J_core=J_core, n={})
        Ot, At, St, Yt = W.collect(16, 2, 1, nonlinear=nonlinear)
        for nB in NB:
            Ob, Ab, Sb, Yb = W.collect(nB, 2, 0, nonlinear=nonlinear)
            cres["n"][str(nB)] = one(W, nonlinear, nB, cell_p, "", Ob, Ab, Sb, Yb, Ot, At, St, Yt)
        # lineage drift: 6 successive contexts (new mixing each), initial cell errors; strict lineage vs circular evidence
        drift = {}
        for e0 in (0.03, 0.08):
            for strict in (True, False):
                lib = Library(); p0 = float(np.clip(p1 + e0, 0, 0.97)); cid = lib.new_cell("pole", [p0], 0, how="drift")
                lib.commit(cid, 0, 0, [p0], np.array([[J_core]]), ["state"], dict(ctx=0), own=True); traj = []
                for k in range(6):
                    Ok, Ak, Sk, Yk = W.collect(2, 10 + k, 0, nonlinear=nonlinear); Ok2 = np.concatenate([Ok, Ok ** 2], 2) if nonlinear else Ok
                    r_ = KJ.kc_loop(Ok2, Ak, M_S, lib, cid, lineage_strict=strict)
                    pc = float(lib.cells[cid]["branches"][0]["mu"][0])
                    traj.append(dict(p_cell=pc, err=abs(pc - p1), fired=r_["fired"], r2=r2(Ok2 @ r_["w"], Sk[:, :, 1]) if r_.get("w") is not None else None))
                drift[f"e0={e0} strict={strict}"] = traj
        cres["drift"] = drift
        res["cond"]["nonlinear" if nonlinear else "linear"] = cres
    res["provenance"] = dict(world="EVALUATOR (worlds_s3)", knowledge="CORE_GENERATED state cells (phase A instrument)", controls="wrong cells: experimenter")
    return res


def jobs():
    return [dict(id=f"s3_{r}", root=r, arm="s3", cap_s=120) for r in ROOTS]
