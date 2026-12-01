"""G-PR3-1 learner-cell JEPA on nonlinear S3 sensor worlds (registered gradient path). Pre-registration:
registry_f015o/HYPOTHESES_PREREGISTERED_F015O_G1.json (v2; v1 superseded before any reported root ran, design log
D-07..D-10). Roots 988901-988912.

Loop per root (Core decisions use observations, actions and observed targets only; latents only in eval_*):
 phase A  instrumented context (2 episodes): experience -> knowledge: state cell C1 (AR pole of the instrumented cause)
          and function cell F1 (y <- leak_q(cause)), both CORE_GENERATED.
 round 1  new nonlinear mixing, 16 episodes (o, a, y observed): knowledge -> representation (arms below), W = 1, and
          W = 16 (registered window) for S_core / SF_core / none.
          Core checks: cross-cell agreement of the state fibre and the function fibre; function-level relaxation
          selection on 4 held-out labelled episodes (M0 / Mfunc / Mcell / Mboth / Mfree); selective revision (cell pole
          and/or function q replaced, SAME encoder continues 1000 steps).
          representation -> new knowledge: latent VAR eigen-cells (C2, HOLD) of the SF_core representation.
          new function y2 (never seen): few-shot (n = 1, 4) downstream learning on each representation.
 round 2  another mixing, only 4 episodes: none / K1 / K1+C2 / K1+C2random / oracle / K1rev (revised knowledge of the
          wrong-state arm, validated on independent experience)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from worlds_g1 import G1World, M_S  # noqa: E402  (EVALUATOR_ONLY)
from lcn0.kcjepa import ar1, kc_direction  # noqa: E402
from lcn0.cells import hedge, gauss_logpdf  # noqa: E402
from lcn1 import funcs as FC  # noqa: E402
from lcn1.nkc import Model  # noqa: E402
import budget15 as B  # noqa: E402

ROOTS = list(range(988901, 988913)); DEV_ROOTS = [990101, 990102]
S1, S2, R2STEPS = 2000, 1000, 1500


# ------------------------------------------------------------------ evaluator-only metrics
def corr2(a, b):
    c = np.corrcoef(np.asarray(a).reshape(-1), np.asarray(b).reshape(-1))[0, 1]; return float(c ** 2) if np.isfinite(c) else 0.0


def probe_r2(Z, S):
    E = Z.shape[0]; h = E // 2; F = lambda Z_: np.concatenate([np.ones(Z_.shape[:2] + (1,)), Z_, Z_ ** 2], 2).reshape(-1, 1 + 2 * Z_.shape[2])
    out = []
    for i in range(S.shape[2]):
        b = np.linalg.lstsq(F(Z[:h]), S[:h, :, i].reshape(-1), rcond=None)[0]; y = S[h:, :, i].reshape(-1)
        out.append(float(1 - ((y - F(Z[h:]) @ b) ** 2).mean() / y.var()))
    return out


def quad(O):
    i, j = np.triu_indices(O.shape[2]); return np.concatenate([O, O[:, :, i] * O[:, :, j]], 2)


# ------------------------------------------------------------------ Core-side
def fibres(Z_U, A_U, Y_U, state, fq):
    """fibre directions of the Core's knowledge inside a representation (closed form on the context's episodes)."""
    out = {}
    if state is not None:
        out["state"] = kc_direction(Z_U, A_U, M_S, state)[0]
    if fq is not None:
        out["func"] = FC.f_direction(Z_U, Y_U, fq)
    return out


def downstream_y2(reps, OL, Y2L, OT, Y2T, ny):
    """few-shot learning of the NEW function y2: candidates = FIR on each 1-d fibre / on the full representation / on
    lifted raw sensors; the Core chooses by forward CV on the ny labelled episodes."""
    cand = {}
    for name, (ZL, ZT, kind) in reps.items():
        cand[name] = (kind, ZL[:ny], ZT)
    cand["FIR_raw"] = ("FIRraw", OL[:ny], OT)
    feat = lambda kind, X: FC.feats_of(kind, X) if kind != "FIRraw" else FC.feats_of("FIRraw", None, O=X)
    cv = {n: FC.cv_loss(k if k != "FIRraw" else "FIRraw", feat(k, XL), Y2L[:ny]) for n, (k, XL, XT) in cand.items()}
    te = {n: FC.nmse(k, feat(k, XL), Y2L[:ny], feat(k, XT), Y2T) for n, (k, XL, XT) in cand.items()}
    ch = min(cv, key=cv.get); return dict(cv=cv, test=te, choice=ch, chosen_nmse=te[ch])


def analyse(md, ctx, p_fibre, q_fibre, relax_p=None):
    """encode; fibres of the Core's knowledge (state pole p_fibre, function q_fibre; closed form on the context's
    episodes); evaluator metrics; Core checks (cross-cell agreement, representation-side tension, function-level
    relaxation selection with F1(q_fibre) on held-out labelled episodes) when relax_p is given.
    ctx = (OU, AU, SU, YU, Y2U, OL, AL, SL, YL, Y2L, OT, AT, ST, YT, Y2T)."""
    OU, AU, SU, YU, Y2U, OL, AL, SL, YL, Y2L, OT, AT, ST, YT, Y2T = ctx
    ZU, ZL, ZT = md.encode(OU), md.encode(OL), md.encode(OT)
    fb = fibres(ZU, AU, YU, p_fibre, q_fibre); ev = {}
    for k, w in fb.items():
        ev[f"r2_{k}_sources"] = [corr2(ZT @ w, ST[:, :, i]) for i in range(ST.shape[2])]
    ev["r2_s1_bestdim"] = max(corr2(ZT[:, :, i], ST[:, :, 1]) for i in range(ZT.shape[2]))
    ev["probe_r2"] = probe_r2(ZT, ST)
    reps = {f"FIR_{k}": (ZL @ w, ZT @ w, "FIR1") for k, w in fb.items()}; reps["FIR_z"] = (ZL, ZT, "FIRz")
    ev["y2"] = {str(ny): downstream_y2(reps, OL, Y2L, OT, Y2T, ny) for ny in (1, 4)}
    core = {}
    if "state" in fb and "func" in fb:
        core["agreement"] = corr2(ZU @ fb["state"], ZU @ fb["func"])          # Core-side: same data, no latents
    if relax_p is not None:
        zs = ZU @ fb["state"]; ph, Jh = ar1(zs); v = 1.0 / Jh + 1e-4
        le = float(hedge(gauss_logpdf([ph], [relax_p], [[v + 0.05 ** 2]]) - gauss_logpdf([ph], [relax_p], [[v]])))
        core["repr_tension"] = dict(p_hat=float(ph), log_e=le, fired=bool(le >= np.log(100)))
        for ny in (4, 1):
            core[f"relax_n{ny}"] = FC.relaxation_select(ZL[:ny] @ fb["state"], ZL[:ny], ZU, AU, M_S, YL[:ny], q_fibre)
    return dict(eval=ev, core=core), ZU


def gsum(md):
    lg = md.log; out = dict(steps=md.steps, k_calls=md.k_calls, f_calls=md.f_calls, n_log=len(lg), final={k: v for k, v in lg[-1].items()})
    for c in ("K", "F"):
        g = [r[f"gnorm_{c}"] for r in lg if f"gnorm_{c}" in r]
        if g:
            out[f"gnorm_{c}_min"] = float(min(g)); out[f"gnorm_{c}_med"] = float(np.median(g))
    out["gnorm_pred_med"] = float(np.median([r["gnorm_pred"] for r in lg])); return out


def make(ctx, state_cells, fq, W, seed, fibre="eig", shape=0.0, action=False, skku=None):
    OU, AU, YU = ctx[0], ctx[1], ctx[3]
    cells = [dict(c) for c in state_cells]
    if shape and skku:
        cells[0].update(skew=skku[0], kurt=skku[1])
    md = Model(OU, AU, M_S, cells, W=W, seed=seed, fibre=fibre, shape=shape, action_excess=action, fcell=dict(q=fq) if fq is not None else None, Y=YU)
    md.train(S1 if seed % 10 != 3 else R2STEPS, check=B.check); return md


def run(job):
    root = job["root"]; Wd = G1World(root); r = np.random.default_rng([root, 151, 0])
    res = dict(id=job["id"], root=root, world=dict(poles=Wd.poles.tolist(), pk=Wd.pk, k=Wd.k, pk2=Wd.pk2, k2=Wd.k2))
    OA, AA, SA, YA, _ = Wd.collect2(2, 1, 0, instrumented=True)
    x = OA[:, :, 0]; p_core, J_core = ar1(x); F1 = FC.fit_function_cell(x, YA); q = F1["q"]
    xs = (x - x.mean()) / x.std(); skku = (float((xs ** 3).mean()), float((xs ** 4).mean()))
    res["phaseA"] = dict(p_core=p_core, J_core=J_core, q=q, q_J=F1["J"], skew=skku[0], kurt=skku[1])
    p1, p2, pk = float(Wd.poles[1]), float(Wd.poles[2]), float(Wd.pk)

    def ctx_data(cs, nU):
        U = Wd.collect2(nU, cs, 0); L = Wd.collect2(4, cs, 2); T = Wd.collect2(16, cs, 1)
        return (*U, *L, *T)
    c1 = ctx_data(2, 16)
    res["oracle_y2"] = {str(ny): FC.nmse("FIR1", FC.fir(c1[7][:ny, :, 1]), c1[9][:ny], FC.fir(c1[12][:, :, 1]), c1[14]) for ny in (1, 4)}
    # closed-form direct baseline with the same knowledge: F1 direction on quadratic-lifted raw sensors
    wq = FC.f_direction(quad(c1[0]), c1[3], q); res["direct_quadF"] = dict(r2_s1=corr2(quad(c1[10]) @ wq, c1[12][:, :, 1]),
        y2={str(ny): FC.nmse("FIR1", FC.fir(quad(c1[5])[:ny] @ wq), c1[9][:ny], FC.fir(quad(c1[10]) @ wq), c1[14]) for ny in (1, 4)})
    q_wrong = float(np.clip(q - 0.3, 0.2, 0.95)); p_rand, q_rand = float(r.uniform(0.3, 0.97)), float(r.uniform(0.2, 0.95))
    arms = {  # name: (state pole or None, function q or None, W, fibre, shape, action)
        "none": (None, None, 1, "eig", 0, False), "action": (None, None, 1, "eig", 0, True),
        "S_core_coord": (p_core, None, 1, "coord", 0, False), "S_core": (p_core, None, 1, "eig", 0, False),
        "S_core_shape": (p_core, None, 1, "eig", 1.0, False), "F_core": (None, q, 1, "eig", 0, False),
        "SF_core": (p_core, q, 1, "eig", 0, False), "SF_oracle": (p1, pk, 1, "eig", 0, False),
        "SF_wrong_state": (p2, q, 1, "eig", 0, False), "SF_wrong_func": (p_core, q_wrong, 1, "eig", 0, False),
        "SF_random": (p_rand, q_rand, 1, "eig", 0, False),
        "W16_none": (None, None, 16, "eig", 0, False), "W16_S_core": (p_core, None, 16, "eig", 0, False), "W16_SF_core": (p_core, q, 16, "eig", 0, False)}
    R1 = {}; B.STATE["root"] = root; zs_core = None
    for arm, (ps, fq, W, fib, sh, act) in arms.items():
        md = make(c1, [dict(p=ps)] if ps is not None else [], fq, W, root * 10 + (1 if W == 1 else 6), fibre=fib, shape=sh, action=act, skku=skku)
        # Core uses its OWN knowledge to read fibres; passive arms are read with the Core's knowledge post hoc (closed form)
        p_fib = ps if ps is not None else (p_core if fq is None else None)        # passive arms: post hoc closed-form read
        q_fib = fq if fq is not None else q                                       # the Core always holds F1
        rec, ZU = analyse(md, c1, p_fib, q_fib, relax_p=ps)
        if fib == "coord":
            rec["coord_r2_sources"] = [corr2(md.encode(c1[10])[:, :, 0], c1[12][:, :, i]) for i in range(5)]
        rec.update(p=ps, q=fq, grad=gsum(md))
        rl = rec["core"].get("relax_n4")
        if W == 1 and fib == "eig" and rl and rl["fired"] and not rl["abstain"] and rl["choice"] in ("Mcell", "Mfunc", "Mboth"):
            pn = {"Mcell": rl["p_star"], "Mboth": rl["p_star_both"]}.get(rl["choice"], ps)
            qn = {"Mfunc": rl["q_refit"], "Mboth": rl["q_star_both"]}.get(rl["choice"], fq if fq is not None else q)
            md.set_cells([dict(p=pn)], fcell=dict(q=qn) if fq is not None else None); md.train(S2, check=B.check)
            rec2, _ = analyse(md, c1, pn, qn, relax_p=pn)
            rec["revision"] = dict(p_new=pn, q_new=qn, grad=gsum(md), **rec2)
        if arm == "SF_core":
            zs_core = ZU @ kc_direction(ZU, c1[1], M_S, p_core)[0]
            lc = FC.latent_cells(ZU, c1[1], M_S, exclude=zs_core, p_known=[p_core])
            for c in lc:
                c["eval_r2_sources"] = [corr2(ZU @ np.array(c["w"]), c1[2][:, :, i]) for i in range(5)]
            res["latent_cells"] = lc
        R1[arm] = rec; B.STATE["done"] = list(R1)
    res["round1"] = R1
    # ---- round 2: another mixing, only 4 episodes
    c2 = ctx_data(3, 4); lc = res.get("latent_cells") or []
    new = dict(p=lc[0]["pole"], action=lc[0]["action"]) if lc else None
    rv = R1["SF_wrong_state"].get("revision"); p_rev = rv["p_new"] if rv else p2; q_rev = rv["q_new"] if rv else q
    arms2 = dict(none=([], None), K1=([dict(p=p_core)], q), K1rev=([dict(p=p_rev)], q_rev), oracle=([dict(p=p1), dict(p=p2)], pk))
    if new:
        arms2["K1C2"] = ([dict(p=p_core), new], q); arms2["K1C2rand"] = ([dict(p=p_core), dict(p=float(r.uniform(0.3, 0.97)), action=new["action"])], q)
    R2 = {}
    for arm, (cells, fq) in arms2.items():
        md = make(c2, cells, fq, 1, root * 10 + 3)
        rec, ZU = analyse(md, c2, cells[0]["p"] if cells else p_core, fq if fq is not None else q, relax_p=cells[0]["p"] if cells else None)
        if len(cells) > 1:
            w2 = kc_direction(ZU, c2[1], M_S, cells[1]["p"])[0]; ZT = md.encode(c2[10])
            rec["eval"]["r2_cell2_sources"] = [corr2(ZT @ w2, c2[12][:, :, i]) for i in range(5)]
        rec.update(cells=cells, q=fq, grad=gsum(md)); R2[arm] = rec; B.STATE["done2"] = list(R2)
    res["round2"] = R2; res["p_rev"] = p_rev; res["q_rev"] = q_rev; res["new_cell"] = new
    res["provenance"] = dict(world="EVALUATOR (worlds_g1 = worlds_s3 nonlinear + new function y2)", knowledge="CORE_GENERATED (phase A cells, revisions, latent cells)",
                             controls="wrong cells: CORRUPTED_CONTROL; random: RANDOM_CONTROL; oracle: EVALUATOR upper bound")
    return res


def jobs():
    return [dict(id=f"g1_{r}", root=r, cap_s=2400) for r in ROOTS]
