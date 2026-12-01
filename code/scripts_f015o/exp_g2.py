"""G-PR3-2 neural learner cells + FLM (registered gradient path; pre-registration HYPOTHESES_PREREGISTERED_F015O_G2.json).
Roots 988921-988930. Parent learners (f4, f4c, senders) see 16 episodes (D-11); f5 / f6: 4 episodes; era 3: n = 1.
Eras (worlds_g2): 0 closed-form functions -> closed-form cells; 1 f4 = K + EV (bilinear event) ->
structural residual -> NEURAL cell spawned (HOLD), f4c (no event) = spawn control; senders of other content (EV lag 6 =
contaminated, PROD = different content) are trained the same way; 2 f5 = EV + R: counterfactual forward credit
(promotion), composition; f6 = EV' (threshold 0.8): tension + specialised child; 3 few-shot (n = 1) f7, f8: receivers
with different heads exchange with the cell only through FLM (or FKP / frozen reuse / nothing)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from worlds_g2 import G2World  # noqa: E402  (EVALUATOR_ONLY)
from lcn1 import ncell as N  # noqa: E402
import budget15 as B  # noqa: E402

ROOTS = list(range(988921, 988931)); DEV_ROOTS = [990901]
STEPS_CELL, STEPS_HEAD = 2000, 1000


def corr2(a, b):
    c = np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]; return float(c ** 2) if np.isfinite(c) else 0.0


def cv_add(X, y, feats, cell):
    """counterfactual forward credit: episode-split CV log ratio of [closed form + frozen cell] vs [closed form]."""
    E = X.shape[0]; tot = 0.0
    for tr, te in ((slice(0, E // 2), slice(E // 2, E)), (slice(E // 2, E), slice(0, E // 2))):
        a = N.Receiver(0, head=None, frozen=[cell]).fit(X[tr], y[tr], feats).nmse(X[te], y[te])
        b = N.Receiver(0, head=None).fit(X[tr], y[tr], feats).nmse(X[te], y[te]); tot += np.log(a / b)
    return float(tot)


def make_cell(W, fname, lib, seed, name, E=16):
    X, A, y = W.data(fname, E, 0); feats = N.closed_form_search(X, y, lib); r = N.residual(X, y, feats); Xw = N.windows(X)
    gain = N.rf_cv_gain(Xw, r, seed=seed)
    cell = N.NeuralCell(seed, lineage={(fname, 0, e) for e in range(E)}, name=name).train(Xw, r, STEPS_CELL)
    Xh, Ah, yh = W.data(fname, 4, 2); rh = N.residual(Xh, yh, feats); cb, ca = cell.calibrate(N.windows(Xh), rh)
    Xt, At, yt = W.data(fname, 8, 1); Xwt = N.windows(Xt)
    ev = corr2(cell.predict(Xwt[:, :-1].reshape(-1, 24))[0], W.mech("EV", Xt)[:, :-1])          # EVALUATOR: content of the cell
    return cell, dict(feats=[(t, v, s, i) for t, v, s, i in feats], rf_gain=gain, spawn=bool(gain < -np.log(1.1)), coverage_before=cb, coverage_after=ca,
                      kappa=cell.kappa, r2_with_EV=ev, steps=cell.steps)


def run(job):
    root = job["root"]; W = G2World(root); out = dict(id=job["id"], root=root); lib = []
    # ---- era 0: closed-form cells
    e0 = {}
    for f in ("f1", "f2", "f3"):
        X, A, y = W.data(f, 4, 0); feats = N.closed_form_search(X, y, lib)
        for t, v, s, i in feats:
            if i is None:
                lib.append((t, v))
        r = N.residual(X, y, feats); Xt, At, yt = W.data(f, 8, 1)
        e0[f] = dict(feats=feats, rf_gain=N.rf_cv_gain(N.windows(X), r, seed=root), nmse=N.Receiver(0, head=None).fit(X, y, feats).nmse(Xt, yt))
    out["era0"] = e0; out["lib0"] = lib[:]
    # ---- era 1: structural residual -> neural cell; control function; senders of other content
    cell, c_rec = make_cell(W, "f4", lib, root * 10 + 1, "EVcell")
    X, A, y = W.data("f4c", 16, 0); fc = N.closed_form_search(X, y, lib); gc = N.rf_cv_gain(N.windows(X), N.residual(X, y, fc), seed=root)
    contam, k_rec = make_cell(W, "sender_contam", lib, root * 10 + 2, "contam")
    prod, p_rec = make_cell(W, "sender_prod", lib, root * 10 + 3, "prod")
    out["era1"] = dict(cell=c_rec, control=dict(feats=fc, rf_gain=gc, spawn=bool(gc < -np.log(1.1))), contam=k_rec, prod=p_rec); B.check()
    # ---- era 2: promotion by counterfactual credit, composition, specialisation
    X, A, y = W.data("f5", 4, 0); Xt, At, yt = W.data("f5", 8, 1); f5 = N.closed_form_search(X, y, lib)
    credit = {nm: cv_add(X, y, f5, c) for nm, c in (("cell", cell), ("contam", contam), ("prod", prod))}
    promoted = {nm: bool(v < -np.log(1.1)) for nm, v in credit.items()}
    comp = dict(cf_only=N.Receiver(0, head=None).fit(X, y, f5).nmse(Xt, yt), composition=N.Receiver(0, head=None, frozen=[cell]).fit(X, y, f5).nmse(Xt, yt),
                neural_only=N.Receiver(root, head=(32, 32)).fit(X, y, [], steps=STEPS_HEAD).nmse(Xt, yt),
                cf_plus_fresh_head=N.Receiver(root, head=(16,)).fit(X, y, f5, steps=STEPS_HEAD).nmse(Xt, yt))
    probes_all = N.windows(W.data("f4", 16, 3)[0])[:, :-1].reshape(-1, 24)                       # sender-side probe support (1024)
    probes = probes_all[np.random.default_rng([root, 931]).choice(len(probes_all), 128, replace=False)]; msg128 = cell.message(probes)
    X6, A6, y6 = W.data("f6", 4, 0); Xt6, At6, yt6 = W.data("f6", 8, 1); f6 = N.closed_form_search(X6, y6, lib)
    fresh6 = N.Receiver(root, head=(16,)).fit(X6, y6, f6, steps=STEPS_HEAD)
    own = fresh6.head(N.torch.tensor(probes, dtype=N.torch.float32)).detach().double().numpy() * float(fresh6.a.detach())
    le6, c6 = N.tension_output(own, np.full(len(own), float(np.var(own)) * 0.05 + 1e-4), msg128)
    r6 = N.residual(X6, y6, f6); child = N.NeuralCell(root * 10 + 4, lineage=cell.lineage | {("f6", 0, e) for e in range(4)}, name="EVchild")
    child.net.load_state_dict(cell.net.state_dict()); child.parent = cell.name; child.revision = cell.revision + 1
    child.train(N.windows(X6), r6, 1000)
    spec = dict(tension_log_e=le6, frozen=N.Receiver(0, head=None, frozen=[cell]).fit(X6, y6, f6).nmse(Xt6, yt6), child=N.Receiver(0, head=None, frozen=[child]).fit(X6, y6, f6).nmse(Xt6, yt6),
                fresh_cell=N.Receiver(0, head=None, frozen=[N.NeuralCell(root * 10 + 5).train(N.windows(X6), r6, STEPS_CELL)]).fit(X6, y6, f6).nmse(Xt6, yt6),
                fresh_head=fresh6.nmse(Xt6, yt6))
    out["era2"] = dict(f5_feats=f5, credit=credit, promoted=promoted, composition=comp, specialisation=spec); B.check()
    # ---- era 3: few-shot receivers through FLM
    msgs = {nm: c.message(probes_all) for nm, c in (("cell", cell), ("contam", contam), ("prod", prod))}
    fixed_s = float(np.mean(np.diag(msgs["cell"]["S"])))
    e3 = {}
    for f in ("f7", "f8"):
        X, A, y = W.data(f, 1, 0); Xt, At, yt = W.data(f, 8, 1); fe = N.closed_form_search(X, y, lib); rec = dict(feats=fe)
        R = {}
        R["cf_only"] = N.Receiver(0, head=None).fit(X, y, fe)
        R["fresh_head"] = N.Receiver(root, head=(16,)).fit(X, y, fe, steps=STEPS_HEAD)
        R["module"] = N.Receiver(root, head=(32, 32)).fit(X, y, fe, steps=STEPS_HEAD)
        R["frozen_reuse"] = N.Receiver(0, head=None, frozen=[cell]).fit(X, y, fe)
        R["flm"] = N.Receiver(root, head=(16,)).fit(X, y, fe, steps=STEPS_HEAD, msg=dict(msgs["cell"]))
        R["fkp"] = N.Receiver(root, head=(16,)).fit(X, y, fe, steps=STEPS_HEAD, msg=dict(msgs["cell"]), fixed_S=fixed_s)
        R["flm_128probes"] = N.Receiver(root, head=(16,)).fit(X, y, fe, steps=STEPS_HEAD, msg=dict(msg128))
        R["flm_prod"] = N.Receiver(root, head=(16,)).fit(X, y, fe, steps=STEPS_HEAD, msg=dict(msgs["prod"]))
        R["flm_contam_ungated"] = N.Receiver(root, head=(16,)).fit(X, y, fe, steps=STEPS_HEAD, msg=dict(msgs["contam"]))
        rec["nmse"] = {k: v.nmse(Xt, yt) for k, v in R.items()}
        # gates for every message: output-space tension vs the receiver's own fresh fit + forward (time-split) CV gate
        own = R["fresh_head"].head(N.torch.tensor(probes_all, dtype=N.torch.float32)).detach().double().numpy() * float(R["fresh_head"].a.detach()); gates = {}
        h = X.shape[1] // 2
        for nm in ("cell", "contam", "prod"):
            le, c = N.tension_output(own, np.full(len(own), float(np.var(own)) * 0.05 + 1e-4), msgs[nm])
            a = N.Receiver(root, head=(16,)).fit(X[:, :h + 1], y[:, :h + 1], fe, steps=STEPS_HEAD, msg=dict(msgs[nm])).nmse(X[:, h:], y[:, h:])
            b = N.Receiver(root, head=(16,)).fit(X[:, :h + 1], y[:, :h + 1], fe, steps=STEPS_HEAD).nmse(X[:, h:], y[:, h:])
            gates[nm] = dict(tension_log_e=le, gain=c, tension_fired=bool(le >= np.log(100)), cv_log_ratio=float(np.log(a / b)), cv_accept=bool(a < b))
            gates[nm]["accept"] = bool(gates[nm]["cv_accept"] and not gates[nm]["tension_fired"])
        rec["gates"] = gates
        rec["nmse"]["flm_contam_gated"] = rec["nmse"]["flm_contam_ungated"] if gates["contam"]["accept"] else rec["nmse"]["fresh_head"]
        rec["nmse"]["flm_gated"] = rec["nmse"]["flm"] if gates["cell"]["accept"] else rec["nmse"]["fresh_head"]
        e3[f] = rec; B.check()
    out["era3"] = e3
    out["message_status"] = {nm: dict(status=m["status"], revision=m["revision"], lineage_atoms=len(m["lineage"])) for nm, m in msgs.items()}
    out["steps"] = dict(cells=cell.steps + contam.steps + prod.steps + child.steps + STEPS_CELL, heads_note="receiver heads <= 1000 steps each")
    out["provenance"] = dict(world="EVALUATOR (worlds_g2)", cells="CORE_GENERATED", senders="contam / prod: CORRUPTED_CONTROL / different-content control")
    return out


def jobs():
    return [dict(id=f"g2_{r}", root=r, cap_s=900) for r in ROOTS]
