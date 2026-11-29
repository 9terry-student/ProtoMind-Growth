"""G-C — ASTRA/OMEGA new DEV environment adapter (Phase 4). Roots 952501-952508 (new; no OMEGA root reused).

G-C0  adapter: the OMEGA v4.2 RPI packet generator (research/omega_v42_rpi_neon/world.py, read-only copy of
      origin/research/protomind-next) is driven on NEW roots. The Core receives only the factual rows
      masked_inputs(packet) = [sensor(3), previous y, previous action one-hot(4)] and the observed final y.
      The evaluator-only hidden signal is never passed to any Core arm.
G-C1  operator cross-validation: OperatorStats (fixed prior precision 0.3 on every coordinate) vs OMEGA ridge()
      on the OMEGA Compact base features -> exact equality expected.
G-C2  coordinate providers on the same data: OMEGA arms (Compact RPI state, window3/8/32/96, kernel, full_prefix,
      history_gru — produced by OMEGA's own state.run on the new root) vs KC-LOOM action-factored recurrence
      KC-AF (h_{t+1} = tanh(h_t A_{a_t} + u_t U + c_{a_t}), closed-form ridge readout on [1, u_T(:4), h_T],
      trained by gradient through the readout; 400 Adam steps, full batch).
G-C3  ledger between providers: the Core splits its 64 source packets 48/16, fits each provider on 48, judges
      paired per-packet credit on the 16 (NSKE-style relative credit vs the incumbent Compact) and deploys the
      winner refit on all 64. The deployed choice is evaluated.
Metrics (EVALUATOR_ONLY): risk on 24 new packets, pair_risk on 32 exact-alias packets (OMEGA units: MSE/0.25)."""
import os, sys, hashlib
import numpy as np
import torch

REF = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "ref", "omega_v42"))
FAMILIES = ("markov", "short", "delay", "integrator", "variable", "impossible")


def jobs():
    return [dict(id=f"GC_{f}_{r}", root=r, family=f, cost=2) for f in FAMILIES for r in range(952501, 952509)]


def _omega():
    if REF not in sys.path:
        sys.path.insert(0, REF)
    import state as om_state, world as om_world
    return om_state, om_world


class KCAF:
    """Action-factored recurrence over packet rows with a differentiable closed-form readout."""

    def __init__(self, seed, kh=8, ch=8, n_act=5, pen=0.3):
        g = torch.Generator().manual_seed(seed)
        self.kh, self.pen = kh, pen
        self.A = (0.6 * torch.eye(kh)[None].repeat(n_act, 1, 1) + 0.2 * torch.randn(n_act, kh, kh, generator=g) / kh ** 0.5).double().requires_grad_(True)
        self.U = (torch.randn(ch, kh, generator=g) / ch ** 0.5).double().requires_grad_(True)
        self.c = (0.1 * torch.randn(n_act, kh, generator=g)).double().requires_grad_(True)

    def set_knowledge(self, cols):
        """Fixed knowledge coordinates: indices into the OMEGA filter bank (pole, channel) flattened (F1)."""
        self.kcols = list(cols)

    def bankfeats(self, rows):
        if not getattr(self, "kcols", None):
            return None
        om_state, _ = _omega()
        Bk = om_state.bank(rows).reshape(len(rows), -1)[:, self.kcols]
        return torch.as_tensor(Bk / self.bsd)

    def feats(self, rows, acts):
        """rows list of (n_i, 8), acts list of (n_i,) previous-action index (0..3, 4 = none)."""
        L = max(len(r) for r in rows); B = len(rows)
        X = torch.zeros(B, L, rows[0].shape[1], dtype=torch.float64); Aa = torch.full((B, L), 4, dtype=torch.long)
        for i, (r, a) in enumerate(zip(rows, acts)):
            X[i, :len(r)] = torch.as_tensor(r); Aa[i, :len(r)] = torch.as_tensor(a)
        lens = torch.as_tensor([len(r) for r in rows])
        h = torch.zeros(B, self.kh, dtype=torch.float64); H = []
        for t in range(L):
            hn = torch.tanh(torch.einsum("bi,bij->bj", h, self.A[Aa[:, t]]) + X[:, t] @ self.U + self.c[Aa[:, t]])
            act = (t < lens).double()[:, None]
            h = act * hn + (1 - act) * h; H.append(h)
        last = X[torch.arange(B), lens - 1, :4]
        parts = [torch.ones(B, 1, dtype=torch.float64), last, h]
        Bk = self.bankfeats(rows)
        if Bk is not None:
            parts.append(Bk)
        return torch.cat(parts, 1)

    def fit(self, rows, acts, y, steps=400, lr=0.02):
        yt = torch.as_tensor(y)
        opt = torch.optim.Adam([self.A, self.U, self.c], lr=lr)
        for _ in range(steps):
            F = self.feats(rows, acts)
            w = torch.linalg.solve(F.T @ F + self.pen * torch.eye(F.shape[1], dtype=torch.float64), F.T @ yt)
            loss = ((F @ w - yt) ** 2).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([self.A, self.U, self.c], 5.0); opt.step()
        loss = loss.detach()
        with torch.no_grad():
            F = self.feats(rows, acts)
            self.w = torch.linalg.solve(F.T @ F + self.pen * torch.eye(F.shape[1], dtype=torch.float64), F.T @ yt)
        return float(loss)

    def predict(self, rows, acts):
        with torch.no_grad():
            return (self.feats(rows, acts) @ self.w).numpy()


def run(job):
    torch.set_num_threads(1)
    om_state, om_world = _omega()
    root, fam = job["root"], job["family"]
    shas = {f: hashlib.sha256(open(os.path.join(REF, f), "rb").read()).hexdigest() for f in ("state.py", "world.py")}
    om = om_state.run(root, fam)                                  # OMEGA's own arms on the new root
    arms = {k: dict(risk=v["risk"], pair_risk=v["pair_risk"], pair_score=v.get("pair_score")) for k, v in om["arms"].items()}
    ancestry, new, shots, paired, _ = om_world.state_world(root, fam)
    target = new + paired
    y = np.array([a[2][-1] for a in ancestry]); y2 = np.array([a[2][-1] for a in target])
    rows = [om_world.masked_inputs(p) for p in ancestry]; rows2 = [om_world.masked_inputs(p) for p in target]
    acts = [np.r_[4, p[1][:-1]] for p in ancestry]; acts2 = [np.r_[4, p[1][:-1]] for p in target]
    mse = om_state.mse
    # ---- G-C1: OperatorStats vs OMEGA ridge on the Compact base features
    from kcloom.opstats import OperatorStats
    base = om_state.bias(np.array([r[-1, :4] for r in rows]))
    w_om = om_state.ridge(base, y, .3)
    st = OperatorStats(base.shape[1], 1, 1, prior_prec=.3, bias_prec=.3); st.update(base, y[:, None], np.zeros(len(y), int))
    gc1 = float(np.max(np.abs(st.K(0)[:, 0] - w_om)) / np.max(np.abs(w_om)))
    # ---- G-C2: KC-AF
    kc = KCAF(root); kc.fit(rows, acts, y)
    p = kc.predict(rows2, acts2)
    arms["KC_AF"] = dict(risk=mse(p[:24], y2[:24]), pair_risk=mse(p[24:], y2[24:]))
    # ---- G-C2b: KC-AF conditioned on Core-selected RPI filter-bank knowledge coordinates (grammar x RPI, F1)
    def select_bank(R, Y, k=4):
        """FWL screening of OMEGA bank coordinates (pole x channel) on a 48/16 split of the given packets."""
        Bk = om_state.bank(R).reshape(len(R), -1)
        sd = Bk.std(0) + 1e-6; Bn = Bk / sd
        cur = om_state.bias(np.array([r[-1, :4] for r in R]))
        ii = np.random.default_rng(root + 7).permutation(len(R)); f_, j_ = ii[: int(.75 * len(R))], ii[int(.75 * len(R)):]
        chosen = []
        for _ in range(k):
            X0 = np.c_[cur, Bn[:, chosen]] if chosen else cur
            w0 = om_state.ridge(X0[f_], Y[f_], .3); base = np.mean((X0[j_] @ w0 - Y[j_]) ** 2)
            best, bc = 0.0, None
            for c in range(Bn.shape[1]):
                if c in chosen:
                    continue
                X1 = np.c_[X0, Bn[:, c]]; w1 = om_state.ridge(X1[f_], Y[f_], .3)
                g = 1 - np.mean((X1[j_] @ w1 - Y[j_]) ** 2) / base
                if g > best:
                    best, bc = g, c
            if bc is None or best < 0.02:
                break
            chosen.append(bc)
        return chosen, sd
    cols, bsd = select_bank(rows, y)
    kl = KCAF(root + 2); kl.bsd = bsd[cols] if cols else None; kl.set_knowledge(cols); kl.fit(rows, acts, y)
    p = kl.predict(rows2, acts2)
    arms["KC_AF_L"] = dict(risk=mse(p[:24], y2[:24]), pair_risk=mse(p[24:], y2[24:]),
                           knowledge=[f"mem{om_state.POLES[c // 8]}(ch{c % 8})" for c in cols])
    # ---- G-C3: ledger between providers on the Core's own source split (48 fit / 16 judge)
    idx = np.random.default_rng(root).permutation(64); fi, ji = idx[:48], idx[48:]
    sub = lambda L, I: [L[i] for i in I]
    preds = {}
    m = om_state.Compact.fit(sub(rows, fi), y[fi]); preds["Compact"] = m.features(sub(rows, ji)) @ m.head
    k2 = KCAF(root + 1); k2.fit(sub(rows, fi), sub(acts, fi), y[fi]); preds["KC_AF"] = k2.predict(sub(rows, ji), sub(acts, ji))
    c3, sd3 = select_bank(sub(rows, fi), y[fi])
    k3 = KCAF(root + 3); k3.bsd = sd3[c3] if c3 else None; k3.set_knowledge(c3); k3.fit(sub(rows, fi), sub(acts, fi), y[fi])
    preds["KC_AF_L"] = k3.predict(sub(rows, ji), sub(acts, ji))
    h, b, _ = om_state.direct(sub(rows, fi), y[fi], "window32"); preds["window32"] = om_state.window(sub(rows, ji), 32) @ h
    err = {k: (v - y[ji]) ** 2 for k, v in preds.items()}
    from kcloom.ledger import Ledger, Item, LIVE, CERTIFIED
    led = Ledger(n_min=4); dec = {}
    for k in ("KC_AF", "KC_AF_L", "window32"):
        it = Item("provider", k, None, 48)
        d = np.log((err["Compact"] + 1e-6) / (err[k] + 1e-6))
        dec[k] = dict(state=led.judge(it, d, 64), credit=it.evals[-1])
    winners = [k for k in dec if dec[k]["state"] in (LIVE, CERTIFIED)]
    chosen = max(winners, key=lambda k: dec[k]["credit"]["mean"]) if winners else "Compact"
    if chosen == "Compact":
        cp = om["arms"]["learned"]
        arms["KC_ledger"] = dict(risk=cp["risk"], pair_risk=cp["pair_risk"], chosen=chosen)
    elif chosen in ("KC_AF", "KC_AF_L"):
        arms["KC_ledger"] = dict(risk=arms[chosen]["risk"], pair_risk=arms[chosen]["pair_risk"], chosen=chosen)
    else:
        arms["KC_ledger"] = dict(risk=om["arms"]["window32"]["risk"], pair_risk=om["arms"]["window32"]["pair_risk"], chosen=chosen)
    return dict(arms=arms, gc1_rel_diff=gc1, ledger=dec, chosen=chosen, omega_code_sha256=shas,
                window_lower_bound=om["window_lower_bound"], exact_alias=om["exact_alias"])
