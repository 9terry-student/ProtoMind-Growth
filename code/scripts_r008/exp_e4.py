"""R8-E4 - inquiry under latent state; ASTRA K2 (official LC, read-only) vs the independent EM mode model.

E4a (roots 960801-960808; R006 worlds modek and gate, where uniform beat every active policy in R7-E3 on modek):
  R006/R007 Core and protocol (20 acquisition episodes x 50 steps, 20 identical later episodes); policies
  uniform | diverse | kfv_op (R007) | kfv_belief (use distribution from the Core's own mode hypothesis) |
  kfv_mix (fixed 50/50 alternation) | kfv_adapt (Core-side bandit between uniform and KFV episodes).
  EVALUATOR_ONLY: NMSE (u, shift), hidden-state identification; later-learning loss on identical episodes.
E4b (roots 960811-960818 test laws; meta-training laws 960880-960895): ASTRA W2 dynamics (official generator,
  read-only, new DEV roots) with ACTION CHOICE: a hidden binary state z flips with probability sigmoid(1.8 a + 0.6 q),
  the observation follows tanh(0.55 q + 0.45 z f(a) + 0.15 z). Per law: one 24-step support episode whose actions
  are chosen by a policy, then the official query episode (alternate actions OOD). Models on the same support:
    K2_init   official unified.LC (K2Only arm) with its initial meta-parameters (no training)
    K2_meta   the same after meta-training on separate DEV laws (registered gradient path; official optimizer,
              <= 300 steps, early stop) - trained once, job e4m
    EM2       independent 2-mode switching regression (EM, continuous action features), EXTERNAL_RESEARCH_AGENT
    POLY      no latent state (ridge on [1, o, a, a^2, o a, tanh terms])
  Policies for the support actions: uniform U(-0.85, 0.85) | k2_inquiry (each step the action on a 9-point grid that
  maximises the K2_meta mode-discrimination: belief-weighted spread of the per-mode predicted outcome) | extreme
  (+-0.85 alternating: coverage only).
  Metrics: query MSE and log-likelihood; mode identification (correlation of the filtered belief with the true z,
  EVALUATOR_ONLY)."""
import os, sys, time
import numpy as np

ASTRA = os.environ.get("ASTRA_R41_REF", r"C:\Users\Home1\NOUS_R007\ref\astra_r41")
POL_A = ("uniform", "diverse", "kfv_op", "kfv_belief", "kfv_mix", "kfv_adapt")
POL_B = ("uniform", "k2_inquiry", "extreme")


def jobs():
    J = [dict(id=f"E4a_{w}_{r}_{p}", part="a", world=w, root=r, policy=p, cost=6) for w in ("modek", "gate") for r in range(960801, 960809) for p in POL_A]
    J += [dict(id=f"E4b_{r}_{p}", part="b", root=r, policy=p, cost=3) for r in range(960811, 960819) for p in POL_B]
    return J


def p1_jobs():
    return [dict(id="P1E4a_modek_960181_kfv_adapt", part="a", world="modek", root=960181, policy="kfv_adapt", cost=6)]


# ------------------------------------------------------------------ E4a
def run_a(job):
    from hcd.worlds import WORLDS, make_eval, score, rngs, Interface, make_eval_ctrl
    from loom0.envs import collect_episode
    from scripts_r006.exp_e2 import Core, state_accuracy, N_ACQ, N_LATER, T
    from kcg.inquiry import KFVPlus
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw); d_o, m = world.d_o, world.m
    evs = dict(u=make_eval(world, re_, ctx_policy="uniform", seq="uniform"), shift=make_eval(world, re_, ctx_policy="blocked", seq="alternating"))
    task = make_eval_ctrl(world, np.random.default_rng([job["root"], 11]))
    later = [collect_episode(world, np.random.default_rng([job["root"], 13, i])) for i in range(N_LATER)]
    t0 = time.process_time()
    C = Core(d_o, m, cseed); iface = Interface(world, rx, T=T); agent = KFVPlus(C.kc, None, job["policy"], np.random.default_rng(cseed + 1))
    eps = []
    for e in range(N_ACQ):
        agent.pool = C.pool; agent.modes = C.modes
        O = [iface.reset()]; A = []
        agent.begin_episode(O[0])
        for t in range(T):
            a = agent.act(O, A); O.append(iface.step(a)); A.append(int(a)); agent.observe_step(O[-2], O[-1], int(a))
        ep = dict(O=np.array(O), A=np.array(A, int)); eps.append(ep)
        C.observe(ep, e + 1, eps, train=False, alarm=agent.alarm_ep)
        agent.end_episode()
    res = {}
    for k, ev in evs.items():
        res[f"mpp_{k}"] = score(C.pool.predict(ev["ctxO"], ev["ctxA"], ev["futA"], "mpp"), ev)
    res["state_id"] = state_accuracy(C.modes, task, getattr(world, "K", 2) if job["world"] != "gate" else 2)
    later_loss = []
    for i, ep in enumerate(later):
        out = C.pool.score_episode(ep); later_loss.append(out["rules"].get("mpp") if out else None)
        C.kc.observe(ep); C.pool.observe(ep)
        if N_ACQ + i + 1 > 4:
            C.kc.evaluate_open()
    res["final_u"] = score(C.pool.predict(evs["u"]["ctxO"], evs["u"]["ctxA"], evs["u"]["futA"], "mpp"), evs["u"])
    return dict(models=res, later=later_loss, agent=agent.summary(), action_counts=np.bincount(np.concatenate([e["A"] for e in eps]), minlength=m).tolist(),
                n_uniform_eps=sum(1 for x in agent.mode_log if x["mode"] == "uniform"), cpu=time.process_time() - t0)


# ------------------------------------------------------------------ E4b helpers (W2 with action choice)
def _astra():
    if ASTRA not in sys.path:
        sys.path.insert(0, ASTRA)
    import torch
    import unified as U
    from pm_astra_next import worlds as W
    return torch, U, W


def w2_support(W, d, g, key, policy, chooser=None, T=24):
    """W2 support episode with policy-chosen actions; returns rows (o, a, y) and the true z sequence (EVALUATOR)."""
    r = W.rng(*key); ar = W.rng(*key, 501); st, o = W.init("W2", r); rows, zs = [], []
    for t in range(T):
        if policy == "uniform":
            a = float(ar.uniform(-.85, .85))
        elif policy == "extreme":
            a = .85 if t % 2 == 0 else -.85
        else:
            a = chooser(np.asarray(rows) if rows else np.zeros((0, 3)), o)
        st, y = W.step("W2", d, g, st, a, r.random(), r.normal(), r.normal()); rows.append((o, a, y)); zs.append(st[1]); o = y
    return np.asarray(rows), np.asarray(zs)


def em2(rows, iters=30, p_stay=0.9, lam=1e-2):
    """Independent 2-mode switching regression (EXTERNAL_RESEARCH_AGENT): y_t ~ N(phi_t w_k, s2_k), sticky chain."""
    o, a, y = rows[:, 0], rows[:, 1], rows[:, 2]
    F = np.c_[np.ones_like(o), o, a, a * a, o * a, np.tanh(2 * a)]
    Tm = np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]]); n = len(y)
    w = np.linalg.lstsq(F, y, rcond=None)[0]; W2 = np.stack([w + 0.1 * np.r_[0, 0, 1, 0, 0, 0], w - 0.1 * np.r_[0, 0, 1, 0, 0, 0]]); s2 = np.full(2, np.var(y - F @ w) + 1e-4)
    for _ in range(iters):
        L = np.stack([-0.5 * (np.log(2 * np.pi * s2[k]) + (y - F @ W2[k]) ** 2 / s2[k]) for k in range(2)], 1)
        al = np.zeros((n, 2)); c = np.zeros(n); p = np.array([.5, .5])
        for t in range(n):
            v = (p if t == 0 else al[t - 1] @ Tm) * np.exp(L[t] - L[t].max()); c[t] = v.sum(); al[t] = v / c[t]
        be = np.ones((n, 2))
        for t in range(n - 2, -1, -1):
            v = Tm @ (np.exp(L[t + 1] - L[t + 1].max()) * be[t + 1]); be[t] = v / v.sum()
        G = al * be; G /= G.sum(1, keepdims=True)
        for k in range(2):
            Wk = G[:, k]; A_ = F.T @ (F * Wk[:, None]) + lam * np.eye(F.shape[1]); W2[k] = np.linalg.solve(A_, F.T @ (Wk * y))
            s2[k] = max((Wk * (y - F @ W2[k]) ** 2).sum() / (Wk.sum() + 1e-9), 1e-5)
    return dict(W=W2, s2=s2, Tm=Tm, filt=al)


def em2_query(M, q):
    o, a, y = q[:, 0], q[:, 1], q[:, 2]; F = np.c_[np.ones_like(o), o, a, a * a, o * a, np.tanh(2 * a)]
    b = M["filt"][-1] if len(M["filt"]) else np.array([.5, .5]); preds, lls = [], []
    for t in range(len(y)):
        pr = b @ M["Tm"]; mu = F[t] @ M["W"].T; preds.append(pr @ mu)
        lk = np.exp(-0.5 * (y[t] - mu) ** 2 / M["s2"]) / np.sqrt(2 * np.pi * M["s2"]); lls.append(np.log(pr @ lk + 1e-300))
        b = pr * lk; b /= b.sum() + 1e-300
    return np.array(preds), np.array(lls)


def poly(rows, q, lam=1e-2):
    def F(r):
        o, a = r[:, 0], r[:, 1]
        return np.c_[np.ones_like(o), o, a, a * a, o * a, np.tanh(2 * a), np.tanh(2 * o)]
    w = np.linalg.solve(F(rows).T @ F(rows) + lam * np.eye(7), F(rows).T @ rows[:, 2]); s2 = np.var(rows[:, 2] - F(rows) @ w) + 1e-5
    p = F(q) @ w; return p, -0.5 * (np.log(2 * np.pi * s2) + (q[:, 2] - p) ** 2 / s2)


def k2_eval(torch, m, rows, q):
    with torch.no_grad():
        b, diag = m.adapt(torch.tensor(rows[None]))
        logp, _, logs, post = m.query(b, torch.tensor(q[None]))
        o, a, y = torch.tensor(q[None]).unbind(-1); means = []
        for i, kind in enumerate(b.kinds):
            ws, wc = b.k2_state[:, i], b.k2_operator[:, i]; var = b.k2_var[:, i, None, None, None]
            lt = m.k2.transition(o, a, kind == "null"); mu = m.k2.emissions(o, a, ws, wc)
            from unified import log_filter, gaussian
            _, past, _ = log_filter(lt, gaussian(mu, var, y[..., None, None]))
            means.append(((past[..., :, None] + lt).exp() * mu).sum((-1, -2)))
        pred = (post.exp() * torch.stack(means, -1)).sum(-1)[0].numpy()
        # mode belief of the promoted kind on the support (filtered past beliefs) for identification
        o2, a2, y2 = torch.tensor(rows[None]).unbind(-1); i = int(diag["promoted"][0])
        kind = b.kinds[i]; lt = m.k2.transition(o2, a2, kind == "null"); mu = m.k2.emissions(o2, a2, b.k2_state[:, i], b.k2_operator[:, i])
        _, past, _ = log_filter(lt, gaussian(mu, b.k2_var[:, i, None, None, None], y2[..., None, None]))
        belief = past.exp()[0, :, 1].numpy()
    return pred, logp[0].numpy(), belief, b.kinds[i]


def k2_chooser(torch, m, d, W, g):
    grid = np.linspace(-.85, .85, 9)

    def choose(rows, o):
        if len(rows) < 3:
            return float(grid[np.random.default_rng(len(rows)).integers(9)])
        with torch.no_grad():
            b, diag = m.adapt(torch.tensor(rows[None])); i = int(diag["promoted"][0])
            ws, wc = b.k2_state[:, i], b.k2_operator[:, i]
            oo = torch.full((1, 9), float(o), dtype=torch.float64); aa = torch.tensor(grid[None])
            mu = m.k2.emissions(oo, aa, ws, wc)                 # (1, 9, 2, 2): per (from, to) mode
            spread = (mu[..., 0] - mu[..., 1]).abs().mean(-1)[0].numpy()
        return float(grid[int(np.argmax(spread))])
    return choose


def run_b(job):
    torch, U, W = _astra(); torch.set_num_threads(1)
    from kcg.common8 import RUNS_ROOT
    t0 = time.process_time(); root, pol = job["root"], job["policy"]
    m0 = U.Unified(has_k1=False).eval()
    mm = U.Unified(has_k1=False).eval(); pth = os.path.join(RUNS_ROOT, "E4M", "k2_meta_state.pt")
    meta_ok = os.path.exists(pth)
    if meta_ok:
        mm.load_state_dict(torch.load(pth))
    out = []
    for i in range(12):
        d = W.law("W2", root, i); g = i % 3
        chooser = k2_chooser(torch, mm if meta_ok else m0, d, W, g) if pol == "k2_inquiry" else None
        rows, zs = w2_support(W, d, g, (root, 2, i, g, 1), pol, chooser)
        q = W.episode("W2", d, g, (root, 2, i, g, 2), query=True)
        r = dict(law=i, g=g, actions=rows[:, 1].round(3).tolist())
        for name, mdl in (("K2_init", m0), ("K2_meta", mm if meta_ok else None)):
            if mdl is None:
                continue
            pred, ll, bel, kind = k2_eval(torch, mdl, rows, q)
            r[name] = dict(mse=float(np.mean((pred - q[:, 2]) ** 2)), ll=float(ll.mean()), kind=kind,
                           z_corr=float(abs(np.corrcoef(bel, zs)[0, 1])) if np.std(bel) > 1e-9 and np.std(zs) > 0 else 0.0)
        M = em2(rows); p, ll = em2_query(M, q)
        r["EM2"] = dict(mse=float(np.mean((p - q[:, 2]) ** 2)), ll=float(ll.mean()),
                        z_corr=float(abs(np.corrcoef(M["filt"][:, 1], zs)[0, 1])) if np.std(M["filt"][:, 1]) > 1e-9 and np.std(zs) > 0 else 0.0)
        p, ll = poly(rows, q); r["POLY"] = dict(mse=float(np.mean((p - q[:, 2]) ** 2)), ll=float(ll.mean()))
        out.append(r)
    return dict(laws=out, meta_available=meta_ok, cpu=time.process_time() - t0)


def run(job):
    return run_a(job) if job["part"] == "a" else run_b(job)
