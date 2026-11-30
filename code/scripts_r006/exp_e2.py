"""R6-E2 — knowledge x questions: Hypothesis-Conditioned Discovery vs Info vs R005 inquiry, with Yoked separation.
Roots 954601-954608. Worlds: modek (3 hidden modes; one action uninformative), mode (R003 hidden sign), gate (rare
hidden regime), pend (state coverage / extrapolation).

Acquisition: 20 episodes x 50 steps chosen by the policy. The acting Core updates online: KnowledgeCore (grammar
rounds 4/8/12/16, ledger), prequential pool (K, LIN, RPI, MODE when formed, Mfull/Mind after learned cycles),
latent-mode hypotheses refit at 4/8/12/16/20 (hcd.modes.select_modes), learned KC v2 coordinates trained at 10 and
20 (1500 steps each) -> representation -> hypotheses -> plans -> experience -> representation (directive §6).
Policies: uniform | info (R005 one-step Info) | r005 (R005 Inquirer, propensity not available) | hcd | hcd_op.
Separation (same experience): KCon (acting Core) | KCy (Yoked-KC: passive Core, same episodes, same cycles) |
GRUy (GRU world model on the same episodes, same steps). Effects: A experience value = GRUy(policy)/GRUy(uniform);
B structure = KCy/GRUy; C interaction = KCon/KCy; D later learning = prequential loss of KCon vs KCy on 20 further
uniform episodes that are IDENTICAL across policies (separate fixed random stream), closed-form updates only.
EVALUATOR_ONLY: NMSE (u, shift[, charge]), hidden-state identification accuracy (modek, mode, gate: best mode
permutation), decision task (reach a reachable target in 4 steps from the true state, Core plans with its pool)."""
import itertools, time
import numpy as np
from hcd.worlds import WORLDS, make_eval, score, rngs, Interface, make_eval_ctrl, ctrl_score
from loom0.envs import collect_episode
from kcloom.knowledge import KnowledgeCore
from kcloom.core import make_model
from kcloom import core
from kcloom.baselines import GRUWM
from kcloom.inquiry import Inquirer
from hcd.experts import LinStats, KCExpert, KCoreExpert, rpi_bank, rollout
from hcd.pool import PrequentialPool
from hcd.modes import select_modes
from hcd.inquiry import HCDAgent

N_ACQ, N_LATER, T = 20, 20, 50
ROUNDS = (4, 8, 12, 16)
MODE_FITS = (4, 8, 12, 16, 20)
CYCLES = (10, 20)
WORLD_LIST = ("modek", "mode", "gate", "pend")
POLICIES = ("uniform", "info", "r005", "hcd", "hcd_op")


def jobs():
    return [dict(id=f"E2_{w}_{r}_{p}", world=w, root=r, policy=p, cost=10)
            for w in WORLD_LIST for r in range(954601, 954609) for p in POLICIES]


def p1_jobs():
    return [dict(id=f"P1E2_{w}_954131_{p}", world=w, root=954131, policy=p, cost=10) for w in ("modek", "pend") for p in ("uniform", "hcd")]


class Core:
    """One Core: knowledge, pool, modes, learned model. `acting` Cores choose actions via an agent."""

    def __init__(self, d_o, m, seed):
        self.d_o, self.m, self.seed = d_o, m, seed
        self.kc = KnowledgeCore(d_o, m, seed); self.pool = None; self.modes = None; self.mdl = None
        self.mode_reports = []; self.cycles = []; self.pq = []

    def observe(self, ep, n, eps_all, train=True, alarm=False):
        kc = self.kc
        if self.pool is not None:
            out = self.pool.score_episode(ep); self.pq.append(dict(n=n, **(out or {})))
        kc.observe(ep)
        if self.pool is not None:
            self.pool.observe(ep)
        extra = alarm and n >= 4
        if n in ROUNDS or (extra and n > 4):
            kc.grammar_round(); self.mode_reports.append(dict(n=n, ev="ROUND", trigger="schedule" if n in ROUNDS else "conflict"))
        if n > 4:
            kc.evaluate_open()
        if n == 4:
            P = PrequentialPool(kc.sd); P.add(KCoreExpert("K", kc), now=n)
            rpi = LinStats("RPI", self.d_o, self.m, kc.mu, kc.sd, lift=rpi_bank(self.d_o, self.m)); rpi.set_Lnorm_from(eps_all[:n]); rpi.rebuild(eps_all[:n])
            lin = LinStats("LIN", self.d_o, self.m, kc.mu, kc.sd); lin.rebuild(eps_all[:n])
            P.add(rpi, now=n); P.add(lin, now=n); self.pool = P
        if (n in MODE_FITS or (extra and n > 4)) and kc.mu is not None:
            sm, rep = select_modes(eps_all[:n], self.d_o, self.m, kc.mu, kc.sd, self.seed + n)
            rep["n"] = n; self.mode_reports.append(rep)
            if sm.K > 1:
                sm.name = "MODE"; self.modes = sm
                (self.pool.replace if "MODE" in self.pool.experts else self.pool.add)(sm, now=n)
            elif "MODE" in self.pool.experts:
                self.pool.remove("MODE", now=n, why="K=1 selected"); self.modes = None
        if train and n in CYCLES:
            new = make_model(self.d_o, self.m, self.seed + 17 * len(self.cycles), kc.lift, core.KC_MAIN, prev=self.mdl)
            if self.mdl is None or new.lift.sigs() != self.mdl.lift.sigs():
                new.set_norm(eps_all[: n - max(1, round(0.2 * n))], keep_x=self.mdl is not None)
            else:
                new = self.mdl
            info = new.train(eps_all[:n], steps=1500); self.mdl = new
            for nm, cols in (("Mfull", list(range(new.d))), ("Mind", new.cols_ind)):
                e = KCExpert(nm, new, cols); e.rebuild(eps_all[:n])
                (self.pool.replace if nm in self.pool.experts else self.pool.add)(e, now=n)
            self.cycles.append(dict(n=n, steps=info["steps_used"], events=info["events"], lift=new.lift.sigs()))


def choose_ctrl(pool, task, m, how="mpp"):
    """Core plans the decision task with its own pool predictor (exhaustive over m^H sequences)."""
    H = task["H"]; seqs = np.array(list(itertools.product(range(m), repeat=H)))
    best = []
    for i in range(len(task["ctxO"])):
        cO = np.repeat(task["ctxO"][i:i + 1], len(seqs), 0); cA = np.repeat(task["ctxA"][i:i + 1], len(seqs), 0)
        pr = pool.predict(cO, cA, seqs, how)[:, -1]
        sd = pool.sd
        best.append(seqs[int(np.argmin((((pr - task["target"][i]) / sd) ** 2).sum(1)))])
    return best


def state_accuracy(sm, task, K_true):
    if sm is None:
        z = task["z_end"]; return dict(acc=float(np.max(np.bincount(z.astype(int), minlength=K_true)) / len(z)), K_core=1, chance=True)
    B = sm.start(task["ctxO"], task["ctxA"])["b"]; zc = B.argmax(1); z = task["z_end"].astype(int)
    best = 0.0
    for perm in itertools.permutations(range(max(K_true, sm.K)), sm.K):
        best = max(best, float(np.mean(np.array(perm)[zc] == z)))
    return dict(acc=best, K_core=int(sm.K), chance=False)


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw); d_o, m = world.d_o, world.m
    evs = dict(u=make_eval(world, re_, ctx_policy="uniform", seq="uniform"), shift=make_eval(world, re_, ctx_policy="blocked", seq="alternating"))
    if job["world"] == "gate":
        evs["charge"] = make_eval(world, re_, ctx_policy="charge", seq="charge")
    task = make_eval_ctrl(world, np.random.default_rng([job["root"], 11]))
    later = [collect_episode(world, np.random.default_rng([job["root"], 13, i])) for i in range(N_LATER)]
    t0 = time.time()
    # ---------------- acquisition by the acting Core
    C = Core(d_o, m, cseed); iface = Interface(world, rx, T=T); arng = np.random.default_rng(cseed + 1)
    pol = job["policy"]
    agent = HCDAgent(C.kc, None, pol if pol in ("hcd", "hcd_op", "info") else "uniform", arng)
    r005 = Inquirer(C.kc, "inquiry", arng) if pol == "r005" else None
    eps = []
    for e in range(N_ACQ):
        agent.pool = C.pool; agent.modes = C.modes
        O = [iface.reset()]; A = []
        agent.begin_episode(O[0])
        if r005 is not None:
            r005.begin_episode()
        for t in range(T):
            a = r005.act(O, A) if r005 is not None else agent.act(O, A)
            O.append(iface.step(a)); A.append(int(a))
            agent.observe_step(O[-2], O[-1], int(a))
        prop = np.array([np.nan if (p.get("p_first") is None) else p["p_first"] for p in agent.prop[-T:]]) if r005 is None else np.full(T, np.nan)
        ep = dict(O=np.array(O), A=np.array(A, int), prop=prop); eps.append(ep)
        C.observe(ep, e + 1, eps, alarm=agent.alarm_ep)
    acq = dict(agent=agent.summary(), r005_questions=(None if r005 is None else {s: r005.qlog.count(s) for s in set(r005.qlog)}),
               action_counts=np.bincount(np.concatenate([e["A"] for e in eps]), minlength=m).tolist(),
               propensity_records=agent.prop[:400], mode_reports=C.mode_reports, cycles=C.cycles)
    O_all = np.vstack([e["O"] for e in eps]); acq["obs_range"] = dict(lo=O_all.min(0), hi=O_all.max(0))
    if hasattr(world, "thr"):
        fr = []
        for e in eps:
            c = 0.0; k = 0
            for a in e["A"]:
                c = 0.75 * c + (1.0 if a == 2 else 0.0); k += c > world.thr
            fr.append(k / len(e["A"]))
        acq["regime_frac_EVALUATOR_ONLY"] = float(np.mean(fr))
    # ---------------- Yoked-KC (passive Core, same episodes, same cycles)
    Y = Core(d_o, m, cseed)
    for i, ep in enumerate(eps):
        Y.observe(ep, i + 1, eps)
    # ---------------- Yoked-GRU (same episodes, same steps)
    g = GRUWM(d_o, m, cseed)
    for n in CYCLES:
        g.train(eps[:n], steps=1500)
    # ---------------- evaluation after acquisition
    K_true = getattr(world, "K", 2)
    res = {}
    for lab, X in (("KCon", C), ("KCy", Y)):
        r = {}
        for k, ev in evs.items():
            for how in ("mpp", "pa", "K", "Mfull"):
                try:
                    r[f"{how}_{k}"] = score(X.pool.predict(ev["ctxO"], ev["ctxA"], ev["futA"], how), ev)
                except Exception as ex:
                    r[f"{how}_{k}"] = dict(error=repr(ex))
            r[f"R005_sel_{k}"] = score(X.mdl.predict(ev, "sel"), ev)
        r["ctrl_mpp"] = ctrl_score(world, task, choose_ctrl(X.pool, task, m, "mpp"))
        if job["world"] in ("modek", "mode", "gate"):
            r["state_id"] = state_accuracy(X.modes, task, K_true if job["world"] != "gate" else 2)
        r["weights"] = dict(zip(X.pool.mix["mpp"].names, X.pool.mix["mpp"].w().round(4).tolist()))
        r["lift"] = X.kc.lift.sigs()
        res[lab] = r
    rg = {f"full_{k}": score(g.predict(ev), ev) for k, ev in evs.items()}
    res["GRUy"] = rg
    # ---------------- D: later learning on identical uniform episodes (closed-form updates, mode refits)
    D = {}
    for lab, X in (("KCon", C), ("KCy", Y)):
        losses = []
        for i, ep in enumerate(later):
            n = N_ACQ + i + 1
            out = X.pool.score_episode(ep)
            losses.append(dict(n=n, mpp=out["rules"].get("mpp") if out else None, K=out["experts"].get("K") if out else None))
            X.kc.observe(ep); X.pool.observe(ep)
            if n > 4:
                X.kc.evaluate_open()
            if n in (30, 40) and X.kc.mu is not None:
                sm, rep = select_modes(X.kc.eps, d_o, m, X.kc.mu, X.kc.sd, cseed + n)
                if sm.K > 1:
                    sm.name = "MODE"; X.modes = sm; (X.pool.replace if "MODE" in X.pool.experts else X.pool.add)(sm, now=n)
        D[lab] = losses
        D[lab + "_final_u"] = score(X.pool.predict(evs["u"]["ctxO"], evs["u"]["ctxA"], evs["u"]["futA"], "mpp"), evs["u"])
    gl = []
    from hcd.experts import windows
    from hcd.pool import mse_std
    for ep in later:
        its = windows(ep); gl.append(float(np.log(np.mean([mse_std(g.predict(it), it["futO"], C.kc.sd) for it in its]) + 1e-12)))
    D["GRUy_fixed"] = gl
    return dict(acquisition=acq, models=res, later=D, prequential_acq=C.pq, knowledge=C.kc.to_json(), wall=time.time() - t0,
                states=dict(KCon=C.mdl.state(), KCy=Y.mdl.state(), GRUy=g.state(),
                            modes=None if C.modes is None else C.modes.to_json()), kc_main=core.KC_MAIN)
