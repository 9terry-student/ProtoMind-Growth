"""Phase E/F: one operational life in which naturally formed structures and stored segment models become
competing explanations, the Core opens its own questions (no external start signal), chooses actions,
stops on a bounded e-process, assigns / revises / rejects explanations, and detects recurrences.

World: the Core chooses every action a in {-1,-.5,0,.5,1}; sensors follow the v3.4 AR process and do not
depend on actions; hidden regimes follow the v3.4 schedule (old laws recur). Noise per (time, action) is
pre-drawn so that every policy faces common random numbers.
Usage: python active_sri.py <stage> <run_id> [families] [roots]"""
from concurrent.futures import ProcessPoolExecutor
import math
import sys
import time

from common_sri import STUDY, array_hash, check_root, dump, roots, run_path, seed, sha
import numpy as np

from core_csi import Core, Frame, flat, mse, reg, choose_kind
from guard_csi import Guard
from world_csi import ACTIONS, ORDINARY, KINDS, design, dims
from world_sri import u_features
from evidence_bku import Bet
import bank_sri as B
from scoped_sri import ScopedCore

FAMILIES = ("activeClean", "activeNoisy", "activeBothWrong", "activeNoInfo")
POLICIES = ("Inquiry", "Disagreement", "Random", "Passive", "CommitEarly", "NoStructure", "Guard", "Oracle")
REPLAY = ("Inquiry", "Disagreement", "Random", "Fixed", "InquiryNoSpend")
ALPHA = .05
HORIZON = 128


# ------------------------------------------------------------------ world
class ActiveWorld:
    def __init__(self, family, root):
        self.family, self.root = family, root
        g = np.random.default_rng(seed("sri-active-law", root, family))
        D = dims("nonlinear")
        self.UA = np.linalg.qr(g.normal(size=(D, 3)))[0]
        if family == "activeNoInfo":   # second structure almost identical to the first
            self.UB = np.linalg.qr(self.UA + .05 * g.normal(size=(D, 3)))[0]
        else:
            self.UB = np.linalg.qr(g.normal(size=(D, 3)))[0]
        seq = (0, 1, 2, 0, 3, 4, 1, 5, 6, 3, 7, 8, 1, 9, 10, 4, 11, 12, 8)
        self.schedule = [(int(g.integers(120, 181)), i) for i in seq]
        self.edges = np.cumsum([0] + [n for n, _ in self.schedule])
        self.coef = [g.normal(size=3) for _ in range(19)]
        self.fresh = [g.normal(size=dims("nonlinear")) for _ in range(19)]
        n = int(self.edges[-1])
        r = np.random.default_rng(seed("sri-active-stream", root, family))
        s = np.zeros(4); sens, prev = [], []
        for _ in range(n):
            nxt = np.clip(.58 * s + r.normal(0, .47, 4), -1, 1)
            sens.append(nxt); prev.append(s); s = nxt
        self.sens, self.prev = np.array(sens), np.array(prev)
        self.eps = r.normal(size=(n, 5))
        self.ordinary_draw = r.integers(0, 3, n)    # default ordinary action index (common numbers)
        self.uniform = r.random((n, 2))              # common uniforms for policy randomisation

    def group(self, k):
        if self.family == "activeBothWrong" and k % 3 == 2:
            return -1
        return k % 2

    def sigma(self, a):
        a = np.asarray(a, float)
        if self.family == "activeNoisy":
            return np.where(a >= .99, .35, np.where(a >= .49, .20, .045))
        return np.full(a.shape, .045)

    def mean(self, z, k):
        """Hidden laws are members of the Core's nonlinear dictionary (representation adequacy is
        studied in Phase C); two hidden shared subspaces (groups), plus unshared laws in BothWrong."""
        g = self.group(k)
        if g < 0:
            return .56 * (design(z, "nonlinear") @ self.fresh[k]) / np.sqrt(dims("nonlinear"))
        U = self.UA if g == 0 else self.UB
        return .85 * (design(z, "nonlinear") @ (U @ self.coef[k]))

    def regime(self, t):
        return self.schedule[int(np.searchsorted(self.edges[1:], t, side="right"))][1]

    def raw(self, t, a, prev_a=0., prev_y=0.):
        return np.r_[self.sens[t], a, self.prev[t], prev_a, prev_y]

    def outcome(self, t, a, raw):
        k = self.regime(t)
        ai = int(np.argmin(np.abs(ACTIONS - a)))
        return float(np.clip(self.mean(raw, k) + self.sigma(a) * self.eps[t, ai], -1, 1))

    def panel(self, key, k, count, actions=ACTIONS):
        rng = np.random.default_rng(seed("sri-active-panel", self.root, self.family, key))
        s = rng.uniform(-1, 1, (count, 4))
        p = np.clip(.55 * s + rng.normal(0, .45, (count, 4)), -1, 1)
        a = rng.choice(np.asarray(actions), count)
        raw = np.column_stack((s, a, p, rng.choice(ORDINARY, count), rng.uniform(-.6, .6, count)))
        return raw, np.clip(self.mean(raw, k) + self.sigma(a) * rng.normal(size=count), -1, 1)


def score(u, v, y, cap):
    """Bounded loss-difference score of two predictions with a cap fixed before the question:
    the predictions' difference is clipped to +-cap around their midpoint (a fixed surrogate pair, not a
    clipping of outcomes or scores), so z = (u'-v')(u'+v'-2y)/(4 cap) = [(u'-y)^2-(v'-y)^2]/(4 cap)
    lies in [-1,1]. Under 'u' pointwise at least as good as v' the conditional mean is <= 0."""
    m = .5 * (u + v)
    d = float(np.clip(u - v, -cap, cap))
    a, b = float(np.clip(m + d / 2, -1, 1)), float(np.clip(m - d / 2, -1, 1))
    return ((a - y) ** 2 - (b - y) ** 2) / (4 * cap)


def all_actions(raw):
    """Counterfactual copies of one context row for every action."""
    z = np.repeat(raw[None], len(ACTIONS), 0)
    z[:, 4] = ACTIONS
    return z


# ------------------------------------------------------------------ explanations
class Library:
    """Knowledge of one past context: Gaussian prior centred on that context's coefficients
    (precision 2 I), so an exact recurrence is recognised and a related context can still adapt."""
    def __init__(self, seg, created, index):
        x, y = seg["x"], seg["y"]
        self.kind = choose_kind(x, y)
        self.w = reg(design(x, self.kind), y, .25)
        self.created, self.index = created, index
        self.label = f"M{index}"
        self.actions = sorted({float(a) for a in x[:, 4]})
        self.c = B.Cand(self.label, self.kind, 2. * np.eye(len(self.w)), self.w)

    def predict(self, x, y, q):
        if not len(y):
            return design(q, self.kind) @ self.w
        return self.c.Z(q) @ B.fit(self.c, self.c.Z(x), y)

    def loglik(self, x, y):
        return B.log_evidence(self.c.Z(x), y, self.c.P, self.c.mu)


class FrameExp:
    def __init__(self, frame, label):
        self.frame, self.label = frame, label
        self.c = B.frame_cand(frame, label)

    def predict(self, x, y, q):
        if not len(y):
            return np.zeros(len(q))
        return self.c.Z(q) @ B.fit(self.c, self.c.Z(x), y)

    def loglik(self, x, y):
        return B.log_evidence(self.c.Z(x), y, self.c.P)


class DirectExp:
    label = "Direct"

    def predict(self, x, y, q):
        return B.scoped(B.direct_cands(), x, y, q, "bma")[0] if len(y) else np.zeros(len(q))

    def loglik(self, x, y):
        if not len(y):
            return 0.
        ev = [B.log_evidence(c.Z(x), y, c.P) for c in B.direct_cands()]
        m = max(ev)
        return m + math.log(sum(math.exp(e - m) for e in ev) / len(ev))


class Frozen:
    """An explanation frozen at question time: its fit on the context data available when the
    question was opened. The question asks which frozen explanation predicts the context's future."""
    def __init__(self, e, x, y):
        self.e, self.x0, self.y0 = e, x.copy(), y.copy()
        self.label = e.label

    def predict(self, x, y, q):
        return self.e.predict(self.x0, self.y0, q)


# ------------------------------------------------------------------ operational Core
class ActiveCore(ScopedCore):
    """Phase B bank formation (frozen) + library of stored segment models + endogenous inquiry."""

    def __init__(self, policy, world=None):
        super().__init__(kmax=3)
        self.policy = policy
        self.world = world                      # used only by the Oracle diagnostic arm
        self.library = []
        self.ctx_start = 0
        self.assigned = None
        self.question = None
        self.monitor = None
        self.questions = []
        self.decisions = 0
        self.extreme = 0
        self.resid = {float(a): [] for a in ACTIONS}
        self.chain = []
        self.opened = 0
        self.abstained = []
        self.abstain_ctx = None
        self.eval_cpu = 0.
        self.t = 0
        self.snapshots = []

    def detect(self, query, target, oracle=None):
        """v3.4 change score evaluated only on packet rows whose actions lie in the ordinary support:
        self-chosen out-of-support actions are not evidence of an environmental change."""
        keep = np.abs(query[:, 4]) <= .5 + 1e-9
        if keep.sum() < 4:
            return
        return super().detect(query[keep], target[keep], oracle)

    # explanation set --------------------------------------------------------------
    def explanations(self):
        ex = [DirectExp()]
        if self.policy == "NoStructure":
            return ex
        ex += [FrameExp(f, f"S{j}:{f.key[:18]}") for j, f in enumerate(self.bank)]
        ex += self.library[-10:]
        return ex

    WINDOW = 40

    def ctx(self):
        """Current context = the most recent observations since the last self-detected reset (at most 40)."""
        a = max(self.ctx_start, len(self.y) - self.WINDOW)
        return self.x[a:], self.y[a:]

    def posterior(self, ex, x, y):
        groups = {"lib": [e for e in ex if isinstance(e, Library)], "frame": [e for e in ex if isinstance(e, FrameExp)],
                  "direct": [e for e in ex if isinstance(e, DirectExp)]}
        present = [g for g in groups.values() if g]
        lp = []
        for e in ex:
            g = next(v for v in present if e in v)
            lp.append(e.loglik(x, y) - math.log(len(present)) - math.log(len(g)))
        lp = np.array(lp)
        w = np.exp(lp - lp.max())
        return w / w.sum()

    def sigma_hat(self):
        seen = {a: np.sqrt(np.mean(np.square(v[-60:]))) for a, v in self.resid.items() if len(v) >= 4}
        top = max(seen.values()) if seen else .1
        return {a: max(.02, seen.get(a, 2 * top)) for a in self.resid}

    # prediction used for scoring the life -----------------------------------------
    def predict(self, query):
        x, y = self.ctx()
        if self.policy == "Oracle":
            return self.oracle_predict(query, x, y)
        if self.assigned is not None:
            return self.assigned.predict(x, y, query)
        ex = self.explanations()
        if len(ex) == 1 or not len(y):
            return ex[0].predict(x, y, query)
        w = self.posterior(ex, x, y)
        return sum(wi * e.predict(x, y, query) for wi, e in zip(w, ex) if wi > 1e-4)

    def oracle_predict(self, query, x, y):
        """Diagnostic upper bound with evaluator knowledge: stored model of the same regime if one
        exists, otherwise direct learning on data since the true change only."""
        k = self.world.regime(self.t)
        same = [m for m in self.library if m.regime == k]
        start = int(self.world.edges[np.searchsorted(self.world.edges[1:], self.t, side="right")])
        n = len(self.y) - start
        if same:
            return same[-1].predict(self.x[len(self.y) - max(n, 0):], self.y[len(self.y) - max(n, 0):], query)
        if n <= 0:
            return DirectExp().predict(x[:0], y[:0], query)
        return DirectExp().predict(self.x[-n:], self.y[-n:], query)

    # action choice ------------------------------------------------------------------
    def choose_action(self, t, raw0):
        w = self.world
        default = float(ORDINARY[w.ordinary_draw[t]])
        if self.question is None:
            return default
        q = self.question
        x, y = self.ctx()
        z = all_actions(raw0)
        u, v = q["u"].predict(x, y, z), q["v"].predict(x, y, z)
        d = np.abs(np.clip(u, -1, 1) - np.clip(v, -1, 1))
        sig = self.sigma_hat()
        s = np.array([sig[float(a)] for a in ACTIONS])
        pol = self.policy
        if pol == "Random":
            p = np.full(5, .2)
        else:
            p = np.full(5, .04)
            if pol == "Fixed":
                p[4] += .8
            elif pol == "Disagreement":
                p[int(np.argmax(d))] += .8
            else:  # Inquiry / InquiryNoSpend: estimated per-observation log-evidence growth Delta^2/(8 sigma^2)
                p[int(np.argmax(d ** 2 / s ** 2))] += .8
        a = float(ACTIONS[int(np.searchsorted(np.cumsum(p), w.uniform[t, 0] * p.sum()))])
        return a

    # endogenous question opening -----------------------------------------------------
    def maybe_open(self):
        if self.policy in ("NoStructure", "Guard", "Oracle") or self.question is not None or self.assigned is not None:
            return
        x, y = self.ctx()
        if len(y) < 12:
            return
        ex = self.explanations()
        if len(ex) < 2:
            return
        w = self.posterior(ex, x, y)
        order = np.argsort(-w)
        if self.policy == "CommitEarly":
            if len(y) >= 8:
                self.assigned = ex[order[0]]
                self.chain.append({"event": "commit_early", "seen": self.seen, "explanation": ex[order[0]].label,
                                   "posterior": float(w[order[0]])})
                self.open_monitor()
            return
        if w[order[0]] >= .95:
            if len(y) >= 16:
                self.assigned = ex[order[0]]
                self.chain.append({"event": "assign_by_evidence", "seen": self.seen, "explanation": ex[order[0]].label,
                                   "posterior": float(w[order[0]])})
                self.open_monitor()
            return
        if self.policy == "Passive" or self.abstain_ctx == self.ctx_start:
            return
        uo, vo = ex[order[0]], ex[order[1]]
        u, v = Frozen(uo, x, y), Frozen(vo, x, y)
        ref = x[-16:]
        sig = self.sigma_hat()
        info, dmax = [], 0.
        for a in ACTIONS:
            z = ref.copy(); z[:, 4] = a
            d = np.clip(u.predict(x, y, z), -1, 1) - np.clip(v.predict(x, y, z), -1, 1)
            info.append(float(np.mean(d ** 2)) / sig[float(a)] ** 2)
            dmax = max(dmax, float(np.abs(d).max()))
        cap = min(2., max(1.25 * dmax, 1e-3))
        i = self.opened + 1
        thr = 40. if self.policy == "InquiryNoSpend" else i * (i + 1) / ALPHA
        # expected observations to reach the threshold if one frozen explanation were exact:
        # growth ~ E[z]^2/(2 Var z) with E[z]=d^2/(4cap), sd(z)=|d| sigma/(2cap)  ->  d^2/(8 sigma^2)
        need = 8 * math.log(thr) / max(max(info), 1e-9)
        rec = {"index": i, "seen": self.seen, "pair": [u.label, v.label], "posterior": [float(w[order[0]]), float(w[order[1]])], "cap": cap,
               "info_per_action": info, "expected_observations": need, "threshold": thr}
        if need > HORIZON:
            rec["outcome"] = "abstain"
            tick = time.process_time()
            k = self.world.regime(self.t)
            rec["true_risk"] = [true_risk(self.world, k, lambda z: u.predict(x, y, z), ("a", self.seen)),
                                true_risk(self.world, k, lambda z: v.predict(x, y, z), ("a", self.seen))]
            self.eval_cpu += time.process_time() - tick
            self.abstained.append(rec)
            self.abstain_ctx = self.ctx_start
            self.snapshots.append({"t": self.t, "u": u, "v": v, "x": x.copy(), "y": y.copy(), "sigma": dict(sig),
                                   "index": i, "need": need, "abstain": True, "cap": cap})
            return
        self.opened += 1
        rec.update({"actions": [], "outcome": None})
        self.snapshots.append({"t": self.t, "u": u, "v": v, "x": x.copy(), "y": y.copy(), "sigma": dict(sig),
                               "index": i, "need": need, "abstain": False, "cap": cap})
        self.question = {"u": u, "v": v, "uo": uo, "vo": vo, "bet": Bet(thr), "rec": rec, "n": 0, "cap": cap}
        self.questions.append(rec)

    def open_monitor(self):
        # absolute check against recent direct learning; cap fixed from current context before monitoring
        x, y = self.ctx()
        ref = x[-16:]
        cap = 1e-3
        for a in ACTIONS:
            z = ref.copy(); z[:, 4] = a
            d = np.clip(self.assigned.predict(x, y, z), -1, 1) - np.clip(DirectExp().predict(self.x[-24:], self.y[-24:], z), -1, 1)
            cap = max(cap, float(np.abs(d).max()))
        self.monitor = {"bet": Bet(40.), "n": 0, "since": self.seen, "cap": min(2., 1.25 * cap)}

    # one environment step -------------------------------------------------------------
    def step(self, t, prev_a, prev_y):
        w = self.world
        self.t = t
        raw0 = w.raw(t, 0., prev_a, prev_y)
        a = self.choose_action(t, raw0)
        raw = raw0.copy(); raw[4] = a
        q = raw[None]
        pred = self.predict(q)[0]
        x, y_ctx = self.ctx()
        pre = {}
        if self.question is not None:
            qq = self.question
            pre["q"] = (float(np.clip(qq["u"].predict(x, y_ctx, q)[0], -1, 1)), float(np.clip(qq["v"].predict(x, y_ctx, q)[0], -1, 1)))
        if self.monitor is not None and self.assigned is not None:
            pre["m"] = (float(np.clip(self.assigned.predict(x, y_ctx, q)[0], -1, 1)),
                        float(np.clip(DirectExp().predict(self.x[-24:], self.y[-24:], q)[0], -1, 1)))
        y = w.outcome(t, a, raw)
        if abs(a) > .75:
            self.extreme += 1
        # bounded per-observation score z = D/|u-v| = sign(u-v)(u+v-2y)/4 in [-1,1]
        if "q" in pre:
            u_, v_ = pre["q"]
            qq = self.question
            qq["n"] += 1
            qq["rec"]["actions"].append(a)
            qq["bet"].update(score(u_, v_, y, qq["cap"]))
            if qq["bet"].decision or qq["n"] >= HORIZON:
                self.close_question()
        if "m" in pre:
            m_, d_ = pre["m"]
            mon = self.monitor
            mon["n"] += 1
            mon["bet"].update(score(m_, d_, y, mon["cap"]))
            if mon["bet"].decision == 1:     # assigned explanation pointwise worse than recent direct learning
                self.chain.append({"event": "revise_unassign", "seen": self.seen, "explanation": self.assigned.label,
                                   "monitor_observations": mon["n"]})
                self.assigned = None
                self.monitor = None
                self.ctx_start = len(self.y) - 8
            elif mon["bet"].decision == -1:
                self.monitor = None          # assigned explanation confirmed against recent direct learning
        return a, y, pred, raw

    def close_question(self):
        qq = self.question
        rec = qq["rec"]
        rec["observations"] = qq["n"]
        rec["decision"] = int(qq["bet"].decision)
        rec["wealth"] = qq["bet"].wealth.tolist()
        if qq["bet"].decision:
            # decision +1: evidence that u is worse -> v kept; -1: v worse -> u kept
            keep = qq["v"] if qq["bet"].decision == 1 else qq["u"]
            drop = qq["u"] if qq["bet"].decision == 1 else qq["v"]
            tick = time.process_time()   # evaluator-only correctness, never read by the Core
            x, y = self.ctx()
            k = self.world.regime(self.t)
            rec["true_regime"] = k
            rec["true_risk_kept"] = true_risk(self.world, k, lambda z: keep.predict(x, y, z), ("q", self.seen))
            rec["true_risk_rejected"] = true_risk(self.world, k, lambda z: drop.predict(x, y, z), ("q", self.seen))
            self.eval_cpu += time.process_time() - tick
            rec["outcome"] = "decided"
            rec["kept"], rec["rejected"] = keep.label, drop.label
            self.assigned = qq["vo"] if qq["bet"].decision == 1 else qq["uo"]
            self.decisions += 1
            self.chain.append({"event": "question_decided", "seen": self.seen, "kept": keep.label, "rejected": drop.label,
                               "question": rec["index"], "observations": qq["n"]})
            self.open_monitor()
        else:
            rec["outcome"] = "undecided"
            tick = time.process_time()
            x, y = self.ctx()
            k = self.world.regime(self.t)
            rec["true_risk"] = [true_risk(self.world, k, lambda z: qq["u"].predict(x, y, z), ("u", self.seen)),
                                true_risk(self.world, k, lambda z: qq["v"].predict(x, y, z), ("u", self.seen))]
            self.eval_cpu += time.process_time() - tick
        self.question = None

    def end_segment(self, point):
        """v3.4 segment bookkeeping (Core.end_segment) and Phase B fresh confirmation, except that the
        Core's own probe observations (actions outside the ordinary support) are excluded from the
        stored segment used for structure estimation and from stored past-context knowledge."""
        if point - self.cut < 32:
            return
        x, y = self.x[self.cut:point].copy(), self.y[self.cut:point].copy()
        keep = np.abs(x[:, 4]) <= .5 + 1e-9
        if keep.sum() >= 24:
            x, y = x[keep], y[keep]
        fits, rep = {}, {}
        for k in KINDS:
            z = design(x, k)
            fits[k] = reg(z, y, .25)
            if self.live is not None and self.live.kind == k:
                p = self.live.basis @ self.live.basis.T
                rep[k] = reg(z, y, 2 * (np.eye(len(p)) - p) + .20 * p)
            else:
                rep[k] = fits[k]
        self.segments.append({"x": x, "y": y, "fits": fits, "assisted": rep, "lineage": None})
        self.segment_count += 1
        self.segments = self.segments[-14:]
        self.boundaries.append(point)
        self.events.append({"event": "boundary", "seen": self.seen, "inferred": point})
        self.cut = point
        self.streak = 0
        # Phase B fresh-segment confirmation (same rule as ScopedCore.end_segment)
        if self.pending_bank is not None:
            tick = time.process_time()
            frames, gains, labels, learned = self.pending_bank
            g = self.fresh_gain(frames, self.segments[-1])
            if g:
                gains.append((float(np.mean([a for a, _ in g])), float(np.mean([b for _, b in g]))))
            if len(gains) == self.FRESH:
                orient = [a for a, _ in gains]
                need = self.FRESH - 1 if self.attempts == 1 else self.FRESH
                ok = (sum(a > 0 for a in orient) >= need and float(np.mean(orient)) > .001
                      and float(np.mean([b for _, b in gains])) > 0)
                self.events.append({"event": "commit" if ok else "reject", "seen": self.seen, "fresh_gains": gains[:],
                                    "frames": [f.key for f in frames], "K": len(frames), "attempt": self.attempts})
                if ok:
                    self.bank = frames
                    self.archive.extend(frames)
                    self.bank_meta.append({"seen": self.seen, "frames": [f.key for f in frames], "kind": frames[0].kind,
                                           "parents": [f.parent for f in frames], "segment_labels": labels})
                    self.chain.append({"event": "structure_committed", "seen": self.seen, "frames": [f.key for f in frames],
                                       "parents": [f.parent for f in frames],
                                       "question_rejections_in_window": sum(1 for c in self.chain if c["event"] == "question_decided"
                                                                            and c["seen"] > self.seen - 600 and c.get("kept") == "Direct")})
                self.pending_bank = None
            self.cpu["prospective"] += time.process_time() - tick
        seg = self.segments[-1]
        m = Library(seg, self.seen, self.segment_count)
        if self.world is not None:  # evaluator-only label for metrics and the Oracle arm only
            m.regime = self.world.regime(int(point) - 1)
        self.library.append(m)
        self.library = self.library[-14:]
        self.abstain_ctx = None
        if self.question is not None:
            self.question["rec"]["outcome"] = "interrupted_by_boundary"
            self.question["rec"]["observations"] = self.question["n"]
            self.question = None
        if self.assigned is not None:
            self.chain.append({"event": "boundary_release", "seen": self.seen, "explanation": self.assigned.label})
        self.assigned = None
        self.monitor = None


# ------------------------------------------------------------------ evaluator
def true_risk(world, k, fn, key):
    raw, _ = world.panel(("risk", key), k, 96)
    z = np.concatenate([np.column_stack((raw[:, :4], np.full(len(raw), a), raw[:, 5:])) for a in ACTIONS])
    return float(np.mean((np.clip(fn(z), -1, 1) - world.mean(z, k)) ** 2))


def run_policy(world, policy):
    core = Guard() if policy == "Guard" else ActiveCore(policy, world)
    n = int(world.edges[-1])
    prev_a = prev_y = 0.
    losses, held, acts = [], [], []
    xs, ys = [], []
    for t0 in range(0, n, 8):
        if t0 % 32 == 0:
            k = world.regime(t0)
            q, tq = world.panel(("held", t0), k, 64, (-1., 1.))
            o, to = world.panel(("ord", t0), k, 64, ORDINARY)
            held.append({"seen": t0, "regime": k, "mse": mse(core.predict(q), tq), "ordinary": mse(core.predict(o), to)})
        X, Y = [], []
        for t in range(t0, min(t0 + 8, n)):
            if policy == "Guard":
                raw = world.raw(t, float(ORDINARY[world.ordinary_draw[t]]), prev_a, prev_y)
                pred = core.predict(raw[None])[0]
                y = world.outcome(t, raw[4], raw)
                a = raw[4]
            else:
                a, y, pred, raw = core.step(t, prev_a, prev_y)
                # per-action residual of the Core's own used prediction (operational, no hidden info)
                core.resid[float(a)].append(y - pred)
            losses.append((y - pred) ** 2)
            acts.append(a)
            X.append(raw); Y.append(y)
            prev_a, prev_y = a, y
        X, Y = np.array(X), np.array(Y)
        if policy == "Guard":
            core.observe(X, Y)
        else:
            core.observe(X, Y)
            core.maybe_open()
        xs.append(X); ys.append(Y)
    return core, np.array(losses), held, np.array(acts), np.concatenate(xs), np.concatenate(ys)


def replay(world, snap, policy):
    """Counterfactual: the same frozen question (same explanations, same context data, same time) asked
    with a different action policy under common random numbers. Stops at decision, horizon, or the true
    regime change (censored)."""
    t0 = snap["t"]
    k0 = world.regime(t0)
    x, y = snap["x"].copy(), snap["y"].copy()
    u, v = snap["u"], snap["v"]
    i = snap["index"]
    thr = 40. if policy == "InquiryNoSpend" else i * (i + 1) / ALPHA
    bet = Bet(thr)
    sig = dict(snap["sigma"])
    res = {a: [] for a in sig}
    prev_a, prev_y = float(x[-1, 4]), float(y[-1])
    n = 0
    end = int(world.edges[np.searchsorted(world.edges[1:], t0, side="right") + 1])
    acts = []
    for t in range(t0, min(end, t0 + HORIZON, int(world.edges[-1]))):
        raw0 = world.raw(t, 0., prev_a, prev_y)
        z = all_actions(raw0)
        pu, pv = np.clip(u.predict(x, y, z), -1, 1), np.clip(v.predict(x, y, z), -1, 1)
        d = np.abs(pu - pv)
        s = np.array([max(.02, np.sqrt(np.mean(np.square(res[float(a)][-60:]))) if len(res[float(a)]) >= 4 else sig[float(a)]) for a in ACTIONS])
        if policy == "Random":
            p = np.full(5, .2)
        else:
            p = np.full(5, .04)
            if policy == "Fixed":
                p[4] += .8
            elif policy == "Disagreement":
                p[int(np.argmax(d))] += .8
            else:
                p[int(np.argmax(d ** 2 / s ** 2))] += .8
        ai = int(np.searchsorted(np.cumsum(p), world.uniform[t, 1] * p.sum()))
        a = float(ACTIONS[ai])
        raw = raw0.copy(); raw[4] = a
        yy = world.outcome(t, a, raw)
        bet.update(score(float(pu[ai]), float(pv[ai]), yy, snap["cap"]))
        res[a].append(yy - .5 * (pu[ai] + pv[ai]))
        n += 1
        acts.append(a)
        x = np.vstack((x, raw)); y = np.r_[y, yy]
        prev_a, prev_y = a, yy
        if bet.decision:
            break
    out = {"policy": policy, "observations": n, "decision": int(bet.decision), "extreme": int(sum(abs(a) > .75 for a in acts)),
           "censored_by_change": (not bet.decision) and n < HORIZON, "threshold": thr}
    if bet.decision:
        keep, drop = (v, u) if bet.decision == 1 else (u, v)
        out["true_risk_kept"] = true_risk(world, k0, lambda zz: keep.predict(x, y, zz), ("r", t0))
        out["true_risk_rejected"] = true_risk(world, k0, lambda zz: drop.predict(x, y, zz), ("r", t0))
    return out


def job(stage, family, root, out):
    check_root(stage, root)
    world = ActiveWorld(family, root)
    res = {"family": family, "root": root, "stage": stage, "edges": world.edges.tolist(),
           "schedule": [k for _, k in world.schedule], "policies": {}}
    arrays = {}
    for pol in POLICIES:
        t = time.process_time()
        core, losses, held, acts, X, Y = run_policy(world, pol)
        cpu = time.process_time() - t - getattr(core, "eval_cpu", 0.)
        seg = []
        seen_regimes = set()
        for j, (a, b) in enumerate(zip(world.edges[:-1], world.edges[1:])):
            k = world.schedule[j][1]
            rec = {"segment": j, "regime": k, "group": world.group(k), "recurrent": k in seen_regimes,
                   "post_change_loss": float(np.mean(losses[a:a + 64])), "segment_loss": float(np.mean(losses[a:b])),
                   "extreme_actions": int(np.sum(np.abs(acts[a:b]) > .75))}
            seen_regimes.add(k)
            if pol != "Guard":
                ch = [c for c in core.chain if a <= c["seen"] < b + 8]
                rec["chain"] = [c["event"] for c in ch]
                lib_regime = {m.label: getattr(m, "regime", None) for m in core.library}
                rec["recovered"] = any(c["event"] in ("question_decided", "assign_by_evidence", "commit_early") and
                                       lib_regime.get(c.get("kept", c.get("explanation"))) == k for c in ch)
                first = next((c["seen"] for c in ch if c["event"] in ("question_decided", "assign_by_evidence", "commit_early")), None)
                rec["assign_delay"] = None if first is None else int(first - a)
            seg.append(rec)
        entry = {"cpu": cpu, "mean_loss": float(losses.mean()), "held": held, "segments": seg,
                 "extreme_actions": int(np.sum(np.abs(acts) > .75)), "train_sha": array_hash([X, Y])}
        if pol != "Guard":
            # true-risk correctness of every decided question (evaluator-only, after the fact)
            entry.update({"questions": core.questions, "abstained": core.abstained, "eval_cpu": core.eval_cpu, "chain": core.chain, "decisions": core.decisions,
                          "bank_commits": [e for e in core.events if e["event"] in ("commit", "reject")],
                          "bank_final": [f.key for f in core.bank], "library": len(core.library)})
        res["policies"][pol] = entry
        if pol == "Inquiry":
            t = time.process_time()
            res["replay"] = []
            for snap in core.snapshots:
                k = world.regime(snap["t"])
                row = {"t": snap["t"], "index": snap["index"], "abstain": snap["abstain"], "need": snap["need"],
                       "pair": [snap["u"].label, snap["v"].label], "regime": k,
                       "true_risk_pair": [true_risk(world, k, lambda zz: snap["u"].predict(snap["x"], snap["y"], zz), ("p", snap["t"])),
                                          true_risk(world, k, lambda zz: snap["v"].predict(snap["x"], snap["y"], zz), ("p", snap["t"]))],
                       "runs": {p: replay(world, snap, p) for p in REPLAY}}
                res["replay"].append(row)
            res["replay_cpu"] = time.process_time() - t
        arrays[f"{pol}/x"] = X; arrays[f"{pol}/y"] = Y
    ck = out / f"{family}__{root}.npz"
    np.savez_compressed(ck, **arrays)
    res["checkpoint"] = {"file": ck.name, "sha256": sha(ck.read_bytes())}
    dump(out / f"{family}__{root}.json", res)
    return family, root


if __name__ == "__main__":
    stage, run = sys.argv[1], sys.argv[2]
    fams = sys.argv[3].split(",") if len(sys.argv) > 3 else FAMILIES
    rr = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(roots(stage))
    extra = [STUDY / "contracts/INQUIRY_CONTRACT.json"] if (STUDY / "contracts/INQUIRY_CONTRACT.json").exists() else []
    out = run_path(run, f"Phase E/F integrated inquiry ({stage})", ["common_sri.py", "world_sri.py", "bank_sri.py", "scoped_sri.py", "active_sri.py"], extra)
    jobs = [(stage, f, r, out) for r in rr for f in fams]
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        for res in ex.map(job, *zip(*jobs)):
            print(*res, flush=True)
    dump(out / "completion.json", {"jobs": len(jobs), "failed": 0, "elapsed": time.perf_counter() - t})
