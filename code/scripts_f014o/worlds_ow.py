"""S2 open-world (OW) evaluator worlds. EVALUATOR_ONLY (code/lcn0 never imports this file).

A world has a hidden GENERATIVE STRUCTURE phi of its mechanisms (the thing a learner can learn about learning):
  leak family K:      p_i   = p*   + N(0, 0.012^2)                  (shared leak scale)
  resonance family R: rho_i = rho* + N(0, 0.004^2), theta_i ~ U(0.35, 1.1); zero = rho_i cos theta_i (physics)
  delay family D:     d_i   = u * k_i, k_i in {1, 2, 3, 4}           (shared base unit u)
  notch family N:     zeros r_i e^{+-i phi_i}, r_i = r* + N(0, 0.004^2), phi_i ~ U(0.5, 1.4)   (APPEARS ONLY FROM ERA 4)
Every ERA (= life) introduces two NEW mechanisms (never seen before), so the world never stops producing new structure,
while task difficulty is held fixed: every task is a depth-2 composition of two mechanisms of one source channel, 4 tasks
per life, the same noise, the same episode length.
An unobserved REGIME (context) alternates across eras: in regime B every pole-like parameter shifts (p + 0.06,
rho + 0.03, r + 0.03) - a context that acts on many mechanisms at once.
Held-out PROBES (evaluation only, never trained on by the chain): before an era's training, the learner's library copy
learns 4 probe tasks containing the era's NEW mechanisms from ONE episode: 2 x [new o old] and 2 x [new o new'];
16 test episodes. The [new o new'] probes contain no previously seen mechanism, so any gain there is learning-to-learn
(phi-level), not reuse of specific old knowledge or reactivation of an old regime.
Observation noise is raised (process noise 0.12 on targets) so that one episode does not saturate a fresh learner.
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import os, sys
import numpy as np
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "scripts_r012"))
from worlds12 import Life, _delay  # noqa: E402

FAM_SEQ = [("K", "R", "D"), ("K", "R"), ("D", "K"), ("R", "K"), ("N", "R"), ("N", "K"), ("N", "D"), ("R", "N")]
REGIME = [0, 0, 1, 0, 1, 1, 0, 1]
NOISE = (0.12, 0.12, 0.12, 0.12)
SHIFT = dict(p=0.06, rho=0.03, r=0.03)


class OWUniverse:
    def __init__(self, root):
        r = np.random.default_rng([root, 41, 0]); self.root = root
        self.rho = float(r.uniform(0.86, 0.91)); self.p = float(r.uniform(0.72, 0.84)); self.u = int(r.choice([5, 6, 7])); self.rz = float(r.uniform(0.8, 0.88))
        self.mechs = {}; ks = [1, 2, 3, 4]; self.era_new = {}
        for e, fams in enumerate(FAM_SEQ):
            self.era_new[e] = []
            for f in fams:
                mid = f"{f}{len(self.mechs)}"
                if f == "K":
                    par = dict(p=float(self.p + r.normal(0, 0.012)))
                elif f == "R":
                    par = dict(rho=float(self.rho + r.normal(0, 0.004)), th=float(r.uniform(0.35, 1.1)))
                elif f == "D":
                    par = dict(d=int(self.u * ks.pop(0)))
                else:
                    par = dict(r=float(self.rz + r.normal(0, 0.004)), ph=float(r.uniform(0.5, 1.4)))
                self.mechs[mid] = dict(fam=f, era=e, par=par); self.era_new[e].append(mid)
        self.era = 0

    def set_era(self, e):
        self.era = e; return self

    def regime(self):
        return REGIME[self.era]

    def eff(self, mid):
        m = self.mechs[mid]; p = dict(m["par"]); b = self.regime()
        if b:
            if "p" in p:
                p["p"] = min(p["p"] + SHIFT["p"], 0.97)
            if "rho" in p:
                p["rho"] = min(p["rho"] + SHIFT["rho"], 0.97)
            if "r" in p:
                p["r"] = min(p["r"] + SHIFT["r"], 0.97)
        return m["fam"], p

    def apply(self, mid, x):
        f, p = self.eff(mid)
        if f == "K":
            return lfilter([2 * (1 - p["p"])], [1.0, -p["p"]], x, axis=1)
        if f == "R":
            c = np.cos(p["th"]); return lfilter(3 * (1 - p["rho"]) * np.array([1.0, -p["rho"] * c]), [1.0, -2 * p["rho"] * c, p["rho"] ** 2], x, axis=1)
        if f == "D":
            return _delay(x, p["d"])
        b = np.array([1.0, -2 * p["r"] * np.cos(p["ph"]), p["r"] ** 2]); return lfilter(b / b.sum(), [1.0], x, axis=1)

    def ev(self, tree, X, A):
        if tree[0] == "x":
            return X[:, :, tree[1]]
        return self.apply(tree[1], self.ev(tree[2], X, A))

    def true_factors(self):
        """EVALUATOR_ONLY: true factor values of every mechanism introduced so far, under the current regime."""
        out = []
        for mid, m in self.mechs.items():
            if m["era"] > self.era:
                continue
            f, p = self.eff(mid)
            if f == "K":
                out.append(("pole", p["p"]))
            elif f == "R":
                out += [("pair", p["rho"], p["th"]), ("zero", p["rho"] * np.cos(p["th"]))]
            elif f == "D":
                out.append(("delay", p["d"]))
            else:
                out.append(("zpair", p["r"], p["ph"]))
        return out


def train_tasks(uni, e, rng):
    new = uni.era_new[e]; old = [m for m, v in uni.mechs.items() if v["era"] < e]
    pool = old if old else new
    def T(a, b):
        return ("m", a, ("m", b, ("x", int(rng.integers(3)))))
    ts = [T(new[0], str(rng.choice(pool))), T(new[1], str(rng.choice(pool))), T(new[0], new[1]), T(str(rng.choice(pool)), str(rng.choice(pool)))]
    return ts


def probe_tasks(uni, e, rng):
    new = uni.era_new[e][:2]; old = [m for m, v in uni.mechs.items() if v["era"] < e] or new
    def T(a, b):
        return ("m", a, ("m", b, ("x", int(rng.integers(3)))))
    return [T(new[0], str(rng.choice(old))), T(str(rng.choice(old)), new[1]), T(new[0], new[1]), T(new[1], new[0])], ["new_old", "new_old", "new_new", "new_new"]


def ow_life(uni, tasks, seed):
    return Life(uni, tasks, seed, noise=NOISE)


TOLW = dict(pole=(0.03,), pair=(0.03, 0.05), zero=(0.06,), zpair=(0.04, 0.06), delay=(0,))


def ow_audit(core, uni, used):
    tf = uni.true_factors(); lib = core.lib; tot = 0; hit = 0
    for cid in used:
        c = lib.cells.get(cid)
        if c is None:
            continue
        v = [core.vals[cid]] if c["type"] == "delay" else list(np.atleast_1d(core.vals[cid]))
        tot += 1
        for g in tf:
            if g[0] == c["type"] and (int(round(v[0])) == int(g[1]) if c["type"] == "delay" else all(abs(a - b) < t for a, b, t in zip(v, g[1:], TOLW[c["type"]]))):
                hit += 1; break
    return dict(current_true=hit, current_n=tot, precision_current=hit / tot if tot else None)
