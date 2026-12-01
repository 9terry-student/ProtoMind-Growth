"""R10-E: multi-life accumulation. Can operators the Core created in earlier lives replace human temporal primitives
in later lives, at what cost (parent lives included)?
Chain c (5 chains): lives l = 0..3 in NEW TempWorld10 instances (roots 975801 + 10 c + l: new roles, delay, window,
oscillator, gains), 16 training episodes per life, 32 test episodes. One job = one arm over the whole chain.
Arms (all RKL-0):
  fresh        nothing carried
  carry        operator FAMILIES of every operator admitted in earlier lives of this chain: the last tap position is a free
               slot (1-tap: position 1..11; 2-tap: second tap first+1..11; poles kept)  -- Core generalisation, CORE_GENERATED
  carry_exact  the admitted operators themselves (no generalisation)
  human        human temporal primitives lag_1..6, win_2,4,6,8 every life (HUMAN_SPECIFIED_PRIOR reference)
  rand         random kernels of the same classes / counts as `carry` would hold (control: does WHICH operator matter?)
At most 4 families (most-used first) are carried. Metrics per life: NMSE_y, functional formation, CPU; cumulative CPU."""
import time
import numpy as np
import budget10 as B
from common10 import code_hash, geo
from worlds10 import make_world, collect_with_state, hidden_of, functional_formation
from rkl.core import RKL, Config, candidates
from rkl.expr import key, subexprs
from rkl.expr import Evaluator, Registry
from rkl.distill import LMAX
from exp_ab import human_temporal_ops

NE, NTEST, LIVES, MAXFAM = 16, 32, 4, 4
Y = (3, 4, 5, 6)


class RKLE(RKL):
    """offered (carried / human / random) operators enter the grammar as op(s) for every source s (no wrappers, to bound
    cost: 4 families x 11 members); operators created in THIS life get the full grammar treatment (as in RKL-0)."""
    def _cands(self):
        its = self.items if self.cfg.vocab else []
        own = [k for k in self.ops() if k not in self.cfg.offered]
        C = candidates(its, self.d, self.m, self.cfg.poles, own, (), "all")
        S = [("ch", i) for i in range(self.d)] + [("act", b) for b in range(self.m)] + list(its)
        seen = {key(c) for c in C}
        for k in self.cfg.offered:
            for x in S:
                e = ("kern", k, x)
                if key(e) not in seen:
                    seen.add(key(e)); C.append(e)
        return C


def famkey(b, a):
    taps = sorted(b)
    return (len(taps), tuple(taps[:-1]), tuple(round(float(x), 2) for x in a))


def family(spec):
    """members of an operator family: vary the last tap position, keep coefficients and poles."""
    b, a = spec
    taps = sorted(b)
    vals = [b[t] for t in taps]
    out = []
    lo = taps[-2] + 1 if len(taps) > 1 else 1
    for p in range(lo, LMAX):
        nb = dict(zip(taps[:-1] + [p], vals))
        out.append((nb, a))
    return out


def rand_specs(specs, rng):
    out = []
    for b, a in specs:
        taps = sorted(b)
        if len(taps) == 1:
            nb = {int(rng.integers(1, LMAX)): 1.0}
        else:
            t1 = int(rng.integers(0, LMAX - 2)); nb = {t1: 1.0, int(rng.integers(t1 + 1, LMAX)): float(rng.choice([-1.0, 1.0]))}
        if len(a) == 2:
            r, th = rng.uniform(0.6, 0.95), rng.uniform(0.2, 1.4); na = (2 * r * np.cos(th), -r * r)
        elif len(a) == 1:
            na = (float(rng.uniform(0.3, 1.0)),)
        else:
            na = ()
        out.append((nb, na))
    return out


def run(job):
    c, arm = job["chain"], job["arm"]
    carried = []                       # list of (b, a, uses)
    lives, cum = [], 0.0
    rng_r = np.random.default_rng(975901 + c)
    for l in range(LIVES):
        root = 975801 + 10 * c + l
        rng = np.random.default_rng(root); W = make_world("tw", rng)
        O, A, S = collect_with_state(W, rng, NE); Ot, At, St = collect_with_state(W, rng, NTEST)
        reg = Registry(); ops = []
        uniq = {}
        for b, a, u in carried:                             # one entry per family, usage summed
            k = famkey(b, a)
            uniq[k] = (b, a, uniq.get(k, (None, None, 0))[2] + u)
        fam = sorted(uniq.values(), key=lambda x: -x[2])[:MAXFAM] if arm in ("carry", "rand") else sorted(carried, key=lambda x: -x[2])[:MAXFAM]
        if arm == "human":
            ops = human_temporal_ops(reg)
        elif arm in ("carry", "carry_exact", "rand") and fam:
            specs = [(b, a) for b, a, _ in fam]
            if arm == "rand":
                specs = rand_specs(specs, rng_r)
            members = [m for s in specs for m in (family(s) if arm in ("carry", "rand") else [s])]
            for b, a in members:
                k = reg.add_kern(b, a, origin="CARRIED" if arm != "rand" else "RANDOM_CONTROL"); reg.kern[k]["status"] = "admitted"; ops.append(k)
        t0 = time.process_time()
        B.STATE.update(life=l, arm=arm)
        core = RKLE(W.d_o, W.m, Config(seed=root, ops=ops, offered=list(ops), check=B.check), reg).form(Evaluator(O, A, W.m, reg), born=NE)
        cpu = time.process_time() - t0; cum += cpu
        evte = Evaluator(Ot, At, W.m, reg)
        nm = core.predict_nmse(Evaluator(O, A, W.m, reg), evte, range(W.d_o))
        form = functional_formation(evte, core.all_structures(), hidden_of("tw", W, St, Ot))
        used_ops = sorted({x[1] for f in core.all_structures() for x in [f] + subexprs(f) if x[0] == "kern"})
        created = {k: v for k, v in reg.kern.items() if v.get("status") == "admitted" and k not in ops}
        for k in created:                                   # this life's own creations join the chain's knowledge
            carried.append((dict(reg.kern[k]["b"]), tuple(reg.kern[k]["a"]), 1))
        used_fams = {famkey(reg.kern[k]["b"], reg.kern[k]["a"]) for k in used_ops if reg.kern[k].get("origin") == "CARRIED"}
        for i, (b, a, u) in enumerate(carried):            # usage credit: a member of this family was admitted
            if famkey(b, a) in used_fams:
                carried[i] = (b, a, u + 1)
        B.STATE["lives"] = lives
        lives.append(dict(life=l, root=root, nmse_y_geo=geo(nm[j] for j in Y), nmse={str(j): nm[j] for j in range(W.d_o)},
                          formation=form, cpu_s=cpu, cum_cpu_s=cum, n_ops_offered=len(ops), used_ops=used_ops,
                          created=list(created), structures=core.export()["structures"], world=dict(delta=W.delta, w=W.w,
                          rho=W.rho, theta=W.theta)))
    return dict(id=job["id"], chain=c, arm=arm, lives=lives,
                code_sha=code_hash(["rkl/core.py", "rkl/expr.py", "rkl/distill.py", "rkl/latent.py", "scripts_r010/exp_e.py"]))


def jobs():
    return [dict(id=f"e_{arm}_{c}", chain=c, arm=arm, cap_s=1200) for c in range(5)
            for arm in ("carry", "human", "fresh", "carry_exact", "rand")]
