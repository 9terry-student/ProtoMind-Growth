"""Cost-aware operation units (CORE; R010 directive C). Inherits R009 discovery (compression of admitted structures into
templates with argument slots) and replaces the fixed top-2 rule by a compute-budgeted choice:
  value(U)  = R009 compression gain  count(U)(size(U) - 1) - size(U)          (+ usage credit from later lives, if given)
  cost(U)   = number of grammar candidates U instantiates per round = |L|^n_args (x (1 + |ch| + 2) wrappers if n_args <= 2)
  choose units greedily by value / cost under   sum cost <= budget   (budget = |base grammar| x BUDGET_FRAC, per round)
Every sub-template of an admitted structure is itself a template with its own count, so a unit too expensive to
instantiate is replaced by its cheaper sub-templates (decomposition): depth is then rebuilt by vocabulary recursion.
Argument domain L = channels + vocabulary items (as R009) -- the cost is re-evaluated every round as L grows."""
import itertools
import numpy as np
from cps.units import discover, generalise, size as tsize, tkey
from cps.core0 import _subst, _n_args
from .core import RKL, candidates
from .expr import key, has_act, subexprs

BUDGET_FRAC = 1.0


def all_units(structures):
    """every template (size >= 2) with positive compression gain, ranked by gain (R009 discover without the top-k cut)."""
    return discover([s for s in structures if not has_act(s)], top=10 ** 6, min_size=2)


def unit_cost(tmpl, L, n_ch):
    na = _n_args(tmpl)
    return float(L) ** na * ((1 + n_ch + 2) if na <= 2 else 1)


def choose(units, L, n_ch, budget, credit=None):
    """greedy value/cost knapsack. units: [(tmpl, poles, info)]. returns chosen list and a log."""
    rows = []
    for u in units:
        v = u[2]["gain"] + (credit or {}).get(repr(tkey(u[0])), 0.0)
        c = unit_cost(u[0], L, n_ch)
        rows.append((v / c, v, c, u))
    rows.sort(key=lambda r: -r[0])
    used, out, log = 0.0, [], []
    for ratio, v, c, u in rows:
        if v <= 0:
            continue
        ok = used + c <= budget
        log.append(dict(template=repr(u[0]), size=u[2]["size"], n_args=_n_args(u[0]), value=v, cost=c, chosen=ok))
        if ok:
            used += c; out.append((u[0], u[1]))
    return out, log


class RKLU(RKL):
    """RKL-0 with a compute-budgeted unit set re-chosen every round from the carried templates (cfg.unit_pool)."""
    def _cands(self):
        its = self.items if self.cfg.vocab else []
        base = candidates(its, self.d, self.m, self.cfg.poles, self.ops(), (), "all")
        L = self.d + len(its)
        budget = BUDGET_FRAC * len(base)
        chosen, log = choose(self.cfg.unit_pool, L, self.d, budget, getattr(self.cfg, "unit_credit", None))
        self.unit_log = log
        if not chosen:
            return base
        extra = candidates(its, self.d, self.m, self.cfg.poles, self.ops(), chosen, "all")
        return extra


def random_like(units, seed, max_size=6):
    """SHUF control: random templates with the same sizes / argument counts as `units` (R009 failed for size > 3:
    all_templates(6) now enumerates every shape up to 6 operations)."""
    from cps.units import all_templates, number
    rng = np.random.default_rng(seed)
    shapes = {}
    for t in all_templates(max_size):
        tt, npole = number(t)
        shapes.setdefault((tsize(tt), _n_args(tt)), []).append((tt, npole))
    out = []
    used = set()
    for tmpl, poles, info in units:
        k = (info["size"], _n_args(tmpl))
        pool = [s for s in shapes.get(k, []) if repr(tkey(s[0])) != repr(tkey(tmpl)) and repr(tkey(s[0])) not in used]
        if not pool:
            pool = [s for s in shapes.get(k, []) if repr(tkey(s[0])) not in used] or shapes.get(k, [])
        if not pool:
            continue
        tt, npole = pool[int(rng.integers(len(pool)))]
        used.add(repr(tkey(tt)))
        out.append((tt, [0.9] * npole, dict(info, shuffled_from=repr(tkey(tmpl)))))
    return out
