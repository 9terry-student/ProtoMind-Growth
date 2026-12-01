"""Study C: open learner growth in open-phi worlds (pre-registration HYPOTHESES_PREREGISTERED_F015O_C.json).
Roots: fixed 990601-990620, recurring 990621-990640, none 990641-990660. 8 eras; per era: 3 NEW probe families are
learned from n = 1, 2, 4 episodes by every method from the library state BEFORE the era (evaluation only, never
stored), then 3 NEW parent families are learned from 4 episodes with the full learner (phi-mixture prior) and stored.
Methods: fresh | reuse (stored family cells) | phi_single (one phi-cell) | phi_mix (CRP phi-mixture, LCN-1) |
oracle_phi (true law of the family's group; EVALUATOR upper bound; = fresh in 'none').
Costs: objective evaluations of probe and parent fits (candidate evaluation), phi-cell refits (BLR fits), storage
(family cells + phi-cells), revalidation (assignment checks of stored families each era)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from worlds_c import CWorld  # noqa: E402  (EVALUATOR_ONLY)
from lcn1 import phi as P  # noqa: E402
import budget15 as B  # noqa: E402

REG = dict(fixed=range(990601, 990621), recurring=range(990621, 990641), none=range(990641, 990661))
ERAS, NPAR, NPROBE, NS = 8, 3, 3, (1, 2, 4)
METHODS = ("fresh", "reuse", "phi_single", "phi_mix", "oracle_phi")


def oracle_prior(W, fam, relax=0.1, grid=np.linspace(0.3, 1.2, 14)):
    g = W.law_prior(fam["group"])
    if g is None:
        return P.Prior()
    dw = grid[1] - grid[0]; comps = []
    for om in grid:
        rho = np.exp(-g["c"] * om); comps.append((1.0, np.array([rho, om, g["kappa"] * rho * np.cos(om)]), np.diag([1e-4, (dw / 2) ** 2 + 1e-4, 0.02 ** 2 + 1e-4])))
    return P.Prior(P.scaled(comps, 1 - relax))


def run(job):
    root, regime = job["root"], job["regime"]; W = CWorld(root, regime); lib, covs = [], []; eras = []
    for e in range(ERAS):
        c0 = dict(P.COUNT)
        mix = P.PhiMixture(lib) if lib else None
        priors = dict(fresh=P.Prior(), reuse=P.reuse_prior(lib, covs), phi_single=P.single_prior(lib), phi_mix=mix.prior() if mix else P.Prior())
        prior_cost = P.COUNT["evals"] - c0["evals"]
        probes = []
        for i in range(NPROBE):
            fam = W.family(e, "probe", i); x, y = W.data(fam, 4, 0, e * 100 + i); xt, yt = W.data(fam, 16, 1, e * 100 + i)
            chi_t = np.array([fam["rho"], fam["omega"], fam["z"]]); rec = dict(fam={k: fam[k] for k in ("rho", "omega", "z", "group")},
                                                                                floor=P.nmse(chi_t, x, y, xt, yt), m={})
            for meth in METHODS:
                pr = priors[meth] if meth != "oracle_phi" else oracle_prior(W, fam)
                for n in NS:
                    k0 = P.COUNT["evals"]; chi, J = P.fit_family(x[:n], y[:n], pr)
                    rec["m"][f"{meth}/{n}"] = dict(nmse=P.nmse(chi, x[:n], y[:n], xt, yt), err=float(np.abs(chi - chi_t).max()), evals=P.COUNT["evals"] - k0)
                B.check()
            probes.append(rec)
        k0 = P.COUNT["evals"]; par = []
        for i in range(NPAR):
            fam = W.family(e, "parent", i); x, y = W.data(fam, 4, 0, e * 100 + 50 + i)
            chi, J = P.fit_family(x, y, priors["phi_mix"]); lib.append(chi); covs.append(J)
            par.append(dict(err=float(np.abs(chi - np.array([fam["rho"], fam["omega"], fam["z"]])).max()), group=fam["group"]))
        parent_cost = P.COUNT["evals"] - k0
        mix2 = P.PhiMixture(lib); single = P.PhiCell(lib) if len(lib) >= 3 else None
        eras.append(dict(era=e, probes=probes, parents=par, cost=dict(parent_evals=parent_cost, prior_build_evals=prior_cost),
                         storage=dict(families=len(lib), phi_cells=mix2.n_cells, phi_cells_fitted=sum(c is not None for c in mix2.cells)),
                         single_law=single.law if single else None, mix_sizes=[len(m) for m in mix2.members]))
    return dict(id=job["id"], root=root, regime=regime, eras=eras, groups=W.groups)


def jobs():
    return [dict(id=f"c_{reg}_{r}", root=r, regime=reg, cap_s=900) for reg, rs in REG.items() for r in rs]
