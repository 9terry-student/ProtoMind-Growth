"""R10-A/B: minimal integrated architecture (RKL-0) vs CPS-0, human temporal primitives and a direct learner;
representation <-> knowledge interaction by ablation.
Worlds: comp8h (R008 CompWorld8, hidden intermediate; roots 975201-975208) and tw (TempWorld10; roots 975211-975218).
Per root: 64 training episodes are drawn, then 32 test episodes; arms use the first ne in {8, 16, 64} (same test set).
Arms:
  cps0     RKL-0 with M2/M3 off  == CPS-0 (P0 parity)                       grammar only
  cps0T    cps0 + human temporal primitives lag_1..6, win_2,4,6,8 on every source (R009 'CPS-1' proposal)
  rkl      full RKL-0: insufficiency-triggered latent growth, knowledge-conditioned lift, distillation
  rkl_raw  lift without knowledge items (B: does existing knowledge serve as the basis of new representations?)
  rkl_nod  no distillation: latents stay continuous channels (does explicit knowledge matter?)
  direct   ridge on the full raw lift (ungated + channel-gated), CV lambda (strong direct learner, closed form)
Metrics: test NMSE (y channels geo-mean; all channels), FUNCTIONAL formation of hidden quantities (EVALUATOR_ONLY,
|corr| >= 0.95), knowledge components with provenance, CPU and candidate/latent evaluation counts."""
import time
import numpy as np
import budget10 as B
from common10 import code_hash, geo
from worlds10 import make_world, collect_with_state, hidden_of, functional_formation
from rkl.core import RKL, Config
from rkl.expr import Evaluator, Registry
from rkl.baselines import direct_ridge

NTR, NTEST = 64, 32
WORLDS = {"comp8h": (975201, (4, 5, 6, 7)), "tw": (975211, (3, 4, 5, 6))}
ARMS = ("cps0", "cps0T", "rkl", "rkl_raw", "rkl_nod", "direct")


def human_temporal_ops(reg):
    ids = [reg.add_kern({k: 1.0}, (), origin="HUMAN") for k in range(1, 7)]
    ids += [reg.add_kern({i: 1.0 / w for i in range(w)}, (), origin="HUMAN") for w in (2, 4, 6, 8)]
    for k in ids:
        reg.kern[k]["status"] = "admitted"
    return ids


def arm_config(arm, reg, seed):
    base = dict(seed=seed, check=B.check)
    if arm == "cps0":
        return Config(latent=False, **base)
    if arm == "cps0T":
        return Config(latent=False, ops=human_temporal_ops(reg), **base)
    if arm == "rkl":
        return Config(**base)
    if arm == "rkl_raw":
        return Config(lift="raw", **base)
    if arm == "rkl_nod":
        return Config(distill=False, **base)
    raise ValueError(arm)


def run(job):
    world, root, ne, arm = job["world"], job["root"], job["ne"], job["arm"]
    rng = np.random.default_rng(root); W = make_world(world, rng)
    O, A, S = collect_with_state(W, rng, NTR); Ot, At, St = collect_with_state(W, rng, NTEST)
    O, A, S = O[:ne], A[:ne], S[:ne]
    Y = WORLDS[world][1]; d, m = W.d_o, W.m
    t0 = time.process_time()
    out = dict(id=job["id"], world=world, root=root, ne=ne, arm=arm)
    if arm == "direct":
        reg = Registry()
        nm, info = direct_ridge(Evaluator(O, A, m, reg), Evaluator(Ot, At, m, reg), d, m, range(d))
        out.update(direct=info)
        form = None
    else:
        reg = Registry(); cfg = arm_config(arm, reg, root)
        core = RKL(d, m, cfg, reg)
        B.STATE["phase"] = "form"
        core.form(Evaluator(O, A, m, reg), born=ne)
        evte = Evaluator(Ot, At, m, reg)
        nm = core.predict_nmse(Evaluator(O, A, m, reg), evte, range(d))
        form = functional_formation(evte, core.all_structures(), hidden_of(world, W, St, Ot))     # EVALUATOR_ONLY
        out.update(knowledge=core.export(), n_cand_evals=int(core.n_cand_evals), n_latent_evals=int(core.n_latent_evals),
                   log=core.log[-80:])
    out.update(nmse={str(j): nm[j] for j in range(d)}, nmse_y_geo=geo(nm[j] for j in Y), nmse_all_geo=geo(nm.values()),
               formation=form, core_cpu_s=time.process_time() - t0,
               code_sha=code_hash(["rkl/core.py", "rkl/expr.py", "rkl/latent.py", "rkl/distill.py", "rkl/baselines.py",
                                   "scripts_r010/exp_ab.py", "scripts_r010/worlds10.py"]),
               provenance=dict(world="EVALUATOR (worlds10 / R008 CompWorld8)", formation="EVALUATOR_ONLY functional corr",
                               knowledge="CORE_GENERATED except HUMAN temporal ops in cps0T"))
    return out


def jobs():
    out = []
    for i in range(8):                                       # root-major: an early budget stop leaves complete designs
        for ne in (64, 16, 8):
            for world, (base, _) in WORLDS.items():
                for arm in ARMS:
                    out.append(dict(id=f"{world}_{arm}_ne{ne}_{base + i}", world=world, root=base + i, ne=ne, arm=arm))
    return out
