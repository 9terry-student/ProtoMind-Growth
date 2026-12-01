"""R10-G (approved gradient path, registry_r010/GRADIENT_PATH_REGISTRATION_R010.json + GRADIENT_APPROVAL_R010.json).
Same worlds, roots, training prefixes and test sets as A/B (paired with the A/B arms): comp8h 975201-975205, tw 975211-975215.
Arms:
  gru     GRU world model (hidden 32, linear skip), direct recurrent baseline; ne in {8, 16, 64}
  rkl_g   RKL-0 + residual-GRU gradient latent (tried for a target only after the closed-form latent fails there;
          <= 15 fits per life); ne in {16, 64}
torch seeds: model initialisation inside rkl.grad uses the job seed 976601 + k (gradient seed block).
Checkpoints (model + optimizer state) under runs_r010/g/ckpt/<job id>/."""
import os, time
import numpy as np
import torch
import budget10 as B
from common10 import code_hash, geo
from worlds10 import make_world, collect_with_state, hidden_of, functional_formation
from rkl.core import RKL, Config
from rkl.expr import Evaluator, Registry
from rkl.grad import gru_world_model

NTR, NTEST = 64, 32
WORLDS = {"comp8h": (975201, (4, 5, 6, 7)), "tw": (975211, (3, 4, 5, 6))}


def run(job):
    world, root, ne, arm, gseed = job["world"], job["root"], job["ne"], job["arm"], job["gseed"]
    rng = np.random.default_rng(root); W = make_world(world, rng)
    O, A, S = collect_with_state(W, rng, NTR); Ot, At, St = collect_with_state(W, rng, NTEST)
    O, A = O[:ne], A[:ne]; Y = WORLDS[world][1]
    ck = os.path.join(B.RUNS, "g", "ckpt", job["id"]); os.makedirs(ck, exist_ok=True)
    reg = Registry(); t0 = time.process_time(); out = dict(id=job["id"], world=world, root=root, ne=ne, arm=arm, gseed=gseed)
    evte = Evaluator(Ot, At, W.m, reg)
    if arm == "gru":
        nm, model, info = gru_world_model(Evaluator(O, A, W.m, reg), evte, W.d_o, W.m, seed=gseed)
        torch.save(dict(model=model.state_dict(), optimizer=info["opt_state"]), os.path.join(ck, "gru.pt"))
        out.update(train={k: v for k, v in info.items() if k != "opt_state"})
    else:
        core = RKL(W.d_o, W.m, Config(seed=gseed, grad_latent=True, ckpt_dir=ck, check=B.check), reg)
        core.form(Evaluator(O, A, W.m, reg), born=ne)
        nm = core.predict_nmse(Evaluator(O, A, W.m, reg), evte, range(W.d_o))
        out.update(formation=functional_formation(evte, core.all_structures(), hidden_of(world, W, St, Ot)), knowledge=core.export(),
                   grad_events=[e for e in core.events if "grad_G_cf" in e], n_cand_evals=int(core.n_cand_evals))
    out.update(nmse={str(j): nm[j] for j in range(W.d_o)}, nmse_y_geo=geo(nm[j] for j in Y), nmse_all_geo=geo(nm.values()),
               core_cpu_s=time.process_time() - t0,
               code_sha=code_hash(["rkl/core.py", "rkl/expr.py", "rkl/grad.py", "scripts_r010/exp_g.py", "scripts_r010/worlds10.py"]))
    return out


def jobs():
    out, k = [], 0
    for i in range(5):
        for world, (base, _) in WORLDS.items():
            for ne, arm in ((8, "gru"), (16, "gru"), (64, "gru"), (16, "rkl_g"), (64, "rkl_g")):
                out.append(dict(id=f"g_{world}_{arm}_ne{ne}_{base + i}", world=world, root=base + i, ne=ne, arm=arm, gseed=976601 + k))
                k += 1
    return out
