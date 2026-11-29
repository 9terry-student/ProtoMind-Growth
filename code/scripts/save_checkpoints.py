"""Save LOOM model checkpoints (lift definitions + per-action operators + event log) for representative roots.
Deterministic re-runs of P2 root 942001 (identical to the P2 raw results, see regression check)."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import new_run_dir, jdump, utc
from loom0.envs import WORLDS, collect_episode
from loom0.core import LoomCore
from loom0.evaluate import rngs

rid, path = new_run_dir("CHECKPOINTS_LOOM0")
index = []
for env in ("poly", "pend", "hidden", "mode", "noncomm", "chaos", "conserve", "nonconserve"):
    for vname, cfg in (("LOOM_full", {}), ("LOOM_R", dict(families=("prod", "tanh", "mem", "gate", "res")))):
        if vname == "LOOM_R" and env not in ("mode", "pend", "hidden"):
            continue
        rw, rx, re_, cseed, rb = rngs(942001)
        w = WORLDS[env](rw)
        eps = [collect_episode(w, rx) for _ in range(80)]
        core = LoomCore(w.d_o, w.m, cseed, cfg=cfg)
        for e in eps:
            core.observe_episode(e)
        pred = core.checkpoint()
        ck = dict(env=env, variant=vname, root=942001, mode=pred.mode, ridge=core.ridge,
                  coords=[dict(kind=c.kind, sig=c.sig, born=c.born, origin=c.origin) for c in core.lift.coords],
                  K=[k for k in pred.K], log=core.log, obs_sd=pred.obs_sd)
        fn = f"ckpt_{env}_{vname}_942001.pkl"
        with open(os.path.join(path, fn), "wb") as f:
            pickle.dump(dict(lift=core.lift, K=pred.K, mode=pred.mode, obs_sd=pred.obs_sd, cfg=core.cfg), f)
        jdump({k: v for k, v in ck.items() if k != "K"} | dict(K_shapes=[list(k.shape) for k in pred.K]), os.path.join(path, fn.replace(".pkl", "_meta.json")))
        np.savez_compressed(os.path.join(path, fn.replace(".pkl", "_operators.npz")), *pred.K)
        index.append(dict(file=fn, env=env, variant=vname, d=core.lift.d, mode=pred.mode))
jdump(dict(run_id=rid, utc=utc(), note="pickle needs the loom0 package of this study; *_operators.npz and *_meta.json are package-free", index=index), os.path.join(path, "INDEX.json"))
print(rid, len(index))
