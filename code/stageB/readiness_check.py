"""Stage-B readiness (no training): gradient check + LOOM consuming a frozen random encoder block."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from koopman_jepa_np import KJEPA, make_batch, enc_coords, GRADIENT_REGISTRY_ENTRY_DRAFT
from loom0.envs import PolyWorld, collect_episode, make_eval_set
from loom0.core import LoomCore
from loom0.evaluate import nmse_h, summarize
from loom0.util import new_run_dir, jdump, utc

rng = np.random.default_rng(941090)
w = PolyWorld(rng)
eps = [collect_episode(w, rng) for _ in range(20)]
O = np.vstack([e["O"] for e in eps])
res = {}
for H, eta in ((1, 0.0), (2, 0.0), (3, 0.5)):
    m = KJEPA(2, 3, k=6, hidden=16, H=H, eta_law=eta, seed=941091)
    m.set_norm(O)
    law = (lambda o: o[0] ** 2) if eta > 0 else None
    b = make_batch(eps, H, rng, B=64, law=law, weights=lambda e, t: 1.0 + 0.5 * (t % 2))
    mx, md = m.grad_check(b, n_probe=60)
    res[f"grad_check_H{H}_law{eta}"] = dict(max_rel_err=mx, median_rel_err=md, PASS=bool(mx < 1e-5))
# LOOM consumes a frozen random encoder (interface only; parameters never updated)
model = KJEPA(2, 3, k=6, hidden=16, seed=941092); model.set_norm(O)
core = LoomCore(2, 3, 941093, cfg=dict(families=()))
for e in eps:
    core.observe_episode(e)
tr, va = core._split(core.eps)
base = core._fit(core.lift, tr)
base_err = min(core._kerr(base, va, 3).values())
cand = dict(fam="enc", coords=enc_coords(model))
score = float(core._screen([cand], tr, base)[0])
gain, err, errs = core._full_eval(cand, tr, va, base_err)
core._promote(cand["coords"])
pred = core.checkpoint()
ev = make_eval_set(w, np.random.default_rng(941094))
res["loom_consumes_frozen_encoder"] = dict(screen_score=score, selection_gain=float(gain), d_after=core.lift.d,
                                           nmse_after=summarize(nmse_h(core.predict(pred, ev), ev)), PASS=bool(np.isfinite(err)))
res["optimizer_steps_executed"] = 0
res["ALL_PASS"] = all(v["PASS"] for v in res.values() if isinstance(v, dict))
rid, path = new_run_dir("STAGEB_readiness")
jdump(dict(run_id=rid, utc=utc(), results=res, gradient_registry_entry_draft=GRADIENT_REGISTRY_ENTRY_DRAFT), os.path.join(path, "STAGEB_READINESS.json"))
print(rid); print(res)
