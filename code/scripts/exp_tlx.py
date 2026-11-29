"""Follow-up: TLX (operator-algebra degree-2 law extraction from LIVE operators, no refit) vs LAW-LIFT refit.
Usage: python exp_tlx.py TAG ROOT_START N"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import new_run_dir, jdump, utc
from loom0.envs import WORLDS, collect_episode
from loom0.core import LoomCore
from loom0.evaluate import rngs

ENVS = ("conserve", "nonconserve", "noncomm", "poly", "hidden", "mode", "pend", "chaos")
rid, path = new_run_dir(sys.argv[1]); r0, n = int(sys.argv[2]), int(sys.argv[3])
out = []
for env in ENVS:
    for i in range(n):
        root = r0 + i
        rw, rx, re_, cseed, rb = rngs(root)
        w = WORLDS[env](rw)
        eps = [collect_episode(w, rx) for _ in range(48)]
        core = LoomCore(w.d_o, w.m, cseed)
        for e in eps[:40]:
            core.observe_episode(e)
        pred = core.checkpoint()
        tl = core.tensor_laws(pred)
        ratio_tlx = core.test_tensor_law(tl, eps[40:])
        ll = [L for L in core.extract_laws(pred) if L["source"] == "LAW_LIFT_deg2"][0]
        ratio_ll = core.test_law(ll, eps[40:])
        rec = dict(env=env, root=root, live=[c.sig for c in core.lift.coords], tlx_ratio=ratio_tlx, tlx_sv=(tl["sv_min"], tl["sv_next"]),
                   lawlift_ratio=ratio_ll, tlx_supported=bool(ratio_tlx < 0.05), lawlift_supported=bool(ratio_ll < 0.05))
        if env == "conserve":
            W = tl["W"]; sig = [core.lift.coords[k].sig for k in tl["keep"]]
            tgt = np.zeros_like(W)
            for j, sj in enumerate(sig):
                if sj in ("o0", "o1", "o2"):
                    tgt[j, j] = 1.0
            rec["tlx_cos_to_true"] = float(abs((W * tgt).sum()) / (np.linalg.norm(W) * np.linalg.norm(tgt)))
        out.append(rec)
        print(env, root, round(ratio_tlx, 5), round(ratio_ll, 5), rec.get("tlx_cos_to_true", ""), flush=True)
summ = {}
for env in ENVS:
    R = [r for r in out if r["env"] == env]
    summ[env] = dict(n=len(R), tlx_supported=sum(r["tlx_supported"] for r in R), lawlift_supported=sum(r["lawlift_supported"] for r in R),
                     tlx_median_ratio=float(np.median([r["tlx_ratio"] for r in R])))
jdump(dict(run_id=rid, utc=utc(), rows=out, summary=summ), os.path.join(path, "TLX_RESULTS.json"))
print(rid); print(summ)
