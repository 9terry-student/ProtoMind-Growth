"""Cross-environment transfer check on Track B Origin World('E0') and World('E1').

Read-only import of track_b_origin.environment.World; does NOT modify or re-run any
official E0 held protocol or scripts. Tests whether the new P18 Self-Inquiry Core
transfers cleanly to the original Origin E0 (deterministic) and E1 (noisy/partial-obs)
environments without any environment-specific tuning or oracle access.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import mean
import sys
import time
from typing import Any, Dict, Sequence

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track_b_origin.environment import ACTIONS, OBS, World  # noqa: E402


def eval_origin_transfer(
    core_version: str = "v1",
    seeds: Sequence[int] = (830001, 830007, 830013, 830019, 830029, 830037),
    steps: int = 110,
) -> Dict[str, Any]:
    if core_version == "v1":
        from p18_self_inquiry.core_v1 import SelfInquiryCoreV1 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v2":
        from p18_self_inquiry.core_v2 import SelfInquiryCoreV2 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v3":
        from p18_self_inquiry.core_v3 import SelfInquiryCoreV3 as CoreCls, deliver_question_for_arm as deliver_fn
    else:
        from p18_self_inquiry.core_v4 import SelfInquiryCoreV4 as CoreCls, deliver_question_for_arm as deliver_fn

    out: Dict[str, Any] = {"core_version": core_version, "seeds": list(seeds), "environments": {}}
    arms = ("A", "B", "E", "F", "G")
    for kind in ("E0", "E1"):
        per_arm: Dict[str, Any] = {}
        for arm in arms:
            mses = []
            cond_mses = []
            noise_rates = []
            rules_counts = []
            for seed in seeds:
                w = World(kind, seed)
                c = CoreCls(width=OBS, actions=ACTIONS)
                obs = w.reset().tolist()
                noise_picks = 0
                rng = np.random.default_rng(seed ^ 0x9999)
                for s in range(steps):
                    if s > 0 and s % 12 == 0:
                        obs = w.reset().tolist()
                    prep = c.prepare(obs, step=s, generate=(arm == "A"))
                    eff = deliver_fn(arm, prep, s, OBS, ACTIONS)
                    dec = c.act(policy=arm, draw=int(rng.integers(ACTIONS)), effective=eff)
                    if dec["action"] == 4:
                        noise_picks += 1
                    nxt = w.step(dec["action"]).tolist()
                    c.observe(nxt)
                    obs = nxt
                # Heldout evaluation on fresh unseen Origin states (disjoint seeds)
                eval_errs = []
                cond_errs = []
                params = c._fit_baseline_table()
                for es in range(16):
                    ew = World(kind, seed + 50000 + es)
                    o0 = ew.reset().tolist()
                    pred = c.predict(o0, _baseline_params=params)["routed"]
                    for a in range(ACTIONS):
                        ew2 = ew.clone()
                        y = ew2.step(a).tolist()
                        e = mean((y[j] - pred[a][j]) ** 2 for j in range(OBS))
                        eval_errs.append(e)
                        if a in (2, 3):
                            cond_errs.append((y[1] - pred[a][1]) ** 2)
                mses.append(mean(eval_errs))
                cond_mses.append(mean(cond_errs))
                noise_rates.append(noise_picks / steps)
                rules_counts.append(len(c.knowledge))
            per_arm[arm] = {
                "heldout_overall_mse": round(mean(mses), 5),
                "heldout_cond_y_mse_a2_a3": round(mean(cond_mses), 5),
                "action4_rate": round(mean(noise_rates), 4),
                "mean_rules_approved": round(mean(rules_counts), 2),
            }
        out["environments"][kind] = per_arm
    return out


if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else "v1"
    t0 = time.perf_counter()
    res = eval_origin_transfer(core_version=ver)
    res["wall_seconds"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(res, indent=2))
