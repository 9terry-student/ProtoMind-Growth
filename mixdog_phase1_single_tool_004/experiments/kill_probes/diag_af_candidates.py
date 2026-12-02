"""P1ST-004 H-AF post-hoc diagnostic (exploratory, not part of the preregistered verdict).

Lists every candidate ruler OC full built per world and its internal validation score,
to distinguish "action rulers were built and lost" from "no action ruler was built".
Uses only the counted base samples; no blind scoring states.
"""

from __future__ import annotations

import time

from kill_af_anchor_removal import CONDITIONS, N_PER_ACTION, ExactToolOracle, collect_matched_data, fit_oc_jepa, make_world


def main() -> None:
    t0 = time.process_time()
    for cond, warped, anchored, seeds in CONDITIONS:
        for seed in seeds:
            train, _, actions, new_action, meta = make_world(seed, warped, anchored)
            oracle = ExactToolOracle(actions, train, new_action)
            xs, ys = collect_matched_data(oracle, N_PER_ACTION)
            model = fit_oc_jepa(xs, ys, train[0], train[1])
            parts = []
            for c in model["candidates"]:
                score = "fail" if c["score"] is None else f"{c['score']:.2e}/d{c['mean_deg']:.1f}"
                parts.append(f"{c['kind']}[{c['source_action']}]={score}")
            print(f"[{cond} {seed}] anchor={meta['anchor_index']} chosen={model['ruler']['kind']} | " + " ".join(parts))
    cpu_s = time.process_time() - t0
    print(f"Total CPU time: {cpu_s:.4f} s ({cpu_s / 3600.0:.6f} CPU-h)")


if __name__ == "__main__":
    main()
