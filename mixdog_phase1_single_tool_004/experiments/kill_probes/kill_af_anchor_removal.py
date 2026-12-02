"""P1ST-004 KILL-AF: anchor-removal paired probe (preregistered: records/HYPOTHESES_AND_VERDICTS.md, H-AF).

Question: when no action is linear in the generating chart, does an action-derived
ruler (OC full) improve held-out new-action reuse over the same learner restricted
to the identity ruler (OC identity), on the same counted samples?

Seeds 2400300-2400323 (kill-probe range), single thread, 0 gradient steps.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "design_probes"))
from probe_v2_operational_coords import (  # noqa: E402
    ExactToolOracle,
    collect_matched_data,
    fit_new_action_oc,
    fit_new_action_raw,
    fit_oc_jepa,
)

U_SAFE = 1.3
U_TRAIN = 0.9
N_BASE = 5
N_PER_ACTION = 24
Q_NEW_LEVELS = (5, 8)
ERR_FLOOR = 1e-12
CONDITIONS = (
    ("W1-AF", True, False, range(2400300, 2400312)),
    ("W0-AF", False, False, range(2400312, 2400318)),
    ("W1-ANC", True, True, range(2400318, 2400324)),
)


def make_warp(rng: np.random.Generator, warped: bool):
    if not warped:
        ident = lambda x: np.asarray(x, dtype=np.float64)
        return ident, ident, {"kind": "identity"}
    k = float(rng.uniform(0.7, 1.0))
    b = float(rng.uniform(0.15, 0.35))

    def h(u):
        u = np.asarray(u, dtype=np.float64)
        return np.sinh(k * u) + b * u

    def h_inv(s):
        s = np.asarray(s, dtype=np.float64)
        u = np.arcsinh(s) / k
        for _ in range(60):
            u = u - (np.sinh(k * u) + b * u - s) / (k * np.cosh(k * u) + b)
        return u

    return h, h_inv, {"kind": "sinh", "k": k, "b": b}


def sample_quadratic(rng: np.random.Generator):
    """T(u) = c0 + c1 u + c2 u^2, |c2| >= 0.15, strictly increasing on |u| <= U_SAFE."""
    while True:
        c0 = float(rng.uniform(-0.18, 0.18))
        c1 = float(rng.uniform(0.6, 0.95))
        c2 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.30))
        if c1 - 2.0 * U_SAFE * abs(c2) > 0.05:
            return (c0, c1, c2)


def make_action(c, h, h_inv):
    def act(s):
        u = h_inv(s)
        return h(c[0] + c[1] * u + c[2] * u * u)

    return act


def make_world(seed: int, warped: bool, anchored: bool):
    rng = np.random.default_rng(seed)
    h, h_inv, warp_meta = make_warp(rng, warped)
    gens = []
    if anchored:
        mu = float(rng.uniform(0.55, 0.72))
        p = float(rng.uniform(-0.15, 0.15))
        gens.append(("affine_anchor", (p * (1.0 - mu), mu, 0.0)))
    while len(gens) < N_BASE:
        gens.append(("quadratic", sample_quadratic(rng)))
    perm = rng.permutation(N_BASE)
    gens = [gens[int(i)] for i in perm]
    actions = [make_action(c, h, h_inv) for _, c in gens]
    new_c = sample_quadratic(rng)
    new_action = make_action(new_c, h, h_inv)
    check = np.linspace(-U_SAFE, U_SAFE, 201)
    assert float(np.max(np.abs(h_inv(h(check)) - check))) < 1e-12
    meta = {
        "warp": warp_meta,
        "generators": [{"kind": kind, "c": list(c)} for kind, c in gens],
        "new_action_c": list(new_c),
        "anchor_index": [i for i, (kind, _) in enumerate(gens) if kind == "affine_anchor"],
    }
    train = (float(h(-U_TRAIN)), float(h(U_TRAIN)))
    safe = (float(h(-U_SAFE)), float(h(U_SAFE)))
    return train, safe, actions, new_action, meta


def norm_err(pred: np.ndarray, truth: np.ndarray, span: float) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    if not np.all(np.isfinite(pred)):
        return float("inf")
    return float(np.max(np.abs(pred - truth))) / span


def evaluate_world(condition: str, seed: int, warped: bool, anchored: bool) -> dict:
    train, safe, actions, new_action, meta = make_world(seed, warped, anchored)
    span = safe[1] - safe[0]
    width = train[1] - train[0]
    oracle = ExactToolOracle(actions, train, new_action)
    xs, ys = collect_matched_data(oracle, N_PER_ACTION)
    assert oracle.q_used == N_BASE * N_PER_ACTION
    m_full = fit_oc_jepa(xs, ys, train[0], train[1])
    m_id = fit_oc_jepa(xs, ys, train[0], train[1], identity_only=True)
    assert m_id["ruler"]["kind"] == "identity"

    s_in = np.linspace(train[0] + 0.03 * width, train[1] - 0.03 * width, 60)
    s_ext = np.concatenate([
        np.linspace(safe[0], train[0] - 0.02 * span, 20),
        np.linspace(train[1] + 0.02 * span, safe[1], 20),
    ])
    y_in, y_ext = new_action(s_in), new_action(s_ext)

    row = {
        "condition": condition,
        "seed": seed,
        "meta": meta,
        "q_base": oracle.q_used,
        "oc_full_ruler": {
            "kind": m_full["ruler"]["kind"],
            "source_action": m_full["ruler"].get("source_action"),
            "mean_deg": m_full["mean_deg"],
            "val_err": m_full["val_err"],
        },
        "oc_identity_mean_deg": m_id["mean_deg"],
        "oc_identity_val_err": m_id["val_err"],
    }
    for q_new in Q_NEW_LEVELS:
        before = oracle.q_new_used
        x_new = np.linspace(train[0] + 0.1 * width, train[1] - 0.1 * width, q_new)
        y_new = oracle.step_new(x_new)
        assert oracle.q_new_used - before == q_new
        preds = {
            "oc_full": fit_new_action_oc(m_full, x_new, y_new),
            "oc_identity": fit_new_action_oc(m_id, x_new, y_new),
            "legacy_raw_cubic": fit_new_action_raw(x_new, y_new, train[0], train[1]),
        }
        errs = {
            name: {"in": norm_err(f(s_in), y_in, span), "ext": norm_err(f(s_ext), y_ext, span)}
            for name, f in preds.items()
        }
        ratio_in = (errs["oc_full"]["in"] + ERR_FLOOR) / (errs["oc_identity"]["in"] + ERR_FLOOR)
        ratio_ext = (errs["oc_full"]["ext"] + ERR_FLOOR) / (errs["oc_identity"]["ext"] + ERR_FLOOR)
        row[f"q{q_new}"] = {"errors": errs, "ratio_in": ratio_in, "ratio_ext": ratio_ext}
    return row


def summarize(rows: list) -> dict:
    def ratios(cond, key, q=5):
        return np.array([r[f"q{q}"][key] for r in rows if r["condition"] == cond], dtype=np.float64)

    def wins(arr):
        return int(np.sum(np.log(arr) < -1e-9))

    out = {}
    for cond, _, _, seeds in CONDITIONS:
        for q in Q_NEW_LEVELS:
            r_in, r_ext = ratios(cond, "ratio_in", q), ratios(cond, "ratio_ext", q)
            out[f"{cond}_q{q}"] = {
                "n": int(r_in.size),
                "median_ratio_in": float(np.median(r_in)),
                "median_ratio_ext": float(np.median(r_ext)),
                "wins_in": wins(r_in),
                "wins_ext": wins(r_ext),
            }
    af, w0, anc = out["W1-AF_q5"], out["W0-AF_q5"], out["W1-ANC_q5"]
    w0_worst = max(w0["median_ratio_in"], w0["median_ratio_ext"])
    if anc["median_ratio_in"] > 0.5:
        verdict = "INVALID_POSITIVE_CONTROL"
    elif af["median_ratio_in"] >= 0.8 or af["median_ratio_ext"] >= 0.8 or w0_worst > 1.25:
        verdict = "KILL"
    elif (
        af["median_ratio_in"] <= 0.5
        and af["median_ratio_ext"] <= 0.5
        and af["wins_in"] >= 9
        and af["wins_ext"] >= 9
        and w0_worst <= 1.10
    ):
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    out["verdict_H_AF"] = verdict
    return out


def main() -> None:
    t0 = time.process_time()
    rows = []
    for cond, warped, anchored, seeds in CONDITIONS:
        for seed in seeds:
            rows.append(evaluate_world(cond, seed, warped, anchored))
    summary = summarize(rows)
    cpu_s = time.process_time() - t0
    result = {"probe": "P1ST-004 KILL-AF", "cpu_seconds": cpu_s, "summary": summary, "rows": rows}
    (HERE / "kill_af_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    print("=== P1ST-004 KILL-AF (anchor removal, paired OC full vs OC identity) ===")
    for r in rows:
        q5 = r["q5"]
        print(
            f"[{r['condition']} seed={r['seed']}] ruler={r['oc_full_ruler']['kind']}"
            f"(src={r['oc_full_ruler']['source_action']}, anchor={r['meta']['anchor_index']})"
            f" q5 in: full={q5['errors']['oc_full']['in']:.2e} id={q5['errors']['oc_identity']['in']:.2e}"
            f" R={q5['ratio_in']:.3f} | ext: full={q5['errors']['oc_full']['ext']:.2e}"
            f" id={q5['errors']['oc_identity']['ext']:.2e} R={q5['ratio_ext']:.3f}"
        )
    for key, val in summary.items():
        print(f"{key}: {val}")
    print(f"Total CPU time: {cpu_s:.4f} s ({cpu_s / 3600.0:.6f} CPU-h)")


if __name__ == "__main__":
    main()
