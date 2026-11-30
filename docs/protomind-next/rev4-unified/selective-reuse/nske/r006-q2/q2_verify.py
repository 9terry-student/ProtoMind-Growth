"""Readback checks, exposure accounting and paired numerical audit for completed DEV files."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from q2_dev import ARMS, ENVIRONMENTS, HEADS, STEPS, TOL, UPDATE, W_T, digest, experience, jwrite
from q2_evaluate import levels_and_variance, score

PARENT_KEYS = ("w_state_sealed", "w_inline", "s_rms", "Sigma_sealed", "sigma2_sealed",
               "dw_c", "db_c", "k2_w", "k2_rms")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def maxabs(a, b):
    return float(np.max(np.abs(a - b)))


def assert_parent(z, left, right, lanes=slice(None)):
    for key in PARENT_KEYS:
        np.testing.assert_array_equal(z[left + key], z[right + key][lanes])


def accumulated_experience():
    current = len(range(16)) * 3 * sum(STEPS)
    unique = 16 * 3 * 24
    per_view = 16 * sum(g * 24 + T for g in range(3) for T in STEPS)
    return dict(P_physical_sweep=dict(unique=unique, exposure=current, repeated=current - unique),
                P_lineage_sum_across_views_and_D_arm_sweep=dict(unique=unique, exposure=per_view,
                                                                repeated=per_view - unique),
                D_executed_excluding_shared_G1=per_view - 16 * sum(STEPS))


def call_totals(calls):
    totals = defaultdict(lambda: dict(cpu_s=0., wall_s=0.))
    for name, timing in calls.items():
        leaf = name.split(".")[-1]
        key = "donor" if name.startswith("donor.") else leaf
        if ".restore." in name or ".gauge." in name:
            key = "restoration_and_gauge"
        for unit, val in timing.items():
            totals[key][unit] += val
    return dict(totals)


def verify_environment(folder, env):
    forecast = folder / f"{env}.forecast.npz"
    offline = read_json(folder / f"{env}.evaluation.json")
    assert digest(forecast) == offline["forecast_sha256"]
    with np.load(forecast, allow_pickle=False) as z:
        m = json.loads(z["meta"].item())
        S = z["S"]
        assert m["optimizer_steps"] == 0
        assert np.all(z["Q"][..., -1, 1:] == 0.)
        assert offline["max_regenerated_prefix_abs"] <= TOL
        for g in range(3):
            for T in STEPS:
                d = np.concatenate([S[i] for i in range(g)] + [S[g, :, :T]], axis=1)
                expected = experience(S, d, m["identity"]["family"], m["identity"]["root"], g, T)
                actual = m["lineage"][f"G{g + 1}.T{T}"]
                assert actual["P_lineage"] == actual["D_lineage"] == expected
                assert actual["current_rows"] == 16 * T
        assert all(np.isfinite(z[f"{arm}_levels"]).all() for arm in ARMS)
        for arm in ARMS[1:]:
            np.testing.assert_array_equal(z[f"{arm}_levels"][0], z["P_levels"][0])
        for g in (1, 2):
            assert_parent(z, f"g{g}__P__in__", f"g{g - 1}__t24__P__out__")
            for arm in ("R", "D"):
                assert not any(k.startswith(f"g{g}__{arm}__in__") for k in z.files)
                assert z[f"g{g}__t24__{arm}__k2_operator"].shape[1] == 3
            signs, donor = z["signs"], z["donor_signs"]
            for arm, sign in (("Xsame", 1), ("Xcross", -1)):
                lanes = m["donor_lanes"][f"G{g + 1}.{arm}"]
                assert_parent(z, f"g{g}__{arm}__in__", f"donor__g{g - 1}__out__", lanes)
                np.testing.assert_array_equal(signs[:, g - 1] * sign, donor[lanes, g - 1])
            for key in set(PARENT_KEYS) - {"w_inline", "k2_w"}:
                np.testing.assert_array_equal(z[f"g{g}__P__in__{key}"], z[f"g{g}__C__in__{key}"])
            for branch in ("K1", "K2"):
                assert maxabs(z[f"g{g}__C__{branch}_content"], z[f"g{g}__P__{branch}_content"]) > TOL
            np.testing.assert_array_equal(z["restore_levels"][g - 1], z["P_levels"][g, -1])
            assert_parent(z, f"g{g}__t24__restore__out__", f"g{g}__t24__P__out__")
            assert m["controls"][f"G{g + 1}.future_mutation_maxabs"] <= TOL
        return dict(runtime=m["runtime"], forecast=m["forecast_prewrite"],
                    forecast_components=call_totals(m["calls"]),
                    forecast_write=read_json(folder / f"{env}.forecast-write.json"),
                    evaluation=offline["cost"], SHA256=offline["forecast_sha256"])


def pair(base, other, env):
    first = base / f"{env}.forecast.npz"
    second = other / f"{env}.forecast.npz"
    e = read_json(base / f"{env}.evaluation.json")
    with np.load(first, allow_pickle=False) as win, np.load(second, allow_pickle=False) as wsl:
        l, r = [json.loads(z["meta"].item()) for z in (win, wsl)]
        for key in ("contract", "frozen_files_sha256", "family", "root", "model_root", "theta_sha256", "input_sha256"):
            assert l["identity"][key] == r["identity"][key]
        for key in ("S", "Q", "probe_ids", "weights"):
            np.testing.assert_array_equal(win[key], wsl[key])
        x, y = win["P_levels"], wsl["P_levels"]
        a, var = levels_and_variance(x, win["weights"])
        b, _ = levels_and_variance(y, win["weights"])
        ix = slice(len(UPDATE), None)
        weights = var[:, :, :, ix] * W_T[None, :, None, None]
        truth = np.asarray(e["GL256"])
        risk = [score(L[:, :, :, ix], truth, weights) for L in (a, b)]
        deltas = [rr["risk"]["Mix"] - ll["risk"]["Mix"] for ll, rr in zip(*risk)]
        maximum = np.max(np.abs(x - y), axis=(1, 2, 3, 5))
        return dict(runtimes=[l["runtime"], r["runtime"]], cost_second=r["forecast_prewrite"],
                    by_gen=dict(zip(("G1", "G2", "G3"), [dict(node_maxabs=dict(zip(HEADS, m.tolist())),
                    risk_delta=delta, node_under_1e_8=bool(m.max() <= 1e-8), risk_under_6_25e_5=abs(delta) < 6.25e-5)
                    for m, delta in zip(maximum, deltas)])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--windows", required=True, type=Path)
    cli.add_argument("--wsl", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    data = {env: verify_environment(args.windows, env) for env in ENVIRONMENTS}
    jwrite(args.out, dict(environments=data, exposure=accumulated_experience(),
                         paired_runtimes={env: pair(args.windows, args.wsl, env)
                                          for env in ("W1_276001", "W2_276001")}))


if __name__ == "__main__":
    main()
