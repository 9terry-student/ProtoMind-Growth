"""Verifier for FKC-031 frozen archives, strict hard-cap budgets, proof DAGs, and replay.

Usage:
    python -m fkc031.verify [<pkg_dir>] [--replay <other_run.zip>]
"""

import argparse
import hashlib
import json
import os
import sys
import zipfile

from fkc031.run import build_summary, compute_verdicts, limits_from_spec, load_registries, pkg_root
from fkc031.sk_core import expr_from_json
from fkc031.sk_learner import build_panels, replay_proof_dag

TIMING_KEYS = {
    "wall_sec", "cpu_sec", "clocks", "E2b_wall_matched", "environment",
    "code_provenance",
}


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_timing(obj):
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items() if k not in TIMING_KEYS}
    if isinstance(obj, list):
        return [_strip_timing(x) for x in obj]
    return obj


def _check_arm_budgets(name, runs, win_targets, ext_target=None):
    if isinstance(runs, dict):
        runs = [runs]
    for r in runs:
        ws = r["windows"]
        assert len(ws) == len(win_targets), f"{name}: window count mismatch"
        for w, tgt in zip(ws, win_targets):
            bu = w["budget_used"]
            assert bu <= tgt, f"{name} W{w['window']} budget OVERSHOOT: {bu} > {tgt}"
            assert w["exec_allocs"] <= tgt, f"{name} W{w['window']} exec_allocs OVERSHOOT"
            if r.get("charge_retention"):
                assert w["total_allocs_incl_retention"] == bu <= tgt, (
                    f"{name} W{w['window']} charged OVERSHOOT: {w['total_allocs_incl_retention']} > {tgt}"
                )
        if ext_target is not None and "extended" in r:
            eb = r["extended"]["budget_used"]
            assert eb <= ext_target, f"{name} extended budget OVERSHOOT: {eb} > {ext_target}"


def verify_package(pkg_dir, replay_zip=None):
    e1_spec, _e2s, _e3s, reg_hashes = load_registries()

    sums_path = os.path.join(pkg_dir, "SHA256SUMS")
    assert os.path.exists(sums_path), f"Missing {sums_path}"
    entries = {}
    with open(sums_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            h, n = line.split("  ", 1)
            entries[n] = h
    assert set(entries.keys()) == {"run.zip", "summary.json"}, f"Unexpected SHA256SUMS keys: {entries.keys()}"
    for fn, exp in entries.items():
        fp = os.path.join(pkg_dir, fn)
        got = _sha256_file(fp)
        assert got == exp, f"SHA-256 mismatch for {fn}: {got} != {exp}"

    zip_path = os.path.join(pkg_dir, "run.zip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert set(zf.namelist()) == {"e1.json", "e2.json", "e3.json"}
        e1 = json.loads(zf.read("e1.json"))
        e2 = json.loads(zf.read("e2.json"))
        e3 = json.loads(zf.read("e3.json"))

    assert e1["registry_sha256"] == reg_hashes, "Registry SHA-256 mismatch vs frozen e1.json"

    # Strict hard-cap budgets (ZERO slack!)
    b = e1["budget"]
    win_targets = [b["allocs_per_window"] * i for i in range(1, b["windows"] + 1)]
    total_b = b["total_exec_allocs"]
    assert win_targets[-1] == total_b
    frozen_b = b["frozen_transfer_allocs"]
    ext_b = b["prim_bfs_extended_allocs"]

    for name, runs in e1["arms"].items():
        _check_arm_budgets(name, runs, win_targets, ext_b if name == "PRIM_BFS" else None)
    for name, runs in e2["arms"].items():
        _check_arm_budgets(name, runs, win_targets)
    for name, runs in e3["arms"].items():
        _check_arm_budgets(name, runs, win_targets)

    # Knockout strict budgets
    grp = e1["counterfactual_knockouts"]["group_5seed"]
    for key in ("TOP10_HUBS_hard_ban", "MATCHED10_CTRL_hard_ban"):
        assert len(grp[key]) == len(e1["seeds"])
        for row in grp[key]:
            assert row["exec_allocs"] <= total_b, f"Group KO overshoot: {row['exec_allocs']} > {total_b}"
    ind = e1["counterfactual_knockouts"]["individual_seed0"]
    for key in ("TOP10_HUBS_hard_ban", "TOP10_HUBS_soft_drop", "MATCHED10_CTRL_hard_ban"):
        assert len(ind[key]) == 10
        for row in ind[key]:
            assert row["exec_allocs"] <= total_b, f"Ind KO overshoot: {row['exec_allocs']} > {total_b}"

    # Frozen Stage-2 strict budgets
    ft = e3["stage2_causal_frozen_transfer"]
    for key in ("FROZEN_W6_FULL", "FROZEN_W6_EARLY_ONLY"):
        assert len(ft[key]) == len(e1["seeds"])
        for row in ft[key]:
            assert row["exec_allocs"] <= frozen_b, f"Frozen probe overshoot: {row['exec_allocs']} > {frozen_b}"

    # Rebuild panels independently and verify U_hard exclusion from RawSK<=7
    lim = limits_from_spec(e1_spec)
    panels = build_panels(lim)
    assert e1["panel_sizes"]["u_core"] == len(panels["u_core"]) == 267
    assert e1["panel_sizes"]["u_ext"] == len(panels["u_ext"]) == 375
    assert e1["panel_sizes"]["u5_a3"] == len(panels["u5_a3"]) == 2459
    assert e1["panel_sizes"]["u5_a4"] == len(panels["u5_a4"]) == 5639
    assert e1["panel_sizes"]["raw_sk_7_distinct"] == len(panels["raw_sk_7"])
    assert e1["panel_sizes"]["u_hard"] == len(panels["u_hard"])

    for label, rec in (
        ("PRIM_BFS", e1["arms"]["PRIM_BFS"]),
        ("LITERAL_PRIMSIZE[0]", e1["arms"]["LITERAL_PRIMSIZE"][0]),
        ("EXEC_PRIMSIZE[0]", e1["arms"]["EXEC_PRIMSIZE"][0]),
    ):
        raw_keys = rec["u_hard_keys"]
        assert len(raw_keys) == rec["final"]["u_hard"], f"{label}: u_hard_keys count mismatch"
        seen_k = set()
        for ca, cb_j in raw_keys:
            k = (ca, expr_from_json(cb_j))
            assert k not in seen_k, f"{label}: duplicate u_hard key"
            seen_k.add(k)
            assert k in panels["u_ext"], f"{label}: key not in U_ext"
            assert k not in panels["raw_sk_7"], f"{label}: key leaked from RawSK<=7"
            assert k in panels["u_hard"], f"{label}: key not in U_hard"

    # Proof DAG replay verification
    for label, rec, rep_key in (
        ("EXEC_PRIMSIZE[0]", e1["arms"]["EXEC_PRIMSIZE"][0], "EXEC_PRIMSIZE_seed0"),
        ("LITERAL_PRIMSIZE[0]", e1["arms"]["LITERAL_PRIMSIZE"][0], "LITERAL_PRIMSIZE_seed0"),
    ):
        dag = rec["u_hard_proof_dag"]
        ok, msg, vs, va = replay_proof_dag(dag, lim)
        assert ok, f"{label} DAG replay failed: {msg}"
        rep = e1["proof_dag_replay"][rep_key]
        assert rep["nodes"] == len(dag) and rep["verify_steps"] == vs and rep["verify_allocs"] == va
        dag_uh = {
            (n["arity"], expr_from_json(n["canon_body"]))
            for n in dag if n["is_u_hard"]
        }
        exp_uh = {(ca, expr_from_json(cb_j)) for ca, cb_j in rec["u_hard_keys"]}
        assert dag_uh == exp_uh, f"{label}: DAG u_hard set mismatch"

    # Theorem T1 completeness
    t1 = e1["theorem_T1"]
    assert t1["total_trees"] == 626, f"Expected 626 pure S-trees n=1..8, got {t1['total_trees']}"
    assert t1["total_violations"] == 0, f"T1 violations: {t1['total_violations']}"
    assert t1["u_ext_hits_count"] == 1 and t1["u_hard_hits_count"] == 0 and t1["u5_a4_hits_count"] == 1

    # D2 completeness: 10 predictors x 5 targets = 50 cells per arm
    for arm_k, d2m in e3["D2_complete_predictor_matrix"].items():
        assert len(d2m["predictors"]) == 10 and len(d2m["targets"]) == 5
        for pn in d2m["predictors"]:
            assert set(d2m["spearman"][pn].keys()) == set(d2m["targets"]), f"D2 missing target in {arm_k}.{pn}"

    # Verify summary.json exact match and all 11 verdicts
    skip_wall = bool(e2["E2b_wall_matched"].get("skipped"))
    verdicts = compute_verdicts(e1, e2, e3, skip_wall=skip_wall)
    rebuilt = build_summary(e1, e2, e3, verdicts)
    with open(os.path.join(pkg_dir, "summary.json"), encoding="utf-8") as f:
        stored = json.load(f)
    assert stored == rebuilt, "summary.json mismatch vs recomputed summary"

    if replay_zip is not None:
        with zipfile.ZipFile(replay_zip, "r") as zf2:
            assert set(zf2.namelist()) == {"e1.json", "e2.json", "e3.json"}
            for name, orig in (("e1.json", e1), ("e2.json", e2), ("e3.json", e3)):
                other = json.loads(zf2.read(name))
                assert _strip_timing(orig) == _strip_timing(other), f"Replay mismatch in {name}"

    ps = e1["panel_sizes"]
    rep_e = e1["proof_dag_replay"]["EXEC_PRIMSIZE_seed0"]
    rep_l = e1["proof_dag_replay"]["LITERAL_PRIMSIZE_seed0"]
    print(
        f"FKC-031 VERIFY OK | U_hard={ps['u_hard']} (RawSK<=7 distinct={ps['raw_sk_7_distinct']}, "
        f"abs={e1['raw_sk_7_catalog']['abstains']}) | T1=626/0viol | "
        f"EXEC0 DAG={rep_e['nodes']} (va={rep_e['verify_allocs']}) | "
        f"LIT0 DAG={rep_l['nodes']} (va={rep_l['verify_allocs']}) | "
        f"strict_budgets=OK | D2=4x50 | summary.json 100% exact match"
        + (f" | replay={replay_zip} EXACT MATCH" if replay_zip else "")
    )
    print("Verdicts:", json.dumps(verdicts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg_dir", nargs="?", default=os.path.join(pkg_root(), "results"))
    ap.add_argument("--replay", default=None)
    args = ap.parse_args()
    verify_package(args.pkg_dir, replay_zip=args.replay)


if __name__ == "__main__":
    main()
