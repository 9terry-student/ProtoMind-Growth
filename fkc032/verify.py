"""Verifier for FKC-032 frozen archives, code provenance, strict hard-cap budgets,
Theorem T2, E2 informativeness gates, E3 bounded-bank invariants, proof DAGs, and replay.

Usage:
    python -m fkc032.verify [<pkg_dir>] [--replay <other_run.zip>] [--allow-dirty]
"""

import argparse
import hashlib
import json
import os
import zipfile

from fkc032.run import (
    CODE_FILES,
    build_summary,
    compute_verdicts,
    limits_from_spec,
    load_registries,
    pkg_root,
)
from fkc032.sk_core import expr_from_json
from fkc032.sk_learner import build_panels, replay_proof_dag

TIMING_KEYS = {"wall_sec", "cpu_sec", "clocks", "environment", "code_provenance"}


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


def _check_arm_budgets(name, runs, win_targets, ext_target=None, max_active=None):
    if isinstance(runs, dict):
        runs = [runs]
    for r in runs:
        ws = r["windows"]
        assert len(ws) == len(win_targets), f"{name}: window count mismatch"
        for w, tgt in zip(ws, win_targets):
            assert w["budget_used"] <= tgt, f"{name} W{w['window']} OVERSHOOT: {w['budget_used']} > {tgt}"
            assert w["exec_allocs"] <= tgt, f"{name} W{w['window']} exec_allocs OVERSHOOT"
            assert w["eval_allocs"] + w["canon_allocs"] + w["compile_allocs"] == w["exec_allocs"], (
                f"{name} W{w['window']} alloc ledger mismatch"
            )
            assert "sched_ops" in w, f"{name} W{w['window']} missing sched_ops"
            if max_active is not None:
                assert w["active_bank_size"] <= max_active, f"{name} bank exceeded cap"
                assert w["active_seen_size"] <= max_active, f"{name} active_seen exceeded cap"
                assert w["tombstone_bfs_verified"] is True, f"{name} tombstone BFS check failed"
                assert w["peak_effective_retention_nodes"] >= w["effective_retention_nodes"]
        if ext_target is not None and "extended" in r:
            ew = r["extended"]
            assert ew["budget_used"] <= ext_target, f"{name} extended OVERSHOOT"
            assert "sched_ops" in ew, f"{name} extended missing sched_ops"


def verify_package(pkg_dir, replay_zip=None, allow_dirty=False):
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
        got = _sha256_file(os.path.join(pkg_dir, fn))
        assert got == exp, f"SHA-256 mismatch for {fn}: {got} != {exp}"

    zip_path = os.path.join(pkg_dir, "run.zip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert set(zf.namelist()) == {"e1.json", "e2.json", "e3.json"}
        e1 = json.loads(zf.read("e1.json"))
        e2 = json.loads(zf.read("e2.json"))
        e3 = json.loads(zf.read("e3.json"))

    assert e1["registry_sha256"] == reg_hashes, "Registry SHA-256 mismatch vs e1.json"

    # Code provenance & cleanliness check (resolves FKC-031 P3-9)
    prov = e1["code_provenance"]
    repo_root = os.path.dirname(pkg_root())
    if not allow_dirty:
        assert prov["code_or_registry_dirty"] is False, "Confirmatory archive ran on dirty code/registry!"
        for rel in CODE_FILES:
            fp = os.path.join(repo_root, rel.replace("/", os.sep))
            got = _sha256_file(fp)
            assert prov["code_sha256"].get(rel) == got, f"Code SHA-256 drift on {rel}"

    # Strict hard-cap budgets (zero overshoot)
    b = e1["budget"]
    win_targets = [b["allocs_per_window"] * i for i in range(1, b["windows"] + 1)]
    total_b = b["total_exec_allocs"]
    frozen_b = b["frozen_transfer_allocs"]
    ext_b = b["prim_bfs_extended_allocs"]
    k_cap = b["k_cap_derived"]

    for name, runs in e1["arms"].items():
        _check_arm_budgets(name, runs, win_targets, ext_b if name == "PRIM_BFS" else None)

    for tag in ("R3", "R4"):
        blk = e1["e1b_lineage_knockouts"][tag]
        assert len(blk["roots"]) == len(e1["seeds"])
        for reg in ("NODE_ONLY_BAN", "SUBTREE_BAN", "HIST_MATCHED_CTRL"):
            assert len(blk[reg]) == len(e1["seeds"])
            for row in blk[reg]:
                assert row["exec_allocs"] <= total_b, f"E1b {tag}.{reg} OVERSHOOT"
        for sub, ctrl in zip(blk["SUBTREE_BAN"], blk["HIST_MATCHED_CTRL"]):
            assert sub["banned_count"] == ctrl["banned_count"], f"E1b {tag} cardinality mismatch"

    for bk in ("E2a_EXEC_S10", "E2a_LITERAL_S10", "E2b_EXEC_S11", "E2c_EXEC_BANK"):
        for side in ("FULL", "EARLY"):
            rows = e2[bk][side]
            assert len(rows) == len(e1["seeds"])
            for r in rows:
                assert r["exec_allocs"] <= frozen_b, f"E2 {bk}.{side} OVERSHOOT"
                assert sum(v["attempts"] for v in r["stage_pairs"].values()) == r["attempts"]
                assert sum(v["allocs"] for v in r["stage_pairs"].values()) == r["exec_allocs"]
    for row in e2["E2d_PL9_MATCHED_DIAG"]:
        if row["matched_n"] > 0:
            assert row["early"]["exec_allocs"] <= frozen_b
            assert row["late"]["exec_allocs"] <= frozen_b

    for name, runs in e3["arms"].items():
        cap_lim = (k_cap + 2) if name.startswith("BOUNDED_") else None
        _check_arm_budgets(name, runs, win_targets, max_active=cap_lim)

    # Rebuild unbiased panels & verify complements + U_hard exclusion
    lim = limits_from_spec(e1_spec)
    panels = build_panels(lim)
    ps = e1["panel_sizes"]
    assert ps["u_core"] == len(panels["u_core"]) == 267
    assert ps["u_ext"] == len(panels["u_ext"]) == 375
    assert ps["u_hard"] == len(panels["u_hard"]) == 350
    assert ps["u_hard_non_drop"] == 350 and ps["u_hard_non_dup"] == 116
    assert ps["u_hard_non_reord"] == 61 and ps["u_hard_non_rnest"] == 67
    assert ps["u5_a3"] == 2459 and ps["u5_a4"] == 5639
    assert ps["raw_sk_7_distinct"] == len(panels["raw_sk_7"]) == 1261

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
            assert k not in seen_k and k in panels["u_hard"] and k not in panels["raw_sk_7"]
            seen_k.add(k)

    # Proof DAG replay
    for label, rec, rep_key in (
        ("EXEC_PRIMSIZE[0]", e1["arms"]["EXEC_PRIMSIZE"][0], "EXEC_PRIMSIZE_seed0"),
        ("LITERAL_PRIMSIZE[0]", e1["arms"]["LITERAL_PRIMSIZE"][0], "LITERAL_PRIMSIZE_seed0"),
    ):
        dag = rec["u_hard_proof_dag"]
        ok, msg, vs, va = replay_proof_dag(dag, lim)
        assert ok, f"{label} DAG replay failed: {msg}"
        rep = e1["proof_dag_replay"][rep_key]
        assert rep["nodes"] == len(dag) and rep["verify_steps"] == vs and rep["verify_allocs"] == va
        dag_uh = {(n["arity"], expr_from_json(n["canon_body"])) for n in dag if n["is_u_hard"]}
        exp_uh = {(ca, expr_from_json(cb_j)) for ca, cb_j in rec["u_hard_keys"]}
        assert dag_uh == exp_uh

    # Theorem T2 check
    t2 = e1["theorem_T2"]
    assert t2["basis_violations"] == 0
    assert t2["u5_a4_non_dup_count"] == 0 and t2["u5_a4_pigeonhole_violations"] == 0
    assert t2["signature_tables"]["u_hard"]["total"] == 350
    assert t2["signature_tables"]["u5_a4"]["total"] == 5639
    assert t2["signature_tables"]["raw_sk_7"]["total"] == 1261

    # Summary & 10 verdicts exact match
    verdicts = compute_verdicts(e1, e2, e3)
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

    rep_e = e1["proof_dag_replay"]["EXEC_PRIMSIZE_seed0"]
    rep_l = e1["proof_dag_replay"]["LITERAL_PRIMSIZE_seed0"]
    print(
        f"FKC-032 VERIFY OK | U_hard=350 (complements 350/116/61/67) | T2=0viol | "
        f"EXEC0 DAG={rep_e['nodes']} (va={rep_e['verify_allocs']}) | "
        f"LIT0 DAG={rep_l['nodes']} (va={rep_l['verify_allocs']}) | "
        f"strict_budgets=OK | tombstone_bfs=OK | provenance={'ALLOW_DIRTY' if allow_dirty else 'CLEAN_EXACT'} | "
        f"summary.json 100% exact match"
        + (f" | replay={replay_zip} EXACT MATCH" if replay_zip else "")
    )
    print("Verdicts:", json.dumps(verdicts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg_dir", nargs="?", default=os.path.join(pkg_root(), "results"))
    ap.add_argument("--replay", default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    verify_package(args.pkg_dir, replay_zip=args.replay, allow_dirty=args.allow_dirty)


if __name__ == "__main__":
    main()
