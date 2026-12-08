"""Strict independent verifier for PROJECT PROTOMIND — FKC-033.

Recomputes all 10 confirmatory verdicts independently (does NOT import
run.compute_verdicts), validates SHA256SUMS, REGISTRATION_SHA256SUMS,
code_provenance (all 6 files incl. fkc031/sk_core.py and fkc032/sk_core.py),
per-window hard-cap budgets (including E2b knockouts & E3c W7), alloc ledgers,
bounded capacity/seen caps, tombstone BFS flags, Theorem T3 monotonicity and
exclusion bounds, strict derived x derived (zero K/S) probe invariants,
exported proof DAGs, and optional deterministic --replay equality.
"""

import argparse
import hashlib
import json
import os
import statistics
import zipfile

from .sk_core import expr_from_json, verify_theorem_t3_panels
from .sk_learner import build_panels, replay_proof_dag

REGISTRY_FILES = (
    "E1_ORGANIZATION_DECOMPOSITION.json",
    "E2_FORGETTING_AND_LINEAGES.json",
    "E3_CUMULATIVE_CAPABILITY.json",
)

CODE_FILES = (
    "fkc033/sk_core.py",
    "fkc033/sk_learner.py",
    "fkc033/run.py",
    "fkc033/verify.py",
    "fkc032/sk_core.py",
    "fkc031/sk_core.py",
)

VOLATILE_KEYS = {"wall_sec", "cpu_sec", "clocks", "e1b_wall_clock_matching"}


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def _strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [_strip_volatile(x) for x in obj]
    return obj


def _rat(a, b):
    return (a / b) if b > 0 else (float("inf") if a > 0 else 1.0)


def _independent_verdicts(e1, e2, e3):
    """Independently implemented from the 3 frozen registry JSON specifications."""
    med = statistics.median

    def col(src, arm, field):
        return [r["final"][field] for r in src["arms"][arm]]

    # H1a
    dc_g = col(e1, "BOUNDED_DL_COMPACT", "u_hard_gen")
    dc_a = col(e1, "BOUNDED_DL_COMPACT", "u_hard_adm")
    dc_5 = col(e1, "BOUNDED_DL_COMPACT", "u5_a4_gen")
    dc_p = col(e1, "BOUNDED_DL_COMPACT", "peak_effective_retention_nodes")
    lz_p = col(e1, "UNBOUNDED_LAZY_EXEC", "peak_effective_retention_nodes")
    h1a_ok = all((lp - dp) / lp >= 0.60 for dp, lp in zip(dc_p, lz_p))
    for base in ("UNBOUNDED_LAZY_EXEC", "BOUNDED_STATIC_SMALL"):
        bg = col(e1, base, "u_hard_gen")
        ba = col(e1, base, "u_hard_adm")
        b5 = col(e1, base, "u5_a4_gen")
        h1a_ok = h1a_ok and (
            all(x > y for x, y in zip(dc_g, bg)) and med(x - y for x, y in zip(dc_g, bg)) >= 10
            and all(x > y for x, y in zip(dc_a, ba)) and med(x - y for x, y in zip(dc_a, ba)) >= 10
            and all(x > y for x, y in zip(dc_5, b5)) and med(_rat(x, y) for x, y in zip(dc_5, b5)) >= 1.50
        )

    # H1b
    ex_a = col(e1, "EXEC_PRIMSIZE", "u_hard_adm")
    snaps = [r.get("attempt_snapshot") for r in e1["arms"]["BOUNDED_DL_COMPACT"]]
    h1b_ok = all(s is not None for s in snaps) and (
        all(s["u_hard_adm"] > y for s, y in zip(snaps, ex_a))
        and med(s["u_hard_adm"] - y for s, y in zip(snaps, ex_a)) >= 6
    )

    # H1c
    dc_r6 = col(e1, "BOUNDED_DL_COMPACT", "rel_proper_ge6_gen")
    h1c_ok = True
    for base in ("SCHED_DL_UNBOUNDED", "FIXED_DL11_UNBOUNDED"):
        ba = col(e1, base, "u_hard_adm")
        br = col(e1, base, "rel_proper_ge6_gen")
        h1c_ok = h1c_ok and (
            all(x > y for x, y in zip(dc_a, ba)) and med(x - y for x, y in zip(dc_a, ba)) >= 10
            and all(x > y for x, y in zip(dc_r6, br)) and med(_rat(x, y) for x, y in zip(dc_r6, br)) >= 3.0
        )

    # H1d
    ldc_a = col(e1, "LITERAL_DL_COMPACT", "u_hard_adm")
    lit_a = col(e1, "LITERAL_PRIMSIZE", "u_hard_adm")
    h1d_i = all(x > y for x, y in zip(ldc_a, lit_a)) and med(x - y for x, y in zip(ldc_a, lit_a)) >= 8
    wb = e1["e1b_wall_clock_matching"]
    h1d_ii = False
    if not wb["skipped"]:
        wl = [r["u_hard_adm"] for r in wb["arms"]["LITERAL_PRIMSIZE"]]
        for nm in ("BOUNDED_DL_COMPACT", "LITERAL_DL_COMPACT"):
            wc = [r["u_hard_adm"] for r in wb["arms"][nm]]
            if all(x > y for x, y in zip(wc, wl)) and med(x - y for x, y in zip(wc, wl)) >= 6:
                h1d_ii = True
    h1d_ok = h1d_i and h1d_ii

    # H2a
    prows = e2["e2a_stepping_stone_provenance"]["BOUNDED_DL_COMPACT"]
    h2a_ok = all(
        r["u_hard"]["total_adm"] > 0 and (r["u_hard"]["evicted_high_dl_anc_count"] / r["u_hard"]["total_adm"]) >= 0.35
        for r in prows
    )

    # H2b
    dt_r8 = col(e2, "BOUNDED_DUAL_TIER", "rel_proper_ge8_gen")
    dc_r8 = col(e1, "BOUNDED_DL_COMPACT", "rel_proper_ge8_gen")
    dt_r6r = col(e2, "BOUNDED_DUAL_TIER", "rel_proper_ge6_ret")
    dt_a = col(e2, "BOUNDED_DUAL_TIER", "u_hard_adm")
    lz_a = col(e1, "UNBOUNDED_LAZY_EXEC", "u_hard_adm")
    h2b_ok = (
        all(x > y for x, y in zip(dt_r8, dc_r8)) and med(x - y for x, y in zip(dt_r8, dc_r8)) >= 40
        and all(x >= 100 for x in dt_r6r)
        and all(x > y for x, y in zip(dt_a, lz_a)) and med(x - y for x, y in zip(dt_a, lz_a)) >= 5
    )

    # H2c
    rc_d = [r["u_hard_drop"] for r in e2["e2b_disjoint_lineage_knockouts"]["R_COMPACT"]["SUBTREE_BAN"]]
    rb_d = [r["u_hard_drop"] for r in e2["e2b_disjoint_lineage_knockouts"]["R_BLOAT"]["SUBTREE_BAN"]]
    h2c_ok = all(x > y for x, y in zip(rc_d, rb_d)) and med(x - y for x, y in zip(rc_d, rb_d)) >= 5

    # H3a
    e3a = e3["E3a_CROSS_BANK_SHARED_SEEN"]["arms"]
    db = [r["new_proper_beyond_sk7"] for r in e3a["BOUNDED_DL_COMPACT"]]
    h3a_ok = True
    for base in ("UNBOUNDED_LAZY_EXEC", "BOUNDED_STATIC_SMALL"):
        bb = [r["new_proper_beyond_sk7"] for r in e3a[base]]
        h3a_ok = h3a_ok and (
            all(x > y for x, y in zip(db, bb))
            and med(_rat(x, y) for x, y in zip(db, bb)) >= 3.0
            and med(x - y for x, y in zip(db, bb)) >= 20
        )

    # H3b
    yd = [r["new_proper_beyond_sk7"] / r["attempts"] for r in e3a["BOUNDED_DL_COMPACT"]]
    yl = [r["new_proper_beyond_sk7"] / r["attempts"] for r in e3a["UNBOUNDED_LAZY_EXEC"]]
    h3b_ok = all(x > y for x, y in zip(yd, yl)) and med(_rat(x, y) for x, y in zip(yd, yl)) >= 1.50

    # H3c (3-way)
    blk = e3["E3b_STAGE2_DD_WITHIN_BANK"]["BOUNDED_DL_COMPACT"]
    fr, er = blk["FULL"], blk["EARLY"]
    gate = all((r["late_attempts"] / r["attempts"]) >= 0.15 if r["attempts"] else False for r in fr)
    if not gate:
        v_h3c = "UNINFORMATIVE"
    else:
        fb = [r["new_proper_beyond_sk7"] for r in fr]
        eb = [r["new_proper_beyond_sk7"] for r in er]
        cond = (
            all(x > y for x, y in zip(fb, eb))
            and med(_rat(x, y) for x, y in zip(fb, eb)) >= 1.15
            and med(x - y for x, y in zip(fb, eb)) >= 10
        )
        v_h3c = "SUPPORTED" if cond else "NOT_SUPPORTED"

    yn = lambda b: "SUPPORTED" if b else "NOT_SUPPORTED"
    return {
        "H1a_adaptive_compact_beats_unbounded_and_static": yn(h1a_ok),
        "H1b_exceeds_throughput_at_matched_attempts": yn(h1b_ok),
        "H1c_contextual_retention_beats_static_roles_of_dl": yn(h1c_ok),
        "H1d_literal_compact_generalizes_and_wall_beats_literal": yn(h1d_ok),
        "H2a_evicted_high_dl_stepping_stones_feed_uhard": yn(h2a_ok),
        "H2b_dual_tier_recovers_deep_reach_while_beating_unbounded_uhard": yn(h2b_ok),
        "H2c_compact_lineage_ban_hurts_more_than_bloat_lineage_ban": yn(h2c_ok),
        "H3a_organized_bank_dd_beats_unbounded_and_static": yn(h3a_ok),
        "H3b_organized_bank_dd_beats_per_attempt_quality": yn(h3b_ok),
        "H3c_stage2_dd_transfer_within_organized_bank": v_h3c,
    }


def main():
    pkg_dir_default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg_dir", nargs="?", default=pkg_dir_default)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    pkg_root = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(pkg_root)

    # 1. Verify archive SHA256SUMS
    sums_path = os.path.join(args.pkg_dir, "SHA256SUMS")
    for line in open(sums_path, "r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        h, n = line.split("  ", 1)
        got = _sha256_file(os.path.join(args.pkg_dir, n))
        assert got == h, f"SHA256 mismatch for {n}: {got} != {h}"

    with zipfile.ZipFile(os.path.join(args.pkg_dir, "run.zip"), "r") as zf:
        assert zf.testzip() is None
        e1 = json.loads(zf.read("e1.json"))
        e2 = json.loads(zf.read("e2.json"))
        e3 = json.loads(zf.read("e3.json"))
    summary = json.loads(open(os.path.join(args.pkg_dir, "summary.json"), "r", encoding="utf-8").read())

    # 2. Verify REGISTRATION_SHA256SUMS
    reg_dir = os.path.join(pkg_root, "registry")
    reg_exp = {}
    for line in open(os.path.join(reg_dir, "REGISTRATION_SHA256SUMS"), "r", encoding="utf-8"):
        line = line.strip()
        if line:
            h, n = line.split("  ", 1)
            reg_exp[n] = h
    for n in REGISTRY_FILES:
        assert _sha256_file(os.path.join(reg_dir, n)) == reg_exp[n], f"Registry modified: {n}"
    assert e1["registry_sha256"] == reg_exp and summary["registry_sha256"] == reg_exp

    # 3. Verify code provenance
    prov = e1["code_provenance"]
    assert summary["code_provenance"] == prov
    assert set(prov["code_sha256"].keys()) == set(CODE_FILES)
    if not args.allow_dirty:
        assert prov["code_or_registry_dirty"] is False, "Confirmatory run has dirty code/registry!"
        for rel in CODE_FILES:
            got = _sha256_file(os.path.join(repo_root, rel.replace("/", os.sep)))
            assert got == prov["code_sha256"][rel], f"Code hash drift on {rel}: {got} != {prov['code_sha256'][rel]}"
        prov_status = "CLEAN_EXACT"
    else:
        prov_status = "ALLOW_DIRTY"

    # 4. Strict window budgets, alloc ledger, sched_ops, bounded caps, tombstone BFS
    b_spec = e1["budget"]
    k_cap = b_spec["k_cap_derived"]
    scale = e1["environment"]["scale"]
    bounded_arms = {
        "BOUNDED_STATIC_SMALL", "BOUNDED_DL_COMPACT", "LITERAL_DL_COMPACT",
        "BOUNDED_DUAL_TIER", "BOUNDED_BACKBONE_TENURED", "BOUNDED_FIFO_RECENT", "BOUNDED_RANDOM_EVICT",
    }

    pb = e1["arms"]["PRIM_BFS"]
    for w in list(pb["windows"]) + [pb["extended"]]:
        assert w["exec_allocs"] <= w["target_budget"], f"PRIM_BFS overshoot: {w}"
        assert w["eval_allocs"] + w["canon_allocs"] + w["compile_allocs"] == w["exec_allocs"]
        assert "sched_ops" in w and w["sched_ops"] > 0

    for src in (e1, e2):
        for arm_name, runs in src["arms"].items():
            if arm_name == "PRIM_BFS":
                continue
            for r in runs:
                for w in r["windows"]:
                    assert w["exec_allocs"] <= w["target_budget"], f"{arm_name} overshoot"
                    assert w["eval_allocs"] + w["canon_allocs"] + w["compile_allocs"] == w["exec_allocs"]
                    assert "sched_ops" in w and w["sched_ops"] >= 2
                    assert w["tombstone_bfs_verified"] is True, f"{arm_name} tombstone BFS failed"
                    assert w["effective_retention_nodes"] == w["active_retention_nodes"] + w["tombstone_pointer_nodes"]
                    assert w["u_hard_ret"] <= w["u_hard_adm"] <= w["u_hard_gen"]
                    assert w["rel_proper_ge6_ret"] <= w["rel_proper_ge6_adm"] <= w["rel_proper_ge6_gen"]
                    if arm_name in bounded_arms:
                        assert w["active_bank_size"] <= k_cap + 2, f"{arm_name} bank overflow"
                        assert w["active_seen_size"] <= k_cap + 2, f"{arm_name} seen overflow"
                    if arm_name == "BOUNDED_STATIC_SMALL":
                        assert w["evictions"] == 0, "BOUNDED_STATIC_SMALL evicted!"
                    if arm_name in ("BOUNDED_DL_COMPACT", "LITERAL_DL_COMPACT"):
                        assert w["dl_max_monotone_violations"] == 0, f"{arm_name} dl_max monotonicity violated!"

    # Check E2b knockout per-window budgets & disjoint overlap
    for tag in ("R_BLOAT", "R_COMPACT"):
        blk = e2["e2b_disjoint_lineage_knockouts"][tag]
        for reg in ("SUBTREE_BAN", "DISJOINT_HIST_CTRL"):
            for r in blk[reg]:
                assert r["exec_allocs"] <= b_spec["total_exec_allocs"]
                assert len(r["window_exec_allocs"]) == len(r["window_targets"]) == b_spec["windows"]
                for ea, tb in zip(r["window_exec_allocs"], r["window_targets"]):
                    assert ea <= tb, f"E2b {tag}/{reg} window overshoot: {ea} > {tb}"
                if reg == "DISJOINT_HIST_CTRL" and scale == 1.0:
                    assert r["overlap_with_subtree"] == 0, f"E2b {tag} non-zero disjoint ctrl overlap: {r['overlap_with_subtree']}"

    # Check E3 strict derived x derived probes (zero K/S, budget <= frozen_transfer_allocs)
    fbud = b_spec["frozen_transfer_allocs"]
    for nm, rows in e3["E3a_CROSS_BANK_SHARED_SEEN"]["arms"].items():
        for r in rows:
            assert r["primitive_pairs_excluded"] is True and r["prim_leak_count"] == 0
            assert r["exec_allocs"] <= fbud
            assert r["eval_allocs"] + r["canon_allocs"] == r["exec_allocs"]
    for nm, blk in e3["E3b_STAGE2_DD_WITHIN_BANK"].items():
        for side in ("FULL", "EARLY"):
            for r in blk[side]:
                assert r["primitive_pairs_excluded"] is True and r["prim_leak_count"] == 0
                assert r["exec_allocs"] <= fbud
                assert r["eval_allocs"] + r["canon_allocs"] == r["exec_allocs"]
    for nm, rows in e3["E3c_W7_ACTIVE_CONTINUATION_DIAG"].items():
        for r in rows:
            assert r["exec_allocs_w7_end"] <= b_spec["prim_bfs_extended_allocs"]
            assert r["tombstone_bfs_verified"] is True

    # 5. Rebuild panels & verify Theorem T3 independently
    lim = e1["evaluator_limits"]
    panels = build_panels(lim)
    ps = e1["panel_sizes"]
    assert ps["u_core"] == 267 and ps["u_ext"] == 375 and ps["u_hard"] == 350
    assert ps["u5_a3"] == 2459 and ps["u5_a4"] == 5639 and ps["raw_sk_7_distinct"] == 1261
    assert ps["u5_a4_dl_ge12"] == len(panels["u5_a4_dl_ge12"])
    t3p = verify_theorem_t3_panels(panels)
    assert t3p == e1["theorem_T3_panels"]
    assert t3p["formula_violations"] == 0 and t3p["u_hard_gt11_violations"] == 0 and t3p["u5_a4_arity_ge3_lt12_violations"] == 0
    for nm in ("BOUNDED_DL_COMPACT", "LITERAL_DL_COMPACT"):
        assert e1["theorem_T3_runs"][nm]["total_monotone_violations"] == 0
        assert e1["theorem_T3_runs"][nm]["retention_exclusion_violations"] == 0
        for r in e1["arms"][nm]:
            f = r["final"]
            if f["active_dl_max"] is not None and f["active_dl_max"] <= 11:
                assert f["rel_proper_ge6_ret"] == 0

    # 6. Replay all 4 seed-0 proof DAGs independently
    dag_msgs = []
    for arm_name in ("EXEC_PRIMSIZE", "LITERAL_PRIMSIZE", "BOUNDED_DL_COMPACT", "LITERAL_DL_COMPACT"):
        rec0 = e1["arms"][arm_name][0]
        dag = rec0["u_hard_proof_dag"]
        ok, msg, _vs, va = replay_proof_dag(dag, lim)
        assert ok, f"{arm_name} DAG replay failed: {msg}"
        uh_in_dag = {(n["arity"], expr_from_json(n["canon_body"])) for n in dag if n["is_u_hard"]}
        uh_rec = {(k[0], expr_from_json(k[1])) for k in rec0["u_hard_adm_keys"]}
        assert uh_in_dag == uh_rec, f"{arm_name} DAG u_hard set mismatch"
        assert all(k in panels["u_hard"] and k not in panels["raw_sk_7"] for k in uh_rec)
        dag_msgs.append(f"{arm_name[:4]}={len(dag)}(va={va})")

    # 7. Independent 10-verdict recomputation vs summary.json
    ind_v = _independent_verdicts(e1, e2, e3)
    assert ind_v == summary["verdicts"], f"Verdict mismatch!\nind={ind_v}\nsum={summary['verdicts']}"

    # 8. Optional deterministic replay check (strips volatile clock fields)
    rep_msg = ""
    if args.replay:
        with zipfile.ZipFile(args.replay, "r") as zf2:
            for fn, obj in (("e1.json", e1), ("e2.json", e2), ("e3.json", e3)):
                obj2 = json.loads(zf2.read(fn))
                assert _strip_volatile(obj) == _strip_volatile(obj2), f"Replay drift in {fn}!"
        rep_msg = f" | replay={args.replay} EXACT MATCH"

    print(
        f"FKC-033 VERIFY OK | U_hard=350 | U5_dl>=12={ps['u5_a4_dl_ge12']} | T3=0viol | "
        f"DAGs[{', '.join(dag_msgs)}] | strict_budgets=OK | tombstone_bfs=OK | "
        f"strict_dd_no_KS=OK | provenance={prov_status} | 10/10 independent verdicts match{rep_msg}"
    )
    print(f"Verdicts: {json.dumps(ind_v)}")


if __name__ == "__main__":
    main()
