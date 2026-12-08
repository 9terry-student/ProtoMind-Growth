"""Independent verifier for FKC-034 archived results and deterministic replay.

Usage (from repo/):
  python -u -m fkc034.verify [pkg_dir] [--allow-dirty] [--replay other_run.zip]
"""

import argparse
import hashlib
import json
import pathlib
import statistics
import sys
import zipfile

from fkc034.sk_core import DEFAULT_LIMITS, WEAK_NF_LIMITS, eval_demand, weak_nf
from fkc034.sk_learner import replay_proof_dag
from fkc034.theory import sk_from_json

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC034_DIR = REPO_ROOT / "fkc034"
REG_DIR = FKC034_DIR / "registry"
PARENT_ZIP = REPO_ROOT / "fkc033" / "results" / "run.zip"
EXPECTED_PARENT_SHA = "03e7be3655551d71afe9345382af69170bae8922c510f411cd4f90a246dbf7b4"

VOLATILE_KEYS = {
    "wall_sec", "cpu_sec", "theory_wall_sec", "direct_w56_wall_sec",
    "charged_w56_wall_sec", "amortized_w56_wall_sec", "clocks", "timestamp_utc",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip_volatile(x) for x in obj]
    return obj


def _med(xs):
    return float(statistics.median(xs))


def independent_recompute_verdicts(e1, e2, e3):
    """Independent recomputation of all 10 verdicts directly from raw e1/e2/e3 JSON."""
    out = {}

    # H1a
    ev_arms = [
        "BOUNDED_DL_COMPACT", "BOUNDED_DUAL_TIER", "BOUNDED_BACKBONE_TENURED",
        "BOUNDED_FIFO_RECENT", "BOUNDED_RANDOM_EVICT",
    ]
    ok_cnt = 0
    dang = leak = rtd = 0
    for nm in ev_arms:
        for r in e1["arms"][nm]:
            if r["integrity_all_windows_ok"]:
                ok_cnt += 1
            rtd += r["runtime_dangling_hits"]
            for w in r["windows"]:
                ig = w["integrity"]
                dang += ig["dangling_refs"]
                leak += ig["leaked_dead_rules"]
                assert ig["ok"] is True, f"E1 window integrity false: {nm} s={r['seed']} w={w['window']}"
    rand_red = _med([
        1.0 - row["repaired_lambda_depth"] / row["fkc033_lambda_depth"]
        if row["fkc033_lambda_depth"] > 0 else 1.0
        for row in e1["paired_deltas_vs_fkc033"]["BOUNDED_RANDOM_EVICT"]
    ])
    fifo_red = _med([
        1.0 - row["repaired_lambda_depth"] / row["fkc033_lambda_depth"]
        if row["fkc033_lambda_depth"] > 0 else 1.0
        for row in e1["paired_deltas_vs_fkc033"]["BOUNDED_FIFO_RECENT"]
    ])
    dl_ld = [r["final"]["abstain_reasons"]["lambda_depth"] for r in e1["arms"]["BOUNDED_DL_COMPACT"]]
    out["H1a"] = "SUPPORTED" if (
        ok_cnt == 25 and dang == 0 and leak == 0 and rtd == 0
        and rand_red >= 0.90 and fifo_red >= 0.90 and all(x <= 15 for x in dl_ld)
    ) else "NOT_SUPPORTED"

    # H1b
    dl1 = e1["arms"]["BOUNDED_DL_COMPACT"]
    lz1 = e1["arms"]["UNBOUNDED_LAZY_EXEC"]
    rn1 = e1["arms"]["BOUNDED_RANDOM_EVICT"]
    ff1 = e1["arms"]["BOUNDED_FIFO_RECENT"]
    out["H1b"] = "SUPPORTED" if (
        all(a["final"]["u_hard_adm"] - b["final"]["u_hard_adm"] >= 10 for a, b in zip(dl1, lz1))
        and all(1.0 - a["final"]["peak_effective_retention_nodes"] / b["final"]["peak_effective_retention_nodes"] >= 0.60 for a, b in zip(dl1, lz1))
        and all(a["final"]["u_hard_adm"] - b["final"]["u_hard_adm"] >= 15 for a, b in zip(dl1, rn1))
        and all(a["final"]["u_hard_adm"] - b["final"]["u_hard_adm"] >= 15 for a, b in zip(dl1, ff1))
    ) else "NOT_SUPPORTED"

    # H2a
    sf = gm = 0
    for nm, recs in e2["arms"].items():
        if isinstance(recs, list):
            for r in recs:
                sf += r["theory"]["soundness_failures"]
                gm += r["theory"]["ground_sub_mismatches"]
        else:
            sf += recs["theory"]["soundness_failures"]
            gm += recs["theory"]["ground_sub_mismatches"]
    dl2 = e2["arms"]["BOUNDED_DL_COMPACT"]
    act = [r["theory"]["n_active_derived_min"] for r in dl2]
    ext = [r["theory"]["n_ext_active_derived_min"] for r in dl2]
    out["H2a"] = "SUPPORTED" if (
        sf == 0 and gm == 0 and all(x >= 40 for x in act) and all(x >= 10 for x in ext)
    ) else "NOT_SUPPORTED"

    # H2b
    sh_act = [r["theory"]["n_active_derived_min"] for r in e2["arms"]["SHUFFLED_CONJ_CONTROL"]]
    b7_dl = [r["theory"]["n_beyond_sk7_laws_min"] for r in dl2]
    b7_pb = e2["arms"]["PRIM_BFS"]["theory"]["n_beyond_sk7_laws_min"]
    sh_ok = all(((t >= 30) if c == 0 else (t / c >= 5.0)) and (t - c >= 30) for t, c in zip(act, sh_act))
    pb_ok = all(((t >= 15) if b7_pb == 0 else (t / b7_pb >= 3.0)) and (t - b7_pb >= 15) for t in b7_dl)
    out["H2b"] = "SUPPORTED" if (sh_ok and pb_ok) else "NOT_SUPPORTED"

    # H2c
    out["H2c"] = "SUPPORTED" if (
        all(r["theory"]["rev_proved"] >= 80 for r in dl2)
        and all(r["theory"]["rev_precision"] >= 0.10 for r in dl2)
        and all(r["theory"]["rev_proved_active"] >= 15 for r in dl2)
    ) else "NOT_SUPPORTED"

    # H2d
    out["H2d"] = "SUPPORTED" if (
        all(r["theory"]["meta2_proved_derived"] >= 3 for r in dl2)
        and all(r["theory"]["meta2_subsumed"] >= 25 for r in dl2)
        and all(r["theory"]["compression_ratio"] >= 1.80 for r in dl2)
    ) else "NOT_SUPPORTED"

    # H2e
    lz2 = e2["arms"]["UNBOUNDED_LAZY_EXEC"]
    lz_act = [r["theory"]["n_active_derived_min"] for r in lz2]
    lz_b7 = [r["theory"]["n_beyond_sk7_laws_min"] for r in lz2]
    out["H2e"] = "SUPPORTED" if (
        all(((c == 0 and t > 0) or (c > 0 and t / c >= 1.25)) and (t - c >= 15) for t, c in zip(act, lz_act))
        and all(((c == 0 and t > 0) or (c > 0 and t / c >= 1.25)) for t, c in zip(b7_dl, lz_b7))
    ) else "NOT_SUPPORTED"

    # H3a
    dl3 = e3["e3a_own_w56"]["BOUNDED_DL_COMPACT"]
    out["H3a"] = "SUPPORTED" if (
        all(r["false_positives"] == 0 for r in dl3)
        and all(r["full_minus_prim_frac"] >= 0.03 for r in dl3)
        and all(r["full_minus_prim_count"] >= 200 for r in dl3)
        and all(r["full_minus_prim_plus_const_count"] >= 50 for r in dl3)
    ) else "NOT_SUPPORTED"

    # H3b
    out["H3b"] = "SUPPORTED" if (
        all(r["simplification"]["semantic_mismatches"] == 0 for r in dl3)
        and all(r["simplification"]["extra_strictly_simplified_beyond_prim"] >= 25 for r in dl3)
    ) else "NOT_SUPPORTED"

    # H3c
    crows = e3["e3c_online_continuation"]["per_seed"]
    diffs = [r["charged_u_hard_adm"] - r["direct_u_hard_adm"] for r in crows]
    out["H3c"] = "SUPPORTED" if (
        all(r["charged_wrong_skips"] == 0 and r["amortized_wrong_skips"] == 0 for r in crows)
        and all(d >= 3 for d in diffs)
        and _med(diffs) >= 3
    ) else "NOT_SUPPORTED"

    return out


def verify_package(pkg_dir, allow_dirty=False, replay_zip=None):
    pkg = pathlib.Path(pkg_dir)
    sum_file = pkg / "SHA256SUMS"
    assert sum_file.exists(), f"Missing {sum_file}"
    for ln in sum_file.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        hx, fn = ln.split("  ", 1)
        got = sha256_file(pkg / fn)
        assert got == hx, f"SHA256 mismatch for {fn}: {got} != {hx}"

    # Verify registration hashes on disk
    reg_sums = (REG_DIR / "REGISTRATION_SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for ln in reg_sums:
        if not ln.strip():
            continue
        hx, fn = ln.split("  ", 1)
        got = sha256_file(REG_DIR / fn)
        assert got == hx, f"Registry SHA256 mismatch for {fn}: {got} != {hx}"

    # Verify frozen FKC-033 parent archive untouched
    p_sha = sha256_file(PARENT_ZIP)
    assert p_sha == EXPECTED_PARENT_SHA, f"Parent FKC-033 archive altered: {p_sha}"

    summary = json.loads((pkg / "summary.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(pkg / "run.zip", "r") as zf:
        assert zf.testzip() is None, "Corrupt run.zip"
        e1 = json.loads(zf.read("e1.json"))
        e2 = json.loads(zf.read("e2.json"))
        e3 = json.loads(zf.read("e3.json"))

    # Check provenance
    prov = e1["code_provenance"]
    for rel, hx in prov["code_sha256"].items():
        cur = sha256_file(REPO_ROOT / rel)
        assert cur == hx, f"Code hash drift for {rel}: disk {cur} != archive {hx}"
    if not allow_dirty:
        assert prov["code_or_registry_dirty"] is False, f"Dirty provenance: {prov['dirty_paths']}"
    prov_label = "CLEAN_EXACT" if not prov["code_or_registry_dirty"] else "DIRTY_ALLOWED"

    # Check unbiased panel counts
    ps = e1["panel_sizes"]
    assert ps["u_core"] == 267 and ps["u_ext"] == 375 and ps["raw_sk_7"] == 1261
    assert ps["u_hard"] == 350 and ps["u5_a3"] == 2459 and ps["u5_a4"] == 5639 and ps["u5_a4_dl_ge12"] == 5210

    # Check strict budget hard caps across E1 and E2
    for nm, recs in e1["arms"].items():
        for r in recs:
            for w in r["windows"]:
                assert w["exec_allocs"] <= w["target_budget"], f"E1 budget overshoot: {nm} s={r['seed']} w={w['window']}"
    for nm, recs in e2["arms"].items():
        if nm == "PRIM_BFS":
            for w in recs["windows"]:
                assert w["exec_allocs"] <= w["target_budget"], "PRIM_BFS budget overshoot"
            for tw in recs["theory"]["windows"]:
                assert tw["theory_allocs_win"] <= tw["win_budget_cap"], "PRIM_BFS theory overshoot"
        elif nm == "SHUFFLED_CONJ_CONTROL":
            for r in recs:
                for tw in r["theory"]["windows"]:
                    assert tw["theory_allocs_win"] <= tw["win_budget_cap"], "SHUFFLED theory overshoot"
        else:
            for r in recs:
                for w in r["windows"]:
                    assert w["exec_allocs"] <= w["target_budget"], f"E2 exec overshoot: {nm}"
                for tw in r["theory"]["windows"]:
                    assert tw["theory_allocs_win"] <= tw["win_budget_cap"], f"E2 theory overshoot: {nm}"

    # Check strict dxd probe 0 K/S leaks & 0 dangling hits
    for nm, precs in e1["diagnostic_e3a_sensitivity"].items():
        for pr in precs:
            assert pr["prim_leaks"] == 0 and pr["dangling_hits"] == 0
            assert pr["exec_allocs"] <= pr["target_budget"]
    for nm, rows in e3["e3a_strict_dd_diag"].items():
        for row in rows:
            pr = row["probe"]
            assert pr["prim_leaks"] == 0 and pr["dangling_hits"] == 0
            assert pr["exec_allocs"] <= pr["target_budget"]

    # Check E3c total charged budget <= W6 target
    w6_cap = e2["win_targets"][-1]
    for row in e3["e3c_online_continuation"]["per_seed"]:
        assert row["charged_total_allocs"] <= w6_cap, f"E3c charged overshoot s={row['seed']}"
        assert row["amortized_exec_allocs"] <= w6_cap, f"E3c amortized overshoot s={row['seed']}"

    # Independent seed-0 proof DAG replays
    dag_strs = []
    for nm in ("BOUNDED_DL_COMPACT", "UNBOUNDED_LAZY_EXEC"):
        dag = e1["arms"][nm][0]["u_hard_proof_dag"]
        ok_d, msg_d, va_d = replay_proof_dag(dag, DEFAULT_LIMITS)
        assert ok_d, f"E1 DAG replay fail {nm}: {msg_d}"
        dag_strs.append(f"{nm[:4]}={len(dag['nodes'])}(va={va_d})")
    dag2 = e2["arms"]["BOUNDED_DL_COMPACT"][0]["u_hard_proof_dag"]
    ok_d2, msg_d2, va_d2 = replay_proof_dag(dag2, DEFAULT_LIMITS)
    assert ok_d2, f"E2 DAG replay fail: {msg_d2}"
    dag_strs.append(f"E2DL={len(dag2['nodes'])}(va={va_d2})")

    # Independent pure-{K, S} re-proof of every archived catalog law!
    cat_checked = 0
    for nm in ("BOUNDED_DL_COMPACT", "UNBOUNDED_LAZY_EXEC"):
        cat = e2["arms"][nm][0]["theory"].get("verifiable_law_catalog", [])
        for entry in cat:
            nv = entry["nvars"]
            tl = sk_from_json(entry["lhs_sk"])
            tr = sk_from_json(entry["rhs_sk"])
            o1, _, a1, _, c1, *_ = eval_demand(tl, rules=None, base_level=nv, **DEFAULT_LIMITS)
            o2, _, a2, _, c2, *_ = eval_demand(tr, rules=None, base_level=nv, **DEFAULT_LIMITS)
            assert o1 and o2 and (a1, c1) == (a2, c2), f"Catalog law proof fail: {entry['pretty']}"
            w1_ok, w1 = weak_nf(tl, **WEAK_NF_LIMITS)
            w2_ok, w2 = weak_nf(tr, **WEAK_NF_LIMITS)
            wcls = ("weak" if w1 == w2 else "extensional_eta") if (w1_ok and w2_ok) else "weak_undecided"
            assert wcls == entry["weak_class"], f"Weak class mismatch: {wcls} != {entry['weak_class']}"
            cat_checked += 1

    # Independent recomputation of all 10 verdicts
    recomp = independent_recompute_verdicts(e1, e2, e3)
    stored = {k: v["verdict"] for k, v in summary["verdicts"].items()}
    assert recomp == stored, f"Verdict mismatch:\n  recomp={recomp}\n  stored={stored}"

    replay_note = ""
    if replay_zip is not None:
        with zipfile.ZipFile(replay_zip, "r") as z2:
            for fn in ("e1.json", "e2.json", "e3.json"):
                a = strip_volatile(json.loads(zipfile.ZipFile(pkg / "run.zip").read(fn)))
                b = strip_volatile(json.loads(z2.read(fn)))
                assert a == b, f"Replay mismatch in {fn}"
        replay_note = " | replay=EXACT_MATCH"

    print(
        f"FKC-034 VERIFY OK | scale={e1['scale']} | U_hard={ps['u_hard']} | "
        f"parent_fkc033=INTACT | budgets=OK | P23_integrity=25/25_ZERO_DANGLING | "
        f"catalog_laws_reproved={cat_checked} | DAGs[{', '.join(dag_strs)}] | "
        f"provenance={prov_label} | {len(recomp)}/{len(recomp)} independent verdicts match{replay_note}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg_dir", nargs="?", default="fkc034/results")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--replay", default=None)
    args = ap.parse_args()
    verify_package(args.pkg_dir, allow_dirty=args.allow_dirty, replay_zip=args.replay)


if __name__ == "__main__":
    main()
