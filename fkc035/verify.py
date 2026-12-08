"""Independent verification CLI for packaged FKC-035 results.

Usage (from repo/):
    python -u -m fkc035.verify <pkg_dir> [--replay <other_run.zip>] [--allow-dirty]

Checks performed:
  1. SHA256SUMS integrity for run.zip and summary.json.
  2. Strict RFC 8259 JSON compliance across summary.json, e1.json, e2.json, e3.json
     (rejects any bare NaN, Infinity, or -Infinity).
  3. Prospective registration hashes match fkc035/registry/REGISTRATION_SHA256SUMS.
  4. Parent FKC-034 archive SHA-256 unchanged (non-retroactive preservation).
  5. Code SHA-256 provenance matches summary.json (and clean git unless --allow-dirty).
  6. 100% standalone formal verification via fkc035.indep_verify (zero fkc* imports):
       - IPC negative-control rejection
       - Every extracted E1 IPC(->) lemma replayed via DAG & primitive RPN
       - de Bruijn lambda-beta-eta negative-control rejection
       - Every extracted E2 combinator DAG node normalized and matched to canonical key
       - Every archived E3a T_min law proved & checked for zero K/S primitive atoms
       - Every archived E3c simplified expression pair proved equivalent
  7. Exact independent recomputation of all 9 confirmatory verdicts & Wilcoxon p-values.
  8. Optional deterministic --replay comparison ignoring only wall-clock fields.
"""

import argparse
import hashlib
import pathlib
import sys
import zipfile

from fkc035.indep_verify import (
    indep_db_negative_control,
    indep_ipc_negative_control,
    parse_strict_json,
    pat_has_primitive_ks,
    verify_ipc_lemma_library,
    verify_open_equiv_db,
    verify_sk_dag_nodes,
    wilcoxon_onesided_greater,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REG_DIR = pathlib.Path(__file__).resolve().parent / "registry"

CLOCK_KEYS = {"wall_sec", "build_sec"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_clocks(obj):
    if isinstance(obj, dict):
        return {k: strip_clocks(v) for k, v in obj.items() if k not in CLOCK_KEYS}
    if isinstance(obj, list):
        return [strip_clocks(x) for x in obj]
    return obj


def recompute_verdicts_independent(e1, e2, e3, stats):
    seeds = e1["seeds"]
    e1m = {a: {r["seed"]: r for r in lst} for a, lst in e1["arms"].items()}
    e2m = {a: {r["seed"]: r for r in lst} for a, lst in e2["arms"].items()}

    def p_gt(diffs):
        return wilcoxon_onesided_greater(diffs)[0]

    # H1a
    low, high, rndl, shuf, rpol, nrl, nrs = (
        e1m["SELF_SUP_LOW_REPROV"],
        e1m["SELF_SUP_HIGH_REPROV"],
        e1m["SELF_SUP_RAND_LEMMA"],
        e1m["SHUF_GOAL_LOW_REPROV"],
        e1m["RAND_POL_LOW_REPROV"],
        e1m["NO_REUSE_LONG"],
        e1m["NO_REUSE_SHORT"],
    )
    d_nrs = [low[s]["final"]["mg_beyond_raw7"] - nrs[s]["final"]["mg_beyond_raw7"] for s in seeds]
    d_nrl = [low[s]["final"]["mg_beyond_raw7"] - nrl[s]["final"]["mg_beyond_raw7"] for s in seeds]
    mono = [low[s]["final"]["monotone_mg_b7_transitions"] for s in seeds]
    v_h1a = all([
        stats["e1_lemma_failures"] == 0,
        stats["e1_neg_ctrl_ok"] is True,
        sum(x >= 5 for x in mono) >= 6,
        sum(d >= 150 for d in d_nrs) >= 6,
        sum(d >= 100 for d in d_nrl) >= 6,
        p_gt(d_nrl) <= 0.015625,
    ])

    # H1b
    d_rs = [low[s]["final"]["mean_reprov_rate"] - shuf[s]["final"]["mean_reprov_rate"] for s in seeds]
    d_rp = [low[s]["final"]["mean_reprov_rate"] - rpol[s]["final"]["mean_reprov_rate"] for s in seeds]
    d_pm = [low[s]["final"]["mg_beyond_raw7"] - rpol[s]["final"]["mg_beyond_raw7"] for s in seeds]
    v_h1b = all([
        sum(d > 0 for d in d_rs) >= 6,
        p_gt(d_rs) <= 0.015625,
        sum(d > 0 for d in d_rp) >= 6,
        p_gt(d_rp) <= 0.015625,
        sum(d >= 50 for d in d_pm) >= 6,
        p_gt(d_pm) <= 0.015625,
    ])

    # H1c
    d_rl = [low[s]["final"]["mg_beyond_raw7"] - rndl[s]["final"]["mg_beyond_raw7"] for s in seeds]
    d_hi = [low[s]["final"]["mg_beyond_raw7"] - high[s]["final"]["mg_beyond_raw7"] for s in seeds]
    v_h1c = all([
        sum(d >= 100 for d in d_rl) >= 6,
        p_gt(d_rl) <= 0.015625,
        sum(d > 0 for d in d_hi) >= 6,
        p_gt(d_hi) <= 0.015625,
    ])

    # H2a
    sc, sl, sr, ss, sp, sn = (
        e2m["SK_COMPACT_REL"],
        e2m["SK_LOW_REPROV_REL"],
        e2m["SK_RAND_LEMMA"],
        e2m["SK_SHUF_GOAL"],
        e2m["SK_RAND_POL"],
        e2m["SK_NO_REUSE_LONG"],
    )
    dang = sum(r["dangling_rule_hits"] for lst in e2["arms"].values() for r in lst)
    d_cn = [sc[s]["final"]["u_hard"] - sn[s]["final"]["u_hard"] for s in seeds]
    v_h2a = all([
        stats["e2_dag_failures"] == 0,
        dang == 0,
        sum(d >= 5 for d in d_cn) >= 6,
        p_gt(d_cn) <= 0.015625,
        sum(sc[s]["final"]["u_hard_untypable"] >= 3 for s in seeds) >= 6,
    ])

    # H2b
    d_cl = [sc[s]["final"]["u_hard"] - sl[s]["final"]["u_hard"] for s in seeds]
    d_cr = [sc[s]["final"]["u_hard"] - sr[s]["final"]["u_hard"] for s in seeds]
    v_h2b = all([
        sum(d >= 5 for d in d_cl) >= 6,
        p_gt(d_cl) <= 0.015625,
        sum(d >= 5 for d in d_cr) >= 6,
        p_gt(d_cr) <= 0.015625,
    ])

    # H2c
    d_srs = [sc[s]["final"]["mean_reprov_rate"] - ss[s]["final"]["mean_reprov_rate"] for s in seeds]
    d_srp = [sc[s]["final"]["mean_reprov_rate"] - sp[s]["final"]["mean_reprov_rate"] for s in seeds]
    d_cp = [sc[s]["final"]["u_hard"] - sp[s]["final"]["u_hard"] for s in seeds]
    v_h2c = all([
        sum(d > 0 for d in d_srs) >= 6,
        p_gt(d_srs) <= 0.015625,
        sum(d > 0 for d in d_srp) >= 6,
        p_gt(d_srp) <= 0.015625,
        sum(d >= 2 for d in d_cp) >= 6,
        p_gt(d_cp) <= 0.015625,
    ])

    # H3a
    e3ac = {r["seed"]: r for r in e3["e3a"]["SK_COMPACT_REL"]}
    e3ar = {r["seed"]: r for r in e3["e3a"]["SK_RAND_LEMMA"]}
    d_tm = [e3ac[s]["t_min_count"] - e3ar[s]["t_min_count"] for s in seeds]
    gmm = sum(r["bank_wide_ground_sub"]["mismatches"] for lst in e3["e3a"].values() for r in lst)
    v_h3a = all([
        stats["e3a_law_failures"] == 0,
        stats["e3a_prim_ks_violations"] == 0,
        gmm == 0,
        sum(e3ac[s]["t_min_count"] >= 15 for s in seeds) >= 6,
        sum(e3ac[s]["t_min_ge2var_count"] >= 1 for s in seeds) >= 6,
        sum(d >= 10 for d in d_tm) >= 6,
        p_gt(d_tm) <= 0.015625,
    ])

    # H3b
    d_ip_p = [e3["e3b"]["ipc"][str(s)]["WITH_LOW_REPROV_LEMMAS"]["mg_beyond_raw7"] - e3["e3b"]["ipc"][str(s)]["PRIMITIVE_ONLY"]["mg_beyond_raw7"] for s in seeds]
    d_ip_r = [e3["e3b"]["ipc"][str(s)]["WITH_LOW_REPROV_LEMMAS"]["mg_beyond_raw7"] - e3["e3b"]["ipc"][str(s)]["WITH_RAND_LEMMAS"]["mg_beyond_raw7"] for s in seeds]
    d_sk_p = [e3["e3b"]["sk"][str(s)]["WITH_COMPACT_REL_LEMMAS"]["u_hard"] - e3["e3b"]["sk"][str(s)]["PRIMITIVE_ONLY"]["u_hard"] for s in seeds]
    d_sk_r = [e3["e3b"]["sk"][str(s)]["WITH_COMPACT_REL_LEMMAS"]["u_hard"] - e3["e3b"]["sk"][str(s)]["WITH_RAND_LEMMAS"]["u_hard"] for s in seeds]
    v_h3b = all([
        sum(d >= 50 for d in d_ip_p) >= 6,
        p_gt(d_ip_p) <= 0.015625,
        sum(d >= 20 for d in d_ip_r) >= 6,
        p_gt(d_ip_r) <= 0.015625,
        sum(d >= 4 for d in d_sk_p) >= 6,
        p_gt(d_sk_p) <= 0.015625,
        sum(d >= 3 for d in d_sk_r) >= 6,
        p_gt(d_sk_r) <= 0.015625,
    ])

    # H3c
    sm_min = [e3["e3c"][str(s)]["t_min_simplified"] for s in seeds]
    sm_sh = [e3["e3c"][str(s)]["shuffled_ctrl_simplified"] for s in seeds]
    sm_ret = [e3["e3c"][str(s)]["t_min_over_t_full_retention"] for s in seeds]
    d_sm = [a - b for a, b in zip(sm_min, sm_sh)]
    v_h3c = all([
        stats["e3c_simp_failures"] == 0,
        sum(v >= 25 for v in sm_min) >= 6,
        sum(d >= 20 for d in d_sm) >= 6,
        p_gt(d_sm) <= 0.015625,
        sum(r >= 0.95 for r in sm_ret) == 7,
    ])

    return {
        k: ("SUPPORTED" if flag else "NOT_SUPPORTED")
        for k, flag in (
            ("H1a", v_h1a), ("H1b", v_h1b), ("H1c", v_h1c),
            ("H2a", v_h2a), ("H2b", v_h2b), ("H2c", v_h2c),
            ("H3a", v_h3a), ("H3b", v_h3b), ("H3c", v_h3c),
        )
    }


def main():
    ap = argparse.ArgumentParser(description="Verify FKC-035 packaged archive.")
    ap.add_argument("pkg_dir", nargs="?", default="fkc035/results")
    ap.add_argument("--replay", default=None, help="Optional second run.zip for determinism check")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty git flag (smoke tests only)")
    args = ap.parse_args()

    pkg = pathlib.Path(args.pkg_dir)
    if not pkg.is_absolute() and not pkg.exists():
        pkg = REPO_ROOT / args.pkg_dir
    errors = []

    # 1. SHA256SUMS
    sums_p = pkg / "SHA256SUMS"
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        exp_h, fn = line.split(None, 1)
        got_h = sha256_file(pkg / fn.strip())
        if got_h != exp_h:
            errors.append(f"SHA256 mismatch on {fn}: {got_h} != {exp_h}")

    # 2. Strict RFC 8259 JSON parse
    summary = parse_strict_json((pkg / "summary.json").read_bytes())
    with zipfile.ZipFile(pkg / "run.zip", "r") as zf:
        names = sorted(zf.namelist())
        if names != ["e1.json", "e2.json", "e3.json"]:
            errors.append(f"Unexpected zip members: {names}")
        e1 = parse_strict_json(zf.read("e1.json"))
        e2 = parse_strict_json(zf.read("e2.json"))
        e3 = parse_strict_json(zf.read("e3.json"))

    # 3. Registration hashes
    reg_sums = REG_DIR / "REGISTRATION_SHA256SUMS"
    if summary["registration_sha256"].get("REGISTRATION_SHA256SUMS") != sha256_file(reg_sums):
        errors.append("REGISTRATION_SHA256SUMS mismatch")
    for line in reg_sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        eh, fn = line.split(None, 1)
        fn = fn.strip()
        if sha256_file(REG_DIR / fn) != eh or summary["registration_sha256"].get(fn) != eh:
            errors.append(f"Registry hash mismatch for {fn}")

    # 4. Parent FKC-034 archive untouched
    reg_e1 = parse_strict_json((REG_DIR / "E1_IPC_STACK_EXPANSION.json").read_bytes())
    p34 = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
    if sha256_file(p34) != reg_e1["parent_archive_sha256"]:
        errors.append("Parent FKC-034 run.zip hash modified!")

    # 5. Dirty check & code hashes
    if (not args.allow_dirty) and summary["git"].get("code_or_registry_dirty"):
        errors.append("summary.json reports code_or_registry_dirty=True")
    for rel, eh in summary["code_sha256"].items():
        p = REPO_ROOT / rel
        if not p.exists() or sha256_file(p) != eh:
            errors.append(f"Code hash mismatch on {rel}")

    # 6. 100% standalone formal verification
    e1_neg_ok = indep_ipc_negative_control()
    e2_neg_ok = indep_db_negative_control()
    if not e1_neg_ok:
        errors.append("IPC negative control failed")
    if not e2_neg_ok:
        errors.append("de Bruijn negative control failed")

    e1_ok = e1_fail = 0
    for arm, lst in e1["arms"].items():
        for rec in lst:
            ok_c, fails = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128)
            e1_ok += ok_c
            e1_fail += len(fails)
    if e1_fail:
        errors.append(f"E1 independent lemma replay failures: {e1_fail}")

    e2_nodes = e2_fail = 0
    db_maps = {}
    for arm, lst in e2["arms"].items():
        for rec in lst:
            dm, fails = verify_sk_dag_nodes(rec["extracted_dag"], max_steps=8000)
            e2_nodes += max(0, len(dm) - 2)
            e2_fail += len(fails)
            db_maps[(arm, rec["seed"])] = dm
    if e2_fail:
        errors.append(f"E2 independent DAG normalization failures: {e2_fail}")

    e3a_ok = e3a_fail = e3a_prim = 0
    for arm, lst in e3["e3a"].items():
        for rec in lst:
            leids = rec["lemma_eids"]
            dm = db_maps[(arm, rec["seed"])]
            if any(e not in dm for e in leids):
                e3a_fail += len(rec["t_min_laws"])
                continue
            ldb = [dm[e] for e in leids]
            for lw in rec["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], leids) or pat_has_primitive_ks(lw["rhs"], leids):
                    e3a_prim += 1
                ok, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if ok:
                    e3a_ok += 1
                else:
                    e3a_fail += 1
    if e3a_fail or e3a_prim:
        errors.append(f"E3a failures={e3a_fail}, prim_ks_violations={e3a_prim}")

    e3c_ok = e3c_fail = 0
    e3ac_map = {r["seed"]: r for r in e3["e3a"]["SK_COMPACT_REL"]}
    for s_str, rec in e3["e3c"].items():
        s = int(s_str)
        leids = e3ac_map[s]["lemma_eids"]
        dm = db_maps[("SK_COMPACT_REL", s)]
        ldb = [dm[e] for e in leids]
        for pair in rec["simplified_pairs"]:
            if pat_has_primitive_ks(pair["orig"], leids) or pat_has_primitive_ks(pair["rewritten"], leids):
                e3c_fail += 1
                continue
            ok, _ = verify_open_equiv_db(pair["orig"], pair["rewritten"], ldb, max_steps=10000)
            if ok:
                e3c_ok += 1
            else:
                e3c_fail += 1
    if e3c_fail:
        errors.append(f"E3c simplification semantic failures: {e3c_fail}")

    # 7. Exact verdict recomputation
    stats = {
        "e1_neg_ctrl_ok": e1_neg_ok,
        "e1_lemma_failures": e1_fail,
        "e2_dag_failures": e2_fail,
        "e3a_law_failures": e3a_fail,
        "e3a_prim_ks_violations": e3a_prim,
        "e3c_simp_failures": e3c_fail,
    }
    recomp = recompute_verdicts_independent(e1, e2, e3, stats)
    for hid, rv in recomp.items():
        sv = summary["verdicts"][hid]["verdict"]
        if rv != sv:
            errors.append(f"Verdict mismatch for {hid}: recomputed={rv} vs summary={sv}")

    # 8. Optional replay check
    replay_status = None
    if args.replay:
        rp = pathlib.Path(args.replay)
        with zipfile.ZipFile(rp, "r") as z2:
            for fn, ref in (("e1.json", e1), ("e2.json", e2), ("e3.json", e3)):
                other = parse_strict_json(z2.read(fn))
                if strip_clocks(ref) != strip_clocks(other):
                    errors.append(f"Replay mismatch in {fn}")
        replay_status = "EXACT_MATCH" if not any("Replay mismatch" in e for e in errors) else "MISMATCH"

    if errors:
        print("FAIL:")
        for e in errors:
            print(" -", e)
        sys.exit(1)

    sup = sum(1 for v in recomp.values() if v == "SUPPORTED")
    nsup = sum(1 for v in recomp.values() if v == "NOT_SUPPORTED")
    tag = "CLEAN_EXACT" if not summary["git"].get("code_or_registry_dirty") else "DIRTY_SMOKE_EXACT"
    extra = f" replay={replay_status}" if replay_status else ""
    print(
        f"PASS {tag} RFC8259_STRICT "
        f"E1_lemmas={e1_ok}/0 E2_dag={e2_nodes}/0 E3a_laws={e3a_ok}/0(ks=0) E3c_simp={e3c_ok}/0 "
        f"verdicts=9/9 ({sup} SUPPORTED, {nsup} NOT_SUPPORTED){extra}"
    )


if __name__ == "__main__":
    main()
