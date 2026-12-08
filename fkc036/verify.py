"""Independent verifier for FKC-036 packaged results.

Zero imports from `fkc036.run` or `protomind_core.core` or `protomind_core.sk_engine`.
Carries its own standalone exact Wilcoxon signed-rank test, AST isolation audit,
control battery re-execution, FKC-035 SHA-256 check, full 3-valued formal replay of
all E2 DAG nodes, strict d x d laws, contextual RewriteTraces, and E3 IPC lemmas,
exact verdict recomputation, and optional `--replay` determinism comparison.
"""

import argparse
import ast
import hashlib
import pathlib
import sys
import zipfile

from protomind_core.verifier import (
    VerifyStatus,
    infer_single_step_witness,
    parse_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_ipc_lemma_library,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REG_DIR = REPO_ROOT / "fkc036" / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"
CLOCK_KEYS = {"wall_sec", "core_wall_sec", "build_sec", "clocks_sec"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_clocks(obj):
    if isinstance(obj, dict):
        return {k: strip_clocks(v) for k, v in obj.items() if k not in CLOCK_KEYS}
    if isinstance(obj, list):
        return [strip_clocks(v) for v in obj]
    return obj


def indep_wilcoxon_onesided_gt(diffs):
    """Independent exact one-sided Wilcoxon signed-rank p-value (P(W+ >= W+_obs))."""
    vals = [float(x) for x in diffs if x != 0]
    n = len(vals)
    if n == 0:
        return 1.0
    mags = sorted(abs(v) for v in vals)
    rank_of = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and mags[j + 1] == mags[i]:
            j += 1
        rank_of[mags[i]] = (i + j + 2) / 2.0
        i = j + 1
    rks = [rank_of[abs(v)] for v in vals]
    w_obs = sum(r for v, r in zip(vals, rks) if v > 0.0)

    # Exact DP over scaled integer half-ranks (2 * r is always an integer)
    int_rks = [int(round(2.0 * r)) for r in rks]
    target = int(round(2.0 * w_obs))
    counts = {0: 1}
    for r in int_rks:
        nxt = dict(counts)
        for s, c in counts.items():
            nxt[s + r] = nxt.get(s + r, 0) + c
        counts = nxt
    tail = sum(c for s, c in counts.items() if s >= target)
    return tail / float(1 << n)


def check_core_isolation_indep():
    bad = []
    for p in sorted(CORE_DIR.glob("*.py")):
        t = ast.parse(p.read_text(encoding="utf-8"))
        for nd in ast.walk(t):
            if isinstance(nd, ast.Import):
                for a in nd.names:
                    if a.name.startswith("fkc"):
                        bad.append((p.name, a.name))
            elif isinstance(nd, ast.ImportFrom):
                if (nd.module or "").startswith("fkc"):
                    bad.append((p.name, nd.module))
    vt = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"))
    vmods = set()
    vrel = []
    for nd in ast.walk(vt):
        if isinstance(nd, ast.Import):
            for a in nd.names:
                vmods.add(a.name.split(".")[0])
        elif isinstance(nd, ast.ImportFrom):
            if nd.level and nd.level > 0:
                vrel.append(nd.module or ".")
            elif nd.module:
                vmods.add(nd.module.split(".")[0])
    return (len(bad) == 0), (len(vrel) == 0 and all(m in sys.stdlib_module_names for m in vmods)), sorted(vmods)


def recompute_verdicts(reg_e1, reg_e2, e1, e2, e3, st):
    seeds = list(reg_e2["seeds"])
    out = {}

    bat = st["live_battery"]
    neg_k = reg_e1["control_battery"]["negative_controls_must_refute"]
    div_k = reg_e1["control_battery"]["divergence_boundary_must_be_unresolved_under_nf"]
    drw_k = reg_e1["control_battery"]["diverging_context_rewrites_must_be_nf_unresolved_and_struct_proved_weak"]
    neg_ok = sum(1 for k in neg_k if bat["negative_controls"].get(k) == "REFUTED")
    div_ok = sum(1 for k in div_k if bat["divergence_boundary"].get(k) == "UNRESOLVED")
    drw_ok = sum(
        1
        for k in drw_k
        if bat["diverging_context_rewrites"].get(k, {}).get("nf_status") == "UNRESOLVED"
        and bat["diverging_context_rewrites"].get(k, {}).get("structural_status") == "PROVED"
        and bat["diverging_context_rewrites"].get(k, {}).get("structural_reason") == "proved_structural_weak"
    )
    eq = e1["engine_equivalence"]
    out["H1a"] = "SUPPORTED" if (
        st["zero_fkc"]
        and st["verifier_stdlib"]
        and eq["raw_sk_7_mismatches"] == 0
        and eq["raw_sk_7_matches_panel_set"]
        and eq["u_ext_mismatches"] == 0
        and neg_ok == 8
        and div_ok == 2
        and drw_ok == 2
    ) else "NOT_SUPPORTED"

    ra = st["fkc035_live"]
    out["H1b"] = "SUPPORTED" if (
        ra["sha_ok"]
        and ra["e1"] == (1176, 0, 0)
        and ra["e2"] == (1812, 0, 0)
        and ra["e3a"] == (3346, 0, 0, 0)
        and ra["e3c_nf"] == (19, 0, 2)
        and ra["e3c_struct"] == (21, 0, 0)
    ) else "NOT_SUPPORTED"

    def m(lst):
        return {r["seed"]: r for r in lst}

    cu = m(e2["arms"]["CORE_V1_UNIFORM"])
    nr = m(e2["arms"]["NO_REUSE_LONG_MATCHED"])
    rt = m(e2["arms"]["RAND_TOOL_MATCHED"])
    tol = int(reg_e2["core_config"]["alloc_parity_tolerance"])
    d_alloc = [abs(cu[s]["final"]["exec_allocs"] - nr[s]["final"]["exec_allocs"]) for s in seeds]
    d_nr = [cu[s]["final"]["u_hard"] - nr[s]["final"]["u_hard"] for s in seeds]
    untyp = [cu[s]["final"]["u_hard_untypable"] for s in seeds]
    dang = sum(r["final"]["dangling_or_cyclic_errors"] for lst in e2["arms"].values() for r in lst)
    out["H2a"] = "SUPPORTED" if (
        st["e2_dag_bad"] == 0
        and dang == 0
        and bool(e2["checkpoint_determinism"]["exact_match"])
        and sum(1 for x in d_alloc if x <= tol) == 7
        and sum(1 for x in d_nr if x >= 6) >= 6
        and indep_wilcoxon_onesided_gt(d_nr) <= 0.015625
        and sum(1 for x in untyp if x >= 6) >= 6
    ) else "NOT_SUPPORTED"

    d_rt = [cu[s]["final"]["u_hard"] - rt[s]["final"]["u_hard"] for s in seeds]
    lcu = m(e2["laws"]["CORE_V1_UNIFORM"])
    lrt = m(e2["laws"]["RAND_TOOL_MATCHED"])
    gs_ref = sum(r["ground_sub_refuted"] for lst in e2["laws"].values() for r in lst)
    fcu = [lcu[s]["t_min_non_degen_frac"] for s in seeds]
    frt = [lrt[s]["t_min_non_degen_frac"] for s in seeds]
    f_valid = all(x is not None for x in fcu) and all(x is not None for x in frt)
    df = [round(a - b, 6) for a, b in zip(fcu, frt)] if f_valid else [0.0] * len(seeds)
    f_gt = sum(1 for a, b in zip(fcu, frt) if a is not None and b is not None and a > b)
    pf = indep_wilcoxon_onesided_gt(df) if f_valid else 1.0
    g2 = [lcu[s]["t_min_ge2var_non_degen"] for s in seeds]
    ret_ok = sum(
        1
        for s in seeds
        if e2["simplification"][str(s)]["random_corpus"]["retention_min_over_full"] >= 0.95
        and e2["simplification"][str(s)]["observed_corpus"]["retention_min_over_full"] >= 0.95
    )
    out["H2b"] = "SUPPORTED" if (
        sum(1 for x in d_rt if x >= 10) >= 6
        and indep_wilcoxon_onesided_gt(d_rt) <= 0.015625
        and st["e2_law_bad"] == 0
        and st["e2_law_ks"] == 0
        and gs_ref == 0
        and f_gt >= 6
        and pf <= 0.015625
        and sum(1 for x in g2 if x >= 1) >= 6
        and st["e2_simp_bad"] == 0
        and ret_ok == 7
    ) else "NOT_SUPPORTED"

    sol = e2["external_solver_transfer"]
    dsr = [
        sol[str(s)]["WITH_CORE_V1_TOOLS"]["u_hard_newly_composed"]
        - sol[str(s)]["WITH_RAND_TOOLS"]["u_hard_newly_composed"]
        for s in seeds
    ]
    dsp = [
        sol[str(s)]["WITH_CORE_V1_TOOLS"]["u_hard_newly_composed"]
        - sol[str(s)]["PRIM_ONLY_H15"]["u_hard_newly_composed"]
        for s in seeds
    ]
    out["H2c"] = "SUPPORTED" if (
        sum(1 for x in dsr if x >= 3) >= 6
        and indep_wilcoxon_onesided_gt(dsr) <= 0.015625
        and sum(1 for x in dsp if x >= 1) >= 6
        and indep_wilcoxon_onesided_gt(dsp) <= 0.015625
    ) else "NOT_SUPPORTED"

    ihh = m(e3["arms"]["IPC_HINDSIGHT_HIGH_REPROV"])
    iuh = m(e3["arms"]["IPC_UNIFORM_HIGH_REPROV"])
    inr = m(e3["arms"]["IPC_NO_REUSE_LONG"])
    dhh = [ihh[s]["final"]["strict_mg_beyond_raw7"] - inr[s]["final"]["strict_mg_beyond_raw7"] for s in seeds]
    duh = [iuh[s]["final"]["strict_mg_beyond_raw7"] - inr[s]["final"]["strict_mg_beyond_raw7"] for s in seeds]
    ipc_neg_ok = bat["negative_controls"].get("corrupted_ipc_lemma_via_verify_ipc_lemma_library") == "REFUTED"
    out["H3a"] = "SUPPORTED" if (
        st["e3_lem_bad"] == 0
        and ipc_neg_ok
        and sum(1 for x in dhh if x >= 150) >= 6
        and indep_wilcoxon_onesided_gt(dhh) <= 0.015625
        and sum(1 for x in duh if x >= 50) >= 6
        and indep_wilcoxon_onesided_gt(duh) <= 0.015625
    ) else "NOT_SUPPORTED"

    return out


def main():
    ap = argparse.ArgumentParser(description="Independently verify FKC-036 packaged archive.")
    ap.add_argument("pkg_dir", nargs="?", default="fkc036/results")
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
        eh, fn = line.split(None, 1)
        gh = sha256_file(pkg / fn.strip())
        if gh != eh:
            errors.append(f"SHA256 mismatch on {fn}: {gh} != {eh}")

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

    reg_e1 = parse_strict_json((REG_DIR / "E1_RELIABLE_VERIFICATION.json").read_bytes())
    reg_e2 = parse_strict_json((REG_DIR / "E2_PROTOMIND_CORE_V1.json").read_bytes())

    # 4. Dirty flag & code hashes
    if (not args.allow_dirty) and summary["git"].get("code_or_registry_dirty"):
        errors.append("summary.json reports code_or_registry_dirty=True")
    for rel, eh in summary["code_sha256"].items():
        p = REPO_ROOT / rel
        if not p.exists() or sha256_file(p) != eh:
            errors.append(f"Code hash mismatch on {rel}")

    # 5. Live AST isolation & control battery
    zero_fkc, verifier_stdlib, vmods = check_core_isolation_indep()
    if not zero_fkc:
        errors.append("protomind_core imports fkc* module(s)")
    if not verifier_stdlib:
        errors.append(f"verifier.py imports non-stdlib module(s): {vmods}")
    live_bat = run_control_battery()
    if live_bat != e1["control_battery"]:
        errors.append("Live control battery differs from archived e1.json")

    # 6. Live read-only FKC-035 re-audit
    p35 = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
    sha35_ok = sha256_file(p35) == reg_e1["parent_archive_sha256"]
    if not sha35_ok:
        errors.append("Parent FKC-035 run.zip SHA-256 modified!")
    with zipfile.ZipFile(p35, "r") as z35:
        pe1 = parse_strict_json(z35.read("e1.json"))
        pe2 = parse_strict_json(z35.read("e2.json"))
        pe3 = parse_strict_json(z35.read("e3.json"))
    p_e1 = [0, 0, 0]
    for lst in pe1["arms"].values():
        for rec in lst:
            p, r, u = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128)
            p_e1[0] += p; p_e1[1] += len(r); p_e1[2] += len(u)
    p_e2 = [0, 0, 0]
    p_db = {}
    for arm, lst in pe2["arms"].items():
        for rec in lst:
            dm, r, u = verify_sk_dag_nodes(rec["extracted_dag"], max_steps=8000)
            p_e2[0] += max(0, len(dm) - 2); p_e2[1] += len(r); p_e2[2] += len(u)
            p_db[(arm, rec["seed"])] = dm
    p_e3a = [0, 0, 0, 0]
    for arm, lst in pe3["e3a"].items():
        for rec in lst:
            leids = rec["lemma_eids"]
            ldb = [p_db[(arm, rec["seed"])][e] for e in leids]
            for lw in rec["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], leids) or pat_has_primitive_ks(lw["rhs"], leids):
                    p_e3a[3] += 1
                sv, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if sv == VerifyStatus.PROVED: p_e3a[0] += 1
                elif sv == VerifyStatus.REFUTED: p_e3a[1] += 1
                else: p_e3a[2] += 1
    pe3ac = {r["seed"]: r for r in pe3["e3a"]["SK_COMPACT_REL"]}
    p_nfp = p_nfr = p_nfu = 0
    p_sp = p_sr = p_su = 0
    for s_str, rec in pe3["e3c"].items():
        s = int(s_str)
        leids = pe3ac[s]["lemma_eids"]
        ldb = [p_db[("SK_COMPACT_REL", s)][e] for e in leids]
        vl = [
            {"lhs": lw["lhs"], "rhs": lw["rhs"], "status": "PROVED", "weak_class": lw.get("weak_class", "weak_beta")}
            for lw in pe3ac[s]["t_min_laws"]
        ]
        for pair in rec["simplified_pairs"]:
            sn, _ = verify_open_equiv_db(pair["orig"], pair["rewritten"], ldb, max_steps=10000)
            if sn == VerifyStatus.PROVED: p_nfp += 1
            elif sn == VerifyStatus.REFUTED: p_nfr += 1
            else: p_nfu += 1
            ss, _, _, _ = infer_single_step_witness(pair["orig"], pair["rewritten"], vl, len(leids))
            if ss == VerifyStatus.PROVED: p_sp += 1
            elif ss == VerifyStatus.REFUTED: p_sr += 1
            else: p_su += 1
    fkc035_live = {
        "sha_ok": sha35_ok and (sha256_file(p35) == reg_e1["parent_archive_sha256"]),
        "e1": tuple(p_e1),
        "e2": tuple(p_e2),
        "e3a": tuple(p_e3a),
        "e3c_nf": (p_nfp, p_nfr, p_nfu),
        "e3c_struct": (p_sp, p_sr, p_su),
    }
    if p_e1 != [1176, 0, 0] or p_e2 != [1812, 0, 0] or p_e3a != [3346, 0, 0, 0] or (p_nfp, p_nfr, p_nfu) != (19, 0, 2) or (p_sp, p_sr, p_su) != (21, 0, 0):
        errors.append(f"FKC-035 live re-audit mismatch: {fkc035_live}")

    # 7. Independent 3-valued replay of E2 DAGs, laws, contextual RewriteTraces, and E3 IPC lemmas
    e2_dag_ok = e2_dag_bad = 0
    db_maps = {}
    for arm, lst in e2["arms"].items():
        for rec in lst:
            dm, ref, unr = verify_sk_dag_nodes(rec["extracted_dag"], max_steps=8000)
            e2_dag_ok += max(0, len(dm) - 2)
            e2_dag_bad += len(ref) + len(unr)
            db_maps[(arm, rec["seed"])] = dm
    if e2_dag_bad:
        errors.append(f"E2 DAG verification not-proved count: {e2_dag_bad}")

    e2_law_ok = e2_law_bad = e2_law_ks = 0
    for arm, lst in e2["laws"].items():
        for rec in lst:
            teids = rec["tool_eids"]
            dm = db_maps[(arm, rec["seed"])]
            if any(e not in dm for e in teids):
                e2_law_bad += len(rec["t_min_laws"])
                continue
            ldb = [dm[e] for e in teids]
            for lw in rec["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    e2_law_ks += 1
                sv, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if sv == VerifyStatus.PROVED:
                    e2_law_ok += 1
                else:
                    e2_law_bad += 1
    if e2_law_bad or e2_law_ks:
        errors.append(f"E2 law failures={e2_law_bad}, prim_ks={e2_law_ks}")

    lmap = {r["seed"]: r for r in e2["laws"]["CORE_V1_UNIFORM"]}
    e2_simp_ok = e2_simp_bad = 0
    e2_simp_nf_unr = e2_simp_nf_ref = 0
    for s_str, srec in e2["simplification"].items():
        s = int(s_str)
        lrec = lmap[s]
        teids = lrec["tool_eids"]
        v_laws = lrec["t_min_laws"]
        ldb = [db_maps[("CORE_V1_UNIFORM", s)][e] for e in teids]
        for cname in ("random_corpus", "observed_corpus"):
            for item in srec[cname]["records"]:
                ss, _, _ = verify_rewrite_trace(
                    item["orig"], item["rewritten"], item["trace"], v_laws, len(teids)
                )
                if ss == VerifyStatus.PROVED:
                    e2_simp_ok += 1
                else:
                    e2_simp_bad += 1
                sn, _ = verify_open_equiv_db(item["orig"], item["rewritten"], ldb, max_steps=8000)
                if sn == VerifyStatus.UNRESOLVED:
                    e2_simp_nf_unr += 1
                elif sn == VerifyStatus.REFUTED:
                    e2_simp_nf_ref += 1
    if e2_simp_bad or e2_simp_nf_ref:
        errors.append(f"E2 simp structural_bad={e2_simp_bad}, nf_refuted={e2_simp_nf_ref}")

    e3_lem_ok = e3_lem_bad = 0
    for lst in e3["arms"].values():
        for rec in lst:
            p, ref, unr = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128)
            e3_lem_ok += p
            e3_lem_bad += len(ref) + len(unr)
    if e3_lem_bad:
        errors.append(f"E3 IPC lemma not-proved count: {e3_lem_bad}")

    # 8. Independent verdict recomputation
    st = {
        "zero_fkc": zero_fkc,
        "verifier_stdlib": verifier_stdlib,
        "live_battery": live_bat,
        "fkc035_live": fkc035_live,
        "e2_dag_bad": e2_dag_bad,
        "e2_law_bad": e2_law_bad,
        "e2_law_ks": e2_law_ks,
        "e2_simp_bad": e2_simp_bad,
        "e3_lem_bad": e3_lem_bad,
    }
    recomp = recompute_verdicts(reg_e1, reg_e2, e1, e2, e3, st)
    for hid, rv in recomp.items():
        sv = summary["verdicts"][hid]["verdict"]
        if rv != sv:
            errors.append(f"Verdict mismatch on {hid}: recomputed={rv} vs summary={sv}")

    # 9. Optional replay determinism check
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
    nsup = len(recomp) - sup
    tag = "CLEAN_EXACT" if not summary["git"].get("code_or_registry_dirty") else "DIRTY_SMOKE_EXACT"
    extra = f" replay={replay_status}" if replay_status else ""
    print(
        f"PASS {tag} RFC8259_STRICT "
        f"E1_reaudit=(1176,1812,3346,19+2/21) "
        f"E2_dag={e2_dag_ok}/0 E2_laws={e2_law_ok}/0(ks=0) "
        f"E2_simp_struct={e2_simp_ok}/0(nf_unr={e2_simp_nf_unr},nf_ref=0) "
        f"E3_ipc={e3_lem_ok}/0 "
        f"verdicts=6/6 ({sup} SUPPORTED, {nsup} NOT_SUPPORTED){extra}"
    )


if __name__ == "__main__":
    main()
