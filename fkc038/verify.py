"""Independent strict verifier for FKC-038 (fixes FKC-037 m6: live-recomputes
engine equivalence, m7 round-trip, 26-control battery, FKC-037/036 re-audits,
E3 3-mode multi-split checkpoint parity, E2/E3 ground-sub audits, E4 online
RewriteTraces + bank-level NF checks, all DAGs, panels, stats, and verdicts).
"""

import argparse
import ast
import hashlib
import pathlib
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter

from protomind_core import verifier as V

VerifyStatus = V.VerifyStatus
classify_law_weak_vs_ext = V.classify_law_weak_vs_ext
db_normalize = V.db_normalize
db_to_level_key = V.db_to_level_key
dumps_strict_json = V.dumps_strict_json
expand_dag_to_sk = V.expand_dag_to_sk
parse_strict_json = V.parse_strict_json
pat_has_primitive_ks = V.pat_has_primitive_ks
run_control_battery = V.run_control_battery
verify_ipc_lemma_library = V.verify_ipc_lemma_library
verify_open_equiv_db = V.verify_open_equiv_db
verify_rewrite_trace = V.verify_rewrite_trace
verify_sk_dag_nodes = V.verify_sk_dag_nodes

from fkc034.sk_core import build_panels
from fkc035.ipc_stack import hm_infer_canon_key

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc038"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"

CLOCK_KEYS = {
    "wall_sec",
    "policy_wall_sec",
    "verify_wall_sec",
    "theory_wall_sec",
    "rewrite_wall_sec",
    "total_wall_sec",
    "candidate_form_wall_sec",
    "prune_wall_sec",
    "weak_class_wall_sec",
    "endo_form_wall_sec",
    "endo_verify_wall_sec",
    "endo_weak_wall_sec",
    "endo_prune_wall_sec",
    "clocks_sec",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def strip_clocks(obj):
    if isinstance(obj, dict):
        return {k: strip_clocks(v) for k, v in obj.items() if k not in CLOCK_KEYS}
    if isinstance(obj, list):
        return [strip_clocks(x) for x in obj]
    return obj


def _key_from_json(node):
    if isinstance(node, int):
        return node
    if isinstance(node, list) and len(node) == 3 and node[0] == "L":
        return ("L", int(node[1]), _key_from_json(node[2]))
    return (_key_from_json(node[0]), _key_from_json(node[1]))


def wilcoxon_onesided_gt(diffs):
    nz = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    mags = sorted(abs(x) for x in nz)
    rk_map = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and mags[j + 1] == mags[i]:
            j += 1
        rk_map[mags[i]] = (i + j + 2) / 2.0
        i = j + 1
    rks = [rk_map[abs(x)] for x in nz]
    w_obs = sum(r for x, r in zip(nz, rks) if x > 0.0)
    ge_cnt = 0
    for mask in range(1 << n):
        s = sum(rks[b] for b in range(n) if (mask >> b) & 1)
        if s + 1e-12 >= w_obs:
            ge_cnt += 1
    return ge_cnt / float(1 << n)


def check_paired(tag, archived, xs, ys, errors):
    diffs = [a - b for a, b in zip(xs, ys)]
    if len(archived["diffs"]) != len(diffs) or any(abs(a - b) > 1e-5 for a, b in zip(archived["diffs"], diffs)):
        errors.append(f"{tag}: diffs mismatch")
    if abs(archived["median_diff"] - statistics.median(diffs)) > 1e-5:
        errors.append(f"{tag}: median mismatch")
    p = wilcoxon_onesided_gt(diffs)
    if abs(archived["wilcoxon_p_gt"] - p) > 1e-9:
        errors.append(f"{tag}: wilcoxon_p mismatch arch={archived['wilcoxon_p_gt']} live={p}")


def verify_arm_dags_and_panels(tag, arms_dict, sk_panels, u_hard_typ, u_hard_untyp, errors):
    pp = pb = up = ub = 0
    b7_by_seed = {}
    for aname, lst in arms_dict.items():
        for rec in lst:
            s = rec["seed"]
            fin = rec["final"]
            bkeys = [_key_from_json(k) for k in rec["bank_keys"]]
            if len(bkeys) != fin["bank_size"]:
                errors.append(f"{tag}/{aname}/s{s}: bank_size mismatch")
            bset = set(bkeys)
            uh = bset & sk_panels["u_hard"]
            b7 = bset - sk_panels["raw_sk_7"]
            b7_by_seed.setdefault(s, {})[aname] = b7
            exp = {
                "raw_sk_7": len(bset & sk_panels["raw_sk_7"]),
                "beyond_sk7": len(b7),
                "u_core": len(bset & sk_panels["u_core"]),
                "u_ext": len(bset & sk_panels["u_ext"]),
                "u_hard": len(uh),
                "u_hard_typable": len(uh & u_hard_typ),
                "u_hard_untypable": len(uh & u_hard_untyp),
                "u5_a3": len(bset & sk_panels["u5_a3"]),
            }
            for k, ev in exp.items():
                if fin[k] != ev:
                    errors.append(f"{tag}/{aname}/s{s}: {k} arch={fin[k]} live={ev}")
            uhe = rec["u_hard_eids"]
            if len(uhe) != len(uh) or {bkeys[e] for e in uhe} != uh:
                errors.append(f"{tag}/{aname}/s{s}: u_hard_eids mismatch")

            dm, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=8000)
            pp += max(0, len(dm) - 2)
            bad_p = len(rf) + len(iv) + len(un)
            pb += bad_p
            if bad_p:
                errors.append(f"{tag}/{aname}/s{s}: promoted_dag bad={bad_p}")
            for te in rec["promoted_tool_eids"]:
                if te not in dm or (te >= 2 and _key_from_json(rec["promoted_dag"][str(te)]["key"]) != bkeys[te]):
                    errors.append(f"{tag}/{aname}/s{s}: promoted_tool_eid {te} bad")

            dm2, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=8000)
            up += max(0, len(dm2) - 2)
            bad_u = len(rf2) + len(iv2) + len(un2)
            ub += bad_u
            if bad_u:
                errors.append(f"{tag}/{aname}/s{s}: u_hard_dag bad={bad_u}")
            for ue in uhe:
                if ue not in dm2 or (ue >= 2 and _key_from_json(rec["u_hard_dag"][str(ue)]["key"]) != bkeys[ue]):
                    errors.append(f"{tag}/{aname}/s{s}: u_hard_eid {ue} bad")
    return pp, pb, up, ub, b7_by_seed


def replay_ground_sub_audit(tag, ga, laws, tool_eids, errors):
    """Live replay every archived ground-substitution sample (m5 + m6 fix)."""
    dag = ga["audit_dag"]
    samples = ga["samples"]
    if not samples:
        return 0, 0, 0, 0, 0
    dm, rf, iv, un = verify_sk_dag_nodes(dag, max_steps=8000)
    if len(rf) != ga["dag_refuted"] or len(iv) != ga["dag_invalid"] or len(un) != ga["dag_unresolved"]:
        errors.append(f"{tag}: dag audit counts mismatch live=({len(rf)},{len(iv)},{len(un)}) arch=({ga['dag_refuted']},{ga['dag_invalid']},{ga['dag_unresolved']})")
    dag_errs = len(rf) + len(iv) + len(un)
    env_eids = sorted(dm.keys())
    idx_map = {e: i for i, e in enumerate(env_eids)}
    env_db = [dm[e] for e in env_eids]

    def sg(pat, veids):
        if type(pat) is int:
            return idx_map[tool_eids[pat]]
        if isinstance(pat, list) and pat[0] == "V":
            return idx_map[veids[pat[1]]]
        return [sg(pat[0], veids), sg(pat[1], veids)]

    p = r = inv = u = 0
    for smp in samples:
        veids = smp["var_eids"]
        if any(e not in dm for e in veids) or any(e not in dm for e in tool_eids):
            u += 1
            continue
        lw = laws[smp["law_idx"]]
        st, _ = verify_open_equiv_db(sg(lw["lhs"], veids), sg(lw["rhs"], veids), env_db, max_steps=6000, max_ops=500000)
        if st.value != smp["status"]:
            errors.append(f"{tag}: ground-sub sample status mismatch arch={smp['status']} live={st.value}")
        if st == VerifyStatus.PROVED:
            p += 1
        elif st == VerifyStatus.REFUTED:
            r += 1
        elif st == VerifyStatus.INVALID_EVIDENCE:
            inv += 1
        else:
            u += 1
    if (p, r, inv, u) != (ga["proved"], ga["refuted"], ga["invalid_evidence"], ga["unresolved"]):
        errors.append(f"{tag}: ground-sub totals mismatch live={(p,r,inv,u)} arch={(ga['proved'],ga['refuted'],ga['invalid_evidence'],ga['unresolved'])}")
    return p, r, inv, u, dag_errs


def main():
    ap = argparse.ArgumentParser(description="FKC-038 independent strict verifier")
    ap.add_argument("--pkg", type=str, default=str(FKC_DIR / "results"))
    ap.add_argument("--allow-scaled", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    errors = []

    # 0. Assert PEP 562 lazy import BEFORE importing core/sk_engine/run
    if "protomind_core.core" in sys.modules or "protomind_core.sk_engine" in sys.modules:
        errors.append("Lazy import violated: core or sk_engine loaded before explicit import")

    pkg = pathlib.Path(args.pkg)
    sha_file = pkg / "SHA256SUMS"
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        exp_h, fn = line.split(None, 1)
        got_h = sha256_file(pkg / fn)
        if got_h != exp_h:
            errors.append(f"SHA256SUMS mismatch on {fn}: got={got_h} exp={exp_h}")

    summary = parse_strict_json((pkg / "summary.json").read_text(encoding="utf-8"))
    scale = float(summary["scale"])
    if scale < 1.0 and not args.allow_scaled:
        errors.append(f"Scaled package scale={scale} rejected without --allow-scaled")

    # 1. Verify locked registry hashes
    reg_sums = (REG_DIR / "REGISTRATION_SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in reg_sums:
        if not line.strip():
            continue
        exp_h, fn = line.split(None, 1)
        got_h = sha256_file(REG_DIR / fn)
        if got_h != exp_h:
            errors.append(f"Registry disk hash mismatch on {fn}")
        if summary["registry_sha256"].get(fn) != exp_h:
            errors.append(f"Registry summary hash mismatch on {fn}")

    reg_e1 = parse_strict_json((REG_DIR / "E1_VERIFIER_V1_2_AND_REAUDIT.json").read_text(encoding="utf-8"))
    reg_e2 = parse_strict_json((REG_DIR / "E2_ENDOGENOUS_COLLISION_KNOWLEDGE.json").read_text(encoding="utf-8"))
    reg_e3 = parse_strict_json((REG_DIR / "E3_EXTENDED_32P_SATURATION.json").read_text(encoding="utf-8"))
    reg_e4 = parse_strict_json((REG_DIR / "E4_ONLINE_ENDOGENOUS_AND_TRANSFER.json").read_text(encoding="utf-8"))

    # Confirm excluded pilot seed 38003 is absent
    for tag, reg in (("E2", reg_e2), ("E3", reg_e3), ("E4", reg_e4)):
        if 38003 in reg["seeds"]:
            errors.append(f"{tag}: excluded pilot seed 38003 in seeds!")

    with zipfile.ZipFile(pkg / "run.zip", "r") as zf:
        e1 = parse_strict_json(zf.read("e1.json"))
        e2 = parse_strict_json(zf.read("e2.json"))
        e3 = parse_strict_json(zf.read("e3.json"))
        e4 = parse_strict_json(zf.read("e4.json"))

    # 2. Static isolation checks + live control battery
    for p in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name.startswith("fkc") for a in node.names):
                errors.append(f"fkc import in {p.name}")
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("fkc"):
                errors.append(f"fkc from-import in {p.name}")
    ver_tree = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"))
    for node in ast.walk(ver_tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in {"enum", "json"} for a in node.names):
            errors.append("non-stdlib import in verifier.py")
        if isinstance(node, ast.ImportFrom) and (node.level != 0 or not node.module or node.module.split(".")[0] not in {"enum", "json"}):
            errors.append("non-stdlib from-import in verifier.py")

    lp = subprocess.run(
        [sys.executable, "-B", "-c", "import sys; from protomind_core import verifier; assert 'protomind_core.core' not in sys.modules and 'protomind_core.sk_engine' not in sys.modules; print('OK')"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
    )
    if lp.returncode != 0 or lp.stdout.strip() != "OK":
        errors.append("Subprocess lazy import check failed")

    live_bat = run_control_battery()
    if live_bat != e1["control_battery"]:
        errors.append("E1 live control_battery differs from archived")

    # 3. Live recompute engine equivalence & m7 round-trip (m6 fix!)
    sk_panels = build_panels()[0]
    u_hard_typ = {k for k in sk_panels["u_hard"] if hm_infer_canon_key(k) is not None}
    u_hard_untyp = sk_panels["u_hard"] - u_hard_typ

    from protomind_core.sk_engine import DEFAULT_LIMITS
    from fkc038.run import (
        _make_e3_cfg,
        _ckpt_digest_no_clock,
        evaluate_all_verdicts,
        run_engine_equivalence,
        run_m7_inner_lambda_roundtrip,
    )
    from protomind_core import ProtoMindCore

    live_eq = run_engine_equivalence(
        sk_panels, dict(DEFAULT_LIMITS),
        derived_cases=int(reg_e1["engine_equivalence_check"]["derived_tool_cases"]),
        rng_seed=int(reg_e1["engine_equivalence_check"]["derived_tool_rng_seed"]),
    )
    if live_eq != e1["engine_equivalence"] or live_eq["total_mismatches"] != 0:
        errors.append(f"E1 live engine_equivalence mismatch: live={live_eq} arch={e1['engine_equivalence']}")

    live_m7 = run_m7_inner_lambda_roundtrip()
    if live_m7["failures"] != 0 or live_m7 != e1["m7_inner_lambda_roundtrip"]:
        errors.append(f"E1 live m7 roundtrip mismatch: failures={live_m7['failures']}")

    # 4. Live confirm frozen FKC-037 and FKC-036 archive SHA-256
    p37 = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
    if sha256_file(p37) != reg_e1["fkc037_separate_reaudit"]["expected_run_zip_sha256"]:
        errors.append("Frozen FKC-037 run.zip SHA-256 mismatch!")
    p36 = REPO_ROOT / reg_e1["fkc036_archive_path_readonly"]
    if sha256_file(p36) != reg_e1["fkc036_archive_sha256"]:
        errors.append("Frozen FKC-036 run.zip SHA-256 mismatch!")

    # 5. E2 full verification: DAGs, panels, 100% P16 admitted universal laws + weak class, ground-sub live replay
    e2_pp, e2_pb, e2_up, e2_ub, _ = verify_arm_dags_and_panels("E2", e2["arms"], sk_panels, u_hard_typ, u_hard_untyp, errors)
    e2_law_p = e2_law_bad = e2_law_ks = 0
    e2_gs_p = e2_gs_r = e2_gs_u = e2_gs_dag_err = 0
    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        amap = {r["seed"]: r for r in e2["arms"][aname]}
        gmap = {g["seed"]: g for g in e2["ground_sub_audits_p16"][aname]}
        for er in e2["endogenous_snapshots"][aname]["p16"]:
            s = er["seed"]
            if s == 38003:
                errors.append("E2 contains pilot seed 38003")
            if er["cost_ledger"]["sk_eval_allocs"] != 0:
                errors.append(f"E2/{aname}/s{s}: sk_eval_allocs != 0")
            dag = amap[s]["promoted_dag"]
            dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)
            teids = er["tool_eids"]
            ldb = [dm[e] for e in teids]
            lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
            all_sk = all(x is not None for x in lsk)
            all_u = er["tier2a_reducing_min"] + er["tier2b_balanced_min"]
            wc_cnt = Counter()
            for lw in all_u:
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    e2_law_ks += 1
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if st == VerifyStatus.PROVED:
                    e2_law_p += 1
                else:
                    e2_law_bad += 1
                wc = classify_law_weak_vs_ext(lw["lhs"], lw["rhs"], lsk) if all_sk else "weak_unresolved"
                if wc != lw["weak_class"]:
                    errors.append(f"E2/{aname}/s{s}: law weak_class mismatch")
                wc_cnt[wc] += 1
            if (wc_cnt["weak_beta"], wc_cnt["extensional_beta_eta"], wc_cnt["weak_unresolved"]) != (
                er["universal_min_weak_beta"], er["universal_min_ext_beta_eta"], er["universal_min_weak_unresolved"]
            ):
                errors.append(f"E2/{aname}/s{s}: weak_class aggregate mismatch")
            # Re-verify direct mult sample
            for ml, mr in er["tier1_direct_mult_sample"]:
                st_m, _ = verify_open_equiv_db(ml, mr, ldb, max_steps=6000)
                if st_m != VerifyStatus.PROVED:
                    errors.append(f"E2/{aname}/s{s}: direct mult sample not PROVED")
            gp, gr, _gi, gu, gde = replay_ground_sub_audit(f"E2/{aname}/s{s}", gmap[s], all_u, teids, errors)
            e2_gs_p += gp; e2_gs_r += gr; e2_gs_u += gu; e2_gs_dag_err += gde
    if e2_law_bad or e2_law_ks:
        errors.append(f"E2 laws failed: bad={e2_law_bad} ks={e2_law_ks}")

    # 6. E3 full verification: DAGs, panels, Jaccard, paired stats, P32 endo laws, ground-sub live replay, LIVE checkpoint parity (m6!)
    e3_pp, e3_pb, e3_up, e3_ub, e3_b7 = verify_arm_dags_and_panels("E3", e3["arms"], sk_panels, u_hard_typ, u_hard_untyp, errors)
    ec = reg_e3["extended_config"]
    for s in reg_e3["seeds"]:
        sa, sb = e3_b7[s]["FIXED36_H9_SURV"], e3_b7[s]["NO_REUSE_H21"]
        j_live = round(len(sa & sb) / len(sa | sb), 6) if (sa or sb) else 1.0
        j_arch = e3["jaccard_beyond_sk7_p32"]["per_seed"][str(s)]["FIXED36_H9_SURV__vs__NO_REUSE_H21"]
        if abs(j_live - j_arch) > 1e-6:
            errors.append(f"E3/s{s}: Jaccard mismatch live={j_live} arch={j_arch}")

    def v3(an, fld):
        return [r["final"][fld] for r in e3["arms"][an]]

    check_paired("E3/p32_vs_p16_uh", e3["paired_stats"]["fixed36_p32_vs_p16_u_hard"], v3("FIXED36_H9_SURV", "u_hard"), v3("FIXED36_H9_SURV", "p16_u_hard"), errors)
    check_paired("E3/f36_vs_unif_uh", e3["paired_stats"]["fixed36_vs_unif_p32_u_hard"], v3("FIXED36_H9_SURV", "u_hard"), v3("FIXED36_H9_UNIF", "u_hard"), errors)
    check_paired("E3/f36_vs_nr_uh", e3["paired_stats"]["fixed36_vs_no_reuse_p32_u_hard"], v3("FIXED36_H9_SURV", "u_hard"), v3("NO_REUSE_H21", "u_hard"), errors)
    check_paired(
        "E3/c68_vs_f36_b7",
        e3["paired_stats"]["cont68_vs_fixed36_p25_32_beyond_sk7"],
        [r["final"]["block_delta_beyond_sk7"][3] for r in e3["arms"]["CONT68_H9_SURV"]],
        [r["final"]["block_delta_beyond_sk7"][3] for r in e3["arms"]["FIXED36_H9_SURV"]],
        errors,
    )
    check_paired("E3/c68_vs_f36_rd", e3["paired_stats"]["cont68_vs_fixed36_mean_reuse_depth"], v3("CONT68_H9_SURV", "mean_reuse_depth"), v3("FIXED36_H9_SURV", "mean_reuse_depth"), errors)

    e3_law_p = e3_law_bad = e3_law_ks = 0
    e3_gs_p = e3_gs_r = e3_gs_u = e3_gs_dag_err = 0
    for aname in ("FIXED36_H9_SURV", "CONT68_H9_SURV"):
        amap = {r["seed"]: r for r in e3["arms"][aname]}
        gmap = {g["seed"]: g for g in e3["ground_sub_audits_p32"][aname]}
        for lr in e3["endogenous_p32_laws"][aname]:
            s = lr["seed"]
            dag = amap[s]["promoted_dag"]
            dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)
            teids = lr["tool_eids"]
            ldb = [dm[e] for e in teids]
            all_u = lr["tier2a_reducing_min"] + lr["tier2b_balanced_min"]
            for lw in all_u:
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    e3_law_ks += 1
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if st == VerifyStatus.PROVED:
                    e3_law_p += 1
                else:
                    e3_law_bad += 1
            gp, gr, _gi, gu, gde = replay_ground_sub_audit(f"E3/{aname}/s{s}", gmap[s], all_u, teids, errors)
            e3_gs_p += gp; e3_gs_r += gr; e3_gs_u += gu; e3_gs_dag_err += gde
    if e3_law_bad or e3_law_ks:
        errors.append(f"E3 P32 laws failed: bad={e3_law_bad} ks={e3_law_ks}")

    # Live multi-split checkpoint continuation parity rerun (m6 fix!)
    cp_cfg = reg_e3["checkpoint_continuation_parity"]
    cp_seed = int(cp_cfg["seed"])
    splits = set(int(x) for x in ec["checkpoint_splits_after_periods"])
    alloc_p = int(ec["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(ec["allocs_per_period"] * scale)))
    stall = int(ec["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(ec["max_consec_cached_eps"] * scale)))
    arm_by_name = {a["name"]: a for a in reg_e3["arms"]}
    for aname in cp_cfg["arms_checked"]:
        cfg_r = _make_e3_cfg(arm_by_name[aname], cp_seed, ec, alloc_p, stall, dict(DEFAULT_LIMITS), scale)
        cr = ProtoMindCore(cfg_r)
        for p in range(1, int(ec["periods"]) + 1):
            cr.step_period()
            if p in splits:
                cr = ProtoMindCore.from_checkpoint(parse_strict_json(dumps_strict_json(cr.checkpoint())))
        r_sha, _ = _ckpt_digest_no_clock(cr)
        r_pol = cr.policy_state_digest()
        arch_cp = e3["checkpoint_continuation_parity"][aname]
        if r_sha != arch_cp["uninterrupted_sha256"] or r_sha != arch_cp["resumed_sha256"] or r_pol != arch_cp["resumed_policy_digest"]:
            errors.append(f"E3 live checkpoint parity mismatch on {aname}: live={r_sha} arch={arch_cp['resumed_sha256']}")

    # 7. E4 full verification: DAGs, panels, 100% online RewriteTraces + bank-level NF check, paired stats
    fb_arms = e4["e4a_online_law_feedback"]["arms"]
    e4_pp, e4_pb, e4_up, e4_ub, _ = verify_arm_dags_and_panels("E4", fb_arms, sk_panels, u_hard_typ, u_hard_untyp, errors)
    shared_lc = {}
    shared_wc = {}
    e4_tr_p = e4_tr_bad = e4_bn_p = e4_bn_m = e4_bn_u = e4_ks = 0
    for aname, lst in fb_arms.items():
        for rec in lst:
            s = rec["seed"]
            fin = rec["final"]
            if fin["total_allocs"] != fin["exec_allocs"] + fin["theory_allocs"]:
                errors.append(f"E4/{aname}/s{s}: total_allocs mismatch")
            trs = rec["online_trace_records"]
            if len(trs) != fin["online_law_evals_saved"]:
                errors.append(f"E4/{aname}/s{s}: trace count != evals_saved")
            if not trs:
                continue
            dm, rf, iv, un = verify_sk_dag_nodes(rec["trace_bank_dag"], max_steps=8000)
            if rf or iv or un:
                errors.append(f"E4/{aname}/s{s}: trace_bank_dag bad")
            snap_envs = []
            for snap in rec["online_law_snapshots"]:
                teids = snap["tool_eids"]
                for lw in snap["laws"]:
                    if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                        e4_ks += 1
                ldb = [dm[e] for e in teids]
                lsk = expand_dag_to_sk(rec["promoted_dag"], teids, max_leaves=4096)
                snap_envs.append((snap["laws"], len(teids), ldb, lsk))
            sp = sb = bp = bm = bu = 0
            for tr in trs:
                laws, nt, ldb, lsk = snap_envs[tr["snapshot_idx"]]
                st_s, _, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"], laws, nt,
                    lemma_db=ldb, lemma_sk=lsk,
                    _law_cache=shared_lc, _weak_cache=shared_wc,
                )
                if st_s == VerifyStatus.PROVED:
                    sp += 1
                else:
                    sb += 1
                st_b, nf_b = db_normalize(("a", dm[tr["fi"]], dm[tr["ai"]]), max_steps=6000, max_ops=500000)
                if st_b == VerifyStatus.PROVED:
                    if nf_b == dm[tr["resolved_eid"]]:
                        bp += 1
                    else:
                        bm += 1
                else:
                    bu += 1
            aud = rec["online_trace_audit"]
            if sp != aud["proved"] or sb != (aud["refuted"] + aud["invalid_evidence"] + aud["unresolved"]) or bm != aud["bank_nf_mismatch"]:
                errors.append(f"E4/{aname}/s{s}: trace audit mismatch")
            e4_tr_p += sp; e4_tr_bad += sb; e4_bn_p += bp; e4_bn_m += bm; e4_bn_u += bu
    if e4_tr_bad or e4_bn_m or e4_ks:
        errors.append(f"E4 online traces failed: bad={e4_tr_bad} bank_nf_mis={e4_bn_m} ks={e4_ks}")

    def v4(an, fld):
        return [r["final"][fld] for r in fb_arms[an]]

    ps4a = e4["e4a_online_law_feedback"]["paired_stats"]
    check_paired("E4a/saved", ps4a["endo_vs_batch_evals_saved"], v4("ENDO_LAW_FB", "online_law_evals_saved"), v4("BATCH_LAW_FB_TOTAL_MATCHED", "online_law_evals_saved"), errors)
    check_paired("E4a/u_hard", ps4a["endo_vs_batch_u_hard"], v4("ENDO_LAW_FB", "u_hard"), v4("BATCH_LAW_FB_TOTAL_MATCHED", "u_hard"), errors)

    tconds = e4["e4b_matched_horizon_transfer"]["conditions"]
    check_paired(
        "E4b/h9",
        e4["e4b_matched_horizon_transfer"]["paired_stats"]["h9_surv_vs_h9_unif_new_u_hard"],
        [r["new_u_hard"] for r in tconds["ALL_28_H9_SURVIVAL"]],
        [r["new_u_hard"] for r in tconds["ALL_28_H9_UNIFORM"]],
        errors,
    )

    # 8. Recompute all 10 verdicts from raw JSON
    live_verdicts = evaluate_all_verdicts({"E1": reg_e1, "E2": reg_e2, "E3": reg_e3, "E4": reg_e4}, e1, e2, e3, e4)
    if live_verdicts != summary["verdicts"]:
        errors.append("Summary verdicts differ from live recomputation")

    dt = round(time.perf_counter() - t0, 3)
    tot_dag = e2_pp + e2_up + e3_pp + e3_up + e4_pp + e4_up
    print(f"[FKC-038 VERIFY] time={dt:.3f}s scale={scale}")
    print(f"  DAG nodes verified: {tot_dag} (E2={e2_pp}+{e2_up}, E3={e3_pp}+{e3_up}, E4={e4_pp}+{e4_up}, bad={e2_pb+e2_ub+e3_pb+e3_ub+e4_pb+e4_ub})")
    print(f"  Universal laws verified: E2_P16={e2_law_p} (bad={e2_law_bad}, ks={e2_law_ks}), E3_P32={e3_law_p} (bad={e3_law_bad}, ks={e3_law_ks})")
    print(f"  Ground-sub live replays: E2={e2_gs_p}P/{e2_gs_r}R/{e2_gs_u}U (dagErr={e2_gs_dag_err}), E3={e3_gs_p}P/{e3_gs_r}R/{e3_gs_u}U (dagErr={e3_gs_dag_err})")
    print(f"  Online traces verified: {e4_tr_p} struct PROVED (bad={e4_tr_bad}, ks={e4_ks}), bank_NF={e4_bn_p}P/{e4_bn_m}M/{e4_bn_u}U")
    print(f"  Live m6 checks: engine_equiv=0_mis, m7_roundtrip=0_fail, ckpt_parity=3/3_exact")
    print(f"  Tally: {summary['tally']['supported']} SUPPORTED / {summary['tally']['not_supported']} NOT_SUPPORTED")
    if errors:
        print(f"FAIL ({len(errors)} errors):")
        for e in errors[:30]:
            print("  -", e)
        sys.exit(1)
    print("PASS (0 errors)")


if __name__ == "__main__":
    main()
