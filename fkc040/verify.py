"""Standalone independent verifier for FKC-040 archives (m39-C compliant).

Imports zero code from `fkc040.run`. Recomputes all counts, ratios, parity flags,
5-key status identities, primitive K/S constraints, bidirectional entailment counts,
Wilcoxon signed-rank p-values (exact via fractions.Fraction), and verdicts from raw
archived payloads, runs live E1 integrity checks, independently verifies all DAGs,
admitted laws, and rewrite traces at the registered `law_max_ops = 500000`, and
performs live E2/E3/E4 trajectory and compact-v2 round-trip replay on a full seed.
"""

import argparse
import ast
from collections import Counter
from fractions import Fraction
import hashlib
import pathlib
import subprocess
import sys
import time
import zipfile

import protomind_core
from protomind_core import (
    CoreConfig,
    PersistentEndoState,
    ProtoMindCore,
    VerifyCache,
    VerifyStatus,
    __version__ as CORE_VERSION,
    bidir_equational_entailed,
    dumps_strict_json,
    parse_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)
import protomind_core.core as pm_core_mod
import protomind_core.sk_engine as pm_sk_mod
from protomind_core.core import _eq_key_pair, _is_direct_mult, _rep_path, build_rule_index
from protomind_core.sk_engine import key_to_json
from protomind_core.verifier import DB_K, DB_S, db_normalize, db_to_level_key

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc040"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"

REGISTRY_FILES = {
    "E1": "E1_CORE_V1_4_INTEGRITY_AND_ACCOUNTING.json",
    "E2": "E2_PERSISTENT_COMPACTION_AND_LIFECYCLE.json",
    "E3": "E3_UNIFIED_EQUATIONAL_EXPANSION_AND_EXPLANATION.json",
    "E4": "E4_ONLINE_UNIFIED_UTILIZATION.json",
}

EXPECTED_VALID_SOUNDNESS = {
    "ipc_valid_non_principal_instance_m4": {"status": "PROVED", "reason": "proved_instance"},
    "infer_witness_forged_proved_law_rejected_m1": {"status": "UNRESOLVED", "reason": "no_single_step_witness_found"},
    "deep_dag_node_resolved_high_max_depth_d1": {"status": "PROVED", "reason": "proved_within_depth"},
}


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path):
    return _sha256_bytes(pathlib.Path(path).read_bytes())


def _hash_key_set(keys):
    return _sha256_bytes(dumps_strict_json(sorted([list(k) for k in keys]), separators=(",", ":")).encode("utf-8"))


def _law_keys(laws):
    return {_eq_key_pair(d["lhs"], d["rhs"]) for d in laws}


def _freeze_pat(p):
    if type(p) is int:
        return p
    if p[0] == "V":
        return ("V", int(p[1]))
    return (_freeze_pat(p[0]), _freeze_pat(p[1]))


def _check_5key(d):
    req = ("tested", "proved", "refuted", "invalid", "unresolved")
    if not isinstance(d, dict) or any(k not in d for k in req):
        return False
    vals = []
    for k in req:
        v = d[k]
        if type(v) is not int or v < 0:
            return False
        vals.append(v)
    return vals[0] == vals[1] + vals[2] + vals[3] + vals[4]


def _sum_5key(dicts):
    keys = ("tested", "proved", "refuted", "invalid", "unresolved")
    return {k: sum(int(d[k]) for d in dicts) for k in keys}


def _exact_wilcoxon_gt(diffs):
    nz = [int(d) for d in diffs if int(d) != 0]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": "0", "p_num": 1, "p_den": 1, "p_frac": Fraction(1, 1)}
    order = sorted((abs(v), idx) for idx, v in enumerate(nz))
    ranks = [Fraction(0)] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and order[j][0] == order[i][0]:
            j += 1
        r_avg = Fraction(i + 1 + j, 2)
        for k in range(i, j):
            ranks[order[k][1]] = r_avg
        i = j
    w_obs = sum(r for r, v in zip(ranks, nz) if v > 0)
    ge = 0
    tot = 1 << n
    for mask in range(tot):
        s = Fraction(0)
        for b in range(n):
            if (mask >> b) & 1:
                s += ranks[b]
        if s >= w_obs:
            ge += 1
    pf = Fraction(ge, tot)
    return {"n_nonzero": n, "w_plus": str(w_obs), "p_num": int(pf.numerator), "p_den": int(pf.denominator), "p_frac": pf}


def _eval_tool_tree_db(tree, lemma_db, max_steps, max_depth, max_ops):
    def _build(t):
        if type(t) is int:
            return lemma_db[t]
        return ("a", _build(t[0]), _build(t[1]))

    st, nf = db_normalize(_build(tree), max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
    if st != VerifyStatus.PROVED:
        return st, None
    return st, key_to_json(db_to_level_key(nf))


class _DirectEvalCounter:
    def __init__(self):
        self.calls = 0
        self._orig_sk = None
        self._orig_core = None

    def __enter__(self):
        self._orig_sk = pm_sk_mod.eval_demand
        self._orig_core = pm_core_mod.eval_demand

        def _wrapped(*args, **kwargs):
            self.calls += 1
            return self._orig_sk(*args, **kwargs)

        pm_sk_mod.eval_demand = _wrapped
        pm_core_mod.eval_demand = _wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        pm_sk_mod.eval_demand = self._orig_sk
        pm_core_mod.eval_demand = self._orig_core
        return False


def _score_control_battery(bat):
    sr = bat.get("semantic_refuted", {})
    ie = bat.get("invalid_evidence", {})
    vs = bat.get("valid_soundness", {})
    db = bat.get("divergence_boundary", {})
    dr = bat.get("diverging_context_rewrites", {})
    sr_ok = sum(1 for v in sr.values() if v.get("status") == "REFUTED")
    ie_ok = sum(1 for v in ie.values() if v.get("status") == "INVALID_EVIDENCE")
    vs_ok = sum(1 for k, exp in EXPECTED_VALID_SOUNDNESS.items() if vs.get(k) == exp)
    db_ok = sum(1 for v in db.values() if v.get("status") == "UNRESOLVED")
    dr_ok = sum(
        1 for v in dr.values()
        if v.get("nf_status") == "UNRESOLVED"
        and v.get("structural_status") == "PROVED"
        and v.get("structural_reason") == "proved_structural_weak"
    )
    total = len(sr) + len(ie) + len(vs) + len(db) + len(dr)
    passed = sr_ok + ie_ok + vs_ok + db_ok + dr_ok
    return passed, total, (passed == total == 32 and len(vs) == 3)


def _check_self_no_run_import():
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(__file__))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "fkc040.run" or a.name.startswith("fkc040.run."):
                    bad.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "fkc040.run" or mod.startswith("fkc040.run.") or any(a.name == "run" for a in node.names):
                bad.append(f"from {'.'*node.level}{mod}")
    return bad


def _load_registries():
    return {k: parse_strict_json((REG_DIR / fn).read_text(encoding="utf-8")) for k, fn in REGISTRY_FILES.items()}


def _check_registry_sums(meta, errors):
    sums_path = REG_DIR / "REGISTRATION_SHA256SUMS"
    recorded = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        h, fn = line.split(None, 1)
        recorded[fn.strip()] = h.strip()
    for fn in REGISTRY_FILES.values():
        disk_h = _sha256_file(REG_DIR / fn)
        if recorded.get(fn) != disk_h:
            errors.append(f"registry hash mismatch vs REGISTRATION_SHA256SUMS: {fn}")
        if meta["registry_sha256"].get(fn) != disk_h:
            errors.append(f"archive registry_sha256 mismatch vs disk: {fn}")
    if meta.get("registration_sha256sums_sha256") != _sha256_file(sums_path):
        errors.append("archive registration_sha256sums_sha256 mismatch vs disk")


def _check_code_sums(meta, allow_drift, errors):
    drifted = []
    for rel, exp_h in meta.get("code_sha256", {}).items():
        p = REPO_ROOT / rel
        if not p.is_file():
            drifted.append(f"missing:{rel}")
            continue
        got_h = _sha256_file(p)
        if got_h != exp_h:
            drifted.append(rel)
    if drifted and not allow_drift:
        errors.append(f"code_sha256 drift detected: {drifted}")
    return drifted


def _audit_e1(reg, e1, errors):
    vb = reg["verification_budget"]
    allowed_stdlib = {"enum", "json"}
    ver_tree = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"))
    ver_bad = []
    for node in ast.walk(ver_tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in allowed_stdlib:
                    ver_bad.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module or node.module.split(".")[0] not in allowed_stdlib:
                ver_bad.append(f"from {'.'*node.level}{node.module}")
    fkc_bad = []
    for pyf in sorted(CORE_DIR.glob("*.py")):
        t = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(t):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("fkc"):
                        fkc_bad.append(f"{pyf.name}:{a.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("fkc"):
                    fkc_bad.append(f"{pyf.name}:{node.module}")
    cp = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import json, sys; from protomind_core import verifier; "
            "print(json.dumps({'core': 'protomind_core.core' in sys.modules, 'sk': 'protomind_core.sk_engine' in sys.modules}))",
        ],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
    )
    lazy = parse_strict_json(cp.stdout.strip())
    lazy_ok = (not lazy["core"]) and (not lazy["sk"])

    no_tamper = "tamper-resistant" not in (VerifyCache.__doc__ or "").lower()
    sd, rd, _ = verify_rewrite_trace(0, 0, [], [], 1, lemma_db=[DB_K], cache={})
    rej_dict = (sd == VerifyStatus.INVALID_EVIDENCE and rd == "invalid_cache_object")

    class _SubVC(VerifyCache):
        pass

    ss, rs, _ = verify_rewrite_trace(0, 0, [], [], 1, lemma_db=[DB_K], cache=_SubVC())
    rej_sub = (ss == VerifyStatus.INVALID_EVIDENCE and rs == "invalid_cache_object")

    bat_live = run_control_battery()
    bp_live, bt_live, ba_live = _score_control_battery(bat_live)
    bp_arc, bt_arc, ba_arc = _score_control_battery(e1["control_battery"]["raw"])
    if not ba_live or not ba_arc or bp_live != bp_arc or bt_live != bt_arc:
        errors.append(f"E1 control battery mismatch: live={bp_live}/{bt_live} arc={bp_arc}/{bt_arc}")

    id_db = ("a", ("a", DB_S, DB_K), DB_K)
    spine = id_db
    for _ in range(int(vb["deep_spine_n"])):
        spine = ("a", spine, id_db)
    st_sp, _ = db_normalize(
        spine,
        max_steps=int(vb["dag_max_steps"]),
        max_depth=int(vb["dag_max_depth"]),
        max_ops=int(vb["dag_max_ops"]),
    )
    deep_ok = (st_sp == VerifyStatus.PROVED)

    dep = e1["direct_eval_probe"]
    c1a = reg["hypotheses"]["H1a"]["pass_criteria"]
    h1a_chk = {
        "core_version_eq": CORE_VERSION == c1a["core_version_eq"] and e1["core_version"] == c1a["core_version_eq"],
        "verifier_stdlib_only": len(ver_bad) == 0 and e1["verifier_stdlib_only"] is True,
        "core_zero_fkc_imports": len(fkc_bad) == 0 and e1["core_zero_fkc_imports"] is True,
        "lazy_import_isolated": lazy_ok and e1["lazy_import_isolated"] is True,
        "verify_cache_docstring_no_tamper_resistant_claim": no_tamper and e1["verify_cache_docstring_no_tamper_resistant_claim"] is True,
        "verify_cache_rejects_raw_dict": rej_dict and e1["verify_cache_rejects_raw_dict"] is True,
        "verify_cache_rejects_subclass": rej_sub and e1["verify_cache_rejects_subclass"] is True,
        "control_battery_all_passed": ba_live and ba_arc,
        "deep_spine_proved": deep_ok and e1["deep_spine_proved"] is True,
        "direct_eval_probe_positive_control_gt_0": int(dep["positive_control_calls"]) > 0,
        "direct_eval_probe_extract_calls_eq": int(dep["extract_calls"]) == 0,
        "direct_eval_probe_persist_update_calls_eq": int(dep["persist_update_calls"]) == 0,
        "direct_eval_probe_unified_expand_calls_eq": int(dep["unified_expand_calls"]) == 0,
        "direct_eval_probe_online_refresh_calls_eq": int(dep["online_unified_refresh_calls"]) == 0 and int(dep["online_incr_refresh_calls"]) == 0,
        "direct_eval_probe_delta_counters_zero": dep["delta_counters_zero"] is True,
    }

    ap = e1["accounting_probe"]

    def _has_ops(td):
        return isinstance(td, dict) and int(td.get("calls", 0)) > 0 and int(td.get("db_ops", 0)) > 0

    h1b_chk = {
        "tool_dag_stats_promote_tools_recorded": _has_ops(ap["promote_tools_dag"]),
        "tool_dag_stats_extract_recorded": _has_ops(ap["extract_tool_dag"]),
        "tool_dag_stats_persist_recorded": _has_ops(ap["persist_tool_dag"]),
        "tool_dag_stats_k2_recorded": _has_ops(ap["k2_tool_dag"]),
        "tool_dag_stats_unified_expand_recorded": _has_ops(ap["unified_expand_tool_dag"]),
        "tool_dag_stats_discover_laws_recorded": _has_ops(ap["discover_laws_tool_dag"]),
        "persist_wall_incl_serialize_ge_total": ap["persist_wall_incl_serialize_ge_total"] is True,
        "online_incr_endo_state_json_bytes_gt_0": int(ap["online_incr_endo_state_json_bytes"]) > 0,
        "online_unified_endo_state_json_bytes_gt_0": int(ap["online_unified_endo_state_json_bytes"]) > 0,
        "discover_laws_unique_eval_calls_accounted": ap["discover_laws_unique_eval_calls_accounted"] is True,
        "status_5key_sum_identity_all_ok": ap["status_5key_sum_identity_all_ok"] is True,
    }
    return {
        "H1a": {"verdict": "SUPPORTED" if all(h1a_chk.values()) else "NOT_SUPPORTED", "checks": h1a_chk},
        "H1b": {"verdict": "SUPPORTED" if all(h1b_chk.values()) else "NOT_SUPPORTED", "checks": h1b_chk},
    }, {"battery": f"{bp_live}/{bt_live}", "deep_spine": st_sp.value, "lazy_isolated": lazy_ok}


def _audit_e2(reg, e2, errors):
    ec = reg["endo_config"]
    d_st, d_dp, d_op = int(ec["dag_max_steps"]), int(ec["dag_max_depth"]), int(ec["dag_max_ops"])
    l_st, l_dp, l_op = int(ec["verify_max_steps"]), int(ec["verify_max_depth"]), int(ec["verify_max_ops"])
    t1_match = t1_tot = v2v1_match = v2v1_tot = rt_match = 0
    non_proved = ks_viol = dag_bad = dm_bad = gs_ref = gs_unr = st_bad = retracted_tot = 0
    sum_direct_eval = 0
    laws_checked = 0
    laws_unique_verified = 0

    for pol in ("survival", "uniform"):
        for s_str in (str(s) for s in e2["seeds"]):
            r = e2["runs"][pol][s_str]
            teids = r["tool_eids"]
            db_map, ref, inv, unr = verify_sk_dag_nodes(r["tool_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
            if ref or inv or unr:
                dag_bad += len(ref) + len(inv) + len(unr)
            ldb = [db_map[e] for e in teids]
            f_ck = r["checkpoints"]["FULL_REBUILD"]
            v2_ck = r["checkpoints"]["PERS_V2_COMPACT_LOSSLESS"]
            for fc, vc in zip(f_ck, v2_ck):
                t1_tot += 1
                if fc["tier1_hash"] == vc["tier1_hash"] and int(fc["tier1_count"]) == int(vc["tier1_count"]):
                    t1_match += 1
            if pol == "survival":
                v1_ck = r["checkpoints"]["PERS_V1_HIST"]
                for c1, c2 in zip(v1_ck, v2_ck):
                    v2v1_tot += 1
                    if (
                        c1["tier2a_hash"] == c2["tier2a_hash"]
                        and c1["tier2b_hash"] == c2["tier2b_hash"]
                        and c1["proved_hash"] == c2["proved_hash"]
                    ):
                        v2v1_match += 1
                rt = r["roundtrip_p12_to_p20"]
                if (
                    rt
                    and rt["p_end_tier2a_hash"] == rt["expected_tier2a_hash"]
                    and rt["p_end_tier2b_hash"] == rt["expected_tier2b_hash"]
                    and rt["p_end_proved_hash"] == rt["expected_proved_hash"]
                    and rt["expected_tier2a_hash"] == v2_ck[-1]["tier2a_hash"]
                    and rt["expected_tier2b_hash"] == v2_ck[-1]["tier2b_hash"]
                    and rt["expected_proved_hash"] == v2_ck[-1]["proved_hash"]
                ):
                    rt_match += 1
            for aname, ck_list in r["checkpoints"].items():
                tested_sum = 0
                for c in ck_list:
                    if not _check_5key(c["status_5key"]):
                        st_bad += 1
                    tested_sum += int(c["status_5key"]["tested"])
                    sum_direct_eval += int(c["direct_eval_calls"])
                    if aname == "PERS_V2_ACTIVE_ONLY":
                        retracted_tot += int(c["evidence_separation"]["retracted_proved_count"])
                if tested_sum != int(r["cumulative"][aname]["newly_verified_conjectures"]):
                    errors.append(f"E2 cumulative newly_verified mismatch {pol}/{s_str}/{aname}")
                last = ck_list[-1]
                dmv = last["direct_mult_verify"]
                gsv = last["ground_sample_verify"]
                dm_bad += int(dmv.get("REFUTED", 0)) + int(dmv.get("INVALID_EVIDENCE", 0))
                gs_ref += int(gsv.get("REFUTED", 0))
                gs_unr += int(gsv.get("UNRESOLVED", 0))
            seed_law_cache = {}
            all_bundles = list(r["final_laws"].values()) + [r["final_full_laws"]]
            for bundle in all_bundles:
                for lw in bundle["tier2a"] + bundle["tier2b"]:
                    laws_checked += 1
                    if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                        ks_viol += 1
                    fk = (_freeze_pat(lw["lhs"]), _freeze_pat(lw["rhs"]))
                    if fk not in seed_law_cache:
                        st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=l_st, max_depth=l_dp, max_ops=l_op)
                        seed_law_cache[fk] = st
                        laws_unique_verified += 1
                    if seed_law_cache[fk] != VerifyStatus.PROVED:
                        non_proved += 1

    if sum_direct_eval != int(e2["direct_eval_demand_calls_total"]):
        errors.append(f"E2 direct_eval sum mismatch: {sum_direct_eval} != {e2['direct_eval_demand_calls_total']}")

    c2a = reg["hypotheses"]["H2a"]["pass_criteria"]
    h2a_chk = {
        "tier1_parity": t1_match == t1_tot == c2a["tier1_parity_total_eq"],
        "surv_v2_vs_v1_law_parity": v2v1_match == v2v1_tot == c2a["surv_v2_vs_v1_law_parity_total_eq"],
        "surv_roundtrip_p12_to_p20_parity": rt_match == c2a["surv_roundtrip_p12_to_p20_parity_eq"],
        "admitted_p20_laws_non_proved_eq": non_proved == 0,
        "admitted_p20_laws_ks_violations_eq": ks_viol == 0,
        "dag_non_proved_eq": dag_bad == 0,
        "final_direct_mult_refuted_or_invalid_eq": dm_bad == 0,
        "final_ground_sub_refuted_eq": gs_ref == 0,
        "checkpoint_status_5key_mismatches_eq": st_bad == 0,
        "direct_eval_demand_calls_eq": sum_direct_eval == 0,
    }

    ratios, diffs = [], []
    act_le = hist_only_gt0 = 0
    for s in e2["seeds"]:
        r = e2["runs"]["survival"][str(s)]
        b1 = int(r["checkpoints"]["PERS_V1_HIST"][-1]["state_json_bytes"])
        b2 = int(r["checkpoints"]["PERS_V2_COMPACT_LOSSLESS"][-1]["state_json_bytes"])
        ratios.append(Fraction(b2, b1))
        diffs.append(b1 - b2)
        act_sum = sum(int(c["status_5key"]["tested"]) for c in r["checkpoints"]["PERS_V2_ACTIVE_ONLY"])
        hist_sum = sum(int(c["status_5key"]["tested"]) for c in r["checkpoints"]["PERS_V2_COMPACT_LOSSLESS"])
        if act_sum <= hist_sum:
            act_le += 1
        if int(r["checkpoints"]["PERS_V2_ACTIVE_ONLY"][-1]["evidence_separation"]["historical_only_sup_candidates"] or 0) > 0:
            hist_only_gt0 += 1
    le_060 = sum(1 for fr in ratios if fr <= Fraction(3, 5))
    w2b = _exact_wilcoxon_gt(diffs)
    c2b = reg["hypotheses"]["H2b"]["pass_criteria"]
    h2b_chk = {
        "surv_p20_bytes_ratio_le_0_60_count": le_060 >= c2b["surv_p20_bytes_ratio_le_0_60_count_min"],
        "surv_p20_bytes_wilcoxon_p": w2b["p_frac"] <= Fraction(1, 20),
    }
    c2c = reg["hypotheses"]["H2c"]["pass_criteria"]
    h2c_chk = {
        "retracted_proved_total_eq": retracted_tot == 0,
        "surv_p20_active_verified_le_hist_count": act_le >= c2c["surv_p20_active_verified_le_hist_count_min"],
        "surv_p20_historical_only_sup_candidates_gt_0_count": hist_only_gt0 >= c2c["surv_p20_historical_only_sup_candidates_gt_0_count_min"],
    }
    return {
        "H2a": {"verdict": "SUPPORTED" if all(h2a_chk.values()) else "NOT_SUPPORTED", "checks": h2a_chk},
        "H2b": {"verdict": "SUPPORTED" if all(h2b_chk.values()) else "NOT_SUPPORTED", "checks": h2b_chk, "wilcoxon": w2b},
        "H2c": {"verdict": "SUPPORTED" if all(h2c_chk.values()) else "NOT_SUPPORTED", "checks": h2c_chk},
    }, {
        "t1_parity": f"{t1_match}/{t1_tot}",
        "v2_vs_v1": f"{v2v1_match}/{v2v1_tot}",
        "roundtrip": f"{rt_match}/{len(e2['seeds'])}",
        "laws_checked": laws_checked,
        "laws_unique_verified": laws_unique_verified,
        "non_proved": non_proved,
        "ks_viol": ks_viol,
        "gs_unresolved": gs_unr,
        "ratios": [round(float(fr), 4) for fr in ratios],
    }


def _audit_e3(reg, e3, errors):
    xc = reg["expansion_config"]
    entc = reg["entailment_check_config"]
    d_st, d_dp, d_op = int(xc["dag_max_steps"]), int(xc["dag_max_depth"]), int(xc["dag_max_ops"])
    l_st, l_dp, l_op = int(xc["verify_max_steps"]), int(xc["verify_max_depth"]), int(xc["verify_max_ops"])
    non_p = ks_v = dag_bad = cp_ref = gl_ref = gs_ref = gs_unr = ref_adm = st_bad = dag_miss = 0
    tr_fail = tr_checked = loo_self = laws_unique_verified = 0
    sum_direct_eval = 0
    surv_bridge, unif_bridge = [], []
    d_t1, d_margin = [], []

    for pol in ("survival", "uniform"):
        for s_str in (str(s) for s in e3["seeds"]):
            r = e3["runs"][pol][s_str]
            teids = r["tool_eids"]
            db_map, ref, inv, unr = verify_sk_dag_nodes(r["tool_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
            if ref or inv or unr:
                dag_bad += len(ref) + len(inv) + len(unr)
            ldb = [db_map[e] for e in teids]
            ref_ks = {_eq_key_pair(x["lhs"], x["rhs"]) for x in r["refuted_cands_passed"]}
            law_cache = {}

            def _chk_law(lw):
                nonlocal ks_v, non_p, laws_unique_verified
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    ks_v += 1
                fk = (_freeze_pat(lw["lhs"]), _freeze_pat(lw["rhs"]))
                if fk not in law_cache:
                    st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=l_st, max_depth=l_dp, max_ops=l_op)
                    law_cache[fk] = st
                    laws_unique_verified += 1
                if law_cache[fk] != VerifyStatus.PROVED:
                    non_p += 1

            for lw in r["base_tier2a"] + r["base_tier2b"]:
                _chk_law(lw)

            for blk_name in ("law_only_iter", "unified_iter"):
                blk = r[blk_name]
                sum_direct_eval += int(blk["direct_eval_calls"])
                if not _check_5key(blk["status_5key"]):
                    st_bad += 1
                for opv in blk["by_operator"].values():
                    if not _check_5key(opv):
                        st_bad += 1
                if _sum_5key(blk["by_operator"].values()) != {k: int(blk["status_5key"][k]) for k in ("tested", "proved", "refuted", "invalid", "unresolved")}:
                    errors.append(f"E3 by_operator sum mismatch {pol}/{s_str}/{blk_name}")
                for rd in blk["rounds"]:
                    if not _check_5key(rd["status_5key"]):
                        st_bad += 1
                    for opv in rd["by_operator"].values():
                        if not _check_5key(opv):
                            st_bad += 1
                cp_ref += int(blk["by_operator"]["crit_pair"]["refuted"])
                gl_ref += int(blk["by_operator"]["ground_law_overlap"]["refuted"])
                td = blk["cost_ledger"]["verifier_breakdown"].get("tool_dag", {})
                if int(td.get("calls", 0)) <= 0 or int(td.get("db_ops", 0)) <= 0:
                    dag_miss += 1
                for lw in blk["new_reducing_min"] + blk["new_balanced_min"]:
                    if _eq_key_pair(lw["lhs"], lw["rhs"]) in ref_ks:
                        ref_adm += 1
                    _chk_law(lw)
                for lw in blk["combined_min_reducing"] + blk["combined_min_balanced"]:
                    _chk_law(lw)

            # Recompute bidirectional entailment for unified new minimal laws against T2 U LAW_ONLY_ITER
            lo_r_pairs = [(d["lhs"], d["rhs"]) for d in r["law_only_iter"]["combined_min_reducing"]]
            lo_b_pairs = [(d["lhs"], d["rhs"]) for d in r["law_only_iter"]["combined_min_balanced"]]
            lo_idx = build_rule_index(lo_r_pairs) if lo_r_pairs else None
            ne_cnt = Counter()
            for lw in r["unified_iter"]["new_reducing_min"] + r["unified_iter"]["new_balanced_min"]:
                ent = bidir_equational_entailed(
                    lw["lhs"], lw["rhs"], lo_r_pairs, lo_b_pairs,
                    max_nodes=int(entc["max_nodes"]),
                    max_term_size=int(entc["max_term_size"]),
                    fwd_rewrite_steps=int(entc["fwd_rewrite_steps"]),
                    idx_red=lo_idx,
                )
                if not ent:
                    ne_cnt[lw["source"]] += 1
            br_tot = int(ne_cnt["ground_law_overlap"] + ne_cnt["refutation_spec"])
            if br_tot != int(r["non_entailed_bridge_total"]):
                errors.append(f"E3 non_entailed_bridge_total mismatch {pol}/{s_str}: {br_tot} != {r['non_entailed_bridge_total']}")
            (surv_bridge if pol == "survival" else unif_bridge).append(br_tot)

            gs_ref += int(r["ground_sub_verify"]["refuted"])
            gs_unr += int(r["ground_sub_verify"].get("unresolved", 0))

            if pol == "survival":
                samp = r["explanation_sample"]
                tr_map = r["explanation_traces"]
                vc = VerifyCache()
                p2a = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["base_tier2a"]]
                p2b = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["base_tier2b"]]
                lo_r = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["law_only_iter"]["combined_min_reducing"]]
                lo_b = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["law_only_iter"]["combined_min_balanced"]]
                u_r = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["unified_iter"]["combined_min_reducing"]]
                u_b = [{"lhs": x["lhs"], "rhs": x["rhs"]} for x in r["unified_iter"]["combined_min_balanced"]]
                lkw = {"max_law_steps": l_st, "max_law_depth": l_dp, "max_law_ops": l_op, "cache": vc}
                recomp_cov = {}
                for rname, ruleset in (
                    ("R_T2a", p2a),
                    ("R_T2ab", p2a + p2b),
                    ("R_T2ab_LAW_ITER", lo_r + lo_b),
                    ("R_UNIFIED_1step", u_r + u_b),
                ):
                    seen_idx = set()
                    for rec in tr_map[rname]:
                        tr_checked += 1
                        idx = int(rec["idx"])
                        seen_idx.add(idx)
                        l, rr = samp[idx]
                        sl, _, _ = verify_rewrite_trace(l, rec["common"], rec["trace_l"], ruleset, len(teids), lemma_db=ldb, **lkw)
                        sr, _, _ = verify_rewrite_trace(rr, rec["common"], rec["trace_r"], ruleset, len(teids), lemma_db=ldb, **lkw)
                        if sl != VerifyStatus.PROVED or sr != VerifyStatus.PROVED:
                            tr_fail += 1
                    recomp_cov[rname] = len(seen_idx)

                g_cache = {}

                def _chk_ground(gl, gr, tgt_gk):
                    nonlocal loo_self
                    gki = _eq_key_pair(gl, gr)
                    if gki == tgt_gk:
                        loo_self += 1
                        return False
                    if gki not in g_cache:
                        stg, _ = verify_open_equiv_db(gl, gr, ldb, max_steps=l_st, max_depth=l_dp, max_ops=l_op)
                        g_cache[gki] = (stg == VerifyStatus.PROVED)
                    return g_cache[gki]

                seen_dm = set()
                for rec in tr_map["R_UNIFIED_DM_1step"]:
                    tr_checked += 1
                    idx = int(rec["idx"])
                    seen_dm.add(idx)
                    l, rr = samp[idx]
                    tgt_gk = _eq_key_pair(l, rr)
                    ok_rec = True
                    for side_t, tlist in ((l, rec["trace_l"]), (rr, rec["trace_r"])):
                        local_laws = list(u_r) + list(u_b)
                        remapped = []
                        for st in tlist:
                            if st["pool"] == "red":
                                remapped.append({"law_idx": st["law_idx"], "path": st["path"], "subst": st["subst"], "direction": st.get("direction", "fwd")})
                            elif st["pool"] == "bal":
                                remapped.append({"law_idx": len(u_r) + st["law_idx"], "path": st["path"], "subst": st["subst"], "direction": st.get("direction", "fwd")})
                            else:
                                gl, gr = st["ground_eq"]
                                if not _chk_ground(gl, gr, tgt_gk):
                                    ok_rec = False
                                local_laws.append({"lhs": gl, "rhs": gr})
                                remapped.append({"law_idx": len(local_laws) - 1, "path": st["path"], "subst": {}, "direction": "fwd"})
                        stv, _, _ = verify_rewrite_trace(side_t, rec["common"], remapped, local_laws, len(teids), lemma_db=ldb, **lkw)
                        if stv != VerifyStatus.PROVED:
                            ok_rec = False
                    if not ok_rec:
                        tr_fail += 1
                recomp_cov["R_UNIFIED_DM_1step"] = len(seen_dm)

                seen_t1 = set()
                for rec in tr_map["R_T2ab_LOO_T1_1step"]:
                    tr_checked += 1
                    idx = int(rec["idx"])
                    seen_t1.add(idx)
                    l, rr = samp[idx]
                    if rec["kind"] == "t2ab":
                        sl, _, _ = verify_rewrite_trace(l, rec["common"], rec["trace_l"], p2a + p2b, len(teids), lemma_db=ldb, **lkw)
                        sr, _, _ = verify_rewrite_trace(rr, rec["common"], rec["trace_r"], p2a + p2b, len(teids), lemma_db=ldb, **lkw)
                        if sl != VerifyStatus.PROVED or sr != VerifyStatus.PROVED:
                            tr_fail += 1
                    else:
                        gl, gr = rec["ground_eq"]
                        ok_g = _chk_ground(gl, gr, _eq_key_pair(l, rr))
                        src_t, oth_t = (l, rr) if rec["side"] == "l" else (rr, l)
                        exp_sub, rep_sub = (gl, gr) if rec["direction"] == "fwd" else (gr, gl)
                        cur_sub = src_t
                        for bit in rec["path"]:
                            cur_sub = cur_sub[bit]
                        ok_rep = (cur_sub == exp_sub and _rep_path(src_t, tuple(rec["path"]), rep_sub) == rec["mid"])
                        sm, _, _ = verify_rewrite_trace(rec["mid"], rec["common"], rec["trace_mid"], p2a, len(teids), lemma_db=ldb, **lkw)
                        so, _, _ = verify_rewrite_trace(oth_t, rec["common"], rec["trace_other"], p2a, len(teids), lemma_db=ldb, **lkw)
                        if not (ok_g and ok_rep and sm == VerifyStatus.PROVED and so == VerifyStatus.PROVED):
                            tr_fail += 1
                recomp_cov["R_T2ab_LOO_T1_1step"] = len(seen_t1)

                for rn, cnt in recomp_cov.items():
                    if cnt != int(r["explanation_coverage"][rn]):
                        errors.append(f"E3 coverage mismatch {s_str}/{rn}: {cnt} != {r['explanation_coverage'][rn]}")
                g_t1 = recomp_cov["R_T2ab_LOO_T1_1step"] - recomp_cov["R_T2ab"]
                g_lo = recomp_cov["R_T2ab_LAW_ITER"] - recomp_cov["R_T2ab"]
                d_t1.append(g_t1)
                d_margin.append(g_t1 - g_lo)

    if sum_direct_eval != int(e3["direct_eval_demand_calls_total"]):
        errors.append(f"E3 direct_eval sum mismatch: {sum_direct_eval} != {e3['direct_eval_demand_calls_total']}")
    if dag_bad > 0:
        errors.append(f"E3 DAG non-proved nodes: {dag_bad}")

    h3a_chk = {
        "admitted_laws_non_proved_eq": non_p == 0 and dag_bad == 0,
        "admitted_laws_ks_violations_eq": ks_v == 0,
        "deductive_crit_pair_refuted_eq": cp_ref == 0,
        "deductive_ground_overlap_refuted_eq": gl_ref == 0,
        "ground_sub_refuted_eq": gs_ref == 0,
        "refuted_conjectures_admitted_eq": ref_adm == 0,
        "status_5key_mismatches_eq": st_bad == 0,
        "tool_dag_stats_missing_eq": dag_miss == 0,
        "direct_eval_demand_calls_eq": sum_direct_eval == 0,
    }
    ws = _exact_wilcoxon_gt(surv_bridge)
    wu = _exact_wilcoxon_gt(unif_bridge)
    c3b = reg["hypotheses"]["H3b"]["pass_criteria"]
    h3b_chk = {
        "surv_non_entailed_bridge_ge_1_count": sum(1 for x in surv_bridge if x >= 1) >= c3b["surv_non_entailed_bridge_ge_1_count_min"],
        "surv_non_entailed_bridge_wilcoxon_p": ws["p_frac"] <= Fraction(1, 20),
        "unif_non_entailed_bridge_ge_1_count": sum(1 for x in unif_bridge if x >= 1) >= c3b["unif_non_entailed_bridge_ge_1_count_min"],
        "unif_non_entailed_bridge_wilcoxon_p": wu["p_frac"] <= Fraction(1, 20),
    }
    wt1 = _exact_wilcoxon_gt(d_t1)
    wm = _exact_wilcoxon_gt(d_margin)
    c3c = reg["hypotheses"]["H3c"]["pass_criteria"]
    h3c_chk = {
        "explanation_traces_failed_eq": tr_fail == 0,
        "loo_target_self_use_eq": loo_self == 0,
        "surv_loo_t1_gt_t2ab_count": sum(1 for x in d_t1 if x > 0) >= c3c["surv_loo_t1_gt_t2ab_count_min"],
        "surv_loo_t1_gt_t2ab_wilcoxon_p": wt1["p_frac"] <= Fraction(1, 20),
        "surv_loo_t1_gain_gt_law_iter_gain_count": sum(1 for x in d_margin if x > 0) >= c3c["surv_loo_t1_gain_gt_law_iter_gain_count_min"],
        "surv_loo_t1_gain_gt_law_iter_gain_wilcoxon_p": wm["p_frac"] <= Fraction(1, 20),
    }
    return {
        "H3a": {"verdict": "SUPPORTED" if all(h3a_chk.values()) else "NOT_SUPPORTED", "checks": h3a_chk},
        "H3b": {"verdict": "SUPPORTED" if all(h3b_chk.values()) else "NOT_SUPPORTED", "checks": h3b_chk, "surv_wilcoxon": ws, "unif_wilcoxon": wu},
        "H3c": {"verdict": "SUPPORTED" if all(h3c_chk.values()) else "NOT_SUPPORTED", "checks": h3c_chk, "w_t1": wt1, "w_margin": wm},
    }, {
        "laws_unique_verified": laws_unique_verified,
        "non_proved": non_p,
        "ks_viol": ks_v,
        "traces_checked": tr_checked,
        "traces_failed": tr_fail,
        "loo_self": loo_self,
        "surv_bridge": surv_bridge,
        "unif_bridge": unif_bridge,
        "d_t1": d_t1,
        "d_margin": d_margin,
        "gs_unresolved": gs_unr,
    }


def _audit_e4(reg, e4, errors):
    vb = reg["verification_budget"]
    d_st, d_dp, d_op = int(vb["dag_max_steps"]), int(vb["dag_max_depth"]), int(vb["dag_max_ops"])
    l_st, l_dp, l_op = int(vb["law_max_steps"]), int(vb["law_max_depth"]), int(vb["law_max_ops"])
    o_fail = o_nf_bad = o_ks = o_state_ok = o_dag_ok = o_dag_bad = 0
    traces_checked = snap_laws_checked = 0
    sum_ref_eval = 0
    unc_vals, cch_vals, bsk_diffs = [], [], []

    for s in e4["seeds"]:
        s_str = str(s)
        for aname, rec in e4["runs"][s_str].items():
            cl = rec["cost_ledger"]
            sum_ref_eval += int(rec["direct_eval_demand_calls_in_refresh"])
            if int(rec["bank_size"]) - int(rec["raw_sk_7"]) != int(rec["beyond_sk7"]):
                errors.append(f"E4 beyond_sk7 arithmetic mismatch {s_str}/{aname}")
            if int(cl["verify_dag_db_ops"]) > 0:
                o_dag_ok += 1
            if aname == "BASE_NO_LAW":
                continue
            if int(cl["endo_state_json_bytes"]) > 0:
                o_state_ok += 1
            db_map, ref, inv, unr = verify_sk_dag_nodes(rec["audit_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
            if ref or inv or unr:
                o_dag_bad += len(ref) + len(inv) + len(unr)
            snap_envs = []
            for sn in rec["online_law_snapshots"]:
                steids = sn["tool_eids"]
                slaws = [{"lhs": lw["lhs"], "rhs": lw["rhs"]} for lw in sn["laws"]]
                for lw in slaws:
                    snap_laws_checked += 1
                    if pat_has_primitive_ks(lw["lhs"], steids) or pat_has_primitive_ks(lw["rhs"], steids):
                        o_ks += 1
                snap_envs.append((len(steids), [db_map[e] for e in steids], slaws, VerifyCache()))
            n_cached = n_uncached = 0
            for tr in rec["online_trace_records"]:
                traces_checked += 1
                rk = tr.get("resolution_kind")
                if rk == "cached_shortcut":
                    n_cached += 1
                elif rk == "uncached_rewrite_exec":
                    n_uncached += 1
                else:
                    errors.append(f"E4 unknown resolution_kind {rk} in {s_str}/{aname}")
                nt, ldb, slaws, vc = snap_envs[int(tr["snapshot_idx"])]
                stv, _, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"], slaws, nt, lemma_db=ldb,
                    max_law_steps=l_st, max_law_depth=l_dp, max_law_ops=l_op, cache=vc,
                )
                if stv != VerifyStatus.PROVED:
                    o_fail += 1
                so, ko = _eval_tool_tree_db(tr["orig"], ldb, d_st, d_dp, d_op)
                sr, kr = _eval_tool_tree_db(tr["rewritten"], ldb, d_st, d_dp, d_op)
                sa, nfa = db_normalize(("a", db_map[int(tr["fi"])], db_map[int(tr["ai"])]), max_steps=d_st, max_depth=d_dp, max_ops=d_op)
                ka = key_to_json(db_to_level_key(nfa)) if sa == VerifyStatus.PROVED else None
                ke = key_to_json(db_to_level_key(db_map[int(tr["resolved_eid"])]))
                kb = rec["endpoint_keys"][str(tr["resolved_eid"])]
                if not (so == sr == sa == VerifyStatus.PROVED and ko == kr == ka == ke == kb):
                    o_nf_bad += 1
            if n_cached != int(cl["online_law_evals_saved"]):
                errors.append(f"E4 cached_shortcut trace count mismatch {s_str}/{aname}: {n_cached} != {cl['online_law_evals_saved']}")
            if n_uncached != int(cl["online_uncached_rewrite_execs"]):
                errors.append(f"E4 uncached_rewrite_exec trace count mismatch {s_str}/{aname}: {n_uncached} != {cl['online_uncached_rewrite_execs']}")
            if aname == "UNIFIED_REWRITE_EXEC":
                unc_vals.append(n_uncached)
                cch_vals.append(n_cached)
        bsk_diffs.append(
            int(e4["runs"][s_str]["UNIFIED_REWRITE_EXEC"]["beyond_sk7"])
            - int(e4["runs"][s_str]["BASE_NO_LAW"]["beyond_sk7"])
        )

    if sum_ref_eval != int(e4["direct_eval_demand_calls_in_refresh_total"]):
        errors.append(f"E4 refresh direct_eval sum mismatch: {sum_ref_eval} != {e4['direct_eval_demand_calls_in_refresh_total']}")
    if o_dag_bad > 0:
        errors.append(f"E4 audit_dag non-proved nodes: {o_dag_bad}")

    c4a = reg["hypotheses"]["H4a"]["pass_criteria"]
    h4a_chk = {
        "online_traces_failed_eq": o_fail == 0 and o_dag_bad == 0,
        "online_traces_nf_mismatch_eq": o_nf_bad == 0,
        "snapshot_laws_ks_violations_eq": o_ks == 0,
        "direct_eval_demand_calls_in_refresh_eq": sum_ref_eval == 0,
        "law_arms_endo_state_bytes_gt_0_eq": o_state_ok == c4a["law_arms_endo_state_bytes_gt_0_eq"],
        "all_arms_tool_dag_ops_gt_0_eq": o_dag_ok == c4a["all_arms_tool_dag_ops_gt_0_eq"],
    }
    w_unc = _exact_wilcoxon_gt(unc_vals)
    w_cch = _exact_wilcoxon_gt(cch_vals)
    c4b = reg["hypotheses"]["H4b"]["pass_criteria"]
    h4b_chk = {
        "uncached_rewrite_exec_ge_1_count": sum(1 for x in unc_vals if x >= 1) >= c4b["uncached_rewrite_exec_ge_1_count_min"],
        "uncached_rewrite_exec_wilcoxon_p": w_unc["p_frac"] <= Fraction(1, 20),
        "cached_shortcut_ge_1_count": sum(1 for x in cch_vals if x >= 1) >= c4b["cached_shortcut_ge_1_count_min"],
        "cached_shortcut_wilcoxon_p": w_cch["p_frac"] <= Fraction(1, 20),
    }
    w_bsk = _exact_wilcoxon_gt(bsk_diffs)
    c4c = reg["hypotheses"]["H4c"]["pass_criteria"]
    h4c_chk = {
        "beyond_sk7_gt_base_count": sum(1 for x in bsk_diffs if x > 0) >= c4c["beyond_sk7_gt_base_count_min"],
        "beyond_sk7_gt_base_wilcoxon_p": w_bsk["p_frac"] <= Fraction(1, 20),
    }
    return {
        "H4a": {"verdict": "SUPPORTED" if all(h4a_chk.values()) else "NOT_SUPPORTED", "checks": h4a_chk},
        "H4b": {"verdict": "SUPPORTED" if all(h4b_chk.values()) else "NOT_SUPPORTED", "checks": h4b_chk, "w_uncached": w_unc, "w_cached": w_cch},
        "H4c": {"verdict": "SUPPORTED" if all(h4c_chk.values()) else "NOT_SUPPORTED", "checks": h4c_chk, "w_beyond_sk7": w_bsk},
    }, {
        "snap_laws_checked": snap_laws_checked,
        "traces_checked": traces_checked,
        "traces_failed": o_fail,
        "nf_mismatch": o_nf_bad,
        "ks_viol": o_ks,
        "uncached_vals": unc_vals,
        "cached_vals": cch_vals,
        "beyond_sk7_diffs": bsk_diffs,
    }


def _live_replay_seed(regs, e2, e3, e4, seed, errors):
    t0 = time.perf_counter()
    s_str = str(seed)
    rc2 = regs["E2"]["rollout_config"]
    ec2 = regs["E2"]["endo_config"]
    ek_kw = {
        "max_tree_leaves": int(ec2["max_tree_leaves"]),
        "max_pat_size": int(ec2["max_pat_size"]),
        "min_shared_support": int(ec2["min_shared_support"]),
        "min_erase_support": int(ec2["min_erase_support"]),
        "lgg_bucket_cap": int(ec2["lgg_bucket_cap"]),
        "min_lgg_support": int(ec2["min_lgg_support"]),
        "max_lift_vars": int(ec2["max_lift_vars"]),
        "subsumption_max_steps": int(ec2["subsumption_max_steps"]),
        "verify_max_steps": int(ec2["verify_max_steps"]),
        "verify_max_depth": int(ec2["verify_max_depth"]),
        "verify_max_ops": int(ec2["verify_max_ops"]),
    }
    cfg2 = CoreConfig(
        seed=int(seed),
        periods=int(rc2["periods"]),
        allocs_per_period=int(rc2["allocs_per_period"]),
        horizon=int(rc2["horizon"]),
        policy_mode="survival",
        tool_add_schedule=list(rc2["tool_add_schedule"]),
        max_consec_cached_eps=int(rc2["max_consec_cached_eps"]),
        extract_mode=str(rc2["extract_mode"]),
        policy_retain=bool(rc2["policy_retain"]),
        policy_retain_decay=float(rc2["policy_retain_decay"]),
        policy_prune_threshold=float(rc2["policy_prune_threshold"]),
        limits=dict(rc2["limits"]),
    )
    core2 = ProtoMindCore(cfg2)
    ps = PersistentEndoState(
        **ek_kw, verify_dag_max_ops=int(ec2["dag_max_ops"]),
        propagate_old_edges=True, support_policy="historical", compact_storage=True,
    )
    rt = None
    ckpts = [int(x) for x in rc2["checkpoints"]]
    p_split = int(rc2["roundtrip_split_period"])
    arc_v2 = e2["runs"]["survival"][s_str]["checkpoints"]["PERS_V2_COMPACT_LOSSLESS"]
    e3_pair = None
    replay_eval_calls = 0
    ci = 0
    for p in range(1, int(rc2["periods"]) + 1):
        core2.step_period()
        if p in ckpts:
            with _DirectEvalCounter() as dc:
                is_fin = (p == int(rc2["periods"]))
                pres = ps.update(
                    core2,
                    verify_direct_mult_all=(bool(ec2["verify_direct_mult_all_at_final"]) if is_fin else False),
                    verify_ground_sample_count=(int(ec2["verify_ground_sample_count_at_final"]) if is_fin else 0),
                    classify_weak=is_fin,
                    measure_state_bytes=True,
                )
            replay_eval_calls += dc.calls
            ac = arc_v2[ci]
            ci += 1
            if _hash_key_set(ps.active_tier1_keys()) != ac["tier1_hash"]:
                errors.append(f"replay E2 tier1_hash mismatch at P{p}")
            if _hash_key_set(_law_keys(pres["tier2a_reducing_min"])) != ac["tier2a_hash"]:
                errors.append(f"replay E2 tier2a_hash mismatch at P{p}")
            if _hash_key_set(_law_keys(pres["tier2b_balanced_min"])) != ac["tier2b_hash"]:
                errors.append(f"replay E2 tier2b_hash mismatch at P{p}")
            if _hash_key_set(set(ps.proved.keys())) != ac["proved_hash"]:
                errors.append(f"replay E2 proved_hash mismatch at P{p}")
            if int(pres["cost_ledger"]["persistent_state_json_bytes"]) != int(ac["state_json_bytes"]):
                errors.append(f"replay E2 state_json_bytes mismatch at P{p}")
            if p == p_split:
                raw_rt = dumps_strict_json(ps.to_dict(compact=True), separators=(",", ":"))
                rt = PersistentEndoState.from_dict(parse_strict_json(raw_rt))
            if p == 16:
                e3_pair = (
                    ProtoMindCore.from_checkpoint(parse_strict_json(dumps_strict_json(core2.checkpoint(), separators=(",", ":")))),
                    PersistentEndoState.from_dict(parse_strict_json(dumps_strict_json(ps.to_dict(compact=True), separators=(",", ":")))),
                    list(pres["tier2a_reducing_min"]),
                    list(pres["tier2b_balanced_min"]),
                )
            if rt is not None and p > p_split:
                with _DirectEvalCounter() as dc:
                    rt_res = rt.update(core2, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False, measure_state_bytes=False)
                replay_eval_calls += dc.calls
    if _hash_key_set(set(rt.proved.keys())) != arc_v2[-1]["proved_hash"]:
        errors.append("replay E2 roundtrip P20 proved_hash mismatch")

    # Replay E3 P16 unified expansion
    xc3 = regs["E3"]["expansion_config"]
    c3, ps3, t2a3, t2b3 = e3_pair
    dms3 = [(l, rr) for l, rr in ps3.active_tier1_sorted() if _is_direct_mult(l, rr)]
    ref3 = ps3.refuted_candidates_list(
        min_support=int(xc3["refutation_spec_min_support"]),
        max_pat_sum=int(xc3["refutation_spec_max_pat_sum"]),
        nvars=1,
    )
    with _DirectEvalCounter() as dc:
        u3 = c3.expand_equational_knowledge(
            t2a3, t2b3, ground_eqs=dms3, refuted_cands=ref3,
            enable_law_ops=True, enable_ground_overlap=True, enable_refutation_spec=True,
            max_rounds=int(xc3["max_rounds"]),
            max_pool_size_for_next_round=int(xc3["max_pool_size_for_next_round"]),
            max_lift_vars=int(xc3["max_lift_vars"]),
            max_pat_size=int(xc3["max_pat_size"]),
            lgg_bucket_cap=int(xc3["lgg_bucket_cap"]),
            crit_pair_max_lhs_size=int(xc3["crit_pair_max_lhs_size"]),
            crit_pair_max_out_size=int(xc3["crit_pair_max_out_size"]),
            ground_overlap_max_lhs_size=int(xc3["ground_overlap_max_lhs_size"]),
            ground_overlap_max_rhs_size=int(xc3["ground_overlap_max_rhs_size"]),
            ground_overlap_max_out_size=int(xc3["ground_overlap_max_out_size"]),
            refutation_spec_min_support=int(xc3["refutation_spec_min_support"]),
            refutation_spec_max_pat_sum=int(xc3["refutation_spec_max_pat_sum"]),
            refutation_spec_top_k=int(xc3["refutation_spec_top_k"]),
            refutation_spec_max_out_size=int(xc3["refutation_spec_max_out_size"]),
            join_check_max_steps=int(xc3["join_check_max_steps"]),
            subsumption_max_steps=int(xc3["subsumption_max_steps"]),
            verify_max_steps=int(xc3["verify_max_steps"]),
            verify_max_depth=int(xc3["verify_max_depth"]),
            verify_max_ops=int(xc3["verify_max_ops"]),
            dag_max_steps=int(xc3["dag_max_steps"]),
            dag_max_depth=int(xc3["dag_max_depth"]),
            dag_max_ops=int(xc3["dag_max_ops"]),
            classify_weak=True,
        )
    replay_eval_calls += dc.calls
    arc_u3 = e3["runs"]["survival"][s_str]["unified_iter"]
    if int(u3["new_min_total"]) != int(arc_u3["new_min_total"]) or u3["status_5key"] != arc_u3["status_5key"]:
        errors.append("replay E3 unified_iter mismatch")

    # Replay E4 UNIFIED_REWRITE_EXEC
    rc4 = regs["E4"]["rollout_config"]
    ac4 = regs["E4"]["arms"]["UNIFIED_REWRITE_EXEC"]
    cfg4 = CoreConfig(
        seed=int(seed),
        periods=int(rc4["periods"]),
        allocs_per_period=int(rc4["allocs_per_period"]),
        horizon=int(rc4["horizon"]),
        policy_mode=str(rc4["policy_mode"]),
        tool_add_schedule=list(rc4["tool_add_schedule"]),
        law_refresh_periods=list(rc4["law_refresh_periods"]),
        online_rewrite_max_steps=int(rc4["online_rewrite_max_steps"]),
        online_unified_max_rounds=int(rc4["online_unified_max_rounds"]),
        online_law_feedback=bool(ac4["online_law_feedback"]),
        law_feedback_source=str(ac4["law_feedback_source"]),
        online_eval_uncached_rewrite=bool(ac4["online_eval_uncached_rewrite"]),
        max_consec_cached_eps=int(rc4["max_consec_cached_eps"]),
        extract_mode=str(rc4["extract_mode"]),
        policy_retain=bool(rc4["policy_retain"]),
        policy_retain_decay=float(rc4["policy_retain_decay"]),
        policy_prune_threshold=float(rc4["policy_prune_threshold"]),
        limits=dict(rc4["limits"]),
    )
    core4 = ProtoMindCore(cfg4)
    orig_upd = PersistentEndoState.update
    orig_exp = ProtoMindCore.expand_equational_knowledge

    def _wrap_upd(self_ps, *args, **kwargs):
        nonlocal replay_eval_calls
        with _DirectEvalCounter() as dc:
            res = orig_upd(self_ps, *args, **kwargs)
        replay_eval_calls += dc.calls
        return res

    def _wrap_exp(self_c, *args, **kwargs):
        nonlocal replay_eval_calls
        with _DirectEvalCounter() as dc:
            res = orig_exp(self_c, *args, **kwargs)
        replay_eval_calls += dc.calls
        return res

    PersistentEndoState.update = _wrap_upd
    ProtoMindCore.expand_equational_knowledge = _wrap_exp
    try:
        for _ in range(int(rc4["periods"])):
            core4.step_period()
    finally:
        PersistentEndoState.update = orig_upd
        ProtoMindCore.expand_equational_knowledge = orig_exp

    arc_4 = e4["runs"][s_str]["UNIFIED_REWRITE_EXEC"]
    cl4 = core4.cost_ledger()
    acl4 = arc_4["cost_ledger"]
    if len(core4.id_key) != int(arc_4["bank_size"]):
        errors.append(f"replay E4 bank_size mismatch: {len(core4.id_key)} != {arc_4['bank_size']}")
    for k in ("online_law_evals_saved", "online_uncached_rewrite_execs", "online_rw_intermediate_new_bank", "endo_state_json_bytes"):
        if int(cl4[k]) != int(acl4[k]):
            errors.append(f"replay E4 cost_ledger.{k} mismatch: {cl4[k]} != {acl4[k]}")
    if cl4["online_law_hits_by_source"] != acl4["online_law_hits_by_source"]:
        errors.append("replay E4 online_law_hits_by_source mismatch")
    if len(core4.online_trace_records) != len(arc_4["online_trace_records"]):
        errors.append("replay E4 online_trace_records length mismatch")
    if replay_eval_calls != 0:
        errors.append(f"replay direct eval_demand calls non-zero: {replay_eval_calls}")
    return {"seed": int(seed), "direct_eval_calls": replay_eval_calls, "elapsed_wall_sec": round(time.perf_counter() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(description="Standalone independent FKC-040 archive verifier")
    ap.add_argument("archive", type=str, nargs="?", default=str(FKC_DIR / "results" / "run.zip"))
    ap.add_argument("--replay-seed", type=int, default=40013)
    ap.add_argument("--skip-live-replay", action="store_true")
    ap.add_argument("--allow-code-drift", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    errors = []
    bad_self = _check_self_no_run_import()
    if bad_self:
        errors.append(f"verify.py imports fkc040.run: {bad_self}")

    regs = _load_registries()
    arc_path = pathlib.Path(args.archive)
    with zipfile.ZipFile(arc_path, "r") as zf:
        meta = parse_strict_json(zf.read("meta.json").decode("utf-8"))
        verdicts_arc = parse_strict_json(zf.read("verdicts.json").decode("utf-8"))
        e1 = parse_strict_json(zf.read("e1.json").decode("utf-8"))
        e2 = parse_strict_json(zf.read("e2.json").decode("utf-8"))
        e3 = parse_strict_json(zf.read("e3.json").decode("utf-8"))
        e4 = parse_strict_json(zf.read("e4.json").decode("utf-8"))

    _check_registry_sums(meta, errors)
    drifted = _check_code_sums(meta, args.allow_code_drift, errors)

    scale = float(meta["scale"])
    if scale >= 1.0:
        if meta.get("git", {}).get("code_or_registry_dirty"):
            errors.append("full-scale confirmatory run recorded code_or_registry_dirty=True")
        for tag, obj, rk in (("E2", e2, "E2"), ("E3", e3, "E3"), ("E4", e4, "E4")):
            exp_seeds = list(regs[rk]["seeds"])
            if list(obj["seeds"]) != exp_seeds:
                errors.append(f"{tag} seeds mismatch: {obj['seeds']} != {exp_seeds}")
            excl = set(regs[rk]["excluded_pilot_seeds"])
            if excl & set(obj["seeds"]):
                errors.append(f"{tag} includes excluded pilot seed")

    v_all = {}
    v1, s1 = _audit_e1(regs["E1"], e1, errors)
    v2, s2 = _audit_e2(regs["E2"], e2, errors)
    v3, s3 = _audit_e3(regs["E3"], e3, errors)
    v4, s4 = _audit_e4(regs["E4"], e4, errors)
    v_all.update(v1)
    v_all.update(v2)
    v_all.update(v3)
    v_all.update(v4)

    for hk, rv in v_all.items():
        av = verdicts_arc.get(hk)
        if not av:
            errors.append(f"missing verdict in archive: {hk}")
            continue
        if rv["verdict"] != av["verdict"]:
            errors.append(f"verdict mismatch {hk}: recomputed={rv['verdict']} archive={av['verdict']}")
        if rv["checks"] != av["checks"]:
            errors.append(f"checks mismatch {hk}: recomputed={rv['checks']} archive={av['checks']}")
        for wk in ("wilcoxon", "surv_wilcoxon", "unif_wilcoxon", "w_t1", "w_margin", "w_uncached", "w_cached", "w_beyond_sk7"):
            if wk in rv:
                rw, aw = rv[wk], av[wk]
                if (rw["p_num"], rw["p_den"], rw["w_plus"], rw["n_nonzero"]) != (aw["p_num"], aw["p_den"], aw["w_plus"], aw["n_nonzero"]):
                    errors.append(f"Wilcoxon mismatch {hk}.{wk}: {rw} != {aw}")

    replay_summary = "skipped"
    if not args.skip_live_replay and scale >= 1.0:
        replay_summary = _live_replay_seed(regs, e2, e3, e4, args.replay_seed, errors)
    elif scale < 1.0:
        replay_summary = "skipped_subscale"

    out = {
        "archive": str(arc_path),
        "archive_sha256": _sha256_file(arc_path),
        "scale": scale,
        "core_version": CORE_VERSION,
        "sk_engine_sha256": _sha256_file(CORE_DIR / "sk_engine.py"),
        "self_no_fkc040_run_import": len(bad_self) == 0,
        "code_drifted": drifted,
        "git_dirty": bool(meta.get("git", {}).get("code_or_registry_dirty")),
        "e1": s1,
        "e2": s2,
        "e3": s3,
        "e4": s4,
        "live_replay": replay_summary,
        "verdicts": {k: v["verdict"] for k, v in v_all.items()},
        "errors": errors,
        "passed": len(errors) == 0,
        "elapsed_wall_sec": round(time.perf_counter() - t0, 2),
    }
    print(dumps_strict_json(out, indent=2))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
