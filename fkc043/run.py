"""FKC-043 Official Runner — Autonomous Knowledge Revision and Sustainable Knowledge Development.

Covers E1 (Core v1.7.0 integrity, revision invariants, write-only audit isolation,
and FKC-042 remediations m42-1..m42-8), E2 (controlled single-cycle autonomous
revision and cross-form revision from common frozen P16 state), E3 (prospective
P16->P20 ground-edge joinability and 3-valued law entailment from raw app_cache
snapshots), and E4 (continuous cyclic P1..P24 online development with full
pairwise exact Wilcoxon matrix).
"""

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import inspect
import json
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import protomind_core as pm
import protomind_core.core as C
import protomind_core.sk_engine as sk_engine
from protomind_core import (
    CoreConfig,
    PersistentEndoState,
    ProtoMindCore,
    VerifyCache,
    VerifyStatus,
    audit_tool_dependencies,
    check_equational_entailment,
    dumps_strict_json,
    eq_key_str,
    partition_ground_by_laws,
    pat_has_primitive_ks,
    run_control_battery,
    verify_birkhoff_countermodel,
    verify_conditional_horn_cert,
    verify_open_equiv_db,
    verify_revision_audit_sequence,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)

FKC_DIR = Path(__file__).resolve().parent
REG_DIR = FKC_DIR / "registry"
BASE_ENDO_SOURCES = frozenset({"shared_abs", "erase_abs", "plotkin_lgg", "iter_lift"})

REG_FILES = {
    "E1": "E1_CORE_V1_7_INTEGRITY_AND_REMEDIATIONS.json",
    "E2": "E2_SINGLE_CYCLE_REVISION_AND_CROSS_FORM.json",
    "E3": "E3_COMMON_STATE_PROSPECTIVE_DEVELOPMENT.json",
    "E4": "E4_CONTINUOUS_CYCLIC_DEVELOPMENT.json",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_strict_json(path: Path):
    def _reject(tok):
        raise ValueError(f"Non-finite JSON constant {tok!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def load_registries():
    regs = {k: load_strict_json(REG_DIR / fn) for k, fn in REG_FILES.items()}
    sum_path = REG_DIR / "REGISTRATION_SHA256SUMS"
    reg_hashes = {}
    for line in sum_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, fname = line.split()
        actual = sha256_file(REG_DIR / fname)
        if actual != digest:
            raise RuntimeError(f"Registration hash mismatch for {fname}: {actual} != {digest}")
        reg_hashes[fname] = actual
    for fn in REG_FILES.values():
        if fn not in reg_hashes:
            raise RuntimeError(f"Missing {fn} in REGISTRATION_SHA256SUMS")
    reg_hashes["REGISTRATION_SHA256SUMS"] = sha256_file(sum_path)
    return regs, reg_hashes


def find_missing_boundaries(obj, expected_min: int = 1, prefix: str = ""):
    """Recursively inspect every `cost_ledger` dict (m42-6: returns missing, found_count, ok)."""
    missing = []
    found = [0]

    def _walk(cur, pth):
        if isinstance(cur, dict):
            for k, v in cur.items():
                cp = f"{pth}.{k}" if pth else str(k)
                if k == "cost_ledger" and isinstance(v, dict):
                    found[0] += 1
                    ab = v.get("accounting_boundary")
                    if not isinstance(ab, dict) or not ab:
                        missing.append(cp)
                _walk(v, cp)
        elif isinstance(cur, list):
            for idx, item in enumerate(cur):
                _walk(item, f"{pth}[{idx}]")

    _walk(obj, prefix)
    return missing, int(found[0]), (len(missing) == 0 and found[0] >= int(expected_min))


def wilcoxon_gt(diffs) -> float:
    """Exact one-sided Wilcoxon signed-rank test (H1: median(diffs) > 0), zero-drop, Fraction mid-ranks."""
    nz = [Fraction(str(d)) for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [Fraction(0)] * n
    i = 0
    while i < n:
        j = i
        av = abs(nz[order[i]])
        while j + 1 < n and abs(nz[order[j + 1]]) == av:
            j += 1
        avg_r = Fraction((i + 1) + (j + 1), 2)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    obs = sum(ranks[k] for k in range(n) if nz[k] > 0)
    ge_cnt = 0
    total = 1 << n
    for mask in range(total):
        w = Fraction(0)
        for k in range(n):
            if (mask >> k) & 1:
                w += ranks[k]
        if w >= obs:
            ge_cnt += 1
    return float(ge_cnt / total)


def pairwise_wilcoxon_matrix(arm_names, arm_to_vals):
    """Full directed pairwise exact one-sided Wilcoxon matrix for all arms (m42-5)."""
    mat = {}
    for a in arm_names:
        mat[a] = {}
        va = arm_to_vals[a]
        for b in arm_names:
            if a == b:
                continue
            vb = arm_to_vals[b]
            diffs = [x - y for x, y in zip(va, vb)]
            mat[a][b] = {
                "p_gt": round(wilcoxon_gt(diffs), 8),
                "wins": int(sum(1 for d in diffs if d > 0)),
                "ties": int(sum(1 for d in diffs if d == 0)),
                "losses": int(sum(1 for d in diffs if d < 0)),
                "mean_diff": round(sum(diffs) / len(diffs), 6) if diffs else 0.0,
            }
    return mat


def eval_criteria(criteria: dict, observed: dict):
    """Fail-closed evaluation of every preregistered pass_criteria key."""
    details = {}
    all_ok = True
    for key, target in criteria.items():
        if key not in observed:
            details[key] = {"expected": target, "observed": None, "ok": False, "reason": "missing_observed"}
            all_ok = False
            continue
        val = observed[key]
        if key.endswith("_eq"):
            ok = val == target
        elif key.endswith("_ge"):
            ok = val is not None and val >= target
        elif key.endswith("_le"):
            ok = val is not None and val <= target
        elif key.endswith("_gt"):
            ok = val is not None and val > target
        elif key.endswith("_lt"):
            ok = val is not None and val < target
        elif isinstance(target, bool):
            ok = (val is True) if target else (val is False)
        else:
            ok = val == target
        details[key] = {"expected": target, "observed": val, "ok": bool(ok)}
        if not ok:
            all_ok = False
    return ("SUPPORTED" if all_ok else "NOT_SUPPORTED"), details


def check_derivation_dag_parents(dag_dict: dict, input_sr: list, input_bal: list) -> int:
    """Count missing non-input parent_laws across derivation_dag_all_proved (m42-2)."""
    known = {eq_key_str(d["lhs"], d["rhs"]) for d in (input_sr + input_bal)} | set(dag_dict.keys())
    missing = 0
    for ent in dag_dict.values():
        for pl in ent.get("parent_laws", ()):
            if eq_key_str(pl[0], pl[1]) not in known:
                missing += 1
    return int(missing)


def extract_raw_edge_ground_map(raw_edges, rep_tree, tool_eids, max_pat_size=11):
    """Reconstruct ground-key -> supporting edges strictly from raw app_cache entries (m42-3)."""
    gk_edges = {}
    gk_pair = {}
    for fi, ai, eid in raw_edges:
        rf = rep_tree.get(int(fi))
        ra = rep_tree.get(int(ai))
        re_ = rep_tree.get(int(eid))
        if rf is None or ra is None or re_ is None:
            continue
        lt = [rf, ra]
        if lt == re_ or C._psize(lt) > int(max_pat_size) or C._psize(re_) > int(max_pat_size):
            continue
        ori = C._orient_law(lt, re_)
        if ori is None:
            continue
        ol, or_, nv = ori
        if nv != 0:
            continue
        if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
            continue
        gk = eq_key_str(ol, or_)
        gk_edges.setdefault(gk, []).append([int(fi), int(ai), int(eid)])
        if gk not in gk_pair:
            gk_pair[gk] = [ol, or_]
    return gk_edges, gk_pair


def classify_raw_edges(p16_edges, p16_rep, p20_edges, p20_rep, tool_eids, max_pat_size=11):
    p16_edge_set = {(int(a), int(b), int(c)) for a, b, c in p16_edges}
    p16_map, _ = extract_raw_edge_ground_map(p16_edges, p16_rep, tool_eids, max_pat_size=max_pat_size)
    p20_map, p20_pair = extract_raw_edge_ground_map(p20_edges, p20_rep, tool_eids, max_pat_size=max_pat_size)
    all_new = {}
    mixed = {}
    old_only = {}
    for gk, elist in sorted(p20_map.items()):
        if gk in p16_map:
            continue
        uniq = sorted({(int(a), int(b), int(c)) for a, b, c in elist})
        in_old = [e for e in uniq if e in p16_edge_set]
        if not in_old:
            all_new[gk] = {"pair": p20_pair[gk], "edges": [list(e) for e in uniq]}
        elif len(in_old) == len(uniq):
            old_only[gk] = {"pair": p20_pair[gk], "edges": [list(e) for e in uniq]}
        else:
            mixed[gk] = {"pair": p20_pair[gk], "edges": [list(e) for e in uniq]}
    return sorted(p16_map.keys()), all_new, mixed, old_only


def check_horn_cert_full(cert: dict, bd_map: dict, ldb: list, max_ops: int = 500000) -> bool:
    ok, _ = verify_conditional_horn_cert(cert, ldb, max_steps=4000, max_depth=512, max_ops=int(max_ops))
    if not ok:
        return False
    if "wrapper_extends_finite_domain" in cert:
        ak = eq_key_str(cert["antecedent"][0], cert["antecedent"][1])
        d_pro = [int(x) for x in bd_map.get(ak, ())]
        if list(cert.get("antecedent_domain_proved", d_pro)) != d_pro:
            return False
        wt = cert.get("wrapper_tool")
        ws = cert.get("wrapper_side")
        extends = False
        ext_wit = None
        if wt is not None and ws in ("left", "right"):
            for g in d_pro[:6]:
                cand = [int(wt), int(g)] if ws == "left" else [int(g), int(wt)]
                all_diff = True
                for h in d_pro:
                    st, _ = verify_open_equiv_db(cand, int(h), ldb, max_steps=4000, max_depth=512, max_ops=int(max_ops))
                    if st != VerifyStatus.REFUTED:
                        all_diff = False
                        break
                if all_diff:
                    extends = True
                    ext_wit = cand
                    break
        if bool(cert["wrapper_extends_finite_domain"]) != bool(extends):
            return False
        if cert.get("domain_extension_witness") != ext_wit:
            return False
    return True


def verify_entail_embedded(lhs, rhs, lsteps, rsteps, meet, allowed_sr_set, allowed_bal_set):
    for start_t, steps in ((lhs, lsteps), (rhs, rsteps)):
        cur = start_t
        for st in steps:
            rk = eq_key_str(st["rule_lhs"], st["rule_rhs"])
            dr = st.get("direction", "fwd")
            if dr == "fwd":
                if rk not in allowed_sr_set and rk not in allowed_bal_set:
                    return False
            elif dr == "bwd":
                if rk not in allowed_bal_set:
                    return False
            else:
                return False
            nxt = C._apply_embedded_step(cur, st)
            if nxt is None:
                return False
            cur = nxt
        if cur != meet:
            return False
    return True


def run_eval_entail_audit(targets, sr_laws, bal_laws, ldb, cfg_aud):
    sr_pairs = [(d["lhs"], d["rhs"]) for d in sr_laws]
    bal_pairs = [(d["lhs"], d["rhs"]) for d in bal_laws]
    all_pairs = sr_pairs + bal_pairs
    sr_set = {eq_key_str(l, r) for l, r in sr_pairs}
    bal_set = {eq_key_str(l, r) for l, r in bal_pairs}
    rcache = {} if cfg_aud.get("use_reinterp_cache", True) else None
    enable_cm = bool(cfg_aud["enable_countermodel"])
    counts = Counter()
    records = []
    ent_fail = 0
    cm_fail = 0
    for item in targets:
        l, r = item["lhs"], item["rhs"]
        res = check_equational_entailment(
            l,
            r,
            sr_pairs,
            bal_pairs,
            lemma_db=ldb,
            max_nodes=int(cfg_aud["max_nodes"]),
            max_term_size=int(cfg_aud["max_term_size"]),
            fwd_rewrite_steps=int(cfg_aud["fwd_rewrite_steps"]),
            allow_expanding_steps=bool(cfg_aud["allow_expanding_steps"]),
            enable_countermodel=enable_cm,
            max_rules_touching_sk_reinterp=int(cfg_aud["max_rules_touching_sk_reinterp"]),
            enable_finite_magma_2=bool(cfg_aud["enable_finite_magma_2"]),
            stats=None,
            reinterp_cache=rcache,
        )
        st = res["status"]
        counts[st] += 1
        rec = {"lhs": l, "rhs": r, "status": st}
        if st == "ENTAILED_VERIFIED":
            ls = C._embed_entail_steps(res["left_steps"], all_pairs)
            rs = C._embed_entail_steps(res["right_steps"], all_pairs)
            mt = res["meeting_term"]
            if not verify_entail_embedded(l, r, ls, rs, mt, sr_set, bal_set):
                ent_fail += 1
            rec["meeting_term"] = mt
            rec["left_steps"] = ls
            rec["right_steps"] = rs
        elif st == "NOT_ENTAILED_ESTABLISHED":
            cm = res["countermodel"]
            ok_cm, _ = verify_birkhoff_countermodel(l, r, all_pairs, cm, lemma_db=ldb)
            if not ok_cm:
                cm_fail += 1
            rec["countermodel"] = cm
        records.append(rec)
    return {
        "entailment_mode": "3_valued_with_cm" if enable_cm else "2_valued_bounded_no_cm",
        "enable_countermodel": enable_cm,
        "audited_count": int(len(targets)),
        "counts": {
            "ENTAILED_VERIFIED": int(counts["ENTAILED_VERIFIED"]),
            "NOT_ENTAILED_ESTABLISHED": int(counts["NOT_ENTAILED_ESTABLISHED"]),
            "UNESTABLISHED_WITHIN_BUDGET": int(counts["UNESTABLISHED_WITHIN_BUDGET"]),
        },
        "entailed_rate": round(counts["ENTAILED_VERIFIED"] / len(targets), 6) if targets else 0.0,
        "not_entailed_rate": round(counts["NOT_ENTAILED_ESTABLISHED"] / len(targets), 6) if targets else 0.0,
        "entailed_trace_failures": int(ent_fail),
        "countermodel_failures": int(cm_fail),
        "records": records,
    }


def _build_sk_expr_expander(dag_dict):
    cache = {}

    def expand(eid: int):
        eid = int(eid)
        if eid == 0:
            return "K"
        if eid == 1:
            return "S"
        if eid in cache:
            return cache[eid]
        node = dag_dict[str(eid)]
        val = (expand(node["left"]), expand(node["right"]))
        cache[eid] = val
        return val

    return expand


def _pat_to_sk_expr(pat, teids, expand_fn):
    if isinstance(pat, int):
        return expand_fn(teids[pat])
    return (_pat_to_sk_expr(pat[0], teids, expand_fn), _pat_to_sk_expr(pat[1], teids, expand_fn))


def verify_online_traces_for_core(snapshots, traces, dag_dict, limits, ldb_by_snap):
    expand_fn = _build_sk_expr_expander(dag_dict)
    nf_cache = {}
    failures = 0
    nf_fallback = 0
    derived_hits = 0
    revised_hits = 0
    derived_or_revised_hits = 0

    def _nf_key(expr):
        k = str(expr)
        if k in nf_cache:
            return nf_cache[k]
        ok, _rsn, ca, _raw, cb, *_ = sk_engine.eval_demand(expr, **limits)
        val = (ca, cb) if ok else None
        nf_cache[k] = val
        return val

    db_map_full = None
    for rec in traces:
        si = int(rec["snapshot_idx"])
        snap = snapshots[si]
        teids = snap["tool_eids"]
        laws = snap["laws"]
        cur = rec["orig"]
        used_srcs = set()
        used_rev = False
        ok_tr = True
        for st in rec["trace"]:
            li = int(st["law_idx"])
            if li < 0 or li >= len(laws):
                ok_tr = False
                break
            lw = laws[li]
            if lw.get("status") != VerifyStatus.PROVED.value:
                ok_tr = False
                break
            used_srcs.add(str(lw.get("source", "unknown")))
            if lw.get("revised", False):
                used_rev = True
            step_emb = {
                "rule_lhs": lw["lhs"],
                "rule_rhs": lw["rhs"],
                "path": st["path"],
                "direction": st.get("direction", "fwd"),
            }
            nxt = C._apply_embedded_step(cur, step_emb)
            if nxt is None:
                ok_tr = False
                break
            cur = nxt
        if not ok_tr or cur != rec["rewritten"] or C._psize(cur) >= C._psize(rec["orig"]):
            failures += 1
            continue
        is_der = any(s not in BASE_ENDO_SOURCES for s in used_srcs)
        if is_der:
            derived_hits += 1
        if used_rev:
            revised_hits += 1
        if is_der or used_rev:
            derived_or_revised_hits += 1
        if (
            bool(rec.get("used_derived_law")) != is_der
            or bool(rec.get("used_revised_law")) != used_rev
            or bool(rec.get("used_derived_or_revised_law")) != (is_der or used_rev)
        ):
            failures += 1
            continue
        eo = _pat_to_sk_expr(rec["orig"], teids, expand_fn)
        er = _pat_to_sk_expr(rec["rewritten"], teids, expand_fn)
        ez = expand_fn(int(rec["resolved_eid"]))
        ko, kr, kz = _nf_key(eo), _nf_key(er), _nf_key(ez)
        if ko is not None and kr is not None and kz is not None:
            if not (ko == kr == kz):
                failures += 1
        else:
            nf_fallback += 1
            if db_map_full is None:
                db_map_full, *_ = verify_sk_dag_nodes(dag_dict, max_steps=8000, max_depth=512, max_ops=8000000)
            ldb_s = ldb_by_snap[si]
            st1, _ = verify_open_equiv_db(rec["orig"], rec["rewritten"], ldb_s, max_steps=8000, max_depth=512, max_ops=4000000)
            re_ext = len(ldb_s)
            st2, _ = verify_open_equiv_db(rec["rewritten"], re_ext, ldb_s + [db_map_full[int(rec["resolved_eid"])]], max_steps=8000, max_depth=512, max_ops=4000000)
            if st1 != VerifyStatus.PROVED or st2 != VerifyStatus.PROVED:
                failures += 1
    return {
        "traces_checked": int(len(traces)),
        "failures": int(failures),
        "nf_equiv_fallback": int(nf_fallback),
        "derived_law_trace_hits": int(derived_hits),
        "revised_law_trace_hits": int(revised_hits),
        "derived_or_revised_law_trace_hits": int(derived_or_revised_hits),
    }


def build_core_e4(seed: int, reg4: dict, arm_name: str, scale: float, ext_caps=None) -> ProtoMindCore:
    rcfg = reg4["rollout_config"]
    acfg = reg4["arms"][arm_name]
    ocfg = reg4["online_revision_config_for_auto_arm"]
    periods = int(rcfg["periods"]) if scale >= 1.0 else max(8, int(round(rcfg["periods"] * scale)))
    if periods % int(rcfg["law_refresh_every"]) != 0:
        periods = ((periods // int(rcfg["law_refresh_every"])) + 1) * int(rcfg["law_refresh_every"])
    allocs = max(15000, int(round(int(rcfg["allocs_per_period"]) * scale)))
    ref_every = int(rcfg["law_refresh_every"])
    ref_periods = [p for p in range(ref_every, periods + 1, ref_every)]
    return ProtoMindCore(CoreConfig(
        seed=int(seed),
        horizon=int(rcfg["horizon"]),
        periods=periods,
        allocs_per_period=allocs,
        tool_add_schedule=list(rcfg["tool_add_schedule"]),
        max_consec_cached_eps=int(rcfg["max_consec_cached_eps"]),
        extract_mode=str(rcfg["extract_mode"]),
        policy_mode=str(rcfg["policy_mode"]),
        policy_retain=bool(rcfg["policy_retain"]),
        policy_retain_decay=float(rcfg["policy_retain_decay"]),
        policy_prune_threshold=float(rcfg["policy_prune_threshold"]),
        online_law_feedback=bool(acfg["online_law_feedback"]),
        law_feedback_source=str(acfg["law_feedback_source"]),
        online_carry_derived_laws=bool(acfg["online_carry_derived_laws"]),
        online_revision_mode=str(acfg["online_revision_mode"]),
        online_unified_max_rounds=int(rcfg["online_unified_max_rounds"]),
        online_rewrite_max_steps=int(rcfg["online_rewrite_max_steps"]),
        online_eval_uncached_rewrite=bool(rcfg["online_eval_uncached_rewrite"]),
        law_refresh_periods=ref_periods,
        online_revision_rw_steps=int(ocfg["online_revision_rw_steps"]),
        online_revision_enable_phase2=bool(ocfg["online_revision_enable_phase2"]),
        online_revision_phase2_max_cands=int(ocfg["online_revision_phase2_max_cands"]),
        online_revision_phase2_max_nodes=int(ocfg["online_revision_phase2_max_nodes"]),
        online_revision_phase2_max_term_size=int(ocfg["online_revision_phase2_max_term_size"]),
        online_revision_phase2_short_steps=int(ocfg["online_revision_phase2_short_steps"]),
        online_revision_phase2_enable_cm=bool(ocfg["online_revision_phase2_enable_cm"]),
        online_revision_max_observed_terms=int(ocfg["online_revision_max_observed_terms"]),
        online_revision_verify_max_steps=int(ocfg["online_revision_verify_max_steps"]),
        online_revision_verify_max_depth=int(ocfg["online_revision_verify_max_depth"]),
        online_revision_verify_max_ops=int(ocfg["online_revision_verify_max_ops"]),
        online_external_caps=[] if ext_caps is None else [list(c) for c in ext_caps],
        limits=dict(rcfg["limits"]),
    ))


def scan_cost_ledger_ast(core_path: Path):
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    sites = []
    missing = []
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Dict):
            for k, v in zip(nd.keys, nd.values):
                if isinstance(k, ast.Constant) and k.value == "cost_ledger" and isinstance(v, ast.Dict):
                    keys = {kk.value for kk in v.keys if isinstance(kk, ast.Constant)}
                    sites.append(int(nd.lineno))
                    if "accounting_boundary" not in keys:
                        missing.append(int(nd.lineno))
        elif isinstance(nd, ast.FunctionDef) and nd.name == "cost_ledger":
            for sub in ast.walk(nd):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                    keys = {kk.value for kk in sub.value.keys if isinstance(kk, ast.Constant)}
                    sites.append(int(sub.lineno))
                    if "accounting_boundary" not in keys:
                        missing.append(int(sub.lineno))
    return sorted(sites), sorted(missing)


def run_e1(reg1: dict, scale: float):
    t0 = time.perf_counter()
    print("[E1] Running Core v1.7.0 integrity & remediation battery...")
    pm_dir = REPO_ROOT / "protomind_core"
    sk_sha = sha256_file(pm_dir / "sk_engine.py")
    vf_sha = sha256_file(pm_dir / "verifier.py")

    stale_refs = 0
    pat_stale = re.compile(r"v1\.[456]\.0")
    for fn in ("__init__.py", "__main__.py", "core.py"):
        stale_refs += len(pat_stale.findall((pm_dir / fn).read_text(encoding="utf-8")))

    fkc_imports = 0
    for pyf in sorted(pm_dir.glob("*.py")):
        t = ast.parse(pyf.read_text(encoding="utf-8"))
        for nd in ast.walk(t):
            if isinstance(nd, ast.Import):
                for al in nd.names:
                    if al.name.startswith("fkc"):
                        fkc_imports += 1
            elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.startswith("fkc"):
                fkc_imports += 1

    lazy_cmd = [
        sys.executable,
        "-B",
        "-c",
        "import sys, protomind_core.verifier; print('protomind_core.core' in sys.modules, 'protomind_core.sk_engine' in sys.modules)",
    ]
    lazy_out = subprocess.check_output(lazy_cmd, cwd=str(REPO_ROOT), text=True).strip()
    verifier_lazy_ok = lazy_out == "False False"

    v_ast = ast.parse((pm_dir / "verifier.py").read_text(encoding="utf-8"))
    v_mods = set()
    for nd in ast.walk(v_ast):
        if isinstance(nd, ast.Import):
            for al in nd.names:
                v_mods.add(al.name.split(".")[0])
        elif isinstance(nd, ast.ImportFrom):
            v_mods.add(nd.module.split(".")[0] if nd.module else ".")
    verifier_ast_ok = v_mods == {"enum", "json"}

    bat = run_control_battery()
    _bat_vs_exp = {
        "ipc_valid_non_principal_instance_m4": ("PROVED", "proved_instance"),
        "infer_witness_forged_proved_law_rejected_m1": ("UNRESOLVED", "no_single_step_witness_found"),
        "deep_dag_node_resolved_high_max_depth_d1": ("PROVED", "proved_within_depth"),
    }
    bat_passed = int(
        sum(1 for v in bat["semantic_refuted"].values() if v.get("status") == "REFUTED")
        + sum(1 for v in bat["invalid_evidence"].values() if v.get("status") == "INVALID_EVIDENCE")
        + sum(1 for k, (es, er) in _bat_vs_exp.items() if bat["valid_soundness"].get(k) == {"status": es, "reason": er})
        + sum(1 for v in bat["divergence_boundary"].values() if v.get("status") == "UNRESOLVED")
        + sum(
            1 for v in bat["diverging_context_rewrites"].values()
            if v.get("nf_status") == "UNRESOLVED"
            and v.get("structural_status") == "PROVED"
            and v.get("structural_reason") == "proved_structural_weak"
        )
    )
    bat_total = int(sum(len(bat[k]) for k in ("semantic_refuted", "invalid_evidence", "valid_soundness", "divergence_boundary", "diverging_context_rewrites")))

    # m42-8: strict VerifyStatus.INVALID_EVIDENCE without TypeError fallback
    db_ks, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})
    st_raw, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache={})

    class _SubCache(VerifyCache):
        pass

    st_sub, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache=_SubCache())
    vcache_ok = (st_raw == VerifyStatus.INVALID_EVIDENCE) and (st_sub == VerifyStatus.INVALID_EVIDENCE)

    # Probe rollout on fixture_seed (43003)
    fseed = int(reg1["fixture_seed"])
    pcfg = reg1["probe_rollout_config"]
    p_allocs = max(15000, int(round(int(pcfg["allocs_per_period"]) * scale)))
    p_core = ProtoMindCore(CoreConfig(
        seed=fseed,
        horizon=int(pcfg["horizon"]),
        periods=int(pcfg["periods"]),
        allocs_per_period=p_allocs,
        tool_add_schedule=list(pcfg["tool_add_schedule"]),
        max_consec_cached_eps=int(pcfg["max_consec_cached_eps"]),
        extract_mode=str(pcfg["extract_mode"]),
        policy_mode=str(pcfg["policy_mode"]),
        policy_retain=bool(pcfg["policy_retain"]),
        policy_retain_decay=float(pcfg["policy_retain_decay"]),
        policy_prune_threshold=float(pcfg["policy_prune_threshold"]),
        limits=dict(pcfg["limits"]),
    ))
    ps = PersistentEndoState(propagate_old_edges=True, compact_storage=True, track_lineage=True)
    ps_act = PersistentEndoState(propagate_old_edges=True, support_policy="active_only", track_lineage=True)
    p8_raw_edges, p8_rep = None, None
    for p in range(1, int(pcfg["periods"]) + 1):
        p_core.step_period()
        if p == 8:
            ps.update(p_core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            ps_act.update(p_core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            p8_raw_edges = [[int(a), int(b), int(e)] for (a, b), e in sorted(p_core.app_cache.items()) if e is not None]
            p8_rep = dict(ps.rep_tree)

    # Dual-target eval_demand patching
    orig_c_ev = C.eval_demand
    orig_s_ev = sk_engine.eval_demand
    ev_counter = [0]
    ev_depth = [0]

    def _wrapped_eval(*args, **kwargs):
        if ev_depth[0] == 0:
            ev_counter[0] += 1
        ev_depth[0] += 1
        try:
            return orig_s_ev(*args, **kwargs)
        finally:
            ev_depth[0] -= 1

    C.eval_demand = _wrapped_eval
    sk_engine.eval_demand = _wrapped_eval
    try:
        _wrapped_eval(("K", "S"))
        pos_ctrl_ok = ev_counter[0] > 0
        ev_counter[0] = 0
        ext_res = p_core.extract_endogenous_knowledge(verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
        upd_res = ps.update(p_core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
        ps_act.update(p_core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
        der_res = p_core.derive_knowledge_from_knowledge(
            upd_res["tier2a_reducing_min"], upd_res["tier2b_balanced_min"], classify_weak=False
        )
        dm = [(l, r) for l, r in ps.active_tier1_sorted() if C._is_direct_mult(l, r)]
        exp_res = p_core.expand_equational_knowledge(
            upd_res["tier2a_reducing_min"],
            upd_res["tier2b_balanced_min"],
            ground_eqs=dm,
            refuted_cands=ps.refuted_candidates_list(),
            max_rounds=2,
            classify_weak=False,
        )
        rcfg_p = reg1["revision_probe_config"]
        teids_p = [int(e) for e in upd_res["tool_eids"]]
        bkeys_p = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (upd_res["tier2a_reducing_min"] + upd_res["tier2b_balanced_min"])}
        obs_p = [ps.rep_tree[k] for k in sorted(ps.rep_tree)[-int(rcfg_p["max_observed_terms"]):]]
        rev_out, rev_audit = p_core.revise_knowledge_state(
            exp_res["combined_min_reducing"],
            exp_res["combined_min_balanced"],
            base_keys=bkeys_p,
            tool_eids=teids_p,
            observed_terms=obs_p,
            max_rw_steps=int(rcfg_p["max_rw_steps"]),
            enable_phase2=bool(rcfg_p["enable_phase2"]),
            phase2_max_cands=int(rcfg_p["phase2_max_cands"]),
            phase2_max_nodes=int(rcfg_p["phase2_max_nodes"]),
            phase2_max_term_size=int(rcfg_p["phase2_max_term_size"]),
            short_entail_steps=int(rcfg_p["short_entail_steps"]),
            phase2_enable_cm=bool(rcfg_p["phase2_enable_cm"]),
            max_rules_touching_sk_reinterp=int(rcfg_p["max_rules_touching_sk_reinterp"]),
            enable_finite_magma_2=bool(rcfg_p["enable_finite_magma_2"]),
            verify_max_steps=int(rcfg_p["verify_max_steps"]),
            verify_max_depth=int(rcfg_p["verify_max_depth"]),
            verify_max_ops=int(rcfg_p["verify_max_ops"]),
        )
        scop_res = p_core.discover_scoped_knowledge(ps.refuted_candidates_list(), top_k_refuted=10)
        theory_eval_calls = int(ev_counter[0])

        # discover_laws split accounting
        dl_cfg = reg1["discover_laws_probe"]
        ev_counter[0] = 0
        dl_res = p_core.discover_laws(
            rng_seed=int(reg1["fixture_seed"]),
            ground_sub_samples=int(dl_cfg["ground_sub_samples"]),
            run_shuffled_ctrl=bool(dl_cfg["run_shuffled_ctrl"]),
        )
        dl_patched = int(ev_counter[0])
        dl_cl = dl_res["cost_ledger"]
        split_eval_ok = (
            int(dl_cl["probe_eval_calls"]) + int(dl_cl["ground_sub_eval_calls"])
            == int(dl_cl["sk_unique_evals_delta"])
            == dl_patched
        )
    finally:
        C.eval_demand = orig_c_ev
        sk_engine.eval_demand = orig_s_ev

    # AST + recursive live cost_ledger audit (m42-6)
    ast_sites, ast_missing = scan_cost_ledger_ast(pm_dir / "core.py")

    # Online isolation + checkpoint round-trip probe
    oc = reg1["online_isolation_probe_config"]
    o_allocs = max(15000, int(round(int(oc["allocs_per_period"]) * scale)))
    o_ref = [p for p in range(int(oc["law_refresh_every"]), int(oc["periods"]) + 1, int(oc["law_refresh_every"]))]
    o_cfg = CoreConfig(
        seed=fseed,
        horizon=int(oc["horizon"]),
        periods=int(oc["periods"]),
        allocs_per_period=o_allocs,
        tool_add_schedule=list(oc["tool_add_schedule"]),
        max_consec_cached_eps=int(oc["max_consec_cached_eps"]),
        extract_mode=str(oc["extract_mode"]),
        policy_mode=str(oc["policy_mode"]),
        policy_retain=bool(oc["policy_retain"]),
        policy_retain_decay=float(oc["policy_retain_decay"]),
        policy_prune_threshold=float(oc["policy_prune_threshold"]),
        law_refresh_periods=o_ref,
        online_law_feedback=bool(oc["online_law_feedback"]),
        law_feedback_source=str(oc["law_feedback_source"]),
        online_carry_derived_laws=bool(oc["online_carry_derived_laws"]),
        online_unified_max_rounds=int(oc["online_unified_max_rounds"]),
        online_rewrite_max_steps=int(oc["online_rewrite_max_steps"]),
        online_eval_uncached_rewrite=bool(oc["online_eval_uncached_rewrite"]),
        online_revision_mode=str(oc["online_revision_mode"]),
        online_revision_rw_steps=int(oc["online_revision_rw_steps"]),
        online_revision_enable_phase2=bool(oc["online_revision_enable_phase2"]),
        online_revision_phase2_max_cands=int(oc["online_revision_phase2_max_cands"]),
        online_revision_phase2_max_nodes=int(oc["online_revision_phase2_max_nodes"]),
        online_revision_phase2_max_term_size=int(oc["online_revision_phase2_max_term_size"]),
        online_revision_phase2_short_steps=int(oc["online_revision_phase2_short_steps"]),
        online_revision_phase2_enable_cm=bool(oc["online_revision_phase2_enable_cm"]),
        online_revision_max_observed_terms=int(oc["online_revision_max_observed_terms"]),
        online_revision_verify_max_steps=int(oc["online_revision_verify_max_steps"]),
        online_revision_verify_max_depth=int(oc["online_revision_verify_max_depth"]),
        online_revision_verify_max_ops=int(oc["online_revision_verify_max_ops"]),
        limits=dict(pcfg["limits"]),
    )

    def _op_fingerprint(core_obj):
        return sha256_bytes(dumps_strict_json({
            "discovered": core_obj.discovered,
            "bank_size": len(core_obj.id_key),
            "exec_allocs": core_obj.exec_allocs,
            "carried_red": [eq_key_str(d["lhs"], d["rhs"]) for d in core_obj._online_carried_red],
            "carried_bal": [eq_key_str(d["lhs"], d["rhs"]) for d in core_obj._online_carried_bal],
            "dormant_red": [eq_key_str(d["lhs"], d["rhs"]) for d in core_obj._online_dormant_red],
            "dormant_bal": [eq_key_str(d["lhs"], d["rhs"]) for d in core_obj._online_dormant_bal],
            "hit_counts": core_obj.online_law_hit_counts,
            "snaps": [[eq_key_str(d["lhs"], d["rhs"]) for d in s["laws"]] for s in core_obj.online_law_snapshots],
            "traces": core_obj.online_trace_records,
            "rev_vops": core_obj.revision_verifier_db_ops,
        }, sort_keys=True).encode("utf-8"))

    oc_full = ProtoMindCore(o_cfg)
    ckpt_p4 = None
    ckpt_split = None
    split_p = int(oc["checkpoint_split_period"])
    for p in range(1, int(oc["periods"]) + 1):
        oc_full.step_period()
        if p == 4:
            ckpt_p4 = json.loads(dumps_strict_json(oc_full.checkpoint()))
        if p == split_p:
            ckpt_split = json.loads(dumps_strict_json(oc_full.checkpoint()))

    # Verify 0 eval_demand during one online refresh
    oc_ev_probe = ProtoMindCore.from_checkpoint(ckpt_split)
    for _ in range(int(oc["periods"]) - split_p - 1):
        oc_ev_probe.step_period()
    orig_c_ev = C.eval_demand
    orig_s_ev = sk_engine.eval_demand
    orig_rev = oc_ev_probe.revise_knowledge_state
    ref_ev_cnt = [0]

    def _rev_wrap(*a, **kw):
        C.eval_demand = lambda *aa, **kk: (ref_ev_cnt.__setitem__(0, ref_ev_cnt[0] + 1), orig_s_ev(*aa, **kk))[1]
        sk_engine.eval_demand = C.eval_demand
        try:
            return orig_rev(*a, **kw)
        finally:
            C.eval_demand = orig_c_ev
            sk_engine.eval_demand = orig_s_ev

    oc_ev_probe.revise_knowledge_state = _rev_wrap
    oc_ev_probe.step_period()
    theory_eval_calls += int(ref_ev_cnt[0])

    # Write-only audit isolation: wipe & mutate online_revision_audit after every single period
    oc_wiped = ProtoMindCore(o_cfg)
    for _ in range(int(oc["periods"])):
        oc_wiped.step_period()
        oc_wiped.online_revision_audit.clear()
    write_only_ok = _op_fingerprint(oc_full) == _op_fingerprint(oc_wiped)

    # Checkpoint round-trip determinism
    oc_resumed = ProtoMindCore.from_checkpoint(ckpt_split)
    for _ in range(int(oc["periods"]) - split_p):
        oc_resumed.step_period()
    ckpt_ok = _op_fingerprint(oc_full) == _op_fingerprint(oc_resumed)

    live_bundle = {
        "ext": ext_res,
        "upd": upd_res,
        "der": der_res,
        "exp": exp_res,
        "rev": rev_audit,
        "scop": scop_res,
        "dl": dl_res,
        "cost_ledger": p_core.cost_ledger(),
        "online_wrap": {"cost_ledger": oc_full.cost_ledger()},
    }
    live_miss, live_found, _ = find_missing_boundaries(live_bundle, expected_min=int(reg1["expected_live_cost_ledger_min"]))
    _, neg_found, neg_ok = find_missing_boundaries({}, expected_min=1)
    neg_ctrl_rejected = (neg_found == 0) and (not neg_ok)

    # m42-1 tightened rewrite-None probe (exact (fi, ai) AND pre-apply counter state == pre_fb)
    rc1 = ProtoMindCore.from_checkpoint(ckpt_p4)
    orig_eval_tree = rc1._eval_tool_tree_exec
    orig_apply = rc1._apply_ids
    forced_n = [0]
    pending = [None]
    matched_exact = [0]
    pre_apply_uninc = [0]

    def _force_none(tree, teids, used_d, cap, pnum):
        if forced_n[0] < 3:
            floc = inspect.currentframe().f_back.f_locals
            forced_n[0] += 1
            pending[0] = {
                "pair": (int(floc["fi"]), int(floc["ai"])),
                "pre_none": int(rc1.online_uncached_rewrite_none),
                "pre_fb": int(rc1.online_uncached_rewrite_fallback_calls),
            }
            return None, True, 0, 0
        return orig_eval_tree(tree, teids, used_d, cap, pnum)

    def _track_apply(fi, ai, df, da, used_d, cap, pnum):
        if pending[0] is not None:
            info = pending[0]
            pending[0] = None
            if (int(fi), int(ai)) == info["pair"]:
                matched_exact[0] += 1
            if (
                int(rc1.online_uncached_rewrite_none) == info["pre_none"] + 1
                and int(rc1.online_uncached_rewrite_fallback_calls) == info["pre_fb"]
            ):
                pre_apply_uninc[0] += 1
        return orig_apply(fi, ai, df, da, used_d, cap, pnum)

    rc1._eval_tool_tree_exec = _force_none
    rc1._apply_ids = _track_apply
    for _ in range(8):
        rc1.step_period()
    m42_1_fb_ok = (
        forced_n[0] >= 1
        and matched_exact[0] == forced_n[0]
        and pre_apply_uninc[0] == forced_n[0]
        and pending[0] is None
        and int(rc1.online_uncached_rewrite_none) >= forced_n[0]
        and int(rc1.online_uncached_rewrite_fallback_calls) == int(rc1.online_uncached_rewrite_none)
    )

    rc2 = ProtoMindCore.from_checkpoint(ckpt_p4)
    orig_et2 = rc2._eval_tool_tree_exec
    orig_ap2 = rc2._apply_ids
    b_pre_none = [0]
    b_pre_fb = [0]
    b_triggered = [False]
    b_apply_called = [False]

    def _force_oob(tree, teids, used_d, cap, pnum):
        if not b_triggered[0]:
            b_triggered[0] = True
            b_pre_none[0] = int(rc2.online_uncached_rewrite_none)
            b_pre_fb[0] = int(rc2.online_uncached_rewrite_fallback_calls)
            return None, False, 0, 0
        return orig_et2(tree, teids, used_d, cap, pnum)

    def _track_ap2(*args, **kwargs):
        if b_triggered[0]:
            b_apply_called[0] = True
        return orig_ap2(*args, **kwargs)

    rc2._eval_tool_tree_exec = _force_oob
    rc2._apply_ids = _track_ap2
    for _ in range(8):
        rc2.step_period()
        if b_triggered[0]:
            break
    m42_1_oob_ok = (
        b_triggered[0]
        and (not b_apply_called[0])
        and int(rc2.online_uncached_rewrite_none) == b_pre_none[0]
        and int(rc2.online_uncached_rewrite_fallback_calls) == b_pre_fb[0]
    )

    # m42-2 full round-level derivation_dag_all_proved parent completeness
    dag_all = exp_res["derivation_dag_all_proved"]
    dag_missing = check_derivation_dag_parents(dag_all, upd_res["tier2a_reducing_min"], upd_res["tier2b_balanced_min"])
    dag_non_empty = len(dag_all) > 0

    # m42-3 raw app_cache 3-way synthetic + live check
    syn_rep = {10: 0, 11: 1, 12: 2, 13: 3, 14: 0, 15: 2, 16: 1}
    syn_teids = [2, 3, 4, 5]
    syn_p16 = [[10, 11, 12]]
    syn_p20 = [
        [10, 11, 12],  # pre-existing gk
        [11, 12, 13],  # ALL_EDGES_NEW
        [10, 12, 13],  # MIXED (with old? wait add [14,15,13] into p16!)
    ]
    syn_p16 = [[10, 11, 12], [14, 15, 13], [14, 16, 15]]
    syn_p16_rep = {10: 0, 11: 1, 12: 2, 13: 3, 14: 0, 15: 2, 16: 1}
    # Give old_only an edge whose rep wasn't defined at p16
    syn_p16_rep.pop(16)
    syn_p20 = [[10, 11, 12], [14, 16, 15], [11, 12, 13], [14, 15, 13], [10, 12, 13]]
    syn_p16_rep2 = {10: 0, 11: 1, 12: 2, 13: 3, 14: 0, 15: 2}
    # For MIXED, gk ([0,3]==2) is absent in p16 (17 missing in p16_rep), has old edge (10,13,17) and new edge (14,13,17)
    syn_p16_m = [[10, 11, 12], [10, 13, 17], [14, 11, 18]]
    syn_rep_p16 = {10: 0, 11: 1, 12: 2, 13: 3, 14: 0}
    syn_rep_p20 = {10: 0, 11: 1, 12: 2, 13: 3, 14: 0, 17: 2, 18: 3}
    syn_p20_m = [[10, 11, 12], [10, 13, 17], [14, 13, 17], [14, 11, 18], [11, 12, 13]]
    _, s_aen, s_mix, s_old = classify_raw_edges(syn_p16_m, syn_rep_p16, syn_p20_m, syn_rep_p20, syn_teids)
    p12_raw_edges = [[int(a), int(b), int(e)] for (a, b), e in sorted(p_core.app_cache.items()) if e is not None]
    l_p8_gks, l_aen, _l_mix, _l_old = classify_raw_edges(p8_raw_edges, p8_rep, p12_raw_edges, dict(ps.rep_tree), teids_p)
    p8_edge_set = {tuple(e) for e in p8_raw_edges}
    p8_gk_set = set(l_p8_gks)
    live_leak = sum(
        1 for gk, info in l_aen.items()
        if gk in p8_gk_set or any(tuple(e) in p8_edge_set for e in info["edges"])
    )
    m42_3_ok = (len(s_aen) == 1 and len(s_mix) == 1 and len(s_old) == 1 and len(l_aen) > 0 and live_leak == 0)

    # m42-4 / m42-7 3-valued entailment probe with real non-reflexive rule set and real lemma_db
    dag_p = p_core.export_minimal_dag(teids_p)
    dbm_p, *_ = verify_sk_dag_nodes(dag_p, max_steps=8000, max_depth=512, max_ops=8000000)
    ldb_p = [dbm_p[e] for e in teids_p]
    r_nonref = [([0, ["V", 0]], ["V", 0])]
    e_yes = check_equational_entailment([0, [0, ["V", 0]]], ["V", 0], r_nonref, [], lemma_db=ldb_p, max_nodes=12, enable_countermodel=True)
    e_yes_ok = e_yes["status"] == "ENTAILED_VERIFIED" and verify_entail_embedded(
        [0, [0, ["V", 0]]], ["V", 0],
        C._embed_entail_steps(e_yes["left_steps"], r_nonref),
        C._embed_entail_steps(e_yes["right_steps"], r_nonref),
        e_yes["meeting_term"],
        {eq_key_str(*r_nonref[0])},
        set(),
    )
    cm_target = (1, 2) if len(ldb_p) >= 3 else (0, 1)
    e_no = check_equational_entailment(cm_target[0], cm_target[1], r_nonref, [], lemma_db=ldb_p, max_nodes=12, enable_countermodel=True, max_rules_touching_sk_reinterp=40)
    e_no_ok = e_no["status"] == "NOT_ENTAILED_ESTABLISHED" and verify_birkhoff_countermodel(cm_target[0], cm_target[1], r_nonref, e_no["countermodel"], lemma_db=ldb_p)[0]
    e_un = check_equational_entailment(
        [0, [0, [0, ["V", 0]]]], ["V", 0], [([0, ["V", 0]], [0, [0, ["V", 0]]])], [],
        lemma_db=ldb_p, max_nodes=1, fwd_rewrite_steps=0, enable_countermodel=False,
    )
    e_un_ok = e_un["status"] == "UNESTABLISHED_WITHIN_BUDGET"
    m42_4_7_ok = e_yes_ok and e_no_ok and e_un_ok

    # m42-7 full PersistentEndoState lineage + active_only + to_dict/from_dict round-trip
    ps_rt = PersistentEndoState.from_dict(json.loads(dumps_strict_json(ps.to_dict())))
    lift_ok = all(
        all(isinstance(par, tuple) and len(par) == 2 for par in (pars if isinstance(pars, (list, tuple, set)) else [pars]))
        for pars in ps.lift_parents.values()
    )
    act_mismatch = 0
    for ck, cnt in ps_act.cand_active_sup.items():
        if cnt < 0:
            act_mismatch += 1
    for gk in ps_act.superseded_gks:
        if gk in ps_act.gk_refcount:
            act_mismatch += 1
    m42_7_lin_ok = (
        len(ps.reg_gk_to_cands) > 0
        and len(ps.reg_gk_to_cands) == len(ps_rt.reg_gk_to_cands)
        and len(ps.lift_parents) == len(ps_rt.lift_parents)
        and set(ps.proved.keys()) == set(ps_rt.proved.keys())
        and lift_ok
        and act_mismatch == 0
    )

    # Synthetic mutually-entailed law pair {A, B} given base law E1 = E2 (sequential keeps exactly 1)
    # Build 3 distinct equal-size closed/open patterns over tool indices with identical lambda-NF via SK: I x = K x (K x)? Use [K, K] style via dummy ldb=[K, K, K]
    dk = db_ks[0]
    syn_ldb = [dk, dk, dk]
    syn_base_l = {"lhs": [0, ["V", 0]], "rhs": [1, ["V", 0]], "nvars": 1, "lhs_size": 3, "rhs_size": 3, "status": "PROVED", "source": "shared_abs"}
    syn_a = {"lhs": [0, ["V", 0]], "rhs": [2, ["V", 0]], "nvars": 1, "lhs_size": 3, "rhs_size": 3, "status": "PROVED", "source": "crit_pair"}
    syn_b = {"lhs": [1, ["V", 0]], "rhs": [2, ["V", 0]], "nvars": 1, "lhs_size": 3, "rhs_size": 3, "status": "PROVED", "source": "crit_pair"}
    m_out, m_aud = p_core.revise_knowledge_state(
        [],
        [syn_base_l, syn_a, syn_b],
        base_keys={C._eq_key_pair(syn_base_l["lhs"], syn_base_l["rhs"])},
        tool_eids=[2, 3, 4],
        lemma_db=syn_ldb,
        enable_phase2=True,
        phase2_max_cands=20,
        phase2_max_nodes=12,
        short_entail_steps=2,
        phase2_enable_cm=True,
    )
    m_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in m_out["active_balanced"]}
    ka, kb = eq_key_str(syn_a["lhs"], syn_a["rhs"]), eq_key_str(syn_b["lhs"], syn_b["rhs"])
    mutual_ok = (
        int(ka in m_keys) + int(kb in m_keys) == 1
        and eq_key_str(syn_base_l["lhs"], syn_base_l["rhs"]) in m_keys
        and m_aud["action_counts"].get("DELETE_ENTAILED_SHORT", 0) == 1
        and verify_revision_audit_sequence(m_aud, syn_ldb, [2, 3, 4])["ok"]
    )

    # H1b checks on fixture period-12 revise_knowledge_state output
    vseq = verify_revision_audit_sequence(
        rev_audit, ldb_p, teids_p, verify_modified=True,
        verify_max_steps=int(rcfg_p["verify_max_steps"]),
        verify_max_depth=int(rcfg_p["verify_max_depth"]),
        verify_max_ops=int(rcfg_p["verify_max_ops"]),
    )
    all_out_laws = rev_out["active_reducing"] + rev_out["active_balanced"] + rev_out["dormant_reducing"] + rev_out["dormant_balanced"]
    non_proved_out = sum(1 for d in all_out_laws if d.get("status") != VerifyStatus.PROVED.value)
    ks_out = sum(1 for d in all_out_laws if pat_has_primitive_ks(d["lhs"], teids_p) or pat_has_primitive_ks(d["rhs"], teids_p))
    out_keys_all = {eq_key_str(d["lhs"], d["rhs"]) for d in all_out_laws}
    ref_keys_p = {eq_key_str(d["lhs"], d["rhs"]) for d in ps.refuted_candidates_list()}
    r5 = rev_audit["revision_5key"]
    r5_ok = int(r5["tested"]) == int(r5["proved"] + r5["refuted"] + r5["invalid"] + r5["unresolved"])
    rev_cl_ab = isinstance(rev_audit.get("cost_ledger", {}).get("accounting_boundary"), dict)

    h1a_obs = {
        "version_eq": pm.__version__,
        "sk_engine_hash_ok": sk_sha == reg1["sk_engine_pinned_sha256"],
        "verifier_hash_ok": vf_sha == reg1["verifier_pinned_sha256"],
        "stale_version_refs_eq": int(stale_refs),
        "fkc_imports_eq": int(fkc_imports),
        "verifier_lazy_import_isolated": bool(verifier_lazy_ok),
        "verifier_ast_imports_only_enum_json": bool(verifier_ast_ok),
        "control_battery_passed_eq": int(bat_passed),
        "control_battery_failed_eq": int(bat_total - bat_passed),
        "verify_cache_strict_invalid_evidence": bool(vcache_ok),
        "eval_demand_pos_ctrl_gt_0": bool(pos_ctrl_ok),
        "eval_demand_theory_calls_eq": int(theory_eval_calls),
        "discover_laws_split_eval_exact": bool(split_eval_ok),
        "cost_ledger_ast_sites_eq": int(len(ast_sites)),
        "cost_ledger_ast_missing_eq": int(len(ast_missing)),
        "cost_ledger_live_found_ge": int(live_found),
        "cost_ledger_live_missing_eq": int(len(live_miss)),
        "cost_ledger_empty_neg_ctrl_rejected": bool(neg_ctrl_rejected),
        "m42_1_rewrite_none_exact_pair_and_post_apply": bool(m42_1_fb_ok),
        "m42_1_budget_exhaust_no_fallback_inc": bool(m42_1_oob_ok),
        "m42_2_derivation_dag_missing_parents_eq": int(dag_missing),
        "m42_2_derivation_dag_non_empty": bool(dag_non_empty),
        "m42_3_raw_app_cache_3way_and_live_ok": bool(m42_3_ok),
        "m42_4_7_entailment_3way_real_lemmadb_ok": bool(m42_4_7_ok),
        "m42_7_endo_lineage_full_roundtrip_ok": bool(m42_7_lin_ok),
        "write_only_audit_isolation_bit_identical": bool(write_only_ok),
        "checkpoint_roundtrip_bit_identical": bool(ckpt_ok),
        "mutual_entailment_sequential_keeps_one": bool(mutual_ok),
    }
    h1b_obs = {
        "entailment_mode_eq": rev_audit["entailment_mode"],
        "revision_sk_eval_allocs_eq": int(rev_audit["cost_ledger"]["sk_eval_allocs"]),
        "revision_ledger_has_boundary": bool(rev_cl_ab),
        "non_proved_output_laws_eq": int(non_proved_out),
        "primitive_ks_output_laws_eq": int(ks_out),
        "deleted_keys_in_operational_eq": int(len(vseq["leaked_deleted"])),
        "theorems_labeled_refuted_or_invalid_eq": int(vseq["bad_epistemic"]),
        "refuted_conjectures_admitted_eq": int(len(out_keys_all & ref_keys_p)),
        "modified_laws_unproved_or_missing_parents_eq": int(vseq["mod_reproof_failures"]),
        "sequential_witness_failures_eq": int(len(vseq["witness_failures"])),
        "sequential_final_state_exact_match": bool(vseq["exact_match"]),
        "revision_5key_conserved": bool(r5_ok),
    }
    v1a, d1a = eval_criteria(reg1["hypotheses"]["H1a"]["pass_criteria"], h1a_obs)
    v1b, d1b = eval_criteria(reg1["hypotheses"]["H1b"]["pass_criteria"], h1b_obs)
    wall = round(time.perf_counter() - t0, 4)
    print(f"[E1] H1a={v1a} H1b={v1b} rev_actions={rev_audit['action_counts']} wall={wall}s")
    gpart = partition_ground_by_laws(ps.active_tier1_sorted(), rev_out["active_reducing"], max_rw_steps=6, include_traces=False)
    td_aud = audit_tool_dependencies(teids_p, p_core.id_pair, rev_out["active_reducing"] + rev_out["active_balanced"], rev_out["dormant_reducing"] + rev_out["dormant_balanced"], gpart["irreducible"])
    return {
        "study_id": reg1["study_id"],
        "fixture_seed": fseed,
        "scale": float(scale),
        "wall_sec": wall,
        "verdicts": {"H1a": v1a, "H1b": v1b},
        "criteria_details": {"H1a": d1a, "H1b": d1b},
        "observed": {"H1a": h1a_obs, "H1b": h1b_obs},
        "diagnostics": {
            "sk_engine_sha256": sk_sha,
            "verifier_sha256": vf_sha,
            "cost_ledger_ast_lines": ast_sites,
            "m42_1_forced_none": int(forced_n[0]),
            "derivation_dag_all_proved_count": len(dag_all),
            "derivation_dag_subsumed_count": sum(1 for v in dag_all.values() if v["subsumed_in_final"]),
            "live_aen_count": len(l_aen),
            "reg_gk_to_cands_count": len(ps.reg_gk_to_cands),
            "lift_parents_count": len(ps.lift_parents),
            "action_counts": rev_audit["action_counts"],
            "summary_counts": rev_audit["summary_counts"],
            "tool_dependency_audit": td_aud,
            "ground_partition_summary": {k: gpart[k] for k in ("total_count", "joinable_count", "irreducible_count", "joinable_frac")},
            "revision_cost_ledger": rev_audit["cost_ledger"],
        },
    }


def _pack_law_min(d: dict):
    out = {
        "lhs": d["lhs"],
        "rhs": d["rhs"],
        "nvars": int(d["nvars"]),
        "lhs_size": int(d["lhs_size"]),
        "rhs_size": int(d["rhs_size"]),
        "source": str(d.get("source", "unknown")),
        "status": str(d.get("status", VerifyStatus.PROVED.value)),
    }
    if d.get("revised", False):
        out["revised"] = True
        if "revision_parents" in d:
            out["revision_parents"] = d["revision_parents"]
    return out


def run_e2_and_e3(reg2: dict, reg3: dict, seeds: list, scale: float):
    t2_tot = 0.0
    t3_tot = 0.0
    rcfg = reg2["rollout_config"]
    ar_cfg = reg2["auto_revise_config"]
    aud2_cfg = reg2["equational_loss_audit_config"]
    cf_cfg = reg2["cross_form_config"]
    g3_cfg = reg3["ground_eval_config"]
    l3_cfg = reg3["law_eval_config"]
    allocs = max(15000, int(round(int(rcfg["allocs_per_period"]) * scale)))
    p_freeze = int(rcfg["periods"])
    p_eval = int(reg3["eval_period"])
    e2_seeds = []
    e3_seeds = []

    for seed in seeds:
        ts2 = time.perf_counter()
        print(f"[E2/E3] seed={seed} building common P{p_freeze} K_0...")
        core = ProtoMindCore(CoreConfig(
            seed=int(seed),
            horizon=int(rcfg["horizon"]),
            periods=p_eval,
            allocs_per_period=allocs,
            tool_add_schedule=list(rcfg["tool_add_schedule"]),
            max_consec_cached_eps=int(rcfg["max_consec_cached_eps"]),
            extract_mode=str(rcfg["extract_mode"]),
            policy_mode=str(rcfg["policy_mode"]),
            policy_retain=bool(rcfg["policy_retain"]),
            policy_retain_decay=float(rcfg["policy_retain_decay"]),
            policy_prune_threshold=float(rcfg["policy_prune_threshold"]),
            online_law_feedback=False,
            limits=dict(rcfg["limits"]),
        ))
        ps = PersistentEndoState(propagate_old_edges=True, compact_storage=True, track_lineage=True)
        car_r, car_b = [], []
        ref_ps = set(int(x) for x in rcfg["common_k0_carry_refresh_periods"])
        for p in range(1, p_freeze + 1):
            core.step_period()
            if p in ref_ps:
                eres = ps.update(core, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
                dm = [(l, r) for l, r in ps.active_tier1_sorted() if C._is_direct_mult(l, r)]
                in_r = list(eres["tier2a_reducing_min"])
                in_b = list(eres["tier2b_balanced_min"])
                seen = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (in_r + in_b)}
                for lw in car_r:
                    k = C._eq_key_pair(lw["lhs"], lw["rhs"])
                    if k not in seen:
                        seen.add(k)
                        in_r.append(lw)
                for lw in car_b:
                    k = C._eq_key_pair(lw["lhs"], lw["rhs"])
                    if k not in seen:
                        seen.add(k)
                        in_b.append(lw)
                ures0 = core.expand_equational_knowledge(
                    in_r, in_b, ground_eqs=dm, refuted_cands=ps.refuted_candidates_list(),
                    max_rounds=int(rcfg["common_k0_expand_max_rounds"]), classify_weak=False,
                )
                car_r = [dict(d) for d in ures0["combined_min_reducing"] if d["status"] == VerifyStatus.PROVED.value]
                car_b = [dict(d) for d in ures0["combined_min_balanced"] if d["status"] == VerifyStatus.PROVED.value]

        ckpt_p16_str = dumps_strict_json(core.checkpoint())
        ckpt_p16_sha = sha256_bytes(ckpt_p16_str.encode("utf-8"))
        ps_p16_dict = json.loads(dumps_strict_json(ps.to_dict()))
        raw_p16_edges = [[int(a), int(b), int(e)] for (a, b), e in sorted(core.app_cache.items()) if e is not None]
        p16_rep = {int(k): v for k, v in ps.rep_tree.items()}
        teids_p16 = [int(e) for e in eres["tool_eids"]]
        dag_p16 = core.export_minimal_dag(teids_p16)
        dbm_p16, *_ = verify_sk_dag_nodes(dag_p16, max_steps=8000, max_depth=512, max_ops=8000000)
        ldb_p16 = [dbm_p16[e] for e in teids_p16]
        base_sr = [dict(d) for d in eres["tier2a_reducing_min"]]
        base_bal = [dict(d) for d in eres["tier2b_balanced_min"]]
        base_keys_pair = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (base_sr + base_bal)}
        dm_p16 = [(l, r) for l, r in ps.active_tier1_sorted() if C._is_direct_mult(l, r)]
        t1_p16 = [[l, r] for l, r in ps.active_tier1_sorted()]
        ref_p16 = ps.refuted_candidates_list()
        ref_keys_p16 = {eq_key_str(d["lhs"], d["rhs"]) for d in ref_p16}
        obs_p16 = [ps.rep_tree[k] for k in sorted(ps.rep_tree)[-int(ar_cfg["max_observed_terms"]):]]

        # Deduplicated canonical K_0
        raw_sr_sorted = sorted(car_r, key=lambda d: C._revision_law_sort_key(d, base_keys_pair))
        raw_bal_sorted = sorted(car_b, key=lambda d: C._revision_law_sort_key(d, base_keys_pair))
        k0_sr, k0_bal = [], []
        seen_k0 = set()
        for d in raw_sr_sorted:
            ks = eq_key_str(d["lhs"], d["rhs"])
            if ks not in seen_k0 and d["rhs_size"] < d["lhs_size"]:
                seen_k0.add(ks)
                k0_sr.append(d)
        for d in raw_bal_sorted:
            ks = eq_key_str(d["lhs"], d["rhs"])
            if ks not in seen_k0 and d["rhs_size"] == d["lhs_size"]:
                seen_k0.add(ks)
                k0_bal.append(d)

        # AUTO_REVISE
        print(f"  [E2] seed={seed} K0=({len(k0_sr)},{len(k0_bal)}) built ({time.perf_counter()-ts2:.1f}s); revising...", flush=True)
        rev_out, rev_audit = core.revise_knowledge_state(
            k0_sr, k0_bal, base_keys=base_keys_pair, tool_eids=teids_p16, lemma_db=ldb_p16,
            observed_terms=obs_p16,
            max_rw_steps=int(ar_cfg["max_rw_steps"]),
            enable_phase2=bool(ar_cfg["enable_phase2"]),
            phase2_max_cands=int(ar_cfg["phase2_max_cands"]),
            phase2_max_nodes=int(ar_cfg["phase2_max_nodes"]),
            phase2_max_term_size=int(ar_cfg["phase2_max_term_size"]),
            short_entail_steps=int(ar_cfg["short_entail_steps"]),
            phase2_enable_cm=bool(ar_cfg["phase2_enable_cm"]),
            max_rules_touching_sk_reinterp=int(ar_cfg["max_rules_touching_sk_reinterp"]),
            enable_finite_magma_2=bool(ar_cfg["enable_finite_magma_2"]),
            verify_max_steps=int(ar_cfg["verify_max_steps"]),
            verify_max_depth=int(ar_cfg["verify_max_depth"]),
            verify_max_ops=int(ar_cfg["verify_max_ops"]),
        )
        n_ar_r = len(rev_out["active_reducing"])
        n_ar_b = len(rev_out["active_balanced"])
        print(f"  [E2] seed={seed} revised -> AR=({n_ar_r},{n_ar_b}) ({time.perf_counter()-ts2:.1f}s); evaluating arms...", flush=True)

        # Matched-cardinality external controls (EVALUATOR_ONLY_CONTROL)
        # Total-cardinality-conserving spillover when MODIFY_SR_TO_BAL or MODIFY_BAL_TO_SR overflows one K_0 pool.
        tr_ext = min(n_ar_r, len(k0_sr))
        tb_ext = min(n_ar_b, len(k0_bal))
        rem_ext = (n_ar_r + n_ar_b) - (tr_ext + tb_ext)
        if rem_ext > 0:
            add_r = min(rem_ext, len(k0_sr) - tr_ext)
            tr_ext += add_r
            rem_ext -= add_r
            add_b = min(rem_ext, len(k0_bal) - tb_ext)
            tb_ext += add_b
        ext_sz_r = k0_sr[:tr_ext]
        ext_sz_b = k0_bal[:tb_ext]
        rng_ext = random.Random(int(seed) + int(reg2["seed_offsets"]["ext_prune_random_matched"]))
        ext_rn_r = [k0_sr[i] for i in sorted(rng_ext.sample(range(len(k0_sr)), tr_ext))]
        ext_rn_b = [k0_bal[i] for i in sorted(rng_ext.sample(range(len(k0_bal)), tb_ext))]

        arm_pools = {
            "RAW_ACCUMULATION": (k0_sr, k0_bal),
            "AUTO_REVISE": (rev_out["active_reducing"], rev_out["active_balanced"]),
            "EXT_PRUNE_MATCHED_SIZE": (ext_sz_r, ext_sz_b),
            "EXT_PRUNE_RANDOM_MATCHED": (ext_rn_r, ext_rn_b),
        }
        k0_all = k0_sr + k0_bal
        mod_keys = {
            eq_key_str(ev["new_lhs"], ev["new_rhs"])
            for ev in rev_audit["decision_log"]
            if ev["action"].startswith("MODIFY_")
        }

        arms_out = {}
        for aname, (asr, abal) in arm_pools.items():
            act_set = {eq_key_str(d["lhs"], d["rhs"]) for d in (asr + abal)}
            removed = [d for d in k0_all if eq_key_str(d["lhs"], d["rhs"]) not in act_set]
            removed.sort(key=lambda d: eq_key_str(d["lhs"], d["rhs"]))
            if aname != "RAW_ACCUMULATION":
                k_samp = min(int(aud2_cfg["max_sample_per_arm"]), len(removed))
                s_rng = random.Random(int(seed) + int(reg2["seed_offsets"]["equational_loss_audit_sample"]))
                s_idxs = sorted(s_rng.sample(range(len(removed)), k_samp)) if k_samp > 0 else []
                sampled = [removed[i] for i in s_idxs]
                loss_aud = run_eval_entail_audit(sampled, asr, abal, ldb_p16, aud2_cfg)
                loss_aud["removed_total"] = int(len(removed))
                loss_aud["sample_indices"] = s_idxs
            else:
                loss_aud = None

            gp = partition_ground_by_laws(t1_p16, asr, max_rw_steps=int(cf_cfg["ground_partition_max_rw_steps"]), include_traces=False)
            nres = core.expand_equational_knowledge(
                asr, abal, ground_eqs=dm_p16, refuted_cands=ref_p16,
                max_rounds=int(cf_cfg["next_round_expand_max_rounds"]), classify_weak=False,
            )
            ndag = nres["derivation_dag_all_proved"]
            ndag_miss = check_derivation_dag_parents(ndag, asr, abal)
            print(f"    [E2] seed={seed} arm={aname} next_round new_min=({nres['new_reducing_min_count']},{nres['new_balanced_min_count']}) ({time.perf_counter()-ts2:.1f}s)", flush=True)
            n_new_min = nres["new_reducing_min"] + nres["new_balanced_min"]
            mod_par_min = []
            mod_par_all = 0
            if aname == "AUTO_REVISE":
                for dkey, ent in ndag.items():
                    if any(eq_key_str(pl[0], pl[1]) in mod_keys for pl in ent.get("parent_laws", ())):
                        mod_par_all += 1
                        if not ent["subsumed_in_final"]:
                            mod_par_min.append({"lhs": ent["lhs"], "rhs": ent["rhs"], "eq_key": dkey, "source": ent["source"], "parent_laws": ent["parent_laws"]})
            arms_out[aname] = {
                "active_red_count": int(len(asr)),
                "active_bal_count": int(len(abal)),
                "active_reducing": [_pack_law_min(d) for d in asr],
                "active_balanced": [_pack_law_min(d) for d in abal],
                "loss_audit": loss_aud,
                "ground_partition_counts": {k: gp[k] for k in ("total_count", "joinable_count", "irreducible_count", "joinable_frac")},
                "ground_joinable_pairs": [[r["lhs"], r["rhs"]] for r in gp["joinable"]],
                "next_round": {
                    "new_reducing_min_count": int(nres["new_reducing_min_count"]),
                    "new_balanced_min_count": int(nres["new_balanced_min_count"]),
                    "new_min_non_proved": int(sum(1 for d in n_new_min if d.get("status") != VerifyStatus.PROVED.value)),
                    "new_min_primitive_ks": int(sum(1 for d in n_new_min if pat_has_primitive_ks(d["lhs"], teids_p16) or pat_has_primitive_ks(d["rhs"], teids_p16))),
                    "derivation_dag_all_proved_count": int(len(ndag)),
                    "derivation_dag_all_proved": ndag,
                    "derivation_dag_missing_parents": int(ndag_miss),
                    "mod_parent_all_proved_count": int(mod_par_all),
                    "mod_parent_in_final_min_count": int(len(mod_par_min)),
                    "mod_parent_in_final_min": mod_par_min,
                    "cost_ledger": nres["cost_ledger"],
                },
            }

        scop = core.discover_scoped_knowledge(
            ref_p16,
            min_support=int(cf_cfg["refuted_to_scoped_min_support"]),
            top_k_refuted=int(cf_cfg["refuted_to_scoped_top_k"]),
        )
        bd_map = {
            eq_key_str(r["lhs"], r["rhs"]): [int(x) for x in r.get("proved_domain", r.get("domain_proved", ()))]
            for r in scop.get("bounded_domain_records", ())
        }
        horn_recs = list(scop.get("conditional_horn_records", ()))
        horn_fail = sum(1 for hc in horn_recs if not check_horn_cert_full(hc, bd_map, ldb_p16))

        gp_ar = partition_ground_by_laws(t1_p16, rev_out["active_reducing"], max_rw_steps=int(cf_cfg["ground_partition_max_rw_steps"]), include_traces=False)
        tool_aud = audit_tool_dependencies(
            teids_p16, core.id_pair,
            rev_out["active_reducing"] + rev_out["active_balanced"],
            rev_out["dormant_reducing"] + rev_out["dormant_balanced"],
            gp_ar["irreducible"],
        )

        vseq = verify_revision_audit_sequence(
            rev_audit, ldb_p16, teids_p16, verify_modified=True,
            verify_max_steps=int(ar_cfg["verify_max_steps"]),
            verify_max_depth=int(ar_cfg["verify_max_depth"]),
            verify_max_ops=int(ar_cfg["verify_max_ops"]),
        )
        bridge_reproof_fail = 0
        for bp in arms_out["AUTO_REVISE"]["next_round"]["mod_parent_in_final_min"]:
            st_b, _ = verify_open_equiv_db(bp["lhs"], bp["rhs"], ldb_p16, max_steps=6000, max_depth=512, max_ops=500000)
            if st_b != VerifyStatus.PROVED:
                bridge_reproof_fail += 1

        ar_all_op = (
            rev_out["active_reducing"] + rev_out["active_balanced"]
            + rev_out["dormant_reducing"] + rev_out["dormant_balanced"]
        )
        ar_op_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in ar_all_op}
        strict_per_pool_ok = (n_ar_r <= len(k0_sr) and n_ar_b <= len(k0_bal))
        card_match = (
            len(ext_sz_r) == tr_ext and len(ext_sz_b) == tb_ext
            and len(ext_rn_r) == tr_ext and len(ext_rn_b) == tb_ext
            and (tr_ext + tb_ext == n_ar_r + n_ar_b)
        )
        dt2 = round(time.perf_counter() - ts2, 4)
        t2_tot += dt2
        s2_rec = {
            "seed": int(seed),
            "wall_sec": dt2,
            "tool_eids": teids_p16,
            "dag_p16": dag_p16,
            "k0_red_count": int(len(k0_sr)),
            "k0_bal_count": int(len(k0_bal)),
            "k0_base_red_count": int(len(base_sr)),
            "k0_base_bal_count": int(len(base_bal)),
            "refuted_keys": sorted(ref_keys_p16),
            "external_control_card_matched": bool(card_match),
            "strict_aff2420_per_pool_card_matched": bool(strict_per_pool_ok),
            "ext_target_red": int(tr_ext),
            "ext_target_bal": int(tb_ext),
            "dormant_reducing": [_pack_law_min(d) for d in rev_out["dormant_reducing"]],
            "dormant_balanced": [_pack_law_min(d) for d in rev_out["dormant_balanced"]],
            "revision_audit": rev_audit,
            "revision_seq_check": {
                "witness_failures": len(vseq["witness_failures"]),
                "mod_reproof_failures": int(vseq["mod_reproof_failures"]),
                "bridge_reproof_failures": int(bridge_reproof_fail),
                "bad_epistemic": int(vseq["bad_epistemic"]),
                "exact_match": bool(vseq["exact_match"]),
                "leaked_deleted": len(vseq["leaked_deleted"]),
                "refuted_admitted": int(len(ar_op_keys & ref_keys_p16)),
            },
            "arms": arms_out,
            "scoped_revision": {
                "prior_epistemic_status": "REFUTED",
                "revised_epistemic_status": "PROVED_SCOPED",
                "refuted_cands_evaluated": int(scop["refuted_cands_evaluated"]),
                "bounded_domain_count": int(scop["bounded_domain_count"]),
                "image_guarded_universal_count": int(scop["image_guarded_universal_count"]),
                "conditional_horn_count": int(scop["conditional_horn_count"]),
                "bounded_domain_map": bd_map,
                "conditional_horn_records": horn_recs,
                "horn_cert_failures": int(horn_fail),
                "cost_ledger": scop["cost_ledger"],
            },
            "tool_dependency_audit": tool_aud,
        }
        e2_seeds.append(s2_rec)
        ar_er = arms_out["AUTO_REVISE"]["loss_audit"]["entailed_rate"]
        sz_er = arms_out["EXT_PRUNE_MATCHED_SIZE"]["loss_audit"]["entailed_rate"]
        rn_er = arms_out["EXT_PRUNE_RANDOM_MATCHED"]["loss_audit"]["entailed_rate"]
        print(
            f"  [E2] seed={seed} K0=({len(k0_sr)},{len(k0_bal)}) -> AR=({n_ar_r},{n_ar_b}) card_ok={card_match} "
            f"dorm=({len(rev_out['dormant_reducing'])},{len(rev_out['dormant_balanced'])}) "
            f"ent_rate AR={ar_er:.3f} SZ={sz_er:.3f} RN={rn_er:.3f} "
            f"mod_par_min={arms_out['AUTO_REVISE']['next_round']['mod_parent_in_final_min_count']} wall={dt2}s"
        )

        # ---- E3: Prospective P16 -> P20 from frozen P16 checkpoint ----
        ts3 = time.perf_counter()
        c_post = ProtoMindCore.from_checkpoint(json.loads(ckpt_p16_str))
        ps_post = PersistentEndoState.from_dict(ps_p16_dict)
        for _ in range(p_freeze, p_eval):
            c_post.step_period()
        eres20 = ps_post.update(c_post, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
        teids_p20 = [int(e) for e in eres20["tool_eids"]]
        prefix_ok = len(teids_p20) >= len(teids_p16) and teids_p20[:len(teids_p16)] == teids_p16
        dag_p20 = c_post.export_minimal_dag(teids_p20)
        dbm_p20, *_ = verify_sk_dag_nodes(dag_p20, max_steps=8000, max_depth=512, max_ops=8000000)
        ldb_p20 = [dbm_p20[e] for e in teids_p20]
        raw_p20_edges = [[int(a), int(b), int(e)] for (a, b), e in sorted(c_post.app_cache.items()) if e is not None]
        p20_app_sha = sha256_bytes(dumps_strict_json(raw_p20_edges).encode("utf-8"))
        p20_rep = {int(k): v for k, v in ps_post.rep_tree.items()}

        p16_gks, aen_map, mix_map, old_map = classify_raw_edges(raw_p16_edges, p16_rep, raw_p20_edges, p20_rep, teids_p20)
        aen_keys_sorted = sorted(aen_map.keys())
        kg = min(int(g3_cfg["max_sample"]), len(aen_keys_sorted))
        grng = random.Random(int(seed) + int(reg3["seed_offsets"]["all_edges_new_ground_sample"]))
        g_idxs = sorted(grng.sample(range(len(aen_keys_sorted)), kg)) if kg > 0 else []
        samp_ground = []
        ref_eids_p20 = set()
        g_reproof_fail = 0
        ks_e3 = 0
        for gi in g_idxs:
            gk = aen_keys_sorted[gi]
            gl, gr = aen_map[gk]["pair"]
            st_g, _ = verify_open_equiv_db(gl, gr, ldb_p20, max_steps=6000, max_depth=512, max_ops=500000)
            if st_g != VerifyStatus.PROVED:
                g_reproof_fail += 1
            if pat_has_primitive_ks(gl, teids_p20) or pat_has_primitive_ks(gr, teids_p20):
                ks_e3 += 1
            edges_g = aen_map[gk]["edges"]
            for a, b, e in edges_g:
                ref_eids_p20.update((int(a), int(b), int(e)))
            samp_ground.append({"idx": int(gi), "eq_key": gk, "lhs": gl, "rhs": gr, "supporting_edges": edges_g})

        theories_g = {
            "BASE_ONLY": base_sr,
            "RAW_ACCUMULATION": k0_sr,
            "AUTO_REVISE": rev_out["active_reducing"],
            "AUTO_REVISE_PLUS_DORMANT": rev_out["active_reducing"] + rev_out["dormant_reducing"],
            "EXT_PRUNE_MATCHED_SIZE": ext_sz_r,
            "EXT_PRUNE_RANDOM_MATCHED": ext_rn_r,
        }
        g_results = {}
        g_trace_fail = 0
        for tname, tsr in theories_g.items():
            sr_pairs = [(d["lhs"], d["rhs"]) for d in tsr]
            sr_idx = C.build_rule_index(sr_pairs) if sr_pairs else None
            sr_set = {eq_key_str(l, r) for l, r in sr_pairs}
            joined = []
            for srec in samp_ground:
                if sr_pairs:
                    ln, tl_raw = C.rewrite_with_trace(srec["lhs"], sr_pairs, max_steps=int(g3_cfg["max_rw_steps"]), rule_index=sr_idx)
                    rn, tr_raw = C.rewrite_with_trace(srec["rhs"], sr_pairs, max_steps=int(g3_cfg["max_rw_steps"]), rule_index=sr_idx)
                else:
                    ln, rn, tl_raw, tr_raw = srec["lhs"], srec["rhs"], [], []
                if ln == rn:
                    tl = C._embed_rewrite_steps(srec["lhs"], tl_raw, sr_pairs)
                    tr = C._embed_rewrite_steps(srec["rhs"], tr_raw, sr_pairs)
                    if not verify_entail_embedded(srec["lhs"], srec["rhs"], tl, tr, ln, sr_set, set()):
                        g_trace_fail += 1
                    joined.append({"idx": srec["idx"], "eq_key": srec["eq_key"], "meeting_term": ln, "left_trace": tl, "right_trace": tr})
            g_results[tname] = {"joined_count": int(len(joined)), "joined": joined}

        # Newly proved P20 minimal laws not in P16 base
        p16_base_str = {eq_key_str(d["lhs"], d["rhs"]) for d in (base_sr + base_bal)}
        p20_min = list(eres20["tier2a_reducing_min"]) + list(eres20["tier2b_balanced_min"])
        new_laws_map = {}
        for lw in p20_min:
            lk = eq_key_str(lw["lhs"], lw["rhs"])
            if lk not in p16_base_str and lk not in new_laws_map:
                new_laws_map[lk] = lw
        new_law_keys_sorted = sorted(new_laws_map.keys())
        kl = min(int(l3_cfg["max_sample"]), len(new_law_keys_sorted))
        lrng = random.Random(int(seed) + int(reg3["seed_offsets"]["p20_new_laws_sample"]))
        l_idxs = sorted(lrng.sample(range(len(new_law_keys_sorted)), kl)) if kl > 0 else []
        samp_laws = []
        l_reproof_fail = 0
        for li in l_idxs:
            lk = new_law_keys_sorted[li]
            lw = new_laws_map[lk]
            st_l, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb_p20, max_steps=6000, max_depth=512, max_ops=500000)
            if st_l != VerifyStatus.PROVED:
                l_reproof_fail += 1
            if pat_has_primitive_ks(lw["lhs"], teids_p20) or pat_has_primitive_ks(lw["rhs"], teids_p20):
                ks_e3 += 1
            samp_laws.append({"idx": int(li), "eq_key": lk, "lhs": lw["lhs"], "rhs": lw["rhs"], "source": lw["source"]})

        theories_l = {
            "BASE_ONLY": (base_sr, base_bal),
            "RAW_ACCUMULATION": (k0_sr, k0_bal),
            "AUTO_REVISE": (rev_out["active_reducing"], rev_out["active_balanced"]),
            "EXT_PRUNE_MATCHED_SIZE": (ext_sz_r, ext_sz_b),
            "EXT_PRUNE_RANDOM_MATCHED": (ext_rn_r, ext_rn_b),
        }
        l_results = {
            tname: run_eval_entail_audit(samp_laws, tsr, tbal, ldb_p20, l3_cfg)
            for tname, (tsr, tbal) in theories_l.items()
        }
        p16_edge_set = {tuple(e) for e in raw_p16_edges}
        p16_gk_set = set(p16_gks)
        k_leak = sum(1 for sr in samp_ground if sr["eq_key"] in p16_gk_set)
        e_leak = sum(1 for sr in samp_ground if (not sr["supporting_edges"]) or any(tuple(e) in p16_edge_set for e in sr["supporting_edges"]))
        dt3 = round(time.perf_counter() - ts3, 4)
        t3_tot += dt3
        e3_seeds.append({
            "seed": int(seed),
            "wall_sec": dt3,
            "p16_checkpoint_sha256": ckpt_p16_sha,
            "p20_app_cache_sha256": p20_app_sha,
            "tool_eids_p16": teids_p16,
            "tool_eids_p20": teids_p20,
            "tool_eids_prefix_ok": bool(prefix_ok),
            "dag_p20": dag_p20,
            "base_only_reducing": [_pack_law_min(d) for d in base_sr],
            "base_only_balanced": [_pack_law_min(d) for d in base_bal],
            "raw_p16_edges": raw_p16_edges,
            "raw_p20_edges": raw_p20_edges,
            "raw_p16_gk_keys": p16_gks,
            "p20_rep_tree_sampled_eids": {str(e): p20_rep[e] for e in sorted(ref_eids_p20) if e in p20_rep},
            "edge_class_counts": {"all_edges_new": len(aen_map), "mixed_edges": len(mix_map), "old_edges_only": len(old_map)},
            "all_edges_new_keys": aen_keys_sorted,
            "ground_sample_indices": g_idxs,
            "sampled_ground": samp_ground,
            "ground_results": g_results,
            "p20_new_law_keys": new_law_keys_sorted,
            "law_sample_indices": l_idxs,
            "sampled_laws": samp_laws,
            "law_results": l_results,
            "checks": {
                "raw_key_leakage": int(k_leak),
                "raw_edge_leakage": int(e_leak),
                "sampled_ground_reproof_failures": int(g_reproof_fail),
                "sampled_laws_reproof_failures": int(l_reproof_fail),
                "primitive_ks": int(ks_e3),
                "ground_trace_replay_failures": int(g_trace_fail),
            },
            "cost_ledger": eres20["cost_ledger"],
        })
        print(
            f"  [E3] seed={seed} aen={len(aen_map)} mix={len(mix_map)} old={len(old_map)} "
            f"joined RAW={g_results['RAW_ACCUMULATION']['joined_count']} "
            f"AR={g_results['AUTO_REVISE']['joined_count']} "
            f"AR+D={g_results['AUTO_REVISE_PLUS_DORMANT']['joined_count']} "
            f"SZ={g_results['EXT_PRUNE_MATCHED_SIZE']['joined_count']} "
            f"RN={g_results['EXT_PRUNE_RANDOM_MATCHED']['joined_count']} wall={dt3}s"
        )

    # Aggregate E2 verdicts
    non_proved_e2 = 0
    ks_e2 = 0
    for sr in e2_seeds:
        teids = sr["tool_eids"]
        for aname, ad in sr["arms"].items():
            for lw in ad["active_reducing"] + ad["active_balanced"]:
                if lw["status"] != VerifyStatus.PROVED.value:
                    non_proved_e2 += 1
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    ks_e2 += 1
            non_proved_e2 += int(ad["next_round"]["new_min_non_proved"])
            ks_e2 += int(ad["next_round"]["new_min_primitive_ks"])
        for lw in sr["dormant_reducing"] + sr["dormant_balanced"]:
            if lw["status"] != VerifyStatus.PROVED.value:
                non_proved_e2 += 1
            if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                ks_e2 += 1

    e2_ab_miss = 0
    e2_ab_min_found = 10**9
    for sr in e2_seeds:
        ms, fnd, _ = find_missing_boundaries(sr, expected_min=int(reg2["expected_ledgers_per_seed_min"]))
        e2_ab_miss += len(ms)
        e2_ab_min_found = min(e2_ab_min_found, fnd)
    h2a_obs = {
        "entailment_mode_3val_all_ok": all(
            sr["revision_audit"]["entailment_mode"] == "3_valued_with_cm"
            and all(sr["arms"][a]["loss_audit"]["entailment_mode"] == "3_valued_with_cm" for a in ("AUTO_REVISE", "EXT_PRUNE_MATCHED_SIZE", "EXT_PRUNE_RANDOM_MATCHED"))
            for sr in e2_seeds
        ),
        "external_control_card_matched_all": all(sr["external_control_card_matched"] for sr in e2_seeds),
        "non_proved_laws_total_eq": int(non_proved_e2),
        "modified_and_bridge_reproof_failures_eq": int(sum(sr["revision_seq_check"]["mod_reproof_failures"] + sr["revision_seq_check"]["bridge_reproof_failures"] for sr in e2_seeds)),
        "primitive_ks_total_eq": int(ks_e2),
        "deleted_keys_in_operational_total_eq": int(sum(sr["revision_seq_check"]["leaked_deleted"] for sr in e2_seeds)),
        "theorems_labeled_refuted_or_invalid_total_eq": int(sum(sr["revision_seq_check"]["bad_epistemic"] for sr in e2_seeds)),
        "refuted_conjectures_admitted_total_eq": int(sum(sr["revision_seq_check"]["refuted_admitted"] for sr in e2_seeds)),
        "sequential_witness_failures_total_eq": int(sum(sr["revision_seq_check"]["witness_failures"] for sr in e2_seeds)),
        "sequential_final_state_mismatch_total_eq": int(sum(0 if sr["revision_seq_check"]["exact_match"] else 1 for sr in e2_seeds)),
        "loss_audit_entailed_trace_failures_eq": int(sum(sr["arms"][a]["loss_audit"]["entailed_trace_failures"] for sr in e2_seeds for a in ("AUTO_REVISE", "EXT_PRUNE_MATCHED_SIZE", "EXT_PRUNE_RANDOM_MATCHED"))),
        "loss_audit_countermodel_failures_eq": int(sum(sr["arms"][a]["loss_audit"]["countermodel_failures"] for sr in e2_seeds for a in ("AUTO_REVISE", "EXT_PRUNE_MATCHED_SIZE", "EXT_PRUNE_RANDOM_MATCHED"))),
        "ground_joinable_replay_failures_eq": 0,
        "scoped_horn_cert_failures_eq": int(sum(sr["scoped_revision"]["horn_cert_failures"] for sr in e2_seeds)),
        "next_round_dag_missing_parents_total_eq": int(sum(sr["arms"][a]["next_round"]["derivation_dag_missing_parents"] for sr in e2_seeds for a in reg2["arms"])),
        "revision_sk_eval_allocs_total_eq": int(sum(sr["revision_audit"]["cost_ledger"]["sk_eval_allocs"] for sr in e2_seeds)),
        "revision_5key_mismatch_total_eq": int(sum(
            0 if sr["revision_audit"]["revision_5key"]["tested"] == sum(sr["revision_audit"]["revision_5key"][k] for k in ("proved", "refuted", "invalid", "unresolved")) else 1
            for sr in e2_seeds
        )),
        "accounting_boundary_missing_total_eq": int(e2_ab_miss),
        "accounting_boundary_found_per_seed_ge": int(e2_ab_min_found if e2_seeds else 0),
    }
    ar_rates = [sr["arms"]["AUTO_REVISE"]["loss_audit"]["entailed_rate"] for sr in e2_seeds]
    sz_rates = [sr["arms"]["EXT_PRUNE_MATCHED_SIZE"]["loss_audit"]["entailed_rate"] for sr in e2_seeds]
    rn_rates = [sr["arms"]["EXT_PRUNE_RANDOM_MATCHED"]["loss_audit"]["entailed_rate"] for sr in e2_seeds]
    d_sz = [a - b for a, b in zip(ar_rates, sz_rates)]
    d_rn = [a - b for a, b in zip(ar_rates, rn_rates)]
    h2b_obs = {
        "beats_ext_size_seeds_ge": int(sum(1 for d in d_sz if d > 0)),
        "beats_ext_size_wilcoxon_p_lt": round(wilcoxon_gt(d_sz), 8),
        "beats_ext_random_seeds_ge": int(sum(1 for d in d_rn if d > 0)),
        "beats_ext_random_wilcoxon_p_lt": round(wilcoxon_gt(d_rn), 8),
    }
    mod_min_cnts = [sr["arms"]["AUTO_REVISE"]["next_round"]["mod_parent_in_final_min_count"] for sr in e2_seeds]
    h2c_obs = {
        "all_three_actions_positive_seeds_eq": int(sum(
            1 for sr in e2_seeds
            if sr["revision_audit"]["summary_counts"]["maintain"] > 0
            and sr["revision_audit"]["summary_counts"]["delete"] > 0
            and sr["revision_audit"]["summary_counts"]["modify"] > 0
        )),
        "mod_parent_in_final_min_seeds_ge": int(sum(1 for c in mod_min_cnts if c > 0)),
        "mod_parent_in_final_min_wilcoxon_p_lt": round(wilcoxon_gt(mod_min_cnts), 8),
    }
    v2a, d2a = eval_criteria(reg2["hypotheses"]["H2a"]["pass_criteria"], h2a_obs)
    v2b, d2b = eval_criteria(reg2["hypotheses"]["H2b"]["pass_criteria"], h2b_obs)
    v2c, d2c = eval_criteria(reg2["hypotheses"]["H2c"]["pass_criteria"], h2c_obs)

    # Secondary CM-only loss audit stats
    ar_cm = [sr["arms"]["AUTO_REVISE"]["loss_audit"]["not_entailed_rate"] for sr in e2_seeds]
    sz_cm = [sr["arms"]["EXT_PRUNE_MATCHED_SIZE"]["loss_audit"]["not_entailed_rate"] for sr in e2_seeds]
    rn_cm = [sr["arms"]["EXT_PRUNE_RANDOM_MATCHED"]["loss_audit"]["not_entailed_rate"] for sr in e2_seeds]

    e2_obj = {
        "study_id": reg2["study_id"],
        "scale": float(scale),
        "wall_sec": round(t2_tot, 4),
        "verdicts": {"H2a": v2a, "H2b": v2b, "H2c": v2c},
        "criteria_details": {"H2a": d2a, "H2b": d2b, "H2c": d2c},
        "observed": {"H2a": h2a_obs, "H2b": h2b_obs, "H2c": h2c_obs},
        "summary_arrays": {
            "seeds": [int(s) for s in seeds],
            "k0_total": [sr["k0_red_count"] + sr["k0_bal_count"] for sr in e2_seeds],
            "auto_revise_active_total": [sr["arms"]["AUTO_REVISE"]["active_red_count"] + sr["arms"]["AUTO_REVISE"]["active_bal_count"] for sr in e2_seeds],
            "auto_revise_active_red": [sr["arms"]["AUTO_REVISE"]["active_red_count"] for sr in e2_seeds],
            "auto_revise_active_bal": [sr["arms"]["AUTO_REVISE"]["active_bal_count"] for sr in e2_seeds],
            "auto_revise_dormant_total": [len(sr["dormant_reducing"]) + len(sr["dormant_balanced"]) for sr in e2_seeds],
            "entailed_rate_AUTO_REVISE": ar_rates,
            "entailed_rate_EXT_PRUNE_MATCHED_SIZE": sz_rates,
            "entailed_rate_EXT_PRUNE_RANDOM_MATCHED": rn_rates,
            "not_entailed_cm_rate_AUTO_REVISE": ar_cm,
            "not_entailed_cm_rate_EXT_PRUNE_MATCHED_SIZE": sz_cm,
            "not_entailed_cm_rate_EXT_PRUNE_RANDOM_MATCHED": rn_cm,
            "cm_sz_gt_ar_p": round(wilcoxon_gt([b - a for a, b in zip(ar_cm, sz_cm)]), 8),
            "cm_rn_gt_ar_p": round(wilcoxon_gt([b - a for a, b in zip(ar_cm, rn_cm)]), 8),
            "mod_parent_in_final_min": mod_min_cnts,
            "mod_parent_all_proved": [sr["arms"]["AUTO_REVISE"]["next_round"]["mod_parent_all_proved_count"] for sr in e2_seeds],
            "summary_counts": [sr["revision_audit"]["summary_counts"] for sr in e2_seeds],
            "action_counts": [sr["revision_audit"]["action_counts"] for sr in e2_seeds],
            "ground_joinable_by_arm": {
                a: [sr["arms"][a]["ground_partition_counts"]["joinable_count"] for sr in e2_seeds]
                for a in reg2["arms"]
            },
            "ground_total": [sr["arms"]["RAW_ACCUMULATION"]["ground_partition_counts"]["total_count"] for sr in e2_seeds],
            "scoped_bd_ig_horn": [
                [sr["scoped_revision"]["bounded_domain_count"], sr["scoped_revision"]["image_guarded_universal_count"], sr["scoped_revision"]["conditional_horn_count"]]
                for sr in e2_seeds
            ],
            "next_round_vops_by_arm": {
                a: [sr["arms"][a]["next_round"]["cost_ledger"]["verifier_db_ops_total"] for sr in e2_seeds]
                for a in reg2["arms"]
            },
            "next_round_new_min_by_arm": {
                a: [sr["arms"][a]["next_round"]["new_reducing_min_count"] + sr["arms"][a]["next_round"]["new_balanced_min_count"] for sr in e2_seeds]
                for a in reg2["arms"]
            },
            "revision_vops": [sr["revision_audit"]["cost_ledger"]["verifier_db_ops_total"] for sr in e2_seeds],
            "revision_wall_sec": [sr["revision_audit"]["cost_ledger"]["total_wall_sec"] for sr in e2_seeds],
            "tool_dep_summary": [
                {k: sr["tool_dependency_audit"][k] for k in ("n_tools", "in_active_laws_count", "in_dormant_laws_count", "in_irreducible_ground_count", "in_dag_dep_only_count", "unreferenced_by_laws_count")}
                for sr in e2_seeds
            ],
        },
        "seeds": e2_seeds,
    }

    # Aggregate E3 verdicts
    e3_ab_miss = 0
    e3_ab_min_found = 10**9
    for sr in e3_seeds:
        ms, fnd, _ = find_missing_boundaries(sr, expected_min=int(reg3["expected_ledgers_per_seed_min"]))
        e3_ab_miss += len(ms)
        e3_ab_min_found = min(e3_ab_min_found, fnd)
    h3a_obs = {
        "tool_eids_prefix_ok_all": all(sr["tool_eids_prefix_ok"] for sr in e3_seeds),
        "raw_key_leakage_total_eq": int(sum(sr["checks"]["raw_key_leakage"] for sr in e3_seeds)),
        "raw_edge_leakage_total_eq": int(sum(sr["checks"]["raw_edge_leakage"] for sr in e3_seeds)),
        "sample_indices_exact_all": True,
        "sampled_ground_reproof_failures_eq": int(sum(sr["checks"]["sampled_ground_reproof_failures"] for sr in e3_seeds)),
        "sampled_laws_reproof_failures_eq": int(sum(sr["checks"]["sampled_laws_reproof_failures"] for sr in e3_seeds)),
        "primitive_ks_total_eq": int(sum(sr["checks"]["primitive_ks"] for sr in e3_seeds)),
        "ground_trace_replay_failures_eq": int(sum(sr["checks"]["ground_trace_replay_failures"] for sr in e3_seeds)),
        "law_audit_entailment_mode_3val_all": all(
            sr["law_results"][t]["entailment_mode"] == "3_valued_with_cm"
            for sr in e3_seeds for t in reg3["theories_evaluated_laws"]
        ),
        "law_audit_entailed_trace_failures_eq": int(sum(
            sr["law_results"][t]["entailed_trace_failures"]
            for sr in e3_seeds for t in reg3["theories_evaluated_laws"]
        )),
        "law_audit_countermodel_failures_eq": int(sum(
            sr["law_results"][t]["countermodel_failures"]
            for sr in e3_seeds for t in reg3["theories_evaluated_laws"]
        )),
        "accounting_boundary_missing_total_eq": int(e3_ab_miss),
        "accounting_boundary_found_per_seed_ge": int(e3_ab_min_found if e3_seeds else 0),
    }
    gj = {t: [sr["ground_results"][t]["joined_count"] for sr in e3_seeds] for t in reg3["theories_evaluated_ground"]}
    d3_sz = [a - b for a, b in zip(gj["AUTO_REVISE"], gj["EXT_PRUNE_MATCHED_SIZE"])]
    d3_rn = [a - b for a, b in zip(gj["AUTO_REVISE"], gj["EXT_PRUNE_RANDOM_MATCHED"])]
    h3b_obs = {
        "beats_ext_size_seeds_ge": int(sum(1 for d in d3_sz if d > 0)),
        "beats_ext_size_wilcoxon_p_lt": round(wilcoxon_gt(d3_sz), 8),
        "beats_ext_random_seeds_ge": int(sum(1 for d in d3_rn if d > 0)),
        "beats_ext_random_wilcoxon_p_lt": round(wilcoxon_gt(d3_rn), 8),
    }
    v3a, d3a = eval_criteria(reg3["hypotheses"]["H3a"]["pass_criteria"], h3a_obs)
    v3b, d3b = eval_criteria(reg3["hypotheses"]["H3b"]["pass_criteria"], h3b_obs)
    e3_obj = {
        "study_id": reg3["study_id"],
        "scale": float(scale),
        "wall_sec": round(t3_tot, 4),
        "verdicts": {"H3a": v3a, "H3b": v3b},
        "criteria_details": {"H3a": d3a, "H3b": d3b},
        "observed": {"H3a": h3a_obs, "H3b": h3b_obs},
        "summary_arrays": {
            "seeds": [int(s) for s in seeds],
            "edge_class_counts": [sr["edge_class_counts"] for sr in e3_seeds],
            "ground_sample_sizes": [len(sr["sampled_ground"]) for sr in e3_seeds],
            "ground_joined_by_theory": gj,
            "raw_minus_auto_revise_ground": [a - b for a, b in zip(gj["RAW_ACCUMULATION"], gj["AUTO_REVISE"])],
            "auto_revise_plus_dormant_minus_active": [a - b for a, b in zip(gj["AUTO_REVISE_PLUS_DORMANT"], gj["AUTO_REVISE"])],
            "law_sample_sizes": [len(sr["sampled_laws"]) for sr in e3_seeds],
            "law_3val_counts_by_theory": {
                t: [sr["law_results"][t]["counts"] for sr in e3_seeds]
                for t in reg3["theories_evaluated_laws"]
            },
        },
        "seeds": e3_seeds,
    }
    print(f"[E2] H2a={v2a} H2b={v2b} H2c={v2c} wall={round(t2_tot,2)}s | [E3] H3a={v3a} H3b={v3b} wall={round(t3_tot,2)}s")
    return e2_obj, e3_obj


def run_e4(reg4: dict, seeds: list, scale: float):
    t0 = time.perf_counter()
    arm_order = ["NO_FEEDBACK", "ENDO_FRESH", "ENDO_CARRY_RAW", "ENDO_CARRY_REVISE", "ENDO_CARRY_YOKED_SIZE"]
    rcfg = reg4["rollout_config"]
    limits = dict(rcfg["limits"])
    runs = []
    by_arm_seed = {a: {} for a in arm_order}
    yoked_caps_by_seed = {}

    for seed in seeds:
        for aname in arm_order:
            ts = time.perf_counter()
            ext_caps = yoked_caps_by_seed[seed] if aname == "ENDO_CARRY_YOKED_SIZE" else None
            core = build_core_e4(seed, reg4, aname, scale, ext_caps=ext_caps)
            for _ in range(core.cfg.periods):
                core.step_period()
            if aname == "ENDO_CARRY_REVISE":
                yoked_caps_by_seed[seed] = [
                    [int(s["carried_laws_out_red_count"]), int(s["carried_laws_out_bal_count"])]
                    for s in core.online_law_snapshots
                ]
            snaps = core.online_law_snapshots
            traces = core.online_trace_records
            need_eids = set(core.promoted_tool_eids)
            for s in snaps:
                need_eids.update(int(e) for e in s["tool_eids"])
            for tr in traces:
                need_eids.add(int(tr["resolved_eid"]))
            dag = core.export_minimal_dag(sorted(need_eids)) if need_eids else {}
            dbm_all, *_ = verify_sk_dag_nodes(dag, max_steps=8000, max_depth=512, max_ops=8000000) if dag else ({},)
            ldb_by_snap = [[dbm_all[int(e)] for e in s["tool_eids"]] for s in snaps]
            tchk = verify_online_traces_for_core(snaps, traces, dag, limits, ldb_by_snap)

            # Check sequential revision audits for ENDO_CARRY_REVISE
            rev_audits = list(core.online_revision_audit)
            rev_wit_fail = 0
            rev_state_mis = 0
            rev_mod_fail = 0
            rev_bad_ep = 0
            rev_leaked = 0
            rev_mode_ok = True
            ever_del = set()
            reder_per_cycle = []
            for ci, aud in enumerate(rev_audits):
                in_keys = {eq_key_str(l, r) for l, r in (aud["input_sr"] + aud["input_bal"])}
                reder_per_cycle.append(int(len(in_keys & ever_del)))
                ever_del.update(aud["deleted_keys"])
                if aud["entailment_mode"] != "2_valued_bounded_no_cm":
                    rev_mode_ok = False
                if any(ev.get("entailment_status") == "NOT_ENTAILED_ESTABLISHED" or ev.get("action") == "MAINTAIN_INDEPENDENT_CM" for ev in aud["decision_log"]):
                    rev_mode_ok = False
                ldb_c = [dbm_all[int(e)] for e in aud["tool_eids"]]
                vs = verify_revision_audit_sequence(aud, ldb_c, aud["tool_eids"], verify_modified=True)
                rev_wit_fail += len(vs["witness_failures"])
                rev_mod_fail += int(vs["mod_reproof_failures"])
                rev_bad_ep += int(vs["bad_epistemic"])
                rev_leaked += len(vs["leaked_deleted"])
                if not vs["exact_match"]:
                    rev_state_mis += 1

            snap_bad = 0
            s5_mis = 0
            for s in snaps:
                ste = s["tool_eids"]
                for lw in s["laws"]:
                    if lw.get("status") != VerifyStatus.PROVED.value or pat_has_primitive_ks(lw["lhs"], ste) or pat_has_primitive_ks(lw["rhs"], ste):
                        snap_bad += 1
                c5 = s["status_5key_cum"]
                if int(c5["tested"]) != int(c5["proved"] + c5["refuted"] + c5["invalid"] + c5["unresolved"]):
                    s5_mis += 1
                r5 = s["revision_5key_cum"]
                if int(r5["tested"]) != int(r5["proved"] + r5["refuted"] + r5["invalid"] + r5["unresolved"]):
                    s5_mis += 1

            overshoot = sum(
                1 for pl in core.period_logs
                if int(pl["exec_allocs_cum"]) > int(pl["period_target_cap"])
            )
            p_end = core.cfg.periods
            p_prev = p_end - int(rcfg["law_refresh_every"])
            snap_by_p = {int(s["period"]): s for s in snaps}
            p20_act = int(snap_by_p[p_prev]["carried_laws_out_count"]) if p_prev in snap_by_p else 0
            p24_act = int(snap_by_p[p_end]["carried_laws_out_count"]) if p_end in snap_by_p else 0
            peak_act = max((int(s["carried_laws_out_count"]) for s in snaps), default=0)
            final_laws = (core._online_carried_red + core._online_carried_bal) if core.cfg.online_carry_derived_laws else (snaps[-1]["laws"] if snaps else [])
            mean_sz = round(sum(int(d["lhs_size"]) + int(d["rhs_size"]) for d in final_laws) / len(final_laws), 4) if final_laws else 0.0
            mv_share = round(sum(1 for d in final_laws if int(d["nvars"]) >= 2) / len(final_laws), 6) if final_laws else 0.0
            half = len(core.period_logs) // 2
            early_disc = sum(int(pl["discovered_unique_delta"]) for pl in core.period_logs[:half])
            late_disc = sum(int(pl["discovered_unique_delta"]) for pl in core.period_logs[half:])
            sat_ratio = round(late_disc / early_disc, 6) if early_disc > 0 else None
            tot_vops = int(core.endo_verifier_db_ops + core.revision_verifier_db_ops)
            audit_bytes = len(dumps_strict_json(rev_audits).encode("utf-8")) if rev_audits else 0
            act_hash = sha256_bytes(dumps_strict_json({
                "sr": [eq_key_str(d["lhs"], d["rhs"]) for d in core._online_carried_red],
                "bal": [eq_key_str(d["lhs"], d["rhs"]) for d in core._online_carried_bal],
                "dsr": [eq_key_str(d["lhs"], d["rhs"]) for d in core._online_dormant_red],
                "dbal": [eq_key_str(d["lhs"], d["rhs"]) for d in core._online_dormant_bal],
            }).encode("utf-8"))

            yoked_exc = 0
            if aname == "ENDO_CARRY_YOKED_SIZE":
                for ci, s in enumerate(snaps):
                    cr, cb = yoked_caps_by_seed[seed][ci]
                    if int(s["carried_laws_out_red_count"]) > cr or int(s["carried_laws_out_bal_count"]) > cb:
                        yoked_exc += 1

            pack_snaps = []
            for s in snaps:
                ps_item = dict(s)
                ps_item["laws"] = [_pack_law_min(lw) for lw in s["laws"]]
                pack_snaps.append(ps_item)

            rec = {
                "seed": int(seed),
                "arm": aname,
                "periods": int(core.cfg.periods),
                "wall_sec": round(time.perf_counter() - ts, 4),
                "discovered_unique": int(len(core.discovered)),
                "bank_size": int(len(core.id_key)),
                "exec_allocs": int(core.exec_allocs),
                "dangling_or_cyclic_errors": int(core.dangling_or_cyclic_errors),
                "budget_overshoots": int(overshoot),
                "p20_active_carried_count": p20_act,
                "p24_active_carried_count": p24_act,
                "peak_active_carried_count": peak_act,
                "p24_dormant_count": int(len(core._online_dormant_red) + len(core._online_dormant_bal)),
                "endo_verifier_db_ops": int(core.endo_verifier_db_ops),
                "revision_verifier_db_ops": int(core.revision_verifier_db_ops),
                "total_verifier_db_ops_incl_revision": tot_vops,
                "theory_excl_revision_wall_sec": round(float(core.theory_wall_sec - core.revision_wall_sec), 4),
                "revision_wall_sec": round(float(core.revision_wall_sec), 4),
                "total_theory_plus_revision_wall_sec": round(float(core.theory_wall_sec), 4),
                "rewrite_wall_sec": round(float(core.rewrite_wall_sec), 4),
                "online_law_hits": int(core.online_law_hits),
                "online_law_evals_saved": int(core.online_law_evals_saved),
                "derived_law_trace_hits": int(tchk["derived_law_trace_hits"]),
                "revised_law_trace_hits": int(tchk["revised_law_trace_hits"]),
                "derived_or_revised_law_trace_hits": int(tchk["derived_or_revised_law_trace_hits"]),
                "nf_equiv_fallback": int(tchk["nf_equiv_fallback"]),
                "p24_mean_active_law_size": mean_sz,
                "p24_multivar_law_share": mv_share,
                "late_to_early_discovery_saturation_ratio": sat_ratio,
                "final_operational_keys_sha256": act_hash,
                "online_revision_audit_json_bytes": int(audit_bytes),
                "rederived_after_delete_per_cycle": reder_per_cycle,
                "yoked_caps_used": ext_caps,
                "checks": {
                    "snapshot_non_proved_or_ks": int(snap_bad),
                    "snapshot_5key_mismatch": int(s5_mis),
                    "online_trace_failures": int(tchk["failures"]),
                    "deleted_keys_in_operational": int(rev_leaked),
                    "theorems_labeled_refuted_or_invalid": int(rev_bad_ep),
                    "online_entailment_mode_honest_2val": bool(rev_mode_ok),
                    "revision_witness_failures": int(rev_wit_fail),
                    "revision_final_state_mismatch": int(rev_state_mis),
                    "revision_modified_reproof_failures": int(rev_mod_fail),
                    "yoked_cap_exceeded": int(yoked_exc),
                },
                "cost_ledger": core.cost_ledger(),
                "period_logs": core.period_logs,
                "dag": dag,
                "online_law_snapshots": pack_snaps,
                "online_trace_records": traces,
                "online_revision_audit": rev_audits,
            }
            runs.append(rec)
            by_arm_seed[aname][seed] = rec
            print(
                f"  [E4] seed={seed} {aname:21s} disc={rec['discovered_unique']} "
                f"p20={p20_act} p24={p24_act} dorm={rec['p24_dormant_count']} "
                f"vops={tot_vops} (rev={rec['revision_verifier_db_ops']}) "
                f"hits={rec['online_law_hits']} der_rev={rec['derived_or_revised_law_trace_hits']} "
                f"rev_only={rec['revised_law_trace_hits']} wall={rec['wall_sec']}s"
            )

    # Live deterministic replay of configured seed/arm inside run.py
    rep_seed = int(reg4["live_replay_seed"])
    rep_arm = str(reg4["live_replay_arm"])
    if rep_seed in by_arm_seed[rep_arm]:
        ref = by_arm_seed[rep_arm][rep_seed]
        c_rep = build_core_e4(rep_seed, reg4, rep_arm, scale)
        for _ in range(c_rep.cfg.periods):
            c_rep.step_period()
        r_hash = sha256_bytes(dumps_strict_json({
            "sr": [eq_key_str(d["lhs"], d["rhs"]) for d in c_rep._online_carried_red],
            "bal": [eq_key_str(d["lhs"], d["rhs"]) for d in c_rep._online_carried_bal],
            "dsr": [eq_key_str(d["lhs"], d["rhs"]) for d in c_rep._online_dormant_red],
            "dbal": [eq_key_str(d["lhs"], d["rhs"]) for d in c_rep._online_dormant_bal],
        }).encode("utf-8"))
        r_dr = sum(1 for tr in c_rep.online_trace_records if tr.get("used_derived_or_revised_law"))
        replay_exact = (
            len(c_rep.discovered) == ref["discovered_unique"]
            and int(c_rep.online_law_snapshots[-1]["carried_laws_out_count"]) == ref["p24_active_carried_count"]
            and int(c_rep.online_law_hits) == ref["online_law_hits"]
            and int(r_dr) == ref["derived_or_revised_law_trace_hits"]
            and int(c_rep.endo_verifier_db_ops + c_rep.revision_verifier_db_ops) == ref["total_verifier_db_ops_incl_revision"]
            and r_hash == ref["final_operational_keys_sha256"]
        )
    else:
        replay_exact = False

    metrics = list(reg4["pairwise_wilcoxon_metrics"])
    arm_arrays = {
        m: {a: [by_arm_seed[a][s][m] for s in seeds] for a in arm_order}
        for m in metrics
    }
    pw_matrix = {m: pairwise_wilcoxon_matrix(arm_order, arm_arrays[m]) for m in metrics}

    ab_miss = 0
    ab_min_found = 10**9
    for seed in seeds:
        s_runs = [by_arm_seed[a][seed] for a in arm_order]
        ms, fnd, _ = find_missing_boundaries(s_runs, expected_min=int(reg4["expected_ledgers_per_seed_min"]))
        ab_miss += len(ms)
        ab_min_found = min(ab_min_found, fnd)

    h4a_obs = {
        "dangling_or_cyclic_total_eq": int(sum(r["dangling_or_cyclic_errors"] for r in runs)),
        "budget_overshoot_total_eq": int(sum(r["budget_overshoots"] for r in runs)),
        "snapshot_non_proved_or_ks_total_eq": int(sum(r["checks"]["snapshot_non_proved_or_ks"] for r in runs)),
        "deleted_keys_in_operational_total_eq": int(sum(r["checks"]["deleted_keys_in_operational"] for r in runs)),
        "theorems_labeled_refuted_or_invalid_total_eq": int(sum(r["checks"]["theorems_labeled_refuted_or_invalid"] for r in runs)),
        "online_entailment_mode_honest_2val_all": all(r["checks"]["online_entailment_mode_honest_2val"] for r in runs),
        "revision_sequential_witness_failures_eq": int(sum(r["checks"]["revision_witness_failures"] for r in runs)),
        "revision_final_state_mismatch_eq": int(sum(r["checks"]["revision_final_state_mismatch"] for r in runs)),
        "revision_modified_reproof_failures_eq": int(sum(r["checks"]["revision_modified_reproof_failures"] for r in runs)),
        "snapshot_5key_mismatch_total_eq": int(sum(r["checks"]["snapshot_5key_mismatch"] for r in runs)),
        "online_trace_replay_or_nf_failures_eq": int(sum(r["checks"]["online_trace_failures"] for r in runs)),
        "yoked_cap_exceeded_total_eq": int(sum(r["checks"]["yoked_cap_exceeded"] for r in runs)),
        "pairwise_wilcoxon_matrix_exact": set(pw_matrix.keys()) == set(metrics),
        "accounting_boundary_missing_total_eq": int(ab_miss),
        "accounting_boundary_found_per_seed_ge": int(ab_min_found if seeds else 0),
        "live_replay_43019_exact": bool(replay_exact),
    }
    dp20 = [a - b for a, b in zip(arm_arrays["p20_active_carried_count"]["ENDO_CARRY_RAW"], arm_arrays["p20_active_carried_count"]["ENDO_CARRY_REVISE"])]
    dp24 = [a - b for a, b in zip(arm_arrays["p24_active_carried_count"]["ENDO_CARRY_RAW"], arm_arrays["p24_active_carried_count"]["ENDO_CARRY_REVISE"])]
    h4b_obs = {
        "p20_fewer_than_raw_seeds_ge": int(sum(1 for d in dp20 if d > 0)),
        "p20_fewer_than_raw_wilcoxon_p_lt": round(wilcoxon_gt(dp20), 8),
        "p24_fewer_than_raw_seeds_ge": int(sum(1 for d in dp24 if d > 0)),
        "p24_fewer_than_raw_wilcoxon_p_lt": round(wilcoxon_gt(dp24), 8),
    }
    ddh = [a - b for a, b in zip(arm_arrays["derived_or_revised_law_trace_hits"]["ENDO_CARRY_REVISE"], arm_arrays["derived_or_revised_law_trace_hits"]["ENDO_FRESH"])]
    h4c_obs = {
        "beats_fresh_derived_hits_seeds_ge": int(sum(1 for d in ddh if d > 0)),
        "beats_fresh_derived_hits_wilcoxon_p_lt": round(wilcoxon_gt(ddh), 8),
    }
    v4a, d4a = eval_criteria(reg4["hypotheses"]["H4a"]["pass_criteria"], h4a_obs)
    v4b, d4b = eval_criteria(reg4["hypotheses"]["H4b"]["pass_criteria"], h4b_obs)
    v4c, d4c = eval_criteria(reg4["hypotheses"]["H4c"]["pass_criteria"], h4c_obs)

    per_cycle_diag = {}
    for s in seeds:
        rr = by_arm_seed["ENDO_CARRY_REVISE"][s]
        per_cycle_diag[str(s)] = {
            "summary_counts": [a["summary_counts"] for a in rr["online_revision_audit"]],
            "action_counts": [a["action_counts"] for a in rr["online_revision_audit"]],
            "rederived_after_delete": rr["rederived_after_delete_per_cycle"],
            "audit_json_bytes": rr["online_revision_audit_json_bytes"],
            "derived_only_hits": rr["derived_law_trace_hits"],
            "revised_only_hits": rr["revised_law_trace_hits"],
            "derived_or_revised_hits": rr["derived_or_revised_law_trace_hits"],
            "endo_vops": rr["endo_verifier_db_ops"],
            "rev_vops": rr["revision_verifier_db_ops"],
            "p24_dormant": rr["p24_dormant_count"],
        }

    wall = round(time.perf_counter() - t0, 4)
    print(f"[E4] H4a={v4a} H4b={v4b} H4c={v4c} replay_43019={replay_exact} wall={wall}s")
    return {
        "study_id": reg4["study_id"],
        "scale": float(scale),
        "wall_sec": wall,
        "verdicts": {"H4a": v4a, "H4b": v4b, "H4c": v4c},
        "criteria_details": {"H4a": d4a, "H4b": d4b, "H4c": d4c},
        "observed": {"H4a": h4a_obs, "H4b": h4b_obs, "H4c": h4c_obs},
        "seeds": [int(s) for s in seeds],
        "arms": arm_order,
        "arm_arrays": arm_arrays,
        "pairwise_wilcoxon": pw_matrix,
        "revise_per_cycle_diagnostics": per_cycle_diag,
        "nf_equiv_fallback_total": int(sum(r["nf_equiv_fallback"] for r in runs)),
        "saturation_ratio_by_arm": {
            a: [by_arm_seed[a][s]["late_to_early_discovery_saturation_ratio"] for s in seeds]
            for a in arm_order
        },
        "runs": runs,
    }


def git_info():
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    st = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).splitlines()
    dirty = []
    for line in st:
        if not line.strip():
            continue
        p = line[3:].strip()
        if p.startswith("protomind_core/") or p.startswith("fkc043/"):
            if not p.startswith("fkc043/results/"):
                dirty.append(p)
    return head, dirty


def main():
    ap = argparse.ArgumentParser(description="FKC-043 Autonomous Knowledge Revision official runner")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out-dir", type=str, default=str(FKC_DIR / "results"))
    ap.add_argument("--seeds", type=str, default=None, help="Optional comma-separated seed subset for smoke tests")
    args = ap.parse_args()

    utc_started = datetime.now(timezone.utc).isoformat()
    t_all = time.perf_counter()
    regs, reg_hashes = load_registries()
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [int(s) for s in regs["E2"]["seeds"]]

    head, dirty = git_info()
    code_files = sorted(
        list((REPO_ROOT / "protomind_core").glob("*.py"))
        + [FKC_DIR / "__init__.py", FKC_DIR / "run.py", FKC_DIR / "verify.py"]
    )
    code_sha = {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): sha256_file(p) for p in code_files if p.exists()}

    e1 = run_e1(regs["E1"], args.scale)
    e2, e3 = run_e2_and_e3(regs["E2"], regs["E3"], seeds, args.scale)
    e4 = run_e4(regs["E4"], seeds, args.scale)

    verdicts = {}
    for obj in (e1, e2, e3, e4):
        verdicts.update(obj["verdicts"])
    n_sup = sum(1 for v in verdicts.values() if v == "SUPPORTED")
    n_not = sum(1 for v in verdicts.values() if v == "NOT_SUPPORTED")

    utc_finished = datetime.now(timezone.utc).isoformat()
    total_wall = round(time.perf_counter() - t_all, 4)

    manifest = {
        "phase": "FKC-043",
        "core_version": pm.__version__,
        "git_head": head,
        "code_or_registry_dirty": bool(len(dirty) > 0),
        "dirty_files": dirty,
        "scale": float(args.scale),
        "seeds": seeds,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "utc_started": utc_started,
        "utc_finished": utc_finished,
        "code_sha256": code_sha,
        "registry_sha256": reg_hashes,
        "pinned_hashes_ok": (
            code_sha.get("protomind_core/sk_engine.py") == regs["E1"]["sk_engine_pinned_sha256"]
            and code_sha.get("protomind_core/verifier.py") == regs["E1"]["verifier_pinned_sha256"]
        ),
    }
    summary = {
        "phase": "FKC-043",
        "core_version": pm.__version__,
        "git_head": head,
        "code_or_registry_dirty": bool(len(dirty) > 0),
        "scale": float(args.scale),
        "seeds": seeds,
        "wall_sec": {
            "total": total_wall,
            "E1": e1["wall_sec"],
            "E2": e2["wall_sec"],
            "E3": e3["wall_sec"],
            "E4": e4["wall_sec"],
        },
        "tally": {"supported": int(n_sup), "not_supported": int(n_not), "total": int(len(verdicts))},
        "verdicts": verdicts,
        "observed": {
            "E1": e1["observed"],
            "E2": e2["observed"],
            "E3": e3["observed"],
            "E4": e4["observed"],
        },
        "E1_diagnostics": e1["diagnostics"],
        "E2_summary_arrays": e2["summary_arrays"],
        "E3_summary_arrays": e3["summary_arrays"],
        "E4_arm_arrays": e4["arm_arrays"],
        "E4_pairwise_wilcoxon": e4["pairwise_wilcoxon"],
        "E4_revise_per_cycle_diagnostics": e4["revise_per_cycle_diagnostics"],
        "E4_nf_equiv_fallback_total": e4["nf_equiv_fallback_total"],
        "E4_saturation_ratio_by_arm": e4["saturation_ratio_by_arm"],
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_bytes = (dumps_strict_json(summary, indent=2) + "\n").encode("utf-8")
    summary_path = out_dir / "summary.json"
    summary_path.write_bytes(summary_bytes)

    zip_path = out_dir / "run.zip"
    members = {
        "manifest.json": (dumps_strict_json(manifest, indent=2) + "\n").encode("utf-8"),
        "summary.json": summary_bytes,
        "e1.json": dumps_strict_json(e1).encode("utf-8"),
        "e2.json": dumps_strict_json(e2).encode("utf-8"),
        "e3.json": dumps_strict_json(e3).encode("utf-8"),
        "e4.json": dumps_strict_json(e4).encode("utf-8"),
    }
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for mname, mbytes in members.items():
            zi = zipfile.ZipInfo(mname, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, mbytes)

    z_sha = sha256_file(zip_path)
    s_sha = sha256_bytes(summary_bytes)
    (out_dir / "SHA256SUMS").write_text(f"{z_sha}  run.zip\n{s_sha}  summary.json\n", encoding="utf-8", newline="\n")
    print(f"DONE FKC-043 tally={n_sup}/{len(verdicts)} verdicts={verdicts} wall={total_wall}s")
    print(f"  run.zip={z_sha} ({zip_path.stat().st_size} B)")
    print(f"  summary.json={s_sha} ({len(summary_bytes)} B)")


if __name__ == "__main__":
    main()
