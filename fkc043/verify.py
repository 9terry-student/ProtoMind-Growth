"""Strictly independent verifier for FKC-043 artifacts (closes MAJ-1 and m42-1..m42-8).

Imports ZERO symbols from `fkc043` (enforced by AST self-check). Validates
registration hashes, archive checksums, strict JSON (no NaN/Infinity), git
cleanliness when `--require-clean` is supplied, re-executes the full E1
integrity and remediation battery directly (100% parity with run.py),
independently replays every Phase-1/Phase-2/Phase-3 sequential revision witness
in E1, E2, and E4, re-proves all modified/bridge laws and sampled E3 ground
equations and laws via `verify_open_equiv_db`, verifies all archived
ENTAILED_VERIFIED traces and NOT_ENTAILED_ESTABLISHED Birkhoff countermodels,
re-checks all E2 Tier-1 ground joinability claims, conditional Horn certs
(including recomputed `wrapper_extends_finite_domain`), and next-round
`derivation_dag_all_proved` completeness, recomputes E3 raw `app_cache` key and
edge leakage independently, verifies all E4 online rewrite traces (structural
replay + `eval_demand` NF parity with `verify_open_equiv_db` fallback count),
recomputes the full E4 pairwise exact one-sided Wilcoxon matrix and all verdict
predicates fail-closed, checks recursive `cost_ledger.accounting_boundary` with
explicit minimum counts, and executes a live deterministic replay of E4
`ENDO_CARRY_REVISE` on seed `43019`.
"""

import argparse
import ast
from fractions import Fraction
import hashlib
import inspect
import json
from pathlib import Path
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
from protomind_core.verifier import (
    VerifyCache,
    VerifyStatus,
    dumps_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_open_equiv_db,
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


def _sha256_b(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_f(path: Path) -> str:
    return _sha256_b(path.read_bytes())


def _loads_strict(raw: bytes, label: str):
    def _bad(tok):
        raise ValueError(f"Non-finite JSON constant {tok!r} in {label}")
    return json.loads(raw.decode("utf-8"), parse_constant=_bad)


def _eq_key(lhs, rhs) -> str:
    return f"{C._pat_to_str_key(lhs)}=={C._pat_to_str_key(rhs)}"


def _get_sub(term, path):
    cur = term
    for b in path:
        if not (isinstance(cur, list) and len(cur) == 2 and cur[0] != "V") or b not in (0, 1):
            return None
        cur = cur[b]
    return cur


def _apply_step_indep(term, step):
    rl, rr = step["rule_lhs"], step["rule_rhs"]
    dr = step.get("direction", "fwd")
    if dr == "fwd":
        src, dst = rl, rr
    elif dr == "bwd":
        src, dst = rr, rl
    else:
        return None
    sub = _get_sub(term, step["path"])
    if sub is None:
        return None
    env = {}
    if not C._match_pat(src, sub, env):
        return None
    nxt = C._rep_path(term, step["path"], C._subst_pat_int(dst, env))
    if "to" in step and nxt != step["to"]:
        return None
    return nxt


def _replay_steps_indep(start_t, steps, allowed_sr, allowed_bal=None, forbid_key=None):
    cur = start_t
    for st in steps:
        rk = _eq_key(st["rule_lhs"], st["rule_rhs"])
        if forbid_key is not None and rk == forbid_key:
            return None, "self_use"
        dr = st.get("direction", "fwd")
        if dr == "fwd":
            if rk not in allowed_sr and (allowed_bal is None or rk not in allowed_bal):
                return None, f"rule_missing:{rk}"
        elif dr == "bwd":
            if allowed_bal is None or rk not in allowed_bal:
                return None, f"bwd_rule_missing:{rk}"
        else:
            return None, f"bad_dir:{dr}"
        nxt = _apply_step_indep(cur, st)
        if nxt is None:
            return None, "apply_failed"
        cur = nxt
    return cur, "ok"


def _verify_rev_seq_indep(audit, ldb, tool_eids, max_steps=6000, max_depth=512, max_ops=500000):
    alive_sr = {_eq_key(l, r): (l, r) for l, r in audit["input_sr"]}
    alive_bal = {_eq_key(l, r): (l, r) for l, r in audit["input_bal"]}
    in_dorm_sr = {_eq_key(l, r): (l, r) for l, r in audit["input_dorm_sr"]}
    in_dorm_bal = {_eq_key(l, r): (l, r) for l, r in audit["input_dorm_bal"]}
    new_dorm_sr, new_dorm_bal = {}, {}
    sr_frozen = None
    promoted_sr = {}
    in_p2 = False
    in_p3 = False
    out_dsr, out_dbal = None, None
    deleted = set()
    wit_fail = 0
    mod_fail = 0
    bad_ep = 0

    def _p2():
        nonlocal in_p2
        if not in_p2:
            alive_sr.update(promoted_sr)
            promoted_sr.clear()
            in_p2 = True

    def _p3():
        nonlocal in_p3, out_dsr, out_dbal
        _p2()
        if not in_p3:
            out_dsr = dict(new_dorm_sr)
            out_dbal = dict(new_dorm_bal)
            in_p3 = True

    reproof_cache = {}

    def _reprove(nl, nr):
        k = _eq_key(nl, nr)
        if k in reproof_cache:
            return reproof_cache[k]
        st, _ = verify_open_equiv_db(nl, nr, ldb, max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
        ok = st == VerifyStatus.PROVED
        reproof_cache[k] = ok
        return ok

    for ev in audit["decision_log"]:
        if str(ev.get("epistemic_status", "")) in ("REFUTED", "INVALID_EVIDENCE"):
            bad_ep += 1
        ph = ev["phase"]
        act = ev["action"]
        ol0, or0 = ev["orig_lhs"], ev["orig_rhs"]
        ok = _eq_key(ol0, or0)
        if ph == "phase1_inter_reduce_sr":
            if ok not in alive_sr:
                wit_fail += 1
                continue
            ln, _ = _replay_steps_indep(ol0, ev["left_trace"], alive_sr, forbid_key=ok)
            rn, _ = _replay_steps_indep(or0, ev["right_trace"], alive_sr, forbid_key=ok)
            if ln is None or rn is None or (not ev["left_trace"] and not ev["right_trace"]):
                wit_fail += 1
                continue
            if act == "DELETE_JOINABLE":
                if ln != rn:
                    wit_fail += 1
                    continue
                alive_sr.pop(ok)
                deleted.add(ok)
            elif act == "DELETE_EQUIVALENT":
                ori = C._orient_law(ln, rn)
                if ori is None:
                    wit_fail += 1
                    continue
                nk = _eq_key(ori[0], ori[1])
                if nk == ok or (nk not in alive_sr and nk not in alive_bal):
                    wit_fail += 1
                    continue
                alive_sr.pop(ok)
                deleted.add(ok)
            elif act in ("MODIFY_SR_TO_SR", "MODIFY_SR_TO_BAL"):
                ori = C._orient_law(ln, rn)
                nl, nr = ev["new_lhs"], ev["new_rhs"]
                if ori is None or ori[0] != nl or ori[1] != nr:
                    wit_fail += 1
                    continue
                if not ev.get("revision_parents") or pat_has_primitive_ks(nl, tool_eids) or pat_has_primitive_ks(nr, tool_eids):
                    mod_fail += 1
                    continue
                if not _reprove(nl, nr):
                    mod_fail += 1
                nk = _eq_key(nl, nr)
                if nk in alive_sr or nk in alive_bal:
                    wit_fail += 1
                    continue
                alive_sr.pop(ok)
                if act == "MODIFY_SR_TO_SR":
                    if C._psize(nr) >= C._psize(nl):
                        wit_fail += 1
                        continue
                    alive_sr[nk] = (nl, nr)
                else:
                    if C._psize(nr) != C._psize(nl):
                        wit_fail += 1
                        continue
                    alive_bal[nk] = (nl, nr)
            else:
                wit_fail += 1
        elif ph == "phase1_inter_reduce_bal":
            if sr_frozen is None:
                sr_frozen = dict(alive_sr)
            if ok not in alive_bal:
                wit_fail += 1
                continue
            ln, _ = _replay_steps_indep(ol0, ev["left_trace"], sr_frozen)
            rn, _ = _replay_steps_indep(or0, ev["right_trace"], sr_frozen)
            if ln is None or rn is None or (not ev["left_trace"] and not ev["right_trace"]):
                wit_fail += 1
                continue
            if act == "DELETE_JOINABLE":
                if ln != rn:
                    wit_fail += 1
                    continue
                alive_bal.pop(ok)
                deleted.add(ok)
            elif act == "DELETE_EQUIVALENT":
                ori = C._orient_law(ln, rn)
                if ori is None:
                    wit_fail += 1
                    continue
                nk = _eq_key(ori[0], ori[1])
                if nk == ok or (nk not in sr_frozen and nk not in promoted_sr and nk not in alive_bal):
                    wit_fail += 1
                    continue
                alive_bal.pop(ok)
                deleted.add(ok)
            elif act in ("MODIFY_BAL_TO_SR", "MODIFY_BAL_TO_BAL"):
                ori = C._orient_law(ln, rn)
                nl, nr = ev["new_lhs"], ev["new_rhs"]
                if ori is None or ori[0] != nl or ori[1] != nr:
                    wit_fail += 1
                    continue
                if not ev.get("revision_parents") or pat_has_primitive_ks(nl, tool_eids) or pat_has_primitive_ks(nr, tool_eids):
                    mod_fail += 1
                    continue
                if not _reprove(nl, nr):
                    mod_fail += 1
                nk = _eq_key(nl, nr)
                if nk in sr_frozen or nk in promoted_sr or nk in alive_bal:
                    wit_fail += 1
                    continue
                alive_bal.pop(ok)
                if act == "MODIFY_BAL_TO_SR":
                    if C._psize(nr) >= C._psize(nl):
                        wit_fail += 1
                        continue
                    promoted_sr[nk] = (nl, nr)
                else:
                    if C._psize(nr) != C._psize(nl):
                        wit_fail += 1
                        continue
                    alive_bal[nk] = (nl, nr)
            else:
                wit_fail += 1
        elif ph == "phase2_entailment":
            _p2()
            kind = ev["kind"]
            pool = alive_sr if kind == "sr" else alive_bal
            if ok not in pool:
                wit_fail += 1
                continue
            if act in ("DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY", "MAINTAIN_ENTAILED_SHORTCUT"):
                ln, _ = _replay_steps_indep(ol0, ev["left_steps"], alive_sr, alive_bal, forbid_key=ok)
                rn, _ = _replay_steps_indep(or0, ev["right_steps"], alive_sr, alive_bal, forbid_key=ok)
                if ln is None or rn is None or ln != rn or ln != ev["meeting_term"]:
                    wit_fail += 1
                    continue
                if act == "DELETE_ENTAILED_SHORT":
                    pool.pop(ok)
                    deleted.add(ok)
                elif act == "DEACTIVATE_ENTAILED_COSTLY":
                    pair = pool.pop(ok)
                    (new_dorm_sr if kind == "sr" else new_dorm_bal)[ok] = pair
            elif act == "MAINTAIN_INDEPENDENT_CM":
                all_oth = [p for k, p in alive_sr.items() if k != ok] + [p for k, p in alive_bal.items() if k != ok]
                ok_cm, _ = C.verify_birkhoff_countermodel(ol0, or0, all_oth, ev["countermodel"], lemma_db=ldb)
                if not ok_cm:
                    wit_fail += 1
            elif act in ("MAINTAIN_UNESTABLISHED_3VAL", "MAINTAIN_NOT_PROVED_ENTAILED_2VAL"):
                pass
            else:
                wit_fail += 1
        elif ph == "phase3_dormant_review":
            _p3()
            kind = ev["kind"]
            src_d = in_dorm_sr if kind == "sr" else in_dorm_bal
            if ok not in src_d:
                wit_fail += 1
                continue
            pair = src_d.pop(ok)
            if act == "DORMANT_ALREADY_PRESENT":
                if ok not in alive_sr and ok not in alive_bal and ok not in out_dsr and ok not in out_dbal:
                    wit_fail += 1
            elif act == "DORMANT_SUPERSEDED_BY_SAME_CYCLE_DELETE":
                if ok not in deleted:
                    wit_fail += 1
            elif act in ("DORMANT_DELETE_NOW_SHORT", "DORMANT_KEEP"):
                ln, _ = _replay_steps_indep(ol0, ev["left_steps"], alive_sr, alive_bal, forbid_key=ok)
                rn, _ = _replay_steps_indep(or0, ev["right_steps"], alive_sr, alive_bal, forbid_key=ok)
                if ln is None or rn is None or ln != rn or ln != ev["meeting_term"]:
                    wit_fail += 1
                    continue
                if act == "DORMANT_DELETE_NOW_SHORT":
                    deleted.add(ok)
                else:
                    (out_dsr if kind == "sr" else out_dbal)[ok] = pair
            elif act == "REACTIVATE_NOT_ENTAILED":
                (alive_sr if kind == "sr" else alive_bal)[ok] = pair
            elif act == "REACTIVATE_OBSERVED_SHORTCUT":
                if kind != "sr":
                    wit_fail += 1
                    continue
                trig = ev["trigger_term"]
                rw_d, _ = C.rewrite_with_trace(trig, [pair], max_steps=1)
                sr_list = list(alive_sr.values())
                rw_a, _ = C.rewrite_with_trace(trig, sr_list, max_steps=int(audit.get("max_rw_steps", 6))) if sr_list else (trig, [])
                if C._psize(rw_d) >= C._psize(rw_a) or rw_d != ev["dormant_rewritten"]:
                    wit_fail += 1
                    continue
                alive_sr[ok] = pair
            else:
                wit_fail += 1
        else:
            wit_fail += 1

    _p3()
    exact_match = (
        sorted(alive_sr) == sorted(audit["output_sr_keys"])
        and sorted(alive_bal) == sorted(audit["output_bal_keys"])
        and sorted(out_dsr) == sorted(audit["output_dorm_sr_keys"])
        and sorted(out_dbal) == sorted(audit["output_dorm_bal_keys"])
        and len(in_dorm_sr) == 0
        and len(in_dorm_bal) == 0
    )
    final_op = set(alive_sr) | set(alive_bal) | set(out_dsr) | set(out_dbal)
    leaked = len((deleted | set(audit.get("deleted_keys", ()))) & final_op)
    return wit_fail, mod_fail, bad_ep, exact_match, leaked


def _find_missing_boundaries(obj, expected_min: int):
    miss = []
    found = [0]

    def _walk(cur, pth):
        if isinstance(cur, dict):
            for k, v in cur.items():
                cp = f"{pth}.{k}" if pth else str(k)
                if k == "cost_ledger" and isinstance(v, dict):
                    found[0] += 1
                    ab = v.get("accounting_boundary")
                    if not isinstance(ab, dict) or not ab:
                        miss.append(cp)
                _walk(v, cp)
        elif isinstance(cur, list):
            for i, it in enumerate(cur):
                _walk(it, f"{pth}[{i}]")

    _walk(obj, "")
    return len(miss), int(found[0]), (len(miss) == 0 and found[0] >= int(expected_min))


def _wilcoxon_gt(diffs) -> float:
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
        ar = Fraction((i + 1) + (j + 1), 2)
        for k in range(i, j + 1):
            ranks[order[k]] = ar
        i = j + 1
    obs = sum(ranks[k] for k in range(n) if nz[k] > 0)
    ge = 0
    tot = 1 << n
    for m in range(tot):
        w = Fraction(0)
        for k in range(n):
            if (m >> k) & 1:
                w += ranks[k]
        if w >= obs:
            ge += 1
    return float(ge / tot)


def _eval_criteria(criteria: dict, observed: dict):
    all_ok = True
    bad = []
    for k, target in criteria.items():
        if k not in observed:
            all_ok = False
            bad.append(f"{k}:missing")
            continue
        v = observed[k]
        if k.endswith("_eq"):
            ok = v == target
        elif k.endswith("_ge"):
            ok = v is not None and v >= target
        elif k.endswith("_le"):
            ok = v is not None and v <= target
        elif k.endswith("_gt"):
            ok = v is not None and v > target
        elif k.endswith("_lt"):
            ok = v is not None and v < target
        elif isinstance(target, bool):
            ok = (v is True) if target else (v is False)
        else:
            ok = v == target
        if not ok:
            all_ok = False
            bad.append(f"{k}:{v}!={target}")
    return ("SUPPORTED" if all_ok else "NOT_SUPPORTED"), bad


def _check_horn(cert: dict, bd_map: dict, ldb: list) -> bool:
    ok, _ = C.verify_conditional_horn_cert(cert, ldb, max_steps=4000, max_depth=512, max_ops=500000)
    if not ok:
        return False
    if "wrapper_extends_finite_domain" in cert:
        ak = _eq_key(cert["antecedent"][0], cert["antecedent"][1])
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
                    st, _ = verify_open_equiv_db(cand, int(h), ldb, max_steps=4000, max_depth=512, max_ops=500000)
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


def _raw_classify(p16_edges, p16_rep, p20_edges, p20_rep, tool_eids, max_pat_size=11):
    def _build(edges, rep):
        mp, pr = {}, {}
        for fi, ai, eid in edges:
            rf, ra, re_ = rep.get(int(fi)), rep.get(int(ai)), rep.get(int(eid))
            if rf is None or ra is None or re_ is None:
                continue
            lt = [rf, ra]
            if lt == re_ or C._psize(lt) > max_pat_size or C._psize(re_) > max_pat_size:
                continue
            ori = C._orient_law(lt, re_)
            if ori is None or ori[2] != 0:
                continue
            ol, or_, _ = ori
            if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                continue
            gk = _eq_key(ol, or_)
            mp.setdefault(gk, []).append((int(fi), int(ai), int(eid)))
            if gk not in pr:
                pr[gk] = [ol, or_]
        return mp, pr

    p16_es = {(int(a), int(b), int(c)) for a, b, c in p16_edges}
    m16, _ = _build(p16_edges, p16_rep)
    m20, p20 = _build(p20_edges, p20_rep)
    aen, mix, old = {}, {}, {}
    for gk, el in sorted(m20.items()):
        if gk in m16:
            continue
        uniq = sorted(set(el))
        in_o = [e for e in uniq if e in p16_es]
        if not in_o:
            aen[gk] = {"pair": p20[gk], "edges": uniq}
        elif len(in_o) == len(uniq):
            old[gk] = {"pair": p20[gk], "edges": uniq}
        else:
            mix[gk] = {"pair": p20[gk], "edges": uniq}
    return set(m16.keys()), aen, mix, old


def _self_check_no_fkc_imports(errors: list):
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Import):
            for al in nd.names:
                if al.name.startswith("fkc"):
                    errors.append(f"verify.py forbidden import: {al.name}")
        elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.startswith("fkc"):
            errors.append(f"verify.py forbidden from-import: {nd.module}")


def _rerun_e1_live(reg1: dict, scale: float):
    pm_dir = REPO_ROOT / "protomind_core"
    sk_ok = _sha256_f(pm_dir / "sk_engine.py") == reg1["sk_engine_pinned_sha256"]
    vf_ok = _sha256_f(pm_dir / "verifier.py") == reg1["verifier_pinned_sha256"]
    pat_stale = re.compile(r"v1\.[456]\.0")
    stale = sum(len(pat_stale.findall((pm_dir / f).read_text(encoding="utf-8"))) for f in ("__init__.py", "__main__.py", "core.py"))
    fkc_imp = 0
    for pyf in sorted(pm_dir.glob("*.py")):
        t = ast.parse(pyf.read_text(encoding="utf-8"))
        for nd in ast.walk(t):
            if isinstance(nd, ast.Import):
                fkc_imp += sum(1 for a in nd.names if a.name.startswith("fkc"))
            elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.startswith("fkc"):
                fkc_imp += 1
    lazy = subprocess.check_output(
        [sys.executable, "-B", "-c", "import sys, protomind_core.verifier; print('protomind_core.core' in sys.modules, 'protomind_core.sk_engine' in sys.modules)"],
        cwd=str(REPO_ROOT), text=True,
    ).strip() == "False False"
    vast = ast.parse((pm_dir / "verifier.py").read_text(encoding="utf-8"))
    vmods = set()
    for nd in ast.walk(vast):
        if isinstance(nd, ast.Import):
            vmods.update(a.name.split(".")[0] for a in nd.names)
        elif isinstance(nd, ast.ImportFrom):
            vmods.add(nd.module.split(".")[0] if nd.module else ".")
    bat = run_control_battery()
    exp_vs = {
        "ipc_valid_non_principal_instance_m4": ("PROVED", "proved_instance"),
        "infer_witness_forged_proved_law_rejected_m1": ("UNRESOLVED", "no_single_step_witness_found"),
        "deep_dag_node_resolved_high_max_depth_d1": ("PROVED", "proved_within_depth"),
    }
    bpass = int(
        sum(1 for v in bat["semantic_refuted"].values() if v.get("status") == "REFUTED")
        + sum(1 for v in bat["invalid_evidence"].values() if v.get("status") == "INVALID_EVIDENCE")
        + sum(1 for k, (es, er) in exp_vs.items() if bat["valid_soundness"].get(k) == {"status": es, "reason": er})
        + sum(1 for v in bat["divergence_boundary"].values() if v.get("status") == "UNRESOLVED")
        + sum(1 for v in bat["diverging_context_rewrites"].values() if v.get("nf_status") == "UNRESOLVED" and v.get("structural_status") == "PROVED" and v.get("structural_reason") == "proved_structural_weak")
    )
    btot = int(sum(len(bat[k]) for k in ("semantic_refuted", "invalid_evidence", "valid_soundness", "divergence_boundary", "diverging_context_rewrites")))

    # m42-8: strict INVALID_EVIDENCE without TypeError catch
    db_ks, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})
    st_r, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache={})

    class _SC(VerifyCache):
        pass

    st_s, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache=_SC())
    vc_ok = (st_r == VerifyStatus.INVALID_EVIDENCE) and (st_s == VerifyStatus.INVALID_EVIDENCE)

    fseed = int(reg1["fixture_seed"])
    pcfg = reg1["probe_rollout_config"]
    p_allocs = max(15000, int(round(int(pcfg["allocs_per_period"]) * scale)))
    pcore = C.ProtoMindCore(C.CoreConfig(
        seed=fseed, horizon=int(pcfg["horizon"]), periods=int(pcfg["periods"]),
        allocs_per_period=p_allocs, tool_add_schedule=list(pcfg["tool_add_schedule"]),
        max_consec_cached_eps=int(pcfg["max_consec_cached_eps"]),
        extract_mode=str(pcfg["extract_mode"]), policy_mode=str(pcfg["policy_mode"]),
        policy_retain=bool(pcfg["policy_retain"]), policy_retain_decay=float(pcfg["policy_retain_decay"]),
        policy_prune_threshold=float(pcfg["policy_prune_threshold"]), limits=dict(pcfg["limits"]),
    ))
    ps = C.PersistentEndoState(propagate_old_edges=True, compact_storage=True, track_lineage=True)
    ps_act = C.PersistentEndoState(propagate_old_edges=True, support_policy="active_only", track_lineage=True)
    p8_edges, p8_rep = None, None
    for p in range(1, int(pcfg["periods"]) + 1):
        pcore.step_period()
        if p == 8:
            ps.update(pcore, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            ps_act.update(pcore, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
            p8_edges = [[int(a), int(b), int(e)] for (a, b), e in sorted(pcore.app_cache.items()) if e is not None]
            p8_rep = dict(ps.rep_tree)

    oc_ev, os_ev = C.eval_demand, sk_engine.eval_demand
    ecnt = [0]
    edep = [0]

    def _wev(*a, **kw):
        if edep[0] == 0:
            ecnt[0] += 1
        edep[0] += 1
        try:
            return os_ev(*a, **kw)
        finally:
            edep[0] -= 1

    C.eval_demand = _wev
    sk_engine.eval_demand = _wev
    try:
        _wev(("K", "S"))
        pos_ok = ecnt[0] > 0
        ecnt[0] = 0
        ext_r = pcore.extract_endogenous_knowledge(verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
        upd_r = ps.update(pcore, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
        ps_act.update(pcore, verify_direct_mult_all=False, verify_ground_sample_count=0, classify_weak=False)
        der_r = pcore.derive_knowledge_from_knowledge(upd_r["tier2a_reducing_min"], upd_r["tier2b_balanced_min"], classify_weak=False)
        dm = [(l, r) for l, r in ps.active_tier1_sorted() if C._is_direct_mult(l, r)]
        exp_r = pcore.expand_equational_knowledge(upd_r["tier2a_reducing_min"], upd_r["tier2b_balanced_min"], ground_eqs=dm, refuted_cands=ps.refuted_candidates_list(), max_rounds=2, classify_weak=False)
        rc = reg1["revision_probe_config"]
        teids = [int(e) for e in upd_r["tool_eids"]]
        bkp = {C._eq_key_pair(d["lhs"], d["rhs"]) for d in (upd_r["tier2a_reducing_min"] + upd_r["tier2b_balanced_min"])}
        obs_p = [ps.rep_tree[k] for k in sorted(ps.rep_tree)[-int(rc["max_observed_terms"]):]]
        rev_o, rev_a = pcore.revise_knowledge_state(
            exp_r["combined_min_reducing"], exp_r["combined_min_balanced"], base_keys=bkp, tool_eids=teids,
            observed_terms=obs_p, max_rw_steps=int(rc["max_rw_steps"]), enable_phase2=bool(rc["enable_phase2"]),
            phase2_max_cands=int(rc["phase2_max_cands"]), phase2_max_nodes=int(rc["phase2_max_nodes"]),
            phase2_max_term_size=int(rc["phase2_max_term_size"]), short_entail_steps=int(rc["short_entail_steps"]),
            phase2_enable_cm=bool(rc["phase2_enable_cm"]), max_rules_touching_sk_reinterp=int(rc["max_rules_touching_sk_reinterp"]),
            enable_finite_magma_2=bool(rc["enable_finite_magma_2"]), verify_max_steps=int(rc["verify_max_steps"]),
            verify_max_depth=int(rc["verify_max_depth"]), verify_max_ops=int(rc["verify_max_ops"]),
        )
        scop_r = pcore.discover_scoped_knowledge(ps.refuted_candidates_list(), top_k_refuted=10)
        th_ev = int(ecnt[0])
        ecnt[0] = 0
        dl_r = pcore.discover_laws(rng_seed=int(reg1["fixture_seed"]), ground_sub_samples=int(reg1["discover_laws_probe"]["ground_sub_samples"]), run_shuffled_ctrl=bool(reg1["discover_laws_probe"]["run_shuffled_ctrl"]))
        dl_cl = dl_r["cost_ledger"]
        split_ok = int(dl_cl["probe_eval_calls"]) + int(dl_cl["ground_sub_eval_calls"]) == int(dl_cl["sk_unique_evals_delta"]) == int(ecnt[0])
    finally:
        C.eval_demand = oc_ev
        sk_engine.eval_demand = os_ev

    # AST scan of cost_ledger emitters
    ctree = ast.parse((pm_dir / "core.py").read_text(encoding="utf-8"))
    asites, amiss = 0, 0
    for nd in ast.walk(ctree):
        if isinstance(nd, ast.Dict):
            for k, v in zip(nd.keys, nd.values):
                if isinstance(k, ast.Constant) and k.value == "cost_ledger" and isinstance(v, ast.Dict):
                    asites += 1
                    if "accounting_boundary" not in {kk.value for kk in v.keys if isinstance(kk, ast.Constant)}:
                        amiss += 1
        elif isinstance(nd, ast.FunctionDef) and nd.name == "cost_ledger":
            for sub in ast.walk(nd):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                    asites += 1
                    if "accounting_boundary" not in {kk.value for kk in sub.value.keys if isinstance(kk, ast.Constant)}:
                        amiss += 1

    oc = reg1["online_isolation_probe_config"]
    o_allocs = max(15000, int(round(int(oc["allocs_per_period"]) * scale)))
    o_ref = [p for p in range(int(oc["law_refresh_every"]), int(oc["periods"]) + 1, int(oc["law_refresh_every"]))]
    o_cfg = C.CoreConfig(
        seed=fseed, horizon=int(oc["horizon"]), periods=int(oc["periods"]), allocs_per_period=o_allocs,
        tool_add_schedule=list(oc["tool_add_schedule"]), max_consec_cached_eps=int(oc["max_consec_cached_eps"]),
        extract_mode=str(oc["extract_mode"]), policy_mode=str(oc["policy_mode"]),
        policy_retain=bool(oc["policy_retain"]), policy_retain_decay=float(oc["policy_retain_decay"]),
        policy_prune_threshold=float(oc["policy_prune_threshold"]), law_refresh_periods=o_ref,
        online_law_feedback=bool(oc["online_law_feedback"]), law_feedback_source=str(oc["law_feedback_source"]),
        online_carry_derived_laws=bool(oc["online_carry_derived_laws"]), online_unified_max_rounds=int(oc["online_unified_max_rounds"]),
        online_rewrite_max_steps=int(oc["online_rewrite_max_steps"]), online_eval_uncached_rewrite=bool(oc["online_eval_uncached_rewrite"]),
        online_revision_mode=str(oc["online_revision_mode"]), online_revision_rw_steps=int(oc["online_revision_rw_steps"]),
        online_revision_enable_phase2=bool(oc["online_revision_enable_phase2"]), online_revision_phase2_max_cands=int(oc["online_revision_phase2_max_cands"]),
        online_revision_phase2_max_nodes=int(oc["online_revision_phase2_max_nodes"]), online_revision_phase2_max_term_size=int(oc["online_revision_phase2_max_term_size"]),
        online_revision_phase2_short_steps=int(oc["online_revision_phase2_short_steps"]), online_revision_phase2_enable_cm=bool(oc["online_revision_phase2_enable_cm"]),
        online_revision_max_observed_terms=int(oc["online_revision_max_observed_terms"]), online_revision_verify_max_steps=int(oc["online_revision_verify_max_steps"]),
        online_revision_verify_max_depth=int(oc["online_revision_verify_max_depth"]), online_revision_verify_max_ops=int(oc["online_revision_verify_max_ops"]),
        limits=dict(pcfg["limits"]),
    )

    def _fp(co):
        return _sha256_b(dumps_strict_json({
            "discovered": co.discovered, "bank_size": len(co.id_key), "exec_allocs": co.exec_allocs,
            "cr": [_eq_key(d["lhs"], d["rhs"]) for d in co._online_carried_red],
            "cb": [_eq_key(d["lhs"], d["rhs"]) for d in co._online_carried_bal],
            "dr": [_eq_key(d["lhs"], d["rhs"]) for d in co._online_dormant_red],
            "db": [_eq_key(d["lhs"], d["rhs"]) for d in co._online_dormant_bal],
            "hc": co.online_law_hit_counts,
            "sn": [[_eq_key(d["lhs"], d["rhs"]) for d in s["laws"]] for s in co.online_law_snapshots],
            "tr": co.online_trace_records, "rv": co.revision_verifier_db_ops,
        }, sort_keys=True).encode("utf-8"))

    oc_full = C.ProtoMindCore(o_cfg)
    ckpt4, ckp8 = None, None
    sp = int(oc["checkpoint_split_period"])
    for p in range(1, int(oc["periods"]) + 1):
        oc_full.step_period()
        if p == 4:
            ckpt4 = json.loads(dumps_strict_json(oc_full.checkpoint()))
        if p == sp:
            ckp8 = json.loads(dumps_strict_json(oc_full.checkpoint()))

    oc_w = C.ProtoMindCore(o_cfg)
    for _ in range(int(oc["periods"])):
        oc_w.step_period()
        oc_w.online_revision_audit.clear()
    wo_ok = _fp(oc_full) == _fp(oc_w)

    oc_r = C.ProtoMindCore.from_checkpoint(ckp8)
    for _ in range(int(oc["periods"]) - sp):
        oc_r.step_period()
    ck_ok = _fp(oc_full) == _fp(oc_r)

    lmiss, lfound, _ = _find_missing_boundaries(
        {"a": ext_r, "b": upd_r, "c": der_r, "d": exp_r, "e": rev_a, "f": scop_r, "g": dl_r, "cost_ledger": pcore.cost_ledger(), "o": {"cost_ledger": oc_full.cost_ledger()}},
        expected_min=int(reg1["expected_live_cost_ledger_min"]),
    )
    _, nf, nok = _find_missing_boundaries({}, expected_min=1)
    neg_ok = (nf == 0) and (not nok)

    # m42-1
    rc1 = C.ProtoMindCore.from_checkpoint(ckpt4)
    oet, oap = rc1._eval_tool_tree_exec, rc1._apply_ids
    fn, pend, mex, preu = [0], [None], [0], [0]

    def _fn(tr, te, ud, cap, pn):
        if fn[0] < 3:
            fl = inspect.currentframe().f_back.f_locals
            fn[0] += 1
            pend[0] = ((int(fl["fi"]), int(fl["ai"])), int(rc1.online_uncached_rewrite_none), int(rc1.online_uncached_rewrite_fallback_calls))
            return None, True, 0, 0
        return oet(tr, te, ud, cap, pn)

    def _ta(fi, ai, df, da, ud, cap, pn):
        if pend[0] is not None:
            pr, pn0, pf0 = pend[0]
            pend[0] = None
            if (int(fi), int(ai)) == pr:
                mex[0] += 1
            if int(rc1.online_uncached_rewrite_none) == pn0 + 1 and int(rc1.online_uncached_rewrite_fallback_calls) == pf0:
                preu[0] += 1
        return oap(fi, ai, df, da, ud, cap, pn)

    rc1._eval_tool_tree_exec = _fn
    rc1._apply_ids = _ta
    for _ in range(8):
        rc1.step_period()
    m42_1_fb = fn[0] >= 1 and mex[0] == fn[0] and preu[0] == fn[0] and pend[0] is None and rc1.online_uncached_rewrite_fallback_calls == rc1.online_uncached_rewrite_none

    rc2 = C.ProtoMindCore.from_checkpoint(ckpt4)
    oet2, oap2 = rc2._eval_tool_tree_exec, rc2._apply_ids
    bt, ba, bn0, bf0 = [False], [False], [0], [0]

    def _foob(tr, te, ud, cap, pn):
        if not bt[0]:
            bt[0] = True
            bn0[0] = int(rc2.online_uncached_rewrite_none)
            bf0[0] = int(rc2.online_uncached_rewrite_fallback_calls)
            return None, False, 0, 0
        return oet2(tr, te, ud, cap, pn)

    def _ta2(*a, **kw):
        if bt[0]:
            ba[0] = True
        return oap2(*a, **kw)

    rc2._eval_tool_tree_exec = _foob
    rc2._apply_ids = _ta2
    for _ in range(8):
        rc2.step_period()
        if bt[0]:
            break
    m42_1_oob = bt[0] and (not ba[0]) and rc2.online_uncached_rewrite_none == bn0[0] and rc2.online_uncached_rewrite_fallback_calls == bf0[0]

    # m42-2
    dag_all = exp_r["derivation_dag_all_proved"]
    known_in = {_eq_key(d["lhs"], d["rhs"]) for d in (upd_r["tier2a_reducing_min"] + upd_r["tier2b_balanced_min"])} | set(dag_all.keys())
    dag_miss = sum(1 for e in dag_all.values() for pl in e.get("parent_laws", ()) if _eq_key(pl[0], pl[1]) not in known_in)

    # m42-3
    _, sa, sm, so = _raw_classify(
        [[10, 11, 12], [10, 13, 17], [14, 11, 18]],
        {10: 0, 11: 1, 12: 2, 13: 3, 14: 0},
        [[10, 11, 12], [10, 13, 17], [14, 13, 17], [14, 11, 18], [11, 12, 13]],
        {10: 0, 11: 1, 12: 2, 13: 3, 14: 0, 17: 2, 18: 3},
        [2, 3, 4, 5],
    )
    p12_edges = [[int(a), int(b), int(e)] for (a, b), e in sorted(pcore.app_cache.items()) if e is not None]
    lp8_gks, laen, _, _ = _raw_classify(p8_edges, p8_rep, p12_edges, dict(ps.rep_tree), teids)
    p8_es = {tuple(e) for e in p8_edges}
    lleak = sum(1 for gk, info in laen.items() if gk in lp8_gks or any(e in p8_es for e in info["edges"]))
    m42_3_ok = len(sa) == 1 and len(sm) == 1 and len(so) == 1 and len(laen) > 0 and lleak == 0

    # m42-4 / m42-7 real non-reflexive rule set + real lemma_db
    dbmp, *_ = verify_sk_dag_nodes(pcore.export_minimal_dag(teids), max_steps=8000, max_depth=512, max_ops=8000000)
    ldb = [dbmp[e] for e in teids]
    rnr = [([0, ["V", 0]], ["V", 0])]
    ey = C.check_equational_entailment([0, [0, ["V", 0]]], ["V", 0], rnr, [], lemma_db=ldb, max_nodes=12, enable_countermodel=True)
    ey_ok = ey["status"] == "ENTAILED_VERIFIED"
    if ey_ok:
        ln, _ = _replay_steps_indep([0, [0, ["V", 0]]], C._embed_entail_steps(ey["left_steps"], rnr), {_eq_key(*rnr[0])})
        rn, _ = _replay_steps_indep(["V", 0], C._embed_entail_steps(ey["right_steps"], rnr), {_eq_key(*rnr[0])})
        ey_ok = ln == rn == ey["meeting_term"]
    cmt = (1, 2) if len(ldb) >= 3 else (0, 1)
    en = C.check_equational_entailment(cmt[0], cmt[1], rnr, [], lemma_db=ldb, max_nodes=12, enable_countermodel=True, max_rules_touching_sk_reinterp=40)
    en_ok = en["status"] == "NOT_ENTAILED_ESTABLISHED" and C.verify_birkhoff_countermodel(cmt[0], cmt[1], rnr, en["countermodel"], lemma_db=ldb)[0]
    eu = C.check_equational_entailment([0, [0, [0, ["V", 0]]]], ["V", 0], [([0, ["V", 0]], [0, [0, ["V", 0]]])], [], lemma_db=ldb, max_nodes=1, fwd_rewrite_steps=0, enable_countermodel=False)
    m42_4_7_ok = ey_ok and en_ok and (eu["status"] == "UNESTABLISHED_WITHIN_BUDGET")

    # m42-7 full lineage round-trip
    ps_rt = C.PersistentEndoState.from_dict(json.loads(dumps_strict_json(ps.to_dict())))
    lift_ok = all(all(isinstance(par, tuple) and len(par) == 2 for par in (pars if isinstance(pars, (list, tuple, set)) else [pars])) for pars in ps.lift_parents.values())
    act_bad = sum(1 for v in ps_act.cand_active_sup.values() if v < 0) + sum(1 for g in ps_act.superseded_gks if g in ps_act.gk_refcount)
    m42_7_lin = len(ps.reg_gk_to_cands) > 0 and len(ps.reg_gk_to_cands) == len(ps_rt.reg_gk_to_cands) and len(ps.lift_parents) == len(ps_rt.lift_parents) and set(ps.proved.keys()) == set(ps_rt.proved.keys()) and lift_ok and act_bad == 0

    # Mutual entailment sequential probe
    dk = db_ks[0]
    sldb = [dk, dk, dk]
    sb = {"lhs": [0, ["V", 0]], "rhs": [1, ["V", 0]], "nvars": 1, "lhs_size": 3, "rhs_size": 3, "status": "PROVED", "source": "shared_abs"}
    s1 = {"lhs": [0, ["V", 0]], "rhs": [2, ["V", 0]], "nvars": 1, "lhs_size": 3, "rhs_size": 3, "status": "PROVED", "source": "crit_pair"}
    s2 = {"lhs": [1, ["V", 0]], "rhs": [2, ["V", 0]], "nvars": 1, "lhs_size": 3, "rhs_size": 3, "status": "PROVED", "source": "crit_pair"}
    mo, ma = pcore.revise_knowledge_state([], [sb, s1, s2], base_keys={C._eq_key_pair(sb["lhs"], sb["rhs"])}, tool_eids=[2, 3, 4], lemma_db=sldb, enable_phase2=True, phase2_max_cands=20, phase2_max_nodes=12, short_entail_steps=2, phase2_enable_cm=True)
    mk = {_eq_key(d["lhs"], d["rhs"]) for d in mo["active_balanced"]}
    mw, mm, me, mexm, mlk = _verify_rev_seq_indep(ma, sldb, [2, 3, 4])
    mut_ok = int(_eq_key(s1["lhs"], s1["rhs"]) in mk) + int(_eq_key(s2["lhs"], s2["rhs"]) in mk) == 1 and _eq_key(sb["lhs"], sb["rhs"]) in mk and ma["action_counts"].get("DELETE_ENTAILED_SHORT", 0) == 1 and mw == 0 and mm == 0 and me == 0 and mexm and mlk == 0

    # H1b
    wf, mf, be, exm, lk = _verify_rev_seq_indep(rev_a, ldb, teids)
    out_all = rev_o["active_reducing"] + rev_o["active_balanced"] + rev_o["dormant_reducing"] + rev_o["dormant_balanced"]
    np_out = sum(1 for d in out_all if d.get("status") != VerifyStatus.PROVED.value)
    ks_out = sum(1 for d in out_all if pat_has_primitive_ks(d["lhs"], teids) or pat_has_primitive_ks(d["rhs"], teids))
    rkeys = {_eq_key(d["lhs"], d["rhs"]) for d in ps.refuted_candidates_list()}
    r5 = rev_a["revision_5key"]

    h1a_obs = {
        "version_eq": pm.__version__, "sk_engine_hash_ok": sk_ok, "verifier_hash_ok": vf_ok,
        "stale_version_refs_eq": int(stale), "fkc_imports_eq": int(fkc_imp),
        "verifier_lazy_import_isolated": bool(lazy), "verifier_ast_imports_only_enum_json": vmods == {"enum", "json"},
        "control_battery_passed_eq": bpass, "control_battery_failed_eq": btot - bpass,
        "verify_cache_strict_invalid_evidence": bool(vc_ok), "eval_demand_pos_ctrl_gt_0": bool(pos_ok),
        "eval_demand_theory_calls_eq": th_ev, "discover_laws_split_eval_exact": bool(split_ok),
        "cost_ledger_ast_sites_eq": asites, "cost_ledger_ast_missing_eq": amiss,
        "cost_ledger_live_found_ge": lfound, "cost_ledger_live_missing_eq": lmiss,
        "cost_ledger_empty_neg_ctrl_rejected": bool(neg_ok),
        "m42_1_rewrite_none_exact_pair_and_post_apply": bool(m42_1_fb),
        "m42_1_budget_exhaust_no_fallback_inc": bool(m42_1_oob),
        "m42_2_derivation_dag_missing_parents_eq": int(dag_miss),
        "m42_2_derivation_dag_non_empty": len(dag_all) > 0,
        "m42_3_raw_app_cache_3way_and_live_ok": bool(m42_3_ok),
        "m42_4_7_entailment_3way_real_lemmadb_ok": bool(m42_4_7_ok),
        "m42_7_endo_lineage_full_roundtrip_ok": bool(m42_7_lin),
        "write_only_audit_isolation_bit_identical": bool(wo_ok),
        "checkpoint_roundtrip_bit_identical": bool(ck_ok),
        "mutual_entailment_sequential_keeps_one": bool(mut_ok),
    }
    h1b_obs = {
        "entailment_mode_eq": rev_a["entailment_mode"],
        "revision_sk_eval_allocs_eq": int(rev_a["cost_ledger"]["sk_eval_allocs"]),
        "revision_ledger_has_boundary": isinstance(rev_a.get("cost_ledger", {}).get("accounting_boundary"), dict),
        "non_proved_output_laws_eq": int(np_out), "primitive_ks_output_laws_eq": int(ks_out),
        "deleted_keys_in_operational_eq": int(lk), "theorems_labeled_refuted_or_invalid_eq": int(be),
        "refuted_conjectures_admitted_eq": len({_eq_key(d["lhs"], d["rhs"]) for d in out_all} & rkeys),
        "modified_laws_unproved_or_missing_parents_eq": int(mf),
        "sequential_witness_failures_eq": int(wf), "sequential_final_state_exact_match": bool(exm),
        "revision_5key_conserved": int(r5["tested"]) == int(r5["proved"] + r5["refuted"] + r5["invalid"] + r5["unresolved"]),
    }
    return h1a_obs, h1b_obs


def _verify_audit_records_indep(aud: dict, asr: list, abal: list, ldb: list):
    sr_set = {_eq_key(d["lhs"], d["rhs"]) for d in asr}
    bal_set = {_eq_key(d["lhs"], d["rhs"]) for d in abal}
    all_pairs = [(d["lhs"], d["rhs"]) for d in asr] + [(d["lhs"], d["rhs"]) for d in abal]
    ef, cf = 0, 0
    cnts = {"ENTAILED_VERIFIED": 0, "NOT_ENTAILED_ESTABLISHED": 0, "UNESTABLISHED_WITHIN_BUDGET": 0}
    for rec in aud["records"]:
        st = rec["status"]
        cnts[st] = cnts.get(st, 0) + 1
        if st == "ENTAILED_VERIFIED":
            ln, _ = _replay_steps_indep(rec["lhs"], rec["left_steps"], sr_set, bal_set)
            rn, _ = _replay_steps_indep(rec["rhs"], rec["right_steps"], sr_set, bal_set)
            if ln is None or rn is None or ln != rn or ln != rec["meeting_term"]:
                ef += 1
        elif st == "NOT_ENTAILED_ESTABLISHED":
            ok_cm, _ = C.verify_birkhoff_countermodel(rec["lhs"], rec["rhs"], all_pairs, rec["countermodel"], lemma_db=ldb)
            if not ok_cm:
                cf += 1
    if cnts != aud["counts"]:
        ef += 1
    return ef, cf, cnts


def main():
    ap = argparse.ArgumentParser(description="Standalone independent verifier for FKC-043")
    ap.add_argument("--results-dir", type=str, default=str(FKC_DIR / "results"))
    ap.add_argument("--require-clean", action="store_true")
    ap.add_argument("--skip-replay", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    errors = []
    _self_check_no_fkc_imports(errors)

    rdir = Path(args.results_dir)
    zpath = rdir / "run.zip"
    spath = rdir / "summary.json"
    cpath = rdir / "SHA256SUMS"
    for p in (zpath, spath, cpath):
        if not p.exists():
            print(f"FAIL: missing {p}")
            sys.exit(1)

    # SHA256SUMS
    for line in cpath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        dig, fn = line.split()
        if _sha256_f(rdir / fn) != dig:
            errors.append(f"SHA256SUMS mismatch for {fn}")

    # Load zip members strictly (no NaN/Infinity)
    with zipfile.ZipFile(zpath, "r") as zf:
        names = set(zf.namelist())
        expected = {"manifest.json", "summary.json", "e1.json", "e2.json", "e3.json", "e4.json"}
        if names != expected:
            errors.append(f"unexpected zip members: {sorted(names)}")
        s_zip_bytes = zf.read("summary.json")
        if s_zip_bytes != spath.read_bytes():
            errors.append("disk summary.json differs from zip summary.json")
        manifest = _loads_strict(zf.read("manifest.json"), "manifest.json")
        summary = _loads_strict(s_zip_bytes, "summary.json")
        e1 = _loads_strict(zf.read("e1.json"), "e1.json")
        e2 = _loads_strict(zf.read("e2.json"), "e2.json")
        e3 = _loads_strict(zf.read("e3.json"), "e3.json")
        e4 = _loads_strict(zf.read("e4.json"), "e4.json")

    # Registration lock hashes
    regs = {k: _loads_strict((REG_DIR / fn).read_bytes(), fn) for k, fn in REG_FILES.items()}
    for line in (REG_DIR / "REGISTRATION_SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        dig, fn = line.split()
        act = _sha256_f(REG_DIR / fn)
        if act != dig or manifest["registry_sha256"].get(fn) != dig:
            errors.append(f"registration hash mismatch: {fn}")
    if manifest["registry_sha256"].get("REGISTRATION_SHA256SUMS") != _sha256_f(REG_DIR / "REGISTRATION_SHA256SUMS"):
        errors.append("REGISTRATION_SHA256SUMS manifest mismatch")
    for rel, dig in manifest["code_sha256"].items():
        if _sha256_f(REPO_ROOT / rel) != dig:
            errors.append(f"code hash mismatch: {rel}")

    if args.require_clean:
        if manifest.get("code_or_registry_dirty"):
            errors.append(f"manifest reports dirty tree: {manifest.get('dirty_files')}")
        head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        if head != manifest.get("git_head"):
            errors.append(f"git HEAD {head} != manifest {manifest.get('git_head')}")
        st = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).splitlines()
        dirty_now = [ln[3:].strip() for ln in st if ln.strip() and (ln[3:].strip().startswith("protomind_core/") or (ln[3:].strip().startswith("fkc043/") and not ln[3:].strip().startswith("fkc043/results/")))]
        if dirty_now:
            errors.append(f"working tree dirty: {dirty_now}")

    scale = float(summary["scale"])
    # E1 live re-execution
    h1a_obs, h1b_obs = _rerun_e1_live(regs["E1"], scale)
    v1a, b1a = _eval_criteria(regs["E1"]["hypotheses"]["H1a"]["pass_criteria"], h1a_obs)
    v1b, b1b = _eval_criteria(regs["E1"]["hypotheses"]["H1b"]["pass_criteria"], h1b_obs)
    if v1a != summary["verdicts"]["H1a"]:
        errors.append(f"H1a verdict mismatch: {v1a} ({b1a}) vs {summary['verdicts']['H1a']}")
    if v1b != summary["verdicts"]["H1b"]:
        errors.append(f"H1b verdict mismatch: {v1b} ({b1b}) vs {summary['verdicts']['H1b']}")

    # E2 full independent verification
    e2_np, e2_repf, e2_ks, e2_del, e2_ep, e2_refa, e2_wf, e2_sm, e2_ef, e2_cf, e2_gf, e2_hf, e2_dm, e2_ska, e2_r5m, e2_abm = (0,) * 16
    e2_abmin = 10**9
    e2_3val_ok = True
    e2_card_ok = True
    ar_rates, sz_rates, rn_rates = [], [], []
    all3_pos, mod_min_cnts = 0, []
    e2_arms_by_seed = {}
    for sr in e2["seeds"]:
        teids = sr["tool_eids"]
        dbm, *_ = verify_sk_dag_nodes(sr["dag_p16"], max_steps=8000, max_depth=512, max_ops=8000000)
        ldb = [dbm[int(e)] for e in teids]
        ra = sr["revision_audit"]
        if ra["entailment_mode"] != "3_valued_with_cm":
            e2_3val_ok = False
        wf, mf, be, exm, lk = _verify_rev_seq_indep(ra, ldb, teids)
        e2_wf += wf
        e2_repf += mf
        e2_ep += be
        e2_del += lk
        if not exm:
            e2_sm += 1
        e2_ska += int(ra["cost_ledger"]["sk_eval_allocs"])
        r5 = ra["revision_5key"]
        if int(r5["tested"]) != int(r5["proved"] + r5["refuted"] + r5["invalid"] + r5["unresolved"]):
            e2_r5m += 1
        ar_r = len(sr["arms"]["AUTO_REVISE"]["active_reducing"])
        ar_b = len(sr["arms"]["AUTO_REVISE"]["active_balanced"])
        k0_r = int(sr["k0_red_count"])
        k0_b = int(sr["k0_bal_count"])
        tr_exp = min(ar_r, k0_r)
        tb_exp = min(ar_b, k0_b)
        rem_exp = (ar_r + ar_b) - (tr_exp + tb_exp)
        if rem_exp > 0:
            add_r = min(rem_exp, k0_r - tr_exp)
            tr_exp += add_r
            rem_exp -= add_r
            tb_exp += min(rem_exp, k0_b - tb_exp)
        if tr_exp + tb_exp != ar_r + ar_b:
            e2_card_ok = False
        for ec in ("EXT_PRUNE_MATCHED_SIZE", "EXT_PRUNE_RANDOM_MATCHED"):
            if len(sr["arms"][ec]["active_reducing"]) != tr_exp or len(sr["arms"][ec]["active_balanced"]) != tb_exp:
                e2_card_ok = False
        rkeys = set(sr["refuted_keys"])
        ar_op = sr["arms"]["AUTO_REVISE"]["active_reducing"] + sr["arms"]["AUTO_REVISE"]["active_balanced"] + sr["dormant_reducing"] + sr["dormant_balanced"]
        e2_refa += len({_eq_key(d["lhs"], d["rhs"]) for d in ar_op} & rkeys)
        for lw in sr["dormant_reducing"] + sr["dormant_balanced"]:
            if lw["status"] != VerifyStatus.PROVED.value:
                e2_np += 1
            if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                e2_ks += 1
        mod_keys = {_eq_key(ev["new_lhs"], ev["new_rhs"]) for ev in ra["decision_log"] if ev["action"].startswith("MODIFY_")}
        e2_arms_by_seed[int(sr["seed"])] = sr
        for aname, ad in sr["arms"].items():
            asr, abal = ad["active_reducing"], ad["active_balanced"]
            for lw in asr + abal:
                if lw["status"] != VerifyStatus.PROVED.value:
                    e2_np += 1
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    e2_ks += 1
            if aname != "RAW_ACCUMULATION":
                la = ad["loss_audit"]
                if la["entailment_mode"] != "3_valued_with_cm":
                    e2_3val_ok = False
                ef, cf, cnts = _verify_audit_records_indep(la, asr, abal, ldb)
                e2_ef += ef
                e2_cf += cf
                rate = round(cnts["ENTAILED_VERIFIED"] / len(la["records"]), 6) if la["records"] else 0.0
                if aname == "AUTO_REVISE":
                    ar_rates.append(rate)
                elif aname == "EXT_PRUNE_MATCHED_SIZE":
                    sz_rates.append(rate)
                else:
                    rn_rates.append(rate)
            # Replay all Tier-1 ground joinability claims
            sr_pairs = [(d["lhs"], d["rhs"]) for d in asr]
            sr_idx = C.build_rule_index(sr_pairs) if sr_pairs else None
            rw_s = int(regs["E2"]["cross_form_config"]["ground_partition_max_rw_steps"])
            for gl, gr in ad["ground_joinable_pairs"]:
                ln, _ = C.rewrite_with_trace(gl, sr_pairs, max_steps=rw_s, rule_index=sr_idx)
                rn, _ = C.rewrite_with_trace(gr, sr_pairs, max_steps=rw_s, rule_index=sr_idx)
                if ln != rn:
                    e2_gf += 1
            nr = ad["next_round"]
            e2_np += int(nr["new_min_non_proved"])
            e2_ks += int(nr["new_min_primitive_ks"])
            ndag = nr["derivation_dag_all_proved"]
            known = {_eq_key(d["lhs"], d["rhs"]) for d in (asr + abal)} | set(ndag.keys())
            for ent in ndag.values():
                for pl in ent.get("parent_laws", ()):
                    if _eq_key(pl[0], pl[1]) not in known:
                        e2_dm += 1
                if not ent["subsumed_in_final"] and (pat_has_primitive_ks(ent["lhs"], teids) or pat_has_primitive_ks(ent["rhs"], teids)):
                    e2_ks += 1
            if aname == "AUTO_REVISE":
                mp_cnt = 0
                for dkey, ent in ndag.items():
                    if not ent["subsumed_in_final"] and any(_eq_key(pl[0], pl[1]) in mod_keys for pl in ent.get("parent_laws", ())):
                        mp_cnt += 1
                        st_b, _ = verify_open_equiv_db(ent["lhs"], ent["rhs"], ldb, max_steps=6000, max_depth=512, max_ops=500000)
                        if st_b != VerifyStatus.PROVED:
                            e2_repf += 1
                mod_min_cnts.append(mp_cnt)
        # Recompute maintain/delete/modify positivity directly from decision_log and inputs/outputs
        in_set = {_eq_key(l, r) for l, r in (ra["input_sr"] + ra["input_bal"])}
        out_set = set(ra["output_sr_keys"]) | set(ra["output_bal_keys"])
        d_c = sum(1 for ev in ra["decision_log"] if ev["action"].startswith("DELETE_") or ev["action"] == "DORMANT_DELETE_NOW_SHORT")
        m_c = sum(1 for ev in ra["decision_log"] if ev["action"].startswith("MODIFY_"))
        if len(in_set & out_set) > 0 and d_c > 0 and m_c > 0:
            all3_pos += 1
        sc = sr["scoped_revision"]
        for hc in sc["conditional_horn_records"]:
            if not _check_horn(hc, sc["bounded_domain_map"], ldb):
                e2_hf += 1
        am, af, _ = _find_missing_boundaries(sr, expected_min=int(regs["E2"]["expected_ledgers_per_seed_min"]))
        e2_abm += am
        e2_abmin = min(e2_abmin, af)

    h2a_obs = {
        "entailment_mode_3val_all_ok": e2_3val_ok,
        "external_control_card_matched_all": e2_card_ok,
        "non_proved_laws_total_eq": e2_np,
        "modified_and_bridge_reproof_failures_eq": e2_repf,
        "primitive_ks_total_eq": e2_ks,
        "deleted_keys_in_operational_total_eq": e2_del,
        "theorems_labeled_refuted_or_invalid_total_eq": e2_ep,
        "refuted_conjectures_admitted_total_eq": e2_refa,
        "sequential_witness_failures_total_eq": e2_wf,
        "sequential_final_state_mismatch_total_eq": e2_sm,
        "loss_audit_entailed_trace_failures_eq": e2_ef,
        "loss_audit_countermodel_failures_eq": e2_cf,
        "ground_joinable_replay_failures_eq": e2_gf,
        "scoped_horn_cert_failures_eq": e2_hf,
        "next_round_dag_missing_parents_total_eq": e2_dm,
        "revision_sk_eval_allocs_total_eq": e2_ska,
        "revision_5key_mismatch_total_eq": e2_r5m,
        "accounting_boundary_missing_total_eq": e2_abm,
        "accounting_boundary_found_per_seed_ge": e2_abmin if e2["seeds"] else 0,
    }
    d_sz = [a - b for a, b in zip(ar_rates, sz_rates)]
    d_rn = [a - b for a, b in zip(ar_rates, rn_rates)]
    h2b_obs = {
        "beats_ext_size_seeds_ge": sum(1 for d in d_sz if d > 0),
        "beats_ext_size_wilcoxon_p_lt": round(_wilcoxon_gt(d_sz), 8),
        "beats_ext_random_seeds_ge": sum(1 for d in d_rn if d > 0),
        "beats_ext_random_wilcoxon_p_lt": round(_wilcoxon_gt(d_rn), 8),
    }
    h2c_obs = {
        "all_three_actions_positive_seeds_eq": all3_pos,
        "mod_parent_in_final_min_seeds_ge": sum(1 for c in mod_min_cnts if c > 0),
        "mod_parent_in_final_min_wilcoxon_p_lt": round(_wilcoxon_gt(mod_min_cnts), 8),
    }
    for hn, hobs in (("H2a", h2a_obs), ("H2b", h2b_obs), ("H2c", h2c_obs)):
        vv, bb = _eval_criteria(regs["E2"]["hypotheses"][hn]["pass_criteria"], hobs)
        if vv != summary["verdicts"][hn]:
            errors.append(f"{hn} verdict mismatch: {vv} ({bb}) vs {summary['verdicts'][hn]}")
        if hobs != summary["observed"]["E2"][hn]:
            errors.append(f"{hn} observed mismatch: {hobs} vs {summary['observed']['E2'][hn]}")

    # E3 full independent verification
    e3_pref = True
    e3_samp = True
    e3_3val = True
    e3_kl, e3_el, e3_gf, e3_lf, e3_ks, e3_gtf, e3_lef, e3_lcf, e3_abm = (0,) * 9
    e3_abmin = 10**9
    gj_rec = {t: [] for t in regs["E3"]["theories_evaluated_ground"]}
    for sr in e3["seeds"]:
        seed = int(sr["seed"])
        t16, t20 = sr["tool_eids_p16"], sr["tool_eids_p20"]
        if len(t20) < len(t16) or t20[:len(t16)] != t16:
            e3_pref = False
        dbm, *_ = verify_sk_dag_nodes(sr["dag_p20"], max_steps=8000, max_depth=512, max_ops=8000000)
        ldb = [dbm[int(e)] for e in t20]
        p16_es = {(int(a), int(b), int(c)) for a, b, c in sr["raw_p16_edges"]}
        p20_es = {(int(a), int(b), int(c)) for a, b, c in sr["raw_p20_edges"]}
        p16_gks = set(sr["raw_p16_gk_keys"])
        rep20 = {int(k): v for k, v in sr["p20_rep_tree_sampled_eids"].items()}
        aen_keys = sr["all_edges_new_keys"]
        kg = min(int(regs["E3"]["ground_eval_config"]["max_sample"]), len(aen_keys))
        exp_gi = sorted(random.Random(seed + int(regs["E3"]["seed_offsets"]["all_edges_new_ground_sample"])).sample(range(len(aen_keys)), kg)) if kg > 0 else []
        if exp_gi != sr["ground_sample_indices"] or [aen_keys[i] for i in exp_gi] != [x["eq_key"] for x in sr["sampled_ground"]]:
            e3_samp = False
        s_gmap = {}
        for x in sr["sampled_ground"]:
            s_gmap[x["eq_key"]] = x
            if x["eq_key"] in p16_gks:
                e3_kl += 1
            if not x["supporting_edges"]:
                e3_el += 1
            for fi, ai, eid in x["supporting_edges"]:
                et = (int(fi), int(ai), int(eid))
                if et in p16_es or et not in p20_es:
                    e3_el += 1
                else:
                    rf, ra, re_ = rep20.get(et[0]), rep20.get(et[1]), rep20.get(et[2])
                    ori = None if (rf is None or ra is None or re_ is None) else C._orient_law([rf, ra], re_)
                    if ori is None or _eq_key(ori[0], ori[1]) != x["eq_key"]:
                        e3_el += 1
            st_g, _ = verify_open_equiv_db(x["lhs"], x["rhs"], ldb, max_steps=6000, max_depth=512, max_ops=500000)
            if st_g != VerifyStatus.PROVED:
                e3_gf += 1
            if pat_has_primitive_ks(x["lhs"], t20) or pat_has_primitive_ks(x["rhs"], t20):
                e3_ks += 1
        nl_keys = sr["p20_new_law_keys"]
        kl = min(int(regs["E3"]["law_eval_config"]["max_sample"]), len(nl_keys))
        exp_li = sorted(random.Random(seed + int(regs["E3"]["seed_offsets"]["p20_new_laws_sample"])).sample(range(len(nl_keys)), kl)) if kl > 0 else []
        if exp_li != sr["law_sample_indices"] or [nl_keys[i] for i in exp_li] != [x["eq_key"] for x in sr["sampled_laws"]]:
            e3_samp = False
        for x in sr["sampled_laws"]:
            st_l, _ = verify_open_equiv_db(x["lhs"], x["rhs"], ldb, max_steps=6000, max_depth=512, max_ops=500000)
            if st_l != VerifyStatus.PROVED:
                e3_lf += 1
            if pat_has_primitive_ks(x["lhs"], t20) or pat_has_primitive_ks(x["rhs"], t20):
                e3_ks += 1
        s2 = e2_arms_by_seed[seed]
        th_sr = {
            "BASE_ONLY": sr["base_only_reducing"],
            "RAW_ACCUMULATION": s2["arms"]["RAW_ACCUMULATION"]["active_reducing"],
            "AUTO_REVISE": s2["arms"]["AUTO_REVISE"]["active_reducing"],
            "AUTO_REVISE_PLUS_DORMANT": s2["arms"]["AUTO_REVISE"]["active_reducing"] + s2["dormant_reducing"],
            "EXT_PRUNE_MATCHED_SIZE": s2["arms"]["EXT_PRUNE_MATCHED_SIZE"]["active_reducing"],
            "EXT_PRUNE_RANDOM_MATCHED": s2["arms"]["EXT_PRUNE_RANDOM_MATCHED"]["active_reducing"],
        }
        th_bal = {
            "BASE_ONLY": sr["base_only_balanced"],
            "RAW_ACCUMULATION": s2["arms"]["RAW_ACCUMULATION"]["active_balanced"],
            "AUTO_REVISE": s2["arms"]["AUTO_REVISE"]["active_balanced"],
            "EXT_PRUNE_MATCHED_SIZE": s2["arms"]["EXT_PRUNE_MATCHED_SIZE"]["active_balanced"],
            "EXT_PRUNE_RANDOM_MATCHED": s2["arms"]["EXT_PRUNE_RANDOM_MATCHED"]["active_balanced"],
        }
        for tn, tsr in th_sr.items():
            sset = {_eq_key(d["lhs"], d["rhs"]) for d in tsr}
            seen_j = set()
            for jrec in sr["ground_results"][tn]["joined"]:
                gx = s_gmap.get(jrec["eq_key"])
                if gx is None or jrec["eq_key"] in seen_j:
                    e3_gtf += 1
                    continue
                seen_j.add(jrec["eq_key"])
                ln, _ = _replay_steps_indep(gx["lhs"], jrec["left_trace"], sset)
                rn, _ = _replay_steps_indep(gx["rhs"], jrec["right_trace"], sset)
                if ln is None or rn is None or ln != rn or ln != jrec["meeting_term"]:
                    e3_gtf += 1
            if len(seen_j) != sr["ground_results"][tn]["joined_count"]:
                e3_gtf += 1
            gj_rec[tn].append(len(seen_j))
        for tn in regs["E3"]["theories_evaluated_laws"]:
            la = sr["law_results"][tn]
            if la["entailment_mode"] != "3_valued_with_cm":
                e3_3val = False
            ef, cf, _ = _verify_audit_records_indep(la, th_sr[tn], th_bal[tn], ldb)
            e3_lef += ef
            e3_lcf += cf
        am, af, _ = _find_missing_boundaries(sr, expected_min=int(regs["E3"]["expected_ledgers_per_seed_min"]))
        e3_abm += am
        e3_abmin = min(e3_abmin, af)

    h3a_obs = {
        "tool_eids_prefix_ok_all": e3_pref,
        "raw_key_leakage_total_eq": e3_kl,
        "raw_edge_leakage_total_eq": e3_el,
        "sample_indices_exact_all": e3_samp,
        "sampled_ground_reproof_failures_eq": e3_gf,
        "sampled_laws_reproof_failures_eq": e3_lf,
        "primitive_ks_total_eq": e3_ks,
        "ground_trace_replay_failures_eq": e3_gtf,
        "law_audit_entailment_mode_3val_all": e3_3val,
        "law_audit_entailed_trace_failures_eq": e3_lef,
        "law_audit_countermodel_failures_eq": e3_lcf,
        "accounting_boundary_missing_total_eq": e3_abm,
        "accounting_boundary_found_per_seed_ge": e3_abmin if e3["seeds"] else 0,
    }
    d3_sz = [a - b for a, b in zip(gj_rec["AUTO_REVISE"], gj_rec["EXT_PRUNE_MATCHED_SIZE"])]
    d3_rn = [a - b for a, b in zip(gj_rec["AUTO_REVISE"], gj_rec["EXT_PRUNE_RANDOM_MATCHED"])]
    h3b_obs = {
        "beats_ext_size_seeds_ge": sum(1 for d in d3_sz if d > 0),
        "beats_ext_size_wilcoxon_p_lt": round(_wilcoxon_gt(d3_sz), 8),
        "beats_ext_random_seeds_ge": sum(1 for d in d3_rn if d > 0),
        "beats_ext_random_wilcoxon_p_lt": round(_wilcoxon_gt(d3_rn), 8),
    }
    for hn, hobs in (("H3a", h3a_obs), ("H3b", h3b_obs)):
        vv, bb = _eval_criteria(regs["E3"]["hypotheses"][hn]["pass_criteria"], hobs)
        if vv != summary["verdicts"][hn]:
            errors.append(f"{hn} verdict mismatch: {vv} ({bb}) vs {summary['verdicts'][hn]}")
        if hobs != summary["observed"]["E3"][hn]:
            errors.append(f"{hn} observed mismatch: {hobs} vs {summary['observed']['E3'][hn]}")

    # E4 full independent verification
    limits4 = dict(regs["E4"]["rollout_config"]["limits"])
    e4_dang, e4_oob, e4_sbad, e4_del, e4_ep, e4_rwf, e4_rsm, e4_rmf, e4_s5, e4_tf, e4_yk, e4_fb = (0,) * 12
    e4_mode_ok = True
    by_as = {}
    for r in e4["runs"]:
        by_as[(r["arm"], int(r["seed"]))] = r
        e4_dang += int(r["dangling_or_cyclic_errors"])
        for pl in r["period_logs"]:
            if int(pl["exec_allocs_cum"]) > int(pl["period_target_cap"]):
                e4_oob += 1
        dag = r["dag"]
        dbm, *_ = verify_sk_dag_nodes(dag, max_steps=8000, max_depth=512, max_ops=8000000) if dag else ({},)
        snaps = r["online_law_snapshots"]
        for s in snaps:
            ste = s["tool_eids"]
            for lw in s["laws"]:
                if lw["status"] != VerifyStatus.PROVED.value or pat_has_primitive_ks(lw["lhs"], ste) or pat_has_primitive_ks(lw["rhs"], ste):
                    e4_sbad += 1
            for ck in ("status_5key_cum", "revision_5key_cum"):
                c5 = s[ck]
                if int(c5["tested"]) != int(c5["proved"] + c5["refuted"] + c5["invalid"] + c5["unresolved"]):
                    e4_s5 += 1
        # Replay all online rewrite traces
        exp_cache = {}

        def _exp(eid):
            eid = int(eid)
            if eid == 0:
                return "K"
            if eid == 1:
                return "S"
            if eid in exp_cache:
                return exp_cache[eid]
            nd = dag[str(eid)]
            v = (_exp(nd["left"]), _exp(nd["right"]))
            exp_cache[eid] = v
            return v

        def _p2sk(p, ste):
            return _exp(ste[p]) if isinstance(p, int) else (_p2sk(p[0], ste), _p2sk(p[1], ste))

        nf_cache = {}
        dr_cnt = 0
        for tr in r["online_trace_records"]:
            s = snaps[int(tr["snapshot_idx"])]
            ste, laws = s["tool_eids"], s["laws"]
            cur = tr["orig"]
            srcs, rev_u, ok_t = set(), False, True
            for st in tr["trace"]:
                lw = laws[int(st["law_idx"])]
                srcs.add(str(lw["source"]))
                if lw.get("revised", False):
                    rev_u = True
                nxt = _apply_step_indep(cur, {"rule_lhs": lw["lhs"], "rule_rhs": lw["rhs"], "path": st["path"], "direction": st.get("direction", "fwd")})
                if nxt is None:
                    ok_t = False
                    break
                cur = nxt
            if not ok_t or cur != tr["rewritten"] or C._psize(cur) >= C._psize(tr["orig"]):
                e4_tf += 1
                continue
            if any(x not in BASE_ENDO_SOURCES for x in srcs) or rev_u:
                dr_cnt += 1
            eo, er, ez = _p2sk(tr["orig"], ste), _p2sk(tr["rewritten"], ste), _exp(tr["resolved_eid"])
            keys3 = []
            for ex in (eo, er, ez):
                sk = str(ex)
                if sk not in nf_cache:
                    ok_e, _, ca, _, cb, *_ = sk_engine.eval_demand(ex, **limits4)
                    nf_cache[sk] = (ca, cb) if ok_e else None
                keys3.append(nf_cache[sk])
            if all(k is not None for k in keys3):
                if not (keys3[0] == keys3[1] == keys3[2]):
                    e4_tf += 1
            else:
                e4_fb += 1
                ldb_s = [dbm[int(e)] for e in ste]
                s1, _ = verify_open_equiv_db(tr["orig"], tr["rewritten"], ldb_s, max_steps=8000, max_depth=512, max_ops=4000000)
                s2, _ = verify_open_equiv_db(tr["rewritten"], len(ldb_s), ldb_s + [dbm[int(tr["resolved_eid"])]], max_steps=8000, max_depth=512, max_ops=4000000)
                if s1 != VerifyStatus.PROVED or s2 != VerifyStatus.PROVED:
                    e4_tf += 1
        if dr_cnt != r["derived_or_revised_law_trace_hits"]:
            e4_tf += 1
        for aud in r["online_revision_audit"]:
            if aud["entailment_mode"] != "2_valued_bounded_no_cm":
                e4_mode_ok = False
            if any(ev.get("entailment_status") == "NOT_ENTAILED_ESTABLISHED" or ev.get("action") == "MAINTAIN_INDEPENDENT_CM" for ev in aud["decision_log"]):
                e4_mode_ok = False
            ldb_c = [dbm[int(e)] for e in aud["tool_eids"]]
            wf, mf, be, exm, lk = _verify_rev_seq_indep(aud, ldb_c, aud["tool_eids"])
            e4_rwf += wf
            e4_rmf += mf
            e4_ep += be
            e4_del += lk
            if not exm:
                e4_rsm += 1

    seeds4 = [int(s) for s in e4["seeds"]]
    arms4 = list(e4["arms"])
    e4_abm, e4_abmin = 0, 10**9
    for s in seeds4:
        ref_sn = by_as[("ENDO_CARRY_REVISE", s)]["online_law_snapshots"]
        yk_sn = by_as[("ENDO_CARRY_YOKED_SIZE", s)]["online_law_snapshots"]
        for rs, ys in zip(ref_sn, yk_sn):
            if int(ys["carried_laws_out_red_count"]) > int(rs["carried_laws_out_red_count"]) or int(ys["carried_laws_out_bal_count"]) > int(rs["carried_laws_out_bal_count"]):
                e4_yk += 1
        am, af, _ = _find_missing_boundaries([by_as[(a, s)] for a in arms4], expected_min=int(regs["E4"]["expected_ledgers_per_seed_min"]))
        e4_abm += am
        e4_abmin = min(e4_abmin, af)

    # Recompute full pairwise Wilcoxon matrix (m42-5)
    pw_exact = True
    for m in regs["E4"]["pairwise_wilcoxon_metrics"]:
        if m not in summary.get("E4_pairwise_wilcoxon", {}):
            pw_exact = False
            continue
        for a in arms4:
            va = [by_as[(a, s)][m] for s in seeds4]
            for b in arms4:
                if a == b:
                    continue
                vb = [by_as[(b, s)][m] for s in seeds4]
                diffs = [x - y for x, y in zip(va, vb)]
                cell = summary["E4_pairwise_wilcoxon"][m][a][b]
                if (
                    abs(float(cell["p_gt"]) - round(_wilcoxon_gt(diffs), 8)) > 1e-12
                    or int(cell["wins"]) != sum(1 for d in diffs if d > 0)
                    or int(cell["ties"]) != sum(1 for d in diffs if d == 0)
                    or int(cell["losses"]) != sum(1 for d in diffs if d < 0)
                ):
                    pw_exact = False

    # Live deterministic replay of configured seed & arm
    rseed = int(regs["E4"]["live_replay_seed"])
    rarm = str(regs["E4"]["live_replay_arm"])
    if args.skip_replay:
        replay_ok = bool(summary["observed"]["E4"]["H4a"]["live_replay_43019_exact"])
    elif (rarm, rseed) in by_as:
        rcfg4 = regs["E4"]["rollout_config"]
        acfg4 = regs["E4"]["arms"][rarm]
        ocfg4 = regs["E4"]["online_revision_config_for_auto_arm"]
        periods4 = int(rcfg4["periods"]) if scale >= 1.0 else max(8, int(round(rcfg4["periods"] * scale)))
        if periods4 % int(rcfg4["law_refresh_every"]) != 0:
            periods4 = ((periods4 // int(rcfg4["law_refresh_every"])) + 1) * int(rcfg4["law_refresh_every"])
        allocs4 = max(15000, int(round(int(rcfg4["allocs_per_period"]) * scale)))
        ref4 = [p for p in range(int(rcfg4["law_refresh_every"]), periods4 + 1, int(rcfg4["law_refresh_every"]))]
        cre = C.ProtoMindCore(C.CoreConfig(
            seed=rseed, horizon=int(rcfg4["horizon"]), periods=periods4, allocs_per_period=allocs4,
            tool_add_schedule=list(rcfg4["tool_add_schedule"]), max_consec_cached_eps=int(rcfg4["max_consec_cached_eps"]),
            extract_mode=str(rcfg4["extract_mode"]), policy_mode=str(rcfg4["policy_mode"]),
            policy_retain=bool(rcfg4["policy_retain"]), policy_retain_decay=float(rcfg4["policy_retain_decay"]),
            policy_prune_threshold=float(rcfg4["policy_prune_threshold"]),
            online_law_feedback=bool(acfg4["online_law_feedback"]), law_feedback_source=str(acfg4["law_feedback_source"]),
            online_carry_derived_laws=bool(acfg4["online_carry_derived_laws"]), online_revision_mode=str(acfg4["online_revision_mode"]),
            online_unified_max_rounds=int(rcfg4["online_unified_max_rounds"]), online_rewrite_max_steps=int(rcfg4["online_rewrite_max_steps"]),
            online_eval_uncached_rewrite=bool(rcfg4["online_eval_uncached_rewrite"]), law_refresh_periods=ref4,
            online_revision_rw_steps=int(ocfg4["online_revision_rw_steps"]), online_revision_enable_phase2=bool(ocfg4["online_revision_enable_phase2"]),
            online_revision_phase2_max_cands=int(ocfg4["online_revision_phase2_max_cands"]), online_revision_phase2_max_nodes=int(ocfg4["online_revision_phase2_max_nodes"]),
            online_revision_phase2_max_term_size=int(ocfg4["online_revision_phase2_max_term_size"]), online_revision_phase2_short_steps=int(ocfg4["online_revision_phase2_short_steps"]),
            online_revision_phase2_enable_cm=bool(ocfg4["online_revision_phase2_enable_cm"]), online_revision_max_observed_terms=int(ocfg4["online_revision_max_observed_terms"]),
            online_revision_verify_max_steps=int(ocfg4["online_revision_verify_max_steps"]), online_revision_verify_max_depth=int(ocfg4["online_revision_verify_max_depth"]),
            online_revision_verify_max_ops=int(ocfg4["online_revision_verify_max_ops"]), limits=limits4,
        ))
        for _ in range(periods4):
            cre.step_period()
        ref_r = by_as[(rarm, rseed)]
        rh = _sha256_b(dumps_strict_json({
            "sr": [_eq_key(d["lhs"], d["rhs"]) for d in cre._online_carried_red],
            "bal": [_eq_key(d["lhs"], d["rhs"]) for d in cre._online_carried_bal],
            "dsr": [_eq_key(d["lhs"], d["rhs"]) for d in cre._online_dormant_red],
            "dbal": [_eq_key(d["lhs"], d["rhs"]) for d in cre._online_dormant_bal],
        }).encode("utf-8"))
        rdr = sum(1 for tr in cre.online_trace_records if tr.get("used_derived_or_revised_law"))
        replay_ok = (
            len(cre.discovered) == ref_r["discovered_unique"]
            and int(cre.online_law_snapshots[-1]["carried_laws_out_count"]) == ref_r["p24_active_carried_count"]
            and int(cre.online_law_hits) == ref_r["online_law_hits"]
            and rdr == ref_r["derived_or_revised_law_trace_hits"]
            and int(cre.endo_verifier_db_ops + cre.revision_verifier_db_ops) == ref_r["total_verifier_db_ops_incl_revision"]
            and rh == ref_r["final_operational_keys_sha256"]
        )
    else:
        replay_ok = False

    h4a_obs = {
        "dangling_or_cyclic_total_eq": e4_dang, "budget_overshoot_total_eq": e4_oob,
        "snapshot_non_proved_or_ks_total_eq": e4_sbad, "deleted_keys_in_operational_total_eq": e4_del,
        "theorems_labeled_refuted_or_invalid_total_eq": e4_ep, "online_entailment_mode_honest_2val_all": e4_mode_ok,
        "revision_sequential_witness_failures_eq": e4_rwf, "revision_final_state_mismatch_eq": e4_rsm,
        "revision_modified_reproof_failures_eq": e4_rmf, "snapshot_5key_mismatch_total_eq": e4_s5,
        "online_trace_replay_or_nf_failures_eq": e4_tf, "yoked_cap_exceeded_total_eq": e4_yk,
        "pairwise_wilcoxon_matrix_exact": pw_exact, "accounting_boundary_missing_total_eq": e4_abm,
        "accounting_boundary_found_per_seed_ge": e4_abmin if seeds4 else 0,
        "live_replay_43019_exact": replay_ok,
    }
    dp20 = [by_as[("ENDO_CARRY_RAW", s)]["p20_active_carried_count"] - by_as[("ENDO_CARRY_REVISE", s)]["p20_active_carried_count"] for s in seeds4]
    dp24 = [by_as[("ENDO_CARRY_RAW", s)]["p24_active_carried_count"] - by_as[("ENDO_CARRY_REVISE", s)]["p24_active_carried_count"] for s in seeds4]
    ddh = [by_as[("ENDO_CARRY_REVISE", s)]["derived_or_revised_law_trace_hits"] - by_as[("ENDO_FRESH", s)]["derived_or_revised_law_trace_hits"] for s in seeds4]
    h4b_obs = {
        "p20_fewer_than_raw_seeds_ge": sum(1 for d in dp20 if d > 0),
        "p20_fewer_than_raw_wilcoxon_p_lt": round(_wilcoxon_gt(dp20), 8),
        "p24_fewer_than_raw_seeds_ge": sum(1 for d in dp24 if d > 0),
        "p24_fewer_than_raw_wilcoxon_p_lt": round(_wilcoxon_gt(dp24), 8),
    }
    h4c_obs = {
        "beats_fresh_derived_hits_seeds_ge": sum(1 for d in ddh if d > 0),
        "beats_fresh_derived_hits_wilcoxon_p_lt": round(_wilcoxon_gt(ddh), 8),
    }
    for hn, hobs in (("H4a", h4a_obs), ("H4b", h4b_obs), ("H4c", h4c_obs)):
        vv, bb = _eval_criteria(regs["E4"]["hypotheses"][hn]["pass_criteria"], hobs)
        if vv != summary["verdicts"][hn]:
            errors.append(f"{hn} verdict mismatch: {vv} ({bb}) vs {summary['verdicts'][hn]}")
        if hobs != summary["observed"]["E4"][hn]:
            errors.append(f"{hn} observed mismatch: {hobs} vs {summary['observed']['E4'][hn]}")

    wall = round(time.perf_counter() - t0, 4)
    if errors:
        print(f"FAIL ({len(errors)} errors) wall={wall}s:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    t_sup = sum(1 for v in summary["verdicts"].values() if v == "SUPPORTED")
    print(
        f"PASS fkc043 verify: tally={t_sup}/{len(summary['verdicts'])} "
        f"clean={bool(args.require_clean)} replay={not args.skip_replay} "
        f"nf_fallback={e4_fb} wall={wall}s"
    )


if __name__ == "__main__":
    main()
