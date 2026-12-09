"""Independent standalone verifier for FKC-041 archives (zero imports from fkc041.run)."""

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import protomind_core as PM
from protomind_core import core as C
from protomind_core import sk_engine as SK
from protomind_core.verifier import (
    VerifyCache,
    VerifyStatus,
    dumps_strict_json,
    parse_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)

CODE_FILES = [
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "protomind_core/core.py",
    "fkc041/__init__.py",
    "fkc041/run.py",
    "fkc041/verify.py",
]

REGISTRY_FILES = [
    "fkc041/registry/E1_CORE_V1_5_INTEGRITY_AND_REMEDIATIONS.json",
    "fkc041/registry/E2_PERSISTENT_SUPPORT_PARITY_AND_LIFECYCLE.json",
    "fkc041/registry/E3_CROSS_FORM_EXPANSION_AND_SCOPED_KNOWLEDGE.json",
    "fkc041/registry/E4_PROSPECTIVE_DEVELOPMENT_AND_LOO_AUDIT.json",
    "fkc041/registry/REGISTRATION_SHA256SUMS",
]

PROSP_POOL_MAP = {
    "R_P16_T1_ONLY": (None, True),
    "R_P16_DM_ONLY": (None, True),
    "R_P16_T2ab": ("t2", False),
    "R_P16_LAW_ITER": ("lo", False),
    "R_P16_UNIFIED_RED": ("ur", False),
    "R_P16_UNIFIED_BOTH": ("ub", False),
    "R_P16_UNIFIED_FULL": ("uf", False),
    "R_P16_T2ab_IMG_GUARD": ("t2ig", False),
    "R_P16_T2ab_DM": ("t2", True),
    "R_P16_T2ab_T1": ("t2", True),
    "R_P16_LAW_ITER_T1": ("lo", True),
    "R_P16_UNIFIED_RED_T1": ("ur", True),
    "R_P16_UNIFIED_FULL_T1": ("uf", True),
}

LOO_POOL_MAP = {
    "LOO_T2ab": ("t2", False),
    "LOO_LAW_ITER": ("lo", False),
    "LOO_UNIFIED_FULL": ("uf", False),
    "LOO_T2ab_DM": ("t2", True),
    "LOO_T2ab_T1": ("t2", True),
    "LOO_LAW_ITER_T1": ("lo", True),
}


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha256_file(rel_path):
    with open(os.path.join(REPO_ROOT, rel_path), "rb") as f:
        return _sha256_bytes(f.read())


def _canon_hash(obj):
    return _sha256_bytes(dumps_strict_json(obj, separators=(",", ":")).encode("utf-8"))


def _pat_str(p):
    if isinstance(p, int):
        return str(p)
    if isinstance(p, list) and p[0] == "V":
        return f"v{p[1]}"
    return f"({_pat_str(p[0])},{_pat_str(p[1])})"


def _eq_key(l, r):
    return (_pat_str(l), _pat_str(r))


def _pair_digest(l, r):
    k = _eq_key(l, r)
    return hashlib.sha256(f"{k[0]}={k[1]}".encode("utf-8")).hexdigest()[:24]


def _psize(p):
    if isinstance(p, int) or (isinstance(p, list) and p[0] == "V"):
        return 1
    return 1 + _psize(p[0]) + _psize(p[1])


def _pat_vars(p, out=None):
    if out is None:
        out = set()
    if isinstance(p, list):
        if p[0] == "V":
            out.add(p[1])
        else:
            _pat_vars(p[0], out)
            _pat_vars(p[1], out)
    return out


def _pat_consts(p, out=None):
    if out is None:
        out = set()
    if isinstance(p, int):
        out.add(p)
    elif isinstance(p, list) and p[0] != "V":
        _pat_consts(p[0], out)
        _pat_consts(p[1], out)
    return out


def _match_pat(pat, term, env):
    if isinstance(pat, list) and pat[0] == "V":
        v = pat[1]
        if v in env:
            return env[v] == term
        env[v] = term
        return True
    if isinstance(pat, int):
        return type(term) is int and pat == term
    if isinstance(pat, list) and isinstance(term, list) and len(pat) == 2 and len(term) == 2 and term[0] != "V":
        return _match_pat(pat[0], term[0], env) and _match_pat(pat[1], term[1], env)
    return False


def _subst(pat, env):
    if isinstance(pat, int):
        return pat
    if isinstance(pat, list) and pat[0] == "V":
        return env[pat[1]] if pat[1] in env else pat
    return [_subst(pat[0], env), _subst(pat[1], env)]


def _get_sub(t, path):
    cur = t
    for idx in path:
        if not isinstance(cur, list) or len(cur) != 2 or cur[0] == "V" or idx not in (0, 1):
            return None
        cur = cur[idx]
    return cur


def _rep_sub(t, path, repl):
    if not path:
        return repl
    if path[0] == 0:
        return [_rep_sub(t[0], path[1:], repl), t[1]]
    return [t[0], _rep_sub(t[1], path[1:], repl)]


def _has_boundary(ledger):
    if not isinstance(ledger, dict):
        return False
    ab = ledger.get("accounting_boundary")
    return (
        isinstance(ab, dict)
        and isinstance(ab.get("rollout_cap_includes"), list)
        and isinstance(ab.get("rollout_cap_excludes"), list)
        and ab.get("compute_mode") == "CPU_ONLY_ZERO_GRADIENT"
    )


def _check_5key(d):
    if not isinstance(d, dict):
        return False
    ks = ("tested", "proved", "refuted", "invalid", "unresolved")
    return all(isinstance(d.get(k), int) and d[k] >= 0 for k in ks) and d["tested"] == d["proved"] + d["refuted"] + d["invalid"] + d["unresolved"]


def _wilcoxon_greater(xs, ys=None):
    diffs = [float(x) for x in xs] if ys is None else [float(x) - float(y) for x, y in zip(xs, ys)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs(indexed[j][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg
        i = j
    w_obs = sum(r for d, r in zip(nz, ranks) if d > 0)
    ge = sum(1 for m in range(1 << n) if sum(ranks[b] for b in range(n) if (m >> b) & 1) >= w_obs - 1e-12)
    return ge / float(1 << n)


def _median(vals):
    s = sorted(float(v) for v in vals)
    n = len(s)
    return 0.0 if n == 0 else (s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def _replay_entailment(lhs, rhs, all_rules, eres):
    if not isinstance(eres, dict) or eres.get("status") != "ENTAILED_VERIFIED":
        return False, "not_entailed"

    def _run_side(start, steps):
        cur = start
        if not isinstance(steps, list):
            return None, "steps_not_list"
        for st in steps:
            rid, dr, pth, to_t = st.get("rule_idx"), st.get("direction"), st.get("path"), st.get("to")
            if not (isinstance(rid, int) and 0 <= rid < len(all_rules) and dr in ("fwd", "bwd") and isinstance(pth, list)):
                return None, "bad_step"
            rl, rr = all_rules[rid]
            pl, pr = (rl, rr) if dr == "fwd" else (rr, rl)
            sub = _get_sub(cur, pth)
            if sub is None:
                return None, "bad_path"
            env = {}
            if not _match_pat(pl, sub, env) or not _pat_vars(pr).issubset(env.keys()):
                return None, "match_fail"
            nxt = _rep_sub(cur, pth, _subst(pr, env))
            if nxt != to_t:
                return None, "to_mismatch"
            cur = nxt
        return cur, "ok"

    el, ml = _run_side(lhs, eres.get("left_steps"))
    if ml != "ok":
        return False, ml
    er, mr = _run_side(rhs, eres.get("right_steps"))
    if mr != "ok":
        return False, mr
    if el != eres.get("meeting_term") or er != eres.get("meeting_term"):
        return False, "meet_mismatch"
    return True, "ok"


def _eval_magma(p, cmap, mask, tbl):
    if isinstance(p, int):
        return cmap[p]
    if isinstance(p, list) and p[0] == "V":
        return (mask >> p[1]) & 1
    return tbl[(_eval_magma(p[0], cmap, mask, tbl) << 1) | _eval_magma(p[1], cmap, mask, tbl)]


def _verify_cm(lhs, rhs, all_rules, wit, lemma_db, ks_db, max_steps=3000, max_depth=256, max_ops=100000):
    if not isinstance(wit, dict):
        return False, "not_dict"
    kind = wit.get("kind")
    if kind in ("sk_reinterp_fresh_const", "sk_reinterp_shared_const"):
        c = wit.get("const_idx")
        rn = wit.get("replacement")
        tcs = _pat_consts(lhs) | _pat_consts(rhs)
        if not (isinstance(c, int) and 0 <= c < len(lemma_db) and c in tcs):
            return False, "bad_const"
        if rn == "K":
            rdb = ks_db[0]
        elif rn == "S":
            rdb = ks_db[1]
        elif isinstance(rn, str) and rn.startswith("L") and rn[1:].isdigit():
            j = int(rn[1:])
            if j == c or not (0 <= j < len(lemma_db)):
                return False, "bad_rep"
            rdb = lemma_db[j]
        else:
            return False, "bad_rep_name"
        touch = [(l, r) for l, r in all_rules if c in (_pat_consts(l) | _pat_consts(r))]
        if kind == "sk_reinterp_fresh_const" and len(touch) != 0:
            return False, "fresh_touched"
        if kind == "sk_reinterp_shared_const" and len(touch) == 0:
            return False, "shared_untouched"
        if wit.get("rules_rechecked") != len(touch):
            return False, "recheck_count_mismatch"
        mdb = list(lemma_db)
        mdb[c] = rdb
        st_t, _ = verify_open_equiv_db(lhs, rhs, mdb, max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
        if st_t != VerifyStatus.REFUTED:
            return False, "target_not_refuted"
        for l, r in touch:
            st_r, _ = verify_open_equiv_db(l, r, mdb, max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
            if st_r != VerifyStatus.PROVED:
                return False, "rule_not_proved"
        return True, "ok"
    if kind == "finite_magma_2":
        tbl = wit.get("table")
        raw_cm = wit.get("const_map")
        if wit.get("domain_size") != 2 or not isinstance(tbl, list) or len(tbl) != 4 or any(x not in (0, 1) for x in tbl) or not isinstance(raw_cm, dict):
            return False, "bad_magma"
        cmap = {}
        for k, v in raw_cm.items():
            if not (isinstance(k, str) and k.isdigit() and v in (0, 1)):
                return False, "bad_cmap"
            cmap[int(k)] = int(v)
        needed = _pat_consts(lhs) | _pat_consts(rhs)
        for l, r in all_rules:
            needed |= _pat_consts(l) | _pat_consts(r)
        if not needed.issubset(cmap.keys()):
            return False, "missing_const"
        for l, r in all_rules:
            vs = _pat_vars(l) | _pat_vars(r)
            nv = (max(vs) + 1) if vs else 0
            if nv > 5:
                return False, "too_many_vars"
            for m in range(1 << nv):
                if _eval_magma(l, cmap, m, tbl) != _eval_magma(r, cmap, m, tbl):
                    return False, "rule_false"
        tvs = _pat_vars(lhs) | _pat_vars(rhs)
        tnv = (max(tvs) + 1) if tvs else 0
        va = wit.get("var_assignment")
        if not isinstance(va, list) or len(va) != tnv or any(x not in (0, 1) for x in va):
            return False, "bad_va"
        mask = sum((1 << i) for i, b in enumerate(va) if b)
        if _eval_magma(lhs, cmap, mask, tbl) == _eval_magma(rhs, cmap, mask, tbl):
            return False, "target_equal"
        return True, "ok"
    return False, "unknown_kind"


def _verify_cond_cert(cert, lemma_db, vcache, max_steps=4000, max_depth=512, max_ops=500000):
    if not isinstance(cert, dict) or cert.get("proof_rule") != "SINGLE_CTX_SUBST":
        return False, "bad_rule"
    ant, con, ctx = cert.get("antecedent"), cert.get("consequent"), cert.get("context_pattern")
    orient = cert.get("antecedent_orientation", "fwd")
    if not (isinstance(ant, list) and len(ant) == 2 and isinstance(con, list) and len(con) == 2 and orient in ("fwd", "bwd")):
        return False, "bad_shape"
    if 1 not in _pat_vars(ctx):
        return False, "missing_v1"
    al_r, ar_r = ant
    cl, cr = con
    al, ar = (al_r, ar_r) if orient == "fwd" else (ar_r, al_r)
    ea = _subst(ctx, {1: al})
    eb = _subst(ctx, {1: ar})
    if cl == ea and eb == cr:
        return False, "trivial_syntactic"
    kw = dict(max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
    if cert.get("wrapper_side") == "left" and isinstance(al, list) and ar == ["V", 0] and isinstance(al[0], int) and al[1] == ["V", 0]:
        if isinstance(ctx, list) and isinstance(ctx[0], int) and ctx[1] == ["V", 1]:
            if verify_open_equiv_db(al[0], ctx[0], lemma_db, **kw)[0] != VerifyStatus.REFUTED:
                return False, "alias_left"
    if cert.get("wrapper_side") == "right" and isinstance(al, list) and ar == ["V", 0] and al[0] == ["V", 0] and isinstance(al[1], int):
        if isinstance(ctx, list) and ctx[0] == ["V", 1] and isinstance(ctx[1], int):
            if verify_open_equiv_db(al[1], ctx[1], lemma_db, **kw)[0] != VerifyStatus.REFUTED:
                return False, "alias_right"
    if verify_open_equiv_db(al_r, ar_r, lemma_db, **kw)[0] != VerifyStatus.REFUTED:
        return False, "ant_not_refuted"
    if verify_open_equiv_db(cl, cr, lemma_db, **kw)[0] != VerifyStatus.REFUTED:
        return False, "con_not_refuted"
    if verify_open_equiv_db(cl, ea, lemma_db, **kw)[0] != VerifyStatus.PROVED:
        return False, "bl_not_proved"
    if verify_open_equiv_db(eb, cr, lemma_db, **kw)[0] != VerifyStatus.PROVED:
        return False, "br_not_proved"
    return True, "ok"


def _replay_e4_trace(tl, tr, trc, rr, rb, allow_ground, active_digests, target_digest=None):
    def _apply_fwd(cur, steps):
        for st in steps:
            rid, dr, pth, to_t = st["rule_idx"], st["direction"], st["path"], st["to"]
            if dr != "fwd" or not (0 <= rid < len(rr)):
                return None, "bad_fwd"
            pl, pr = rr[rid]
            sub = _get_sub(cur, pth)
            if sub is None:
                return None, "bad_fwd_path"
            env = {}
            if not _match_pat(pl, sub, env) or not _pat_vars(pr).issubset(env.keys()):
                return None, "fwd_match"
            nxt = _rep_sub(cur, pth, _subst(pr, env))
            if nxt != to_t:
                return None, "fwd_to"
            cur = nxt
        return cur, "ok"

    g_not_active = 0
    g_self = 0

    def _apply_mid(cur, mid):
        nonlocal g_not_active, g_self
        if mid is None:
            return cur, "ok"
        kind = mid.get("kind")
        pth, dr, to_t = mid["path"], mid["direction"], mid["to"]
        sub = _get_sub(cur, pth)
        if sub is None:
            return None, "bad_mid_path"
        if kind == "bal":
            rid = mid["rule_idx"]
            if dr not in ("fwd", "bwd") or not (0 <= rid < len(rb)):
                return None, "bad_bal"
            rl, rrr = rb[rid]
            pl, pr = (rl, rrr) if dr == "fwd" else (rrr, rl)
            env = {}
            if not _match_pat(pl, sub, env) or not _pat_vars(pr).issubset(env.keys()):
                return None, "bal_match"
            nxt = _rep_sub(cur, pth, _subst(pr, env))
            return (nxt, "ok") if nxt == to_t else (None, "bal_to")
        if kind == "ground":
            if not allow_ground:
                return None, "ground_disallowed"
            gl, gr = mid["ground_eq"]
            dg = _pair_digest(gl, gr)
            if dg not in active_digests:
                g_not_active += 1
            if target_digest is not None and dg == target_digest:
                g_self += 1
            pl, pr = (gl, gr) if dr == "fwd" else (gr, gl)
            if sub != pl:
                return None, "ground_mismatch"
            nxt = _rep_sub(cur, pth, pr)
            return (nxt, "ok") if nxt == to_t else (None, "ground_to")
        return None, "bad_mid_kind"

    c1, m1 = _apply_fwd(tl, trc["left_fwd"])
    if m1 != "ok":
        return False, g_not_active, g_self
    c2, m2 = _apply_mid(c1, trc["left_mid"])
    if m2 != "ok":
        return False, g_not_active, g_self
    c3, m3 = _apply_fwd(c2, trc["left_post_fwd"])
    if m3 != "ok":
        return False, g_not_active, g_self
    d1, n1 = _apply_fwd(tr, trc["right_fwd"])
    if n1 != "ok":
        return False, g_not_active, g_self
    d2, n2 = _apply_mid(d1, trc["right_mid"])
    if n2 != "ok":
        return False, g_not_active, g_self
    d3, n3 = _apply_fwd(d2, trc["right_post_fwd"])
    if n3 != "ok":
        return False, g_not_active, g_self
    return (c3 == trc["meeting_term"] == d3), g_not_active, g_self


def _state_hashes_indep(ps, res):
    act_keys = sorted([list(k) for k in ps.active_tier1_keys()])
    t2a_min = sorted([list(_eq_key(d["lhs"], d["rhs"])) for d in res["tier2a_reducing_min"]])
    t2b_min = sorted([list(_eq_key(d["lhs"], d["rhs"])) for d in res["tier2b_balanced_min"]])
    t2_full_keys = sorted([list(k) for k in ps.proved.keys()])
    proved_sup = []
    for k in sorted(ps.proved.keys()):
        _fl, _fr, _nv, src, sup, wits = ps.proved[k]
        _csrc, csup, lsup = ps._sup_detail(k, src)
        proved_sup.append([k[0], k[1], src, int(sup), int(csup), int(lsup), wits])
    ref_sup = []
    for k in sorted(ps.refuted_meta.keys()):
        _fl, _fr, _nv, src, sup = ps.refuted_meta[k]
        _csrc, csup, lsup = ps._sup_detail(k, src)
        ref_sup.append([k[0], k[1], src, int(sup), int(csup), int(lsup)])
    ref_top40 = ps.refuted_candidates_list(min_support=4, max_pat_sum=5, nvars=1)[:40]
    return {
        "active_tier1_sha": _canon_hash(act_keys),
        "active_tier1_count": len(act_keys),
        "direct_mult_count": int(res["tier1_direct_mult_count"]),
        "t2_full_sha": _canon_hash(t2_full_keys),
        "t2_full_count": len(t2_full_keys),
        "t2a_min_sha": _canon_hash(t2a_min),
        "t2b_min_sha": _canon_hash(t2b_min),
        "t2a_min_count": len(t2a_min),
        "t2b_min_count": len(t2b_min),
        "proved_support_sha": _canon_hash(proved_sup),
        "proved_support_count": len(proved_sup),
        "refuted_support_sha": _canon_hash(ref_sup),
        "refuted_support_count": len(ref_sup),
        "refuted_top40_sha": _canon_hash(ref_top40),
        "refuted_top40_count": len(ref_top40),
    }


def _dual_eval_guard():
    orig_c, orig_s = C.eval_demand, SK.eval_demand
    cnt = [0]

    def wc(*a, **kw):
        cnt[0] += 1
        return orig_c(*a, **kw)

    def ws(*a, **kw):
        cnt[0] += 1
        return orig_s(*a, **kw)

    class _Ctx:
        def __enter__(self):
            C.eval_demand = wc
            SK.eval_demand = ws
            return cnt

        def __exit__(self, *exc):
            C.eval_demand = orig_c
            SK.eval_demand = orig_s
            return False

    return _Ctx()


def main():
    ap = argparse.ArgumentParser(description="Standalone verifier for FKC-041")
    ap.add_argument("--zip", dest="zip_path", default=os.path.join(REPO_ROOT, "fkc041", "results", "run.zip"))
    ap.add_argument("--allow-code-drift", action="store_true")
    ap.add_argument("--skip-replay", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    errors = []
    code_drifted = []

    # Self-check: zero fkc041.run imports in verify.py
    with open(os.path.abspath(__file__), "r", encoding="utf-8") as f:
        stree = ast.parse(f.read(), filename="verify.py")
    for node in ast.walk(stree):
        if isinstance(node, ast.Import) and any("fkc041.run" in a.name for a in node.names):
            errors.append("verify.py imports fkc041.run")
        elif isinstance(node, ast.ImportFrom) and "run" in (node.module or "") and "fkc041" in (node.module or ""):
            errors.append("verify.py imports from fkc041.run")

    if not os.path.exists(args.zip_path):
        print(f"FAIL: archive not found: {args.zip_path}")
        sys.exit(1)

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        manifest = parse_strict_json(zf.read("manifest.json").decode("utf-8"))
        e1 = parse_strict_json(zf.read("e1.json").decode("utf-8"))
        e2 = parse_strict_json(zf.read("e2.json").decode("utf-8"))
        e3 = parse_strict_json(zf.read("e3.json").decode("utf-8"))
        e4 = parse_strict_json(zf.read("e4.json").decode("utf-8"))
        e4_sets = parse_strict_json(zf.read("e4_p16_sets.json").decode("utf-8"))

    regs = {}
    for k, rel in (("E1", REGISTRY_FILES[0]), ("E2", REGISTRY_FILES[1]), ("E3", REGISTRY_FILES[2]), ("E4", REGISTRY_FILES[3])):
        with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as f:
            regs[k] = json.load(f)

    # Verify REGISTRATION_SHA256SUMS
    with open(os.path.join(REPO_ROOT, REGISTRY_FILES[4]), "r", encoding="utf-8") as f:
        reg_sum_lines = [ln.strip() for ln in f if ln.strip()]
    expected_reg_map = {}
    for ln in reg_sum_lines:
        h, fn = ln.split()
        expected_reg_map[fn] = h
    for rel in REGISTRY_FILES[:4]:
        fn = os.path.basename(rel)
        actual = _sha256_file(rel)
        if expected_reg_map.get(fn) != actual:
            errors.append(f"REGISTRATION_SHA256SUMS mismatch for {fn}")
        if manifest["registry_sha256"].get(rel) != actual:
            errors.append(f"manifest registry_sha256 mismatch for {rel}")

    for rel in CODE_FILES:
        actual = _sha256_file(rel)
        arch = manifest["code_sha256"].get(rel)
        if arch != actual:
            if args.allow_code_drift:
                code_drifted.append(rel)
            else:
                errors.append(f"code_sha256 mismatch for {rel}: archive={arch} disk={actual}")

    scale = float(manifest["scale"])
    seeds = list(manifest["seeds"])
    if 41011 in seeds:
        errors.append("excluded pilot seed 41011 present in manifest seeds")
    if scale >= 1.0:
        if manifest.get("code_or_registry_dirty"):
            errors.append(f"full-scale archive marked dirty: {manifest.get('dirty_files')}")
        if seeds != regs["E2"]["seeds"]:
            errors.append(f"manifest seeds {seeds} != registered {regs['E2']['seeds']}")

    ks_map, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})
    ks_db = (ks_map[0], ks_map[1])

    # ---- E1 live & raw checks (m40-8: do not trust archived booleans) ----
    pm_dir = os.path.join(REPO_ROOT, "protomind_core")
    fkc_imp = 0
    for fn in sorted(os.listdir(pm_dir)):
        if fn.endswith(".py"):
            with open(os.path.join(pm_dir, fn), "r", encoding="utf-8") as f:
                t = ast.parse(f.read(), filename=fn)
            for nd in ast.walk(t):
                if isinstance(nd, ast.Import) and any(a.name.startswith("fkc") for a in nd.names):
                    fkc_imp += 1
                elif isinstance(nd, ast.ImportFrom) and (nd.module or "").startswith("fkc"):
                    fkc_imp += 1
    v_imp = set()
    v_rel = False
    with open(os.path.join(pm_dir, "verifier.py"), "r", encoding="utf-8") as f:
        vt = ast.parse(f.read(), filename="verifier.py")
    for nd in ast.walk(vt):
        if isinstance(nd, ast.Import):
            v_imp.update(a.name.split(".")[0] for a in nd.names)
        elif isinstance(nd, ast.ImportFrom):
            if nd.level:
                v_rel = True
            if nd.module:
                v_imp.add(nd.module.split(".")[0])
    lazy_res = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", "import json, sys, protomind_core.verifier; print(json.dumps({'c':'protomind_core.core' in sys.modules,'s':'protomind_core.sk_engine' in sys.modules}))"],
        cwd=REPO_ROOT, text=True,
    ))
    bat = run_control_battery()
    _bat_sr_ok = sum(1 for v in bat["semantic_refuted"].values() if v.get("status") == "REFUTED")
    _bat_ie_ok = sum(1 for v in bat["invalid_evidence"].values() if v.get("status") == "INVALID_EVIDENCE")
    _bat_vs_exp = {
        "ipc_valid_non_principal_instance_m4": ("PROVED", "proved_instance"),
        "infer_witness_forged_proved_law_rejected_m1": ("UNRESOLVED", "no_single_step_witness_found"),
        "deep_dag_node_resolved_high_max_depth_d1": ("PROVED", "proved_within_depth"),
    }
    _bat_vs_ok = sum(
        1 for k, (es, er) in _bat_vs_exp.items()
        if bat["valid_soundness"].get(k) == {"status": es, "reason": er}
    )
    _bat_db_ok = sum(1 for v in bat["divergence_boundary"].values() if v.get("status") == "UNRESOLVED")
    _bat_dr_ok = sum(
        1 for v in bat["diverging_context_rewrites"].values()
        if v.get("nf_status") == "UNRESOLVED"
        and v.get("structural_status") == "PROVED"
        and v.get("structural_reason") == "proved_structural_weak"
    )
    bat_total = (
        len(bat["semantic_refuted"])
        + len(bat["invalid_evidence"])
        + len(bat["valid_soundness"])
        + len(bat["divergence_boundary"])
        + len(bat["diverging_context_rewrites"])
    )
    bat_passed = _bat_sr_ok + _bat_ie_ok + _bat_vs_ok + _bat_db_ok + _bat_dr_ok

    class _SubC(VerifyCache):
        pass

    st_d, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[ks_db[0]], cache={})
    st_s, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[ks_db[0]], cache=_SubC())
    m1a = e1["H1a"]["metrics"]
    re_h1a = (
        PM.__version__ == "1.5.0"
        and _sha256_file("protomind_core/sk_engine.py") == regs["E1"]["sk_engine_pinned_sha256"]
        and fkc_imp == 0
        and (not lazy_res["c"] and not lazy_res["s"])
        and (not v_rel and v_imp.issubset({"enum", "json"}))
        and bat_passed == 32 and bat_total == 32 and len(bat["valid_soundness"]) == 3
        and st_d == VerifyStatus.INVALID_EVIDENCE and st_s == VerifyStatus.INVALID_EVIDENCE
        and m1a["dual_eval_pos_ctrl_calls"] > 0
        and sum(m1a["dual_eval_zero_paths"].values()) == 0
        and m1a["discover_laws_gs_eval_calls"] > 0
        and m1a["discover_laws_unique_eval_delta"] == m1a["discover_laws_actual_eval_calls"]
        and len(m1a["accounting_boundary_missing"]) == 0
        and m1a["rewrite_none_count"] > 0
        and m1a["rewrite_fallback_calls"] == m1a["rewrite_none_count"]
        and m1a["direct_apply_after_none_calls"] == m1a["rewrite_none_count"]
    )
    m1b = e1["H1b"]["metrics"]
    sdag = {str(k): v for k, v in m1b["syn_dag"].items()}
    sdm, dr, di, du = verify_sk_dag_nodes(sdag)
    if dr or di or du:
        errors.append("E1 syn_dag failed verification")
    sldb = [sdm[0], sdm[1], sdm[3], sdm[4], sdm[6]]
    cms = m1b["countermodel_samples"]
    sh_rules = [([2, [2, ["V", 0]]], [2, ["V", 0]])]
    cm_pos_ok = (
        _verify_cm([0, ["V", 0]], 0, [], cms["fresh"].get("countermodel"), sldb, ks_db)[0]
        and _verify_cm([2, ["V", 0]], ["V", 0], sh_rules, cms["shared"].get("countermodel"), sldb, ks_db)[0]
        and _verify_cm([["V", 0], ["V", 1]], [["V", 1], ["V", 0]], [], cms["finite_magma_2"].get("countermodel"), sldb, ks_db)[0]
    )
    if not cm_pos_ok:
        errors.append("E1 archived Birkhoff countermodel sample failed independent verification")
    if cms["unestablished"].get("status") != "UNESTABLISHED_WITHIN_BUDGET":
        errors.append("E1 unestablished sample status mismatch")
    if not _verify_cond_cert(m1b["conditional_cert_pos_sample"], sldb, VerifyCache())[0]:
        errors.append("E1 conditional_cert_pos_sample failed independent verification")
    # Independent live tamper checks
    if _verify_cm([0, ["V", 0]], 0, [], dict(cms["fresh"]["countermodel"], kind="sk_reinterp_shared_const"), sldb, ks_db)[0]:
        errors.append("tampered fresh countermodel accepted")
    if _verify_cm([["V", 0], ["V", 1]], [["V", 1], ["V", 0]], [], dict(cms["finite_magma_2"]["countermodel"], table=[0, 0, 0, 0]), sldb, ks_db)[0]:
        errors.append("tampered magma countermodel accepted")
    if (C._pleaves([0, 1]), C._pleaves(2), C._pleaves([[0, 1], 2])) != (2, 1, 3):
        errors.append("_pleaves unit check failed")
    nc_red = [([0, 1], 2), ([[0, 1], ["V", 0]], 3)]
    nc_r = C.check_equational_entailment([[0, 1], ["V", 0]], 3, nc_red, [], max_nodes=40, enable_countermodel=False)
    if not _replay_entailment([[0, 1], ["V", 0]], 3, nc_red, nc_r)[0]:
        errors.append("non-confluent literal self-entailment failed")
    re_h1b = (
        cm_pos_ok
        and m1b["probe_literal_self_failures"] == 0
        and m1b["probe_literal_trace_failures"] == 0
        and m1b["three_valued_statuses_all_exercised"]
        and m1b["countermodel_pos_failures"] == 0
        and m1b["countermodel_tamper_accepted"] == 0
        and m1b["mixed_support_v1_v2_mismatches"] == 0
        and m1b["dual_parent_lgg_transitions"] == [1, 0, 0, 0, 1]
        and m1b["dual_parent_lgg_probe_real"]["lgg_active_mismatches"] == 0
        and m1b["dual_parent_lgg_probe_real"]["lgg_bucket_superseded_entries"] == 0
        and m1b["conditional_cert_pos_ok"]
        and m1b["conditional_cert_neg_accepted"] == 0
    )

    # ---- E2 raw recomputation ----
    v1_v2_key = v1_v2_psup = v1_v2_rsup = v1_v2_t40 = full_t1 = rt_mis = dm_np = e2_dag = e2_ab = e2_ev = lgg_mis = lgg_sup = 0
    s_b1, s_b2, s_rat = [], [], []
    for rec in e2["records"]:
        for p_str, ck in rec["checkpoints"].items():
            hf, h1, h2 = ck["FULL_REBUILD"]["hashes"], ck["PERS_V1_HIST"]["hashes"], ck["PERS_V2_COMPACT"]["hashes"]
            if (h1["active_tier1_sha"], h1["direct_mult_count"], h1["t2_full_sha"], h1["t2a_min_sha"], h1["t2b_min_sha"]) != (
                h2["active_tier1_sha"], h2["direct_mult_count"], h2["t2_full_sha"], h2["t2a_min_sha"], h2["t2b_min_sha"]
            ):
                v1_v2_key += 1
            if h1["proved_support_sha"] != h2["proved_support_sha"]:
                v1_v2_psup += 1
            if h1["refuted_support_sha"] != h2["refuted_support_sha"]:
                v1_v2_rsup += 1
            if h1["refuted_top40_sha"] != h2["refuted_top40_sha"]:
                v1_v2_t40 += 1
            if hf["active_tier1_sha"] != h2["active_tier1_sha"]:
                full_t1 += 1
            for aname, it in ck.items():
                dmv = it["direct_mult_verify"]
                dm_np += int(dmv.get("REFUTED", 0)) + int(dmv.get("INVALID_EVIDENCE", 0)) + int(dmv.get("UNRESOLVED", 0))
                ds = it["tool_dag_stats"]
                if not (ds.get("calls", 0) > 0 and ds.get("db_ops", 0) > 0):
                    e2_dag += 1
                if not it.get("has_accounting_boundary"):
                    e2_ab += 1
                e2_ev += int(it.get("direct_eval_calls", 0))
                if not _check_5key(it["status_5key"]):
                    errors.append(f"E2 5key mismatch {rec['policy']} {rec['seed']} P{p_str} {aname}")
                if "dual_parent_lgg" in it:
                    lgg_mis += int(it["dual_parent_lgg"]["lgg_active_mismatches"])
                    lgg_sup += int(it["dual_parent_lgg"]["lgg_bucket_superseded_entries"])
        if rec["policy"] == "survival":
            for ps_s in ("16", "20"):
                rt = rec["roundtrip_p12_p20"][ps_s]
                ref = rec["checkpoints"][ps_s]["PERS_V2_COMPACT"]
                if rt["hashes"] != ref["hashes"] or rt["state_json_bytes"] != ref["state_json_bytes"]:
                    rt_mis += 1
                e2_ev += int(rt.get("direct_eval_calls", 0))
            b1 = rec["checkpoints"]["20"]["PERS_V1_HIST"]["state_json_bytes"]
            b2 = rec["checkpoints"]["20"]["PERS_V2_COMPACT"]["state_json_bytes"]
            s_b1.append(b1)
            s_b2.append(b2)
            s_rat.append(b1 / float(b2))
    re_h2a = (v1_v2_key == 0 and v1_v2_psup == 0 and v1_v2_rsup == 0 and v1_v2_t40 == 0 and full_t1 == 0 and rt_mis == 0 and dm_np == 0 and e2_dag == 0 and e2_ab == 0 and e2_ev == 0)
    p_e2 = _wilcoxon_greater(s_b1, s_b2)
    re_h2b = (lgg_mis == 0 and lgg_sup == 0 and sum(1 for a, b in zip(s_b1, s_b2) if b < a) == len(seeds) and (p_e2 <= 0.05 if len(seeds) >= 5 else True) and _median(s_rat) >= 2.0)

    # ---- E3 full independent formal verification at law_max_ops = 500000 ----
    e3_reg = regs["E3"]
    law_max_steps = int(e3_reg["expansion_config"]["verify_max_steps"])
    law_max_depth = int(e3_reg["expansion_config"]["verify_max_depth"])
    law_max_ops = int(e3_reg["expansion_config"]["verify_max_ops"])
    sc_max_steps = int(e3_reg["scoped_knowledge_config"]["verify_max_steps"])
    sc_max_depth = int(e3_reg["scoped_knowledge_config"]["verify_max_depth"])
    sc_max_ops = int(e3_reg["scoped_knowledge_config"]["verify_max_ops"])
    cm_steps = int(e3_reg["entailment_check_config"]["verify_max_steps"])
    cm_depth = int(e3_reg["entailment_check_config"]["verify_max_depth"])
    cm_ops = int(e3_reg["entailment_check_config"]["verify_max_ops"])

    e3_non_pro = e3_ks = cp_r = glr_r = gle_r = gs_r = ref_adm = sc_fail = ent_fail = cm_fail = lit_fail = e3_dag = e3_ab = e3_ev = elig_gt0 = 0
    s_glr_t, s_gle_t, s_h3b_new, s_h3b_cm, s_h3c, s_bd, s_nf = [], [], [], [], [], [], []
    total_unique_laws_verified = 0
    total_ent_traces_replayed = 0
    total_cm_verified = 0
    total_cond_verified = 0
    e3_pool_digests = {}

    for run in e3["runs"]:
        pol, seed = run["policy"], int(run["seed"])
        te = run["tool_eids"]
        dag = {str(k): v for k, v in run["tool_dag"].items()}
        dbm, dr, di, du = verify_sk_dag_nodes(dag, max_steps=8000, max_depth=512, max_ops=8000000)
        if dr or di or du:
            errors.append(f"E3 tool_dag failed {pol} {seed}")
            continue
        ldb = [dbm[e] for e in te]
        vc = VerifyCache()
        ref_set = {tuple(k) for k in run["refuted_meta_keys"]}
        law_status_cache = {}

        def _check_law(l, r):
            nonlocal e3_non_pro, e3_ks, ref_adm, total_unique_laws_verified
            if pat_has_primitive_ks(l, te) or pat_has_primitive_ks(r, te):
                e3_ks += 1
            k = _eq_key(l, r)
            if k in ref_set:
                ref_adm += 1
            if k not in law_status_cache:
                st, _ = verify_open_equiv_db(l, r, ldb, max_steps=law_max_steps, max_depth=law_max_depth, max_ops=law_max_ops)
                law_status_cache[k] = st
                total_unique_laws_verified += 1
            if law_status_cache[k] != VerifyStatus.PROVED:
                e3_non_pro += 1

        for lw in run["base_tier2a_min"] + run["base_tier2b_min"]:
            _check_law(lw["lhs"], lw["rhs"])
        for aname, ad in run["arms"].items():
            for lw in ad["new_reducing_min"] + ad["new_balanced_min"]:
                _check_law(lw["lhs"], lw["rhs"])
            for er in ad["expanding_proved_records"]:
                _check_law(er["lhs"], er["rhs"])
                pl, pr = er["parent_law"]
                exp_delta = (_psize(er["lhs"]) + _psize(er["rhs"])) - (_psize(pl) + _psize(pr))
                if exp_delta != er["size_delta"] or er.get("derivation_direction") != "expand_gr_to_gl":
                    errors.append(f"E3 expanding size_delta/dir mismatch {pol} {seed} {aname}")
            if not _check_5key(ad["status_5key"]):
                errors.append(f"E3 arm 5key invalid {pol} {seed} {aname}")
            for rd in ad["rounds"]:
                if not _check_5key(rd["status_5key"]):
                    errors.append(f"E3 round 5key invalid {pol} {seed} {aname}")
                for op_s in rd["by_operator"].values():
                    if not _check_5key(op_s):
                        errors.append(f"E3 round op 5key invalid {pol} {seed} {aname}")
            bo = ad["by_operator"]
            for op_s in bo.values():
                if not _check_5key(op_s):
                    errors.append(f"E3 op 5key invalid {pol} {seed} {aname}")
            cp_r += int(bo["crit_pair"]["refuted"])
            glr_r += int(bo["ground_law_overlap_reduce"]["refuted"])
            gle_r += int(bo["ground_law_overlap_expand"]["refuted"])
            ds = ad["cost_ledger"]["verifier_breakdown"]["tool_dag"]
            if not (ds.get("calls", 0) > 0 and ds.get("db_ops", 0) > 0):
                e3_dag += 1
            if not _has_boundary(ad["cost_ledger"]):
                e3_ab += 1
            e3_ev += int(ad.get("direct_eval_calls", 0))

        lo_r = [(p[0], p[1]) for p in run["law_only_combined_reducing_pairs"]]
        lo_b = [(p[0], p[1]) for p in run["law_only_combined_balanced_pairs"]]
        lo_all = lo_r + lo_b
        lo_keys = {_eq_key(l, r) for l, r in lo_all}
        for l, r in lo_all:
            sr = C.check_equational_entailment(l, r, lo_r, lo_b, max_nodes=40, enable_countermodel=False)
            if not _replay_entailment(l, r, lo_all, sr)[0]:
                lit_fail += 1

        def _check_ent_entry(l, r, eres):
            nonlocal ent_fail, cm_fail, total_ent_traces_replayed, total_cm_verified
            st = eres.get("status")
            if st == "ENTAILED_VERIFIED":
                total_ent_traces_replayed += 1
                if not _replay_entailment(l, r, lo_all, eres)[0]:
                    ent_fail += 1
            elif st == "NOT_ENTAILED_ESTABLISHED":
                total_cm_verified += 1
                if not _verify_cm(l, r, lo_all, eres.get("countermodel"), ldb, ks_db, max_steps=cm_steps, max_depth=cm_depth, max_ops=cm_ops)[0]:
                    cm_fail += 1
            elif st != "UNESTABLISHED_WITHIN_BUDGET":
                errors.append(f"invalid 3-valued entailment status: {st}")

        for sec_name, entries in run["entailment_audits"].items():
            for x in entries:
                l, r = x["lhs"], x["rhs"]
                if (_eq_key(l, r) not in lo_keys) != bool(x["literally_absent_from_law_only"]):
                    errors.append(f"E3 literal_absent mismatch {pol} {seed} {sec_name}")
                _check_ent_entry(l, r, x["entailment"])

        sc = run["scoped_knowledge"]
        sds = sc["cost_ledger"]["verifier_breakdown"]["tool_dag"]
        if not (sds.get("calls", 0) > 0 and sds.get("db_ops", 0) > 0):
            e3_dag += 1
        if not _has_boundary(sc["cost_ledger"]):
            e3_ab += 1
        e3_ev += int(run.get("scoped_direct_eval_calls", 0))
        if not _check_5key(sc["status_5key"]):
            errors.append(f"E3 scoped 5key invalid {pol} {seed}")
        for ig in sc["image_guarded_universal"]:
            _check_law(ig["lhs"], ig["rhs"])
        bd_ge2_re = 0
        for bd in sc["bounded_domain"]:
            rl, rr = bd["lhs"], bd["rhs"]
            if verify_open_equiv_db(rl, rr, ldb, max_steps=sc_max_steps, max_depth=sc_max_depth, max_ops=sc_max_ops)[0] != VerifyStatus.REFUTED:
                sc_fail += 1
            for f_idx in bd["domain_proved"]:
                if verify_open_equiv_db(_subst(rl, {0: f_idx}), _subst(rr, {0: f_idx}), ldb, max_steps=sc_max_steps, max_depth=sc_max_depth, max_ops=sc_max_ops)[0] != VerifyStatus.PROVED:
                    sc_fail += 1
            if bd["domain_proved_distinct_count"] >= 2:
                bd_ge2_re += 1
        for ch in sc["conditional_horn"]:
            total_cond_verified += 1
            if not _verify_cond_cert(ch, ldb, vc, max_steps=sc_max_steps, max_depth=sc_max_depth, max_ops=sc_max_ops)[0]:
                sc_fail += 1
            for bkey, beres in ch.get("bridge_entailment_vs_law_only", {}).items():
                bl, br = ch[bkey]
                _check_ent_entry(bl, br, beres)

        gs_r += int(run["unified_full_ground_sub"]["refuted"])
        mc_r = run["arms"]["UNIFIED_GL_REDUCE"]["manipulation_checks"]
        mc_b = run["arms"]["UNIFIED_GL_BOTH"]["manipulation_checks"]
        if mc_r["ground_overlap_size_unit"] != "leaves":
            errors.append(f"E3 size unit != leaves {pol} {seed}")
        if mc_r["ground_eqs_eligible"] > 0:
            elig_gt0 += 1
        if pol == "survival":
            s_glr_t.append(int(mc_r["gl_reduce_tested"]))
            s_gle_t.append(int(mc_b["gl_expand_tested"]))
            s_h3b_new.append(sum(1 for x in run["entailment_audits"]["unified_gl_reduce"] if (_eq_key(x["lhs"], x["rhs"]) not in lo_keys) and x["entailment"]["status"] != "ENTAILED_VERIFIED"))
            s_h3b_cm.append(sum(1 for x in run["entailment_audits"]["unified_gl_reduce"] if x["entailment"]["status"] == "NOT_ENTAILED_ESTABLISHED"))
            s_h3c.append(sum(1 for er in run["arms"]["UNIFIED_GL_BOTH"]["expanding_proved_records"] if (_psize(er["lhs"]) + _psize(er["rhs"])) > (_psize(er["parent_law"][0]) + _psize(er["parent_law"][1]))))
            s_bd.append(bd_ge2_re)
            s_nf.append(len(sc["image_guarded_universal"]) + len(sc["conditional_horn"]))

        # Cache verified law key sets for cross-checking E4 rule pools
        e3_pool_digests[(pol, seed)] = set(law_status_cache.keys())

    n_s = len(seeds)
    min_s = 6 if n_s == 7 else n_s
    re_h3a = (
        e3_non_pro == 0 and e3_ks == 0 and cp_r == 0 and glr_r == 0 and gle_r == 0
        and gs_r == 0 and ref_adm == 0 and sc_fail == 0 and ent_fail == 0 and cm_fail == 0
        and lit_fail == 0 and e3_dag == 0 and e3_ab == 0 and e3_ev == 0
        and elig_gt0 == 2 * n_s
        and sum(1 for v in s_glr_t if v > 0) >= min_s
        and sum(1 for v in s_gle_t if v > 0) >= min_s
    )
    re_h3b_new = sum(1 for v in s_h3b_new if v >= 1) >= min_s and (_wilcoxon_greater(s_h3b_new) <= 0.05 if n_s >= 5 else True)
    re_h3b_cm = sum(1 for v in s_h3b_cm if v >= 1) >= min_s and (_wilcoxon_greater(s_h3b_cm) <= 0.05 if n_s >= 5 else True)
    re_h3c = sum(1 for v in s_h3c if v >= 1) >= min_s and (_wilcoxon_greater(s_h3c) <= 0.05 if n_s >= 5 else True)
    re_h3d = sum(1 for v in s_bd if v >= 1) == n_s and sum(1 for v in s_nf if v >= 1) >= min_s and (_wilcoxon_greater(s_nf) <= 0.05 if n_s >= 5 else True)

    # ---- E4 full trace, target disjointness, P16 membership & online checks ----
    p_fail = l_fail = leak = g_miss = loo_self = 0
    total_e4_traces_replayed = 0
    s_t2, s_lo, s_uf, s_t1 = [], [], [], []
    for run in e4["runs"]:
        pol, seed = run["policy"], int(run["seed"])
        pset = e4_sets[f"{pol}_{seed}"]
        act_dg = set(pset["active_digests"])
        ever_dg = set(pset["ever_seen_digests"])
        verified_keys = e3_pool_digests.get((pol, seed), set())
        rpools = run["rule_pools"]
        for pname, (rr_l, rb_l) in rpools.items():
            for l, r in rr_l + rb_l:
                if _eq_key(l, r) not in verified_keys:
                    errors.append(f"E4 unverified law in pool {pname} ({pol} {seed})")
        ptargs = run["prospective_targets"]
        for tl, tr in ptargs:
            if _pair_digest(tl, tr) in ever_dg:
                leak += 1
        re_cov = {}
        for rname, (pkey, allow_g) in PROSP_POOL_MAP.items():
            rr_l, rb_l = rpools[pkey] if pkey is not None else ([], [])
            block = run["prospective"][rname]
            seen_t = set()
            for item in block["traces"]:
                ti = int(item["target_idx"])
                if ti in seen_t or not (0 <= ti < len(ptargs)):
                    p_fail += 1
                    continue
                seen_t.add(ti)
                tl, tr = ptargs[ti]
                ok, gm, _gs = _replay_e4_trace(tl, tr, item["trace"], rr_l, rb_l, allow_g, act_dg)
                total_e4_traces_replayed += 1
                if not ok:
                    p_fail += 1
                g_miss += gm
            if len(seen_t) != int(block["covered"]):
                errors.append(f"E4 prospective covered count mismatch {pol} {seed} {rname}")
            re_cov[rname] = len(seen_t)
        ltargs = run["loo_targets"]
        for rname, (pkey, allow_g) in LOO_POOL_MAP.items():
            rr_l, rb_l = rpools[pkey]
            block = run["loo"][rname]
            seen_t = set()
            for item in block["traces"]:
                ti = int(item["target_idx"])
                if ti in seen_t or not (0 <= ti < len(ltargs)):
                    l_fail += 1
                    continue
                seen_t.add(ti)
                tl, tr = ltargs[ti]
                ok, gm, gs = _replay_e4_trace(tl, tr, item["trace"], rr_l, rb_l, allow_g, act_dg, target_digest=_pair_digest(tl, tr))
                total_e4_traces_replayed += 1
                if not ok:
                    l_fail += 1
                g_miss += gm
                loo_self += gs
            if len(seen_t) != int(block["covered"]):
                errors.append(f"E4 loo covered count mismatch {pol} {seed} {rname}")
            if int(block["direct_witness_linked"]) + int(block["witness_disjoint"]) != int(block["covered"]):
                errors.append(f"E4 loo witness split sum mismatch {pol} {seed} {rname}")
        if pol == "survival":
            s_t2.append(re_cov["R_P16_T2ab"])
            s_lo.append(re_cov["R_P16_LAW_ITER"])
            s_uf.append(re_cov["R_P16_UNIFIED_FULL"])
            s_t1.append(re_cov["R_P16_T2ab_T1"])

    on_tr_fail = on_nf = on_fb_mis = e4_ab = sn_mis = on_ev = 0
    total_online_traces_replayed = 0
    for orun in e4["online_runs"]:
        snaps = orun["snapshots"]
        prev_c = {"tested": 0, "proved": 0, "refuted": 0, "invalid": 0, "unresolved": 0}
        for sn in snaps:
            sc_c, sc_d = sn.get("status_5key_cum"), sn.get("status_5key_delta")
            if not (_check_5key(sc_c) and _check_5key(sc_d)) or any(sc_c[k] - prev_c[k] != sc_d[k] for k in prev_c):
                sn_mis += 1
            if sc_c:
                prev_c = dict(sc_c)
        odag = {str(k): v for k, v in orun["tool_dag"].items()}
        odbm, odr, odi, odu = verify_sk_dag_nodes(odag, max_steps=8000, max_depth=512, max_ops=8000000)
        if odr or odi or odu:
            errors.append(f"E4 online tool_dag failed {orun['policy']} {orun['seed']}")
            on_tr_fail += len(orun["traces_sample_all"])
        ovc = VerifyCache()
        for trc in orun["traces_sample_all"]:
            sn = snaps[int(trc["snapshot_idx"])]
            s_te = sn["tool_eids"]
            s_ldb = [odbm[int(e)] for e in s_te]
            rules = [{"lhs": p[0], "rhs": p[1]} for p in sn["laws_pairs"]]
            st_t, _, _ = verify_rewrite_trace(
                trc["orig"], trc["rewritten"], trc["trace"], rules, len(s_te), lemma_db=s_ldb, cache=ovc
            )
            total_online_traces_replayed += 1
            if st_t != VerifyStatus.PROVED:
                on_tr_fail += 1
        on_nf += int(orun["online_nf_mismatches"])
        cl = orun["cost_ledger"]
        if int(cl["online_uncached_rewrite_fallback_calls"]) != int(cl["online_uncached_rewrite_none"]):
            on_fb_mis += 1
        if not _has_boundary(cl):
            e4_ab += 1
        on_ev += int(orun["refresh_direct_eval_calls"])

    gt1 = [a - b for a, b in zip(s_t1, s_t2)]
    glo = [a - b for a, b in zip(s_lo, s_t2)]
    re_h4a = (p_fail == 0 and l_fail == 0 and leak == 0 and g_miss == 0 and loo_self == 0 and on_tr_fail == 0 and on_nf == 0 and on_fb_mis == 0 and e4_ab == 0 and sn_mis == 0 and on_ev == 0)
    re_h4b = (
        sum(1 for a, b in zip(s_t1, s_t2) if a > b) >= min_s
        and (_wilcoxon_greater(s_t1, s_t2) <= 0.05 if n_s >= 5 else True)
        and sum(1 for a, b in zip(gt1, glo) if a > b) >= min_s
        and (_wilcoxon_greater(gt1, glo) <= 0.05 if n_s >= 5 else True)
    )
    re_h4c = sum(1 for a, b in zip(s_uf, s_lo) if a > b) >= min_s and (_wilcoxon_greater(s_uf, s_lo) <= 0.05 if n_s >= 5 else True)

    re_verdicts = {
        "H1a": "SUPPORTED" if re_h1a else "NOT_SUPPORTED",
        "H1b": "SUPPORTED" if re_h1b else "NOT_SUPPORTED",
        "H2a": "SUPPORTED" if re_h2a else "NOT_SUPPORTED",
        "H2b": "SUPPORTED" if re_h2b else "NOT_SUPPORTED",
        "H3a": "SUPPORTED" if re_h3a else "NOT_SUPPORTED",
        "H3b_new": "SUPPORTED" if re_h3b_new else "NOT_SUPPORTED",
        "H3b_nonent": "SUPPORTED" if re_h3b_cm else "NOT_SUPPORTED",
        "H3c": "SUPPORTED" if re_h3c else "NOT_SUPPORTED",
        "H3d": "SUPPORTED" if re_h3d else "NOT_SUPPORTED",
        "H4a": "SUPPORTED" if re_h4a else "NOT_SUPPORTED",
        "H4b": "SUPPORTED" if re_h4b else "NOT_SUPPORTED",
        "H4c": "SUPPORTED" if re_h4c else "NOT_SUPPORTED",
    }
    for hk, hv in re_verdicts.items():
        if manifest["verdicts"].get(hk) != hv:
            errors.append(f"verdict mismatch for {hk}: archive={manifest['verdicts'].get(hk)} recomputed={hv}")

    # ---- Live replay of replay_seed (E2 full arms + P12->P20 round-trip + E4 online P1..P12) ----
    replay_sec = 0.0
    replay_direct_evals = 0
    if not args.skip_replay:
        tr0 = time.perf_counter()
        rseed = int(regs["E2"]["replay_seed"])
        rcfg = dict(regs["E2"]["rollout_config"])
        if scale < 1.0:
            rcfg["allocs_per_period"] = max(6000, int(rcfg["allocs_per_period"] * scale))
        uf = dict(regs["E2"]["update_flags"])
        ps_kw = {k: int(uf[k]) for k in ("verify_max_steps", "verify_max_depth", "verify_max_ops", "verify_dag_max_ops")}
        upd_kw = {
            "verify_direct_mult_all": bool(uf["verify_direct_mult_all"]),
            "verify_ground_sample_count": int(uf["verify_ground_sample_count"]),
            "classify_weak": bool(uf["classify_weak"]),
            "measure_state_bytes": bool(uf["measure_state_bytes"]),
        }
        arch_rec = next(r for r in e2["records"] if r["policy"] == "survival" and int(r["seed"]) == rseed)
        core = C.ProtoMindCore(C.CoreConfig(seed=rseed, policy_mode="survival", **rcfg))
        ps_v1 = C.PersistentEndoState(compact_storage=False, support_policy="historical", **ps_kw)
        ps_v2 = C.PersistentEndoState(compact_storage=True, support_policy="historical", **ps_kw)
        ps_act = C.PersistentEndoState(compact_storage=True, support_policy="active_only", **ps_kw)
        ps_rt = None
        for p in range(1, max(regs["E2"]["checkpoints"]) + 1):
            core.step_period()
            if p not in regs["E2"]["checkpoints"]:
                continue
            ps_full = C.PersistentEndoState(compact_storage=True, support_policy="historical", **ps_kw)
            ck_arch = arch_rec["checkpoints"][str(p)]
            for aname, pst in (("FULL_REBUILD", ps_full), ("PERS_V1_HIST", ps_v1), ("PERS_V2_COMPACT", ps_v2), ("PERS_V2_ACTIVE_ONLY", ps_act)):
                with _dual_eval_guard() as cnt:
                    ures = pst.update(core, **upd_kw)
                replay_direct_evals += cnt[0]
                hh = _state_hashes_indep(pst, ures)
                sb = int(ures["cost_ledger"]["persistent_state_json_bytes"])
                if hh != ck_arch[aname]["hashes"]:
                    errors.append(f"replay E2 {aname} hashes mismatch at P{p}")
                if sb != ck_arch[aname]["state_json_bytes"]:
                    errors.append(f"replay E2 {aname} state_json_bytes mismatch at P{p}: got={sb} arch={ck_arch[aname]['state_json_bytes']}")
            # Independently verify dual-parent LGG & bucket eviction live
            act_set = ps_act.active_tier1_keys()
            exp_c = Counter()
            for g1, g2, ck in ps_act.lgg_pairs:
                if g1 in act_set and g2 in act_set:
                    exp_c[ck] += 1
            for ck in set(exp_c.keys()) | {k for k, v in ps_act.lgg_active_sup.items() if v != 0}:
                if int(ps_act.lgg_active_sup.get(ck, 0)) != int(exp_c.get(ck, 0)):
                    errors.append(f"replay E2 dual-parent LGG mismatch at P{p}")
                    break
            for items in ps_act.lgg_buckets.values():
                if any(_eq_key(l, r) not in act_set for l, r in items):
                    errors.append(f"replay E2 superseded entry in lgg_buckets at P{p}")
                    break
            if p == 12:
                ps_rt = C.PersistentEndoState.from_dict(parse_strict_json(dumps_strict_json(ps_v2.to_dict(), separators=(",", ":"))))
            elif p in (16, 20):
                with _dual_eval_guard() as cnt:
                    rt_res = ps_rt.update(core, **upd_kw)
                replay_direct_evals += cnt[0]
                if _state_hashes_indep(ps_rt, rt_res) != arch_rec["roundtrip_p12_p20"][str(p)]["hashes"]:
                    errors.append(f"replay E2 roundtrip hashes mismatch at P{p}")
                if int(rt_res["cost_ledger"]["persistent_state_json_bytes"]) != arch_rec["roundtrip_p12_p20"][str(p)]["state_json_bytes"]:
                    errors.append(f"replay E2 roundtrip bytes mismatch at P{p}")
        if replay_direct_evals != 0:
            errors.append(f"replay E2 direct_eval_calls={replay_direct_evals} != 0")

        # Live replay E4 online survival replay_seed P1..P12
        oc_cfg = regs["E4"]["online_fallback_check_config"]
        orc = dict(oc_cfg["rollout_config"])
        if scale < 1.0:
            orc["allocs_per_period"] = max(8000, int(orc["allocs_per_period"] * scale))
        ocore = C.ProtoMindCore(C.CoreConfig(seed=rseed, **orc))
        for _ in range(int(oc_cfg["periods"])):
            ocore.step_period()
        o_arch = next(r for r in e4["online_runs"] if int(r["seed"]) == rseed)
        ocl = ocore.cost_ledger()
        for fk in ("exec_allocs", "online_uncached_rewrite_execs", "online_uncached_rewrite_none", "online_uncached_rewrite_fallback_calls"):
            if int(ocl[fk]) != int(o_arch["cost_ledger"][fk]):
                errors.append(f"replay E4 online {fk} mismatch: got={ocl[fk]} arch={o_arch['cost_ledger'][fk]}")
        replay_sec = round(time.perf_counter() - tr0, 2)

    dt = round(time.perf_counter() - t0, 2)
    sup_n = sum(1 for v in re_verdicts.values() if v == "SUPPORTED")
    out = {
        "status": "PASS" if not errors else "FAIL",
        "errors_count": len(errors),
        "errors": errors[:30],
        "code_drifted": code_drifted,
        "scale": scale,
        "verdicts": re_verdicts,
        "tally": f"{sup_n}/{len(re_verdicts)} SUPPORTED",
        "counts": {
            "unique_laws_verified_at_500k": total_unique_laws_verified,
            "entailed_traces_replayed": total_ent_traces_replayed,
            "birkhoff_countermodels_verified": total_cm_verified,
            "conditional_horn_certs_verified": total_cond_verified,
            "e4_explanation_traces_replayed": total_e4_traces_replayed,
            "e4_online_traces_replayed": total_online_traces_replayed,
            "replay_direct_eval_calls": replay_direct_evals,
            "replay_wall_sec": replay_sec,
            "total_wall_sec": dt,
        },
    }
    print(json.dumps(out, indent=2))
    sys.exit(0 if not errors else 1)


if __name__ == "__main__":
    main()
