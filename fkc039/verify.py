"""FKC-039 standalone independent verifier (m-B remediation: ZERO imports from fkc039.run).

Recomputes every SHA-256 checksum, isolation check, 32-control battery, engine
equivalence, m7 round-trip, m-A/D2 probes, DAGs, panel scores, Jaccard matrices,
paired Wilcoxon statistics, 100% of archived universal/K2 laws, 100% of online
and deductive-explanation RewriteTrace proofs (via opaque VerifyCache), ground-sub
audits, live checkpoint/PersistentEndoState parity, and all 11 hypothesis verdicts.
"""

import argparse
import ast
import hashlib
import pathlib
import random
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter

from protomind_core import (
    CoreConfig,
    PersistentEndoState,
    ProtoMindCore,
    VerifyCache,
    VerifyStatus,
    __version__ as CORE_VERSION,
    classify_law_weak_vs_ext,
    dumps_strict_json,
    expand_dag_to_sk,
    parse_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_ipc_lemma_library,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)
from protomind_core.sk_engine import DEFAULT_LIMITS, eval_demand as core_eval_demand, key_to_json
from protomind_core.verifier import DB_K, DB_S, db_normalize, db_to_level_key

from fkc031.sk_core import eval_demand as ref_fkc031_eval_demand
from fkc034.sk_core import build_panels
from fkc035.ipc_stack import hm_infer_canon_key

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc039"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"

EXCLUDED_SEEDS = {38993, 39007}

REGISTRY_FILES = [
    "E1_CORE_V1_3_INTEGRITY_AND_REAUDIT.json",
    "E2_CONTINUOUS_INCREMENTAL_ENDOGENOUS.json",
    "E3_KNOWLEDGE_FROM_KNOWLEDGE_AND_ONLINE.json",
    "E4_EXTENDED_64P_EXPANSION.json",
]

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
    "batch_probe_wall_sec",
    "batch_verify_wall_sec",
    "batch_weak_wall_sec",
    "batch_prune_wall_sec",
    "probe_wall_sec",
    "erase_lift_wall_sec",
    "law_lgg_wall_sec",
    "crit_pair_wall_sec",
    "state_serialize_wall_sec",
    "clocks_sec",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_json(obj):
    return hashlib.sha256(dumps_strict_json(obj, separators=(",", ":")).encode("utf-8")).hexdigest()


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


def _has_var(vl, t):
    if isinstance(t, int):
        return t == vl
    if isinstance(t, str):
        return False
    return _has_var(vl, t[0]) or _has_var(vl, t[1])


def _babs(vl, t):
    if isinstance(t, int):
        return (("S", "K"), "K") if t == vl else ("K", t)
    if isinstance(t, str) or not _has_var(vl, t):
        return ("K", t)
    return (("S", _babs(vl, t[0])), _babs(vl, t[1]))


def _lower_lams(node, depth):
    if isinstance(node, (int, str)):
        return node
    if isinstance(node, (tuple, list)) and len(node) == 3 and node[0] == "L":
        k = int(node[1])
        cur = _lower_lams(node[2], depth + k)
        for v in range(depth + k - 1, depth - 1, -1):
            cur = _babs(v, cur)
        return cur
    return (_lower_lams(node[0], depth), _lower_lams(node[1], depth))


def _key_to_sk(key):
    ar, body = key
    cur = _lower_lams(body, ar)
    for v in range(ar - 1, -1, -1):
        cur = _babs(v, cur)
    return cur


def _sk_to_db(t):
    if t == "K":
        return DB_K
    if t == "S":
        return DB_S
    return ("a", _sk_to_db(t[0]), _sk_to_db(t[1]))


def _fmt_lam(key):
    ar, body = key

    def f(n, d):
        if isinstance(n, int):
            return f"x{n}"
        if isinstance(n, (tuple, list)) and len(n) == 3 and n[0] == "L":
            k = int(n[1])
            bs = " ".join(f"x{d + i}" for i in range(k))
            return f"(lam {bs}. {f(n[2], d + k)})"
        return f"({f(n[0], d)} {f(n[1], d)})"

    if ar == 0:
        return f(body, 0)
    return f"lam {' '.join(f'x{i}' for i in range(ar))}. {f(body, ar)}"


def _enum_sk(nl):
    if nl == 1:
        yield "K"
        yield "S"
        return
    for ln in range(1, nl):
        for lt in _enum_sk(ln):
            for rt in _enum_sk(nl - ln):
                yield (lt, rt)


def _scale_sched(sched, scale):
    if scale >= 1.0:
        return list(sched)
    return [0 if x <= 0 else max(1, int(round(x * max(0.35, scale)))) for x in sched]


def wilcoxon_gt(diffs):
    nz = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    mags = sorted(abs(x) for x in nz)
    rk = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and mags[j + 1] == mags[i]:
            j += 1
        rk[mags[i]] = (i + j + 2) / 2.0
        i = j + 1
    rks = [rk[abs(x)] for x in nz]
    w_obs = sum(r for x, r in zip(nz, rks) if x > 0.0)
    ge = 0
    for mask in range(1 << n):
        s = sum(rks[b] for b in range(n) if (mask >> b) & 1)
        if s + 1e-12 >= w_obs:
            ge += 1
    return ge / float(1 << n)


def check_paired(tag, arch, xs, ys, errors):
    is_f = any(isinstance(a, float) or isinstance(b, float) for a, b in zip(xs, ys))
    diffs = [round(a - b, 6) if is_f else (a - b) for a, b in zip(xs, ys)]
    p_live = wilcoxon_gt(diffs)
    if len(arch["diffs"]) != len(diffs) or any(abs(a - b) > 1e-5 for a, b in zip(arch["diffs"], diffs)):
        errors.append(f"{tag}: diffs mismatch live={diffs} arch={arch['diffs']}")
    if abs(float(arch["wilcoxon_p_gt"]) - p_live) > 1e-9:
        errors.append(f"{tag}: wilcoxon_p mismatch live={p_live} arch={arch['wilcoxon_p_gt']}")
    return diffs, p_live


def verify_arm_dags_and_panels(tag, arms_dict, sk_panels, u_hard_typ, u_hard_untyp, errors, max_steps=8000, max_depth=512, max_ops=8000000):
    pp = pb = up = ub = 0
    b7_by_seed = {}
    for aname, lst in arms_dict.items():
        for rec in lst:
            s = int(rec["seed"])
            if s in EXCLUDED_SEEDS:
                errors.append(f"{tag}/{aname}: contains excluded pilot seed {s}")
            dm, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
            pp += sum(1 for k in rec["promoted_dag"] if int(k) in dm)
            pb += len(rf) + len(iv) + len(un)
            if rf or iv or un:
                errors.append(f"{tag}/{aname}/s{s}: promoted_dag fail ref={len(rf)} inv={len(iv)} unr={len(un)}")
            for te in rec["promoted_tool_eids"]:
                if te not in dm:
                    errors.append(f"{tag}/{aname}/s{s}: promoted eid {te} missing from verified DAG")
            dm2, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=max_steps, max_depth=max_depth, max_ops=max_ops)
            up += sum(1 for k in rec["u_hard_dag"] if int(k) in dm2)
            ub += len(rf2) + len(iv2) + len(un2)
            if rf2 or iv2 or un2:
                errors.append(f"{tag}/{aname}/s{s}: u_hard_dag fail ref={len(rf2)} inv={len(iv2)} unr={len(un2)}")
            keys = {_key_from_json(k) for k in rec["bank_keys"]}
            uh = keys & sk_panels["u_hard"]
            b7 = keys - sk_panels["raw_sk_7"]
            b7_by_seed.setdefault(s, {})[aname] = b7
            fin = rec["final"]
            exp_scores = {
                "raw_sk_7": len(keys & sk_panels["raw_sk_7"]),
                "beyond_sk7": len(b7),
                "u_core": len(keys & sk_panels["u_core"]),
                "u_ext": len(keys & sk_panels["u_ext"]),
                "u_hard": len(uh),
                "u_hard_typable": len(uh & u_hard_typ),
                "u_hard_untypable": len(uh & u_hard_untyp),
                "u5_a3": len(keys & sk_panels["u5_a3"]),
            }
            for fk, fv in exp_scores.items():
                if int(fin[fk]) != fv:
                    errors.append(f"{tag}/{aname}/s{s}: panel {fk} mismatch live={fv} arch={fin[fk]}")
            if len(rec["u_hard_eids"]) != len(uh):
                errors.append(f"{tag}/{aname}/s{s}: u_hard_eids len mismatch")
            for ue in rec["u_hard_eids"]:
                if ue not in dm2:
                    errors.append(f"{tag}/{aname}/s{s}: u_hard eid {ue} missing from verified DAG")
    return pp, pb, up, ub, b7_by_seed


def replay_ground_sub(tag, ga, laws, tool_eids, errors):
    samples = ga["samples"]
    if not samples:
        if ga["n_samples"] != 0:
            errors.append(f"{tag}: empty samples but n_samples={ga['n_samples']}")
        return 0, 0, 0, 0, 0, 0
    vb = ga.get("verification_budget", {})
    d_st = int(vb.get("dag_max_steps", 8000))
    d_dp = int(vb.get("dag_max_depth", 512))
    d_op = int(vb.get("dag_max_ops", 8000000))
    l_st = int(vb.get("law_max_steps", 6000))
    l_dp = int(vb.get("law_max_depth", 512))
    l_op = int(vb.get("law_max_ops", 500000))

    dm, rf, iv, un = verify_sk_dag_nodes(ga["audit_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
    if (len(rf), len(iv), len(un)) != (ga["dag_refuted"], ga["dag_invalid"], ga["dag_unresolved"]):
        errors.append(
            f"{tag}: audit_dag counts mismatch live={(len(rf), len(iv), len(un))} "
            f"arch={(ga['dag_refuted'], ga['dag_invalid'], ga['dag_unresolved'])}"
        )
    ref_ids = {x[0] for x in rf}
    inv_ids = {x[0] for x in iv}
    unr_ids = {x[0] for x in un}
    env_eids = sorted(dm.keys())
    imap = {e: i for i, e in enumerate(env_eids)}
    env_db = [dm[e] for e in env_eids]

    def sg(pat, veids):
        if type(pat) is int:
            return imap[tool_eids[pat]]
        if isinstance(pat, list) and pat[0] == "V":
            return imap[veids[pat[1]]]
        return [sg(pat[0], veids), sg(pat[1], veids)]

    p = r = inv_c = u = 0
    for si, sm in enumerate(samples):
        li = int(sm["law_idx"])
        ve = [int(x) for x in sm["var_eids"]]
        miss = [e for e in (ve + list(tool_eids)) if e not in dm]
        if miss:
            if any(e in ref_ids for e in miss):
                st_s = "REFUTED"; r += 1
            elif any(e in inv_ids for e in miss):
                st_s = "INVALID_EVIDENCE"; inv_c += 1
            elif any(e in unr_ids for e in miss):
                st_s = "UNRESOLVED"; u += 1
            else:
                st_s = "INVALID_EVIDENCE"; inv_c += 1
        else:
            lw = laws[li]
            st, _ = verify_open_equiv_db(
                sg(lw["lhs"], ve), sg(lw["rhs"], ve), env_db,
                max_steps=l_st, max_depth=l_dp, max_ops=l_op,
            )
            st_s = st.value
            if st == VerifyStatus.PROVED:
                p += 1
            elif st == VerifyStatus.REFUTED:
                r += 1
            elif st == VerifyStatus.INVALID_EVIDENCE:
                inv_c += 1
            else:
                u += 1
        if st_s != sm["status"]:
            errors.append(f"{tag}/sample{si}: status mismatch live={st_s} arch={sm['status']}")
    if (p, r, inv_c, u) != (ga["proved"], ga["refuted"], ga["invalid_evidence"], ga["unresolved"]):
        errors.append(f"{tag}: aggregate sample counts mismatch")
    return p, r, inv_c, u, len(rf) + len(iv), len(un)


def _check_self_zero_run_import(errors):
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "fkc039.run" or a.name.startswith("fkc039.run."):
                    errors.append(f"verify.py imports {a.name} (m-B violation)")
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "fkc039.run" or node.module.startswith("fkc039.run.")):
                errors.append(f"verify.py imports from {node.module} (m-B violation)")


def _live_engine_equiv(sk_panels, limits, derived_cases, rng_seed):
    raw_trees = raw_mis = 0
    raw_keys = set()
    for nl in range(1, 8):
        for tr in _enum_sk(nl):
            raw_trees += 1
            r1 = core_eval_demand(tr, need_raw=False, **limits)
            r2 = ref_fkc031_eval_demand(tr, need_raw=False, **limits)
            if (r1[0], r1[1], r1[2], r1[4], r1[7], r1[8]) != (r2[0], r2[1], r2[2], r2[4], r2[7], r2[8]):
                raw_mis += 1
            elif r1[0]:
                raw_keys.add((r1[2], r1[4]))
    ue_ev = ue_mis = 0
    for key in sorted(sk_panels["u_ext"], key=str):
        sk = _key_to_sk(key)
        for nr in (False, True):
            ue_ev += 1
            r1 = core_eval_demand(sk, need_raw=nr, **limits)
            r2 = ref_fkc031_eval_demand(sk, need_raw=nr, **limits)
            if (r1[0], r1[1], r1[2], r1[3], r1[4], r1[7], r1[8]) != (r2[0], r2[1], r2[2], r2[3], r2[4], r2[7], r2[8]):
                ue_mis += 1
    rng = random.Random(rng_seed)
    ct = ProtoMindCore(CoreConfig(seed=rng_seed, periods=3, allocs_per_period=12000, tool_add_schedule=[6, 4, 0], limits=dict(limits)))
    ct.run_all_periods()
    rules = ct.id_rules
    bn = len(rules)
    df = dt = 0
    for _ in range(int(derived_cases)):
        a = rng.randrange(bn); b = rng.randrange(bn)
        expr = ("K" if a == 0 else ("S" if a == 1 else ("D", a)), "K" if b == 0 else ("S" if b == 1 else ("D", b)))
        r1f = core_eval_demand(expr, rules=rules, need_raw=False, **limits)
        r2f = ref_fkc031_eval_demand(expr, rules=rules, need_raw=False, **limits)
        if (r1f[0], r1f[1], r1f[2], r1f[4], r1f[7], r1f[8]) != (r2f[0], r2f[1], r2f[2], r2f[4], r2f[7], r2f[8]):
            df += 1
        r1t = core_eval_demand(expr, rules=rules, need_raw=True, **limits)
        r2t = ref_fkc031_eval_demand(expr, rules=rules, need_raw=True, **limits)
        if (r1t[0], r1t[1], r1t[2], r1t[3], r1t[4], r1t[7], r1t[8]) != (r2t[0], r2t[1], r2t[2], r2t[3], r2t[4], r2t[7], r2t[8]):
            dt += 1
    return {
        "raw_sk_7_trees": raw_trees,
        "raw_sk_7_keys": len(raw_keys),
        "raw_sk_7_mismatches": raw_mis,
        "u_ext_evals": ue_ev,
        "u_ext_mismatches": ue_mis,
        "derived_cases": int(derived_cases),
        "derived_mismatches_need_raw_false": df,
        "derived_mismatches_need_raw_true": dt,
        "total_mismatches": raw_mis + ue_mis + df + dt,
    }


def _live_m7_roundtrip(archived_m7, errors):
    fails = 0
    for c in archived_m7["cases"]:
        k = _key_from_json(c["key"])
        got_fmt = _fmt_lam(k)
        sk = _key_to_sk(k)
        st, nf = db_normalize(_sk_to_db(sk), max_steps=12000, max_depth=512, max_ops=8000000)
        gk = _key_from_json(db_to_level_key(nf)) if st == VerifyStatus.PROVED else None
        ok = (got_fmt == c["expected_fmt"]) and (st == VerifyStatus.PROVED) and (gk == k)
        if not ok:
            fails += 1
            errors.append(f"m7 roundtrip failed on {c['name']}")
    if len(archived_m7["cases"]) < 14:
        errors.append(f"m7 fewer than 14 cases: {len(archived_m7['cases'])}")
    return fails


def _live_accounting_probes(limits):
    c = ProtoMindCore(CoreConfig(
        seed=39902, periods=4, horizon=9, policy_mode="survival", policy_retain=True,
        extract_mode="compact_rel", allocs_per_period=10000, max_consec_cached_eps=5000,
        tool_add_schedule=[4, 4, 2, 2], limits=dict(limits),
    ))
    c.run_all_periods()
    n = c.extract_endogenous_knowledge(max_tree_leaves=7, max_pat_size=11, verify_ground_sample_count=20, classify_weak=False)

    def _inj(obj):
        obj.exec_allocs += 137
        obj.unique_eval_calls += 11

    j = c.extract_endogenous_knowledge(max_tree_leaves=7, max_pat_size=11, verify_ground_sample_count=20, classify_weak=False, _debug_hook=_inj)
    c.exec_allocs -= 137
    c.unique_eval_calls -= 11
    ma_ok = (
        n["cost_ledger"]["sk_eval_allocs"] == 0
        and n["cost_ledger"]["sk_unique_evals_delta"] == 0
        and j["cost_ledger"]["sk_eval_allocs"] == 137
        and j["cost_ledger"]["sk_unique_evals_delta"] == 11
    )
    dl = c.discover_laws(rng_seed=39902, max_tools_2var=8, max_tools_3var=4)
    cl = dl["cost_ledger"]
    led = c.cost_ledger()
    d2_ok = (
        cl["verifier_calls_total"] > 0
        and cl["verifier_db_steps_total"] > 0
        and cl["verifier_db_ops_total"] > 0
        and cl["theory_allocs"] > 0
        and cl["representation_json_bytes"] > 0
        and led["batch_verifier_calls"] == cl["verifier_calls_total"]
        and led["batch_verifier_db_steps"] == cl["verifier_db_steps_total"]
        and led["batch_verifier_db_ops"] == cl["verifier_db_ops_total"]
    )
    return ma_ok, d2_ok


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="FKC-039 standalone independent verifier (zero import of fkc039.run)")
    ap.add_argument("--archive", type=str, default=str(FKC_DIR / "results" / "run.zip"))
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty meta.git (smoke test only)")
    ap.add_argument("--skip-live-e4-ckpt", action="store_true", help="Skip 64p live checkpoint replay (never for confirmatory)")
    args = ap.parse_args()

    errors = []
    _check_self_zero_run_import(errors)

    zp = pathlib.Path(args.archive)
    if not zp.exists():
        print(f"ERROR: Archive not found: {zp}")
        sys.exit(2)
    z_sha = sha256_file(zp)
    with zipfile.ZipFile(zp, "r") as zf:
        meta = parse_strict_json(zf.read("meta.json"))
        e1 = parse_strict_json(zf.read("e1.json"))
        e2 = parse_strict_json(zf.read("e2.json"))
        e3 = parse_strict_json(zf.read("e3.json"))
        e4 = parse_strict_json(zf.read("e4.json"))
        verdicts_arch = parse_strict_json(zf.read("verdicts.json"))

    scale = float(meta["scale"])
    if meta["core_version"] != "1.3.0" or CORE_VERSION != "1.3.0":
        errors.append(f"Core version mismatch: meta={meta['core_version']} live={CORE_VERSION}")
    if scale >= 1.0 and meta["git"].get("code_or_registry_dirty") and not args.allow_dirty:
        errors.append(f"Full-scale run had dirty code/registry: {meta['git'].get('dirty_paths')}")

    # 1. Verify REGISTRATION_SHA256SUMS + registry files + code SHA-256s
    reg_sums_file = REG_DIR / "REGISTRATION_SHA256SUMS"
    locked = {}
    for line in reg_sums_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        locked[pathlib.Path(parts[1]).name] = parts[0]
    regs = {}
    for key, fn in zip(("E1", "E2", "E3", "E4"), REGISTRY_FILES):
        fp = REG_DIR / fn
        h = sha256_file(fp)
        if locked.get(fn) != h:
            errors.append(f"Registry {fn} SHA-256 differs from REGISTRATION_SHA256SUMS")
        if meta["registry_sha256"].get(fn) != h:
            errors.append(f"Registry {fn} SHA-256 differs from meta.json")
        regs[key] = parse_strict_json(fp.read_text(encoding="utf-8"))
    for rel, h_arch in meta["code_sha256"].items():
        fp = REPO_ROOT / rel
        if not fp.exists() or sha256_file(fp) != h_arch:
            if not args.allow_dirty:
                errors.append(f"Code file {rel} SHA-256 differs from meta.json")

    reg_e1, reg_e2, reg_e3, reg_e4 = regs["E1"], regs["E2"], regs["E3"], regs["E4"]

    # 2. E1 live isolation, lazy import, 32 controls, engine equiv, m7, m-A/D2 probes
    fkc_viols = []
    for p in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("fkc"):
                        fkc_viols.append(f"{p.name}:{a.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("fkc"):
                    fkc_viols.append(f"{p.name}:{node.module}")
    ver_bad = []
    vtree = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"))
    for node in ast.walk(vtree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in {"enum", "json"}:
                    ver_bad.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module or node.module.split(".")[0] not in {"enum", "json"}:
                ver_bad.append(str(node.module))
    lp = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import sys; from protomind_core import verifier; "
            "bad=[m for m in ('protomind_core.core','protomind_core.sk_engine') if m in sys.modules]; "
            "print('OK' if not bad else 'BAD:'+','.join(bad))",
        ],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
    )
    lazy_ok = (lp.returncode == 0 and lp.stdout.strip() == "OK")
    if fkc_viols or ver_bad or not lazy_ok:
        errors.append(f"Isolation check failed: fkc={fkc_viols} ver_bad={ver_bad} lazy={lazy_ok}")

    live_cb = run_control_battery()
    if live_cb != e1["control_battery"]:
        errors.append("E1 live control_battery differs from archived")

    sk_panels = build_panels()[0]
    u_hard_typ = {k for k in sk_panels["u_hard"] if hm_infer_canon_key(k) is not None}
    u_hard_untyp = sk_panels["u_hard"] - u_hard_typ
    limits = dict(DEFAULT_LIMITS)

    live_eq = _live_engine_equiv(
        sk_panels, limits,
        int(reg_e1["engine_equivalence_check"]["derived_tool_cases"]),
        int(reg_e1["engine_equivalence_check"]["derived_tool_rng_seed"]),
    )
    if live_eq != e1["engine_equivalence"] or live_eq["total_mismatches"] != 0:
        errors.append(f"E1 live engine_equivalence mismatch: {live_eq}")

    m7_fails = _live_m7_roundtrip(e1["m7_inner_lambda_roundtrip"], errors)
    ma_ok, d2_ok = _live_accounting_probes(limits)
    if not ma_ok or not d2_ok:
        errors.append(f"E1 live accounting probes failed: mA={ma_ok} D2={d2_ok}")

    # Live SHA-256 & full historical re-audit spot/complete checks (FKC-038, FKC-037, FKC-036)
    p38 = REPO_ROOT / reg_e1["fkc038_archive_path_readonly"]
    p37 = REPO_ROOT / reg_e1["fkc037_archive_path_readonly"]
    p36 = REPO_ROOT / reg_e1["fkc036_archive_path_readonly"]
    sha38_ok = (sha256_file(p38) == reg_e1["fkc038_archive_sha256"])
    sha37_ok = (sha256_file(p37) == reg_e1["fkc037_archive_sha256"])
    sha36_ok = (sha256_file(p36) == reg_e1["fkc036_archive_sha256"])
    if not (sha38_ok and sha37_ok and sha36_ok):
        errors.append(f"Historical archive SHA-256 mismatch: 38={sha38_ok} 37={sha37_ok} 36={sha36_ok}")

    # Live replay FKC-038 D1 diagnostic node + FKC-038 counts
    bud = reg_e1["default_verification_budget"]
    d_st, d_dp, d_op = int(bud["max_steps"]), int(bud["max_depth"]), int(bud["max_ops"])
    with zipfile.ZipFile(p38, "r") as zf38:
        f38_e2 = parse_strict_json(zf38.read("e2.json"))
        f38_e3 = parse_strict_json(zf38.read("e3.json"))
        f38_e4 = parse_strict_json(zf38.read("e4.json"))
    d38_p = d38_np = 0
    e2_38_dm = {}
    e3_38_dm = {}
    for tg, ad in (("E2", f38_e2["arms"]), ("E3", f38_e3["arms"]), ("E4a", f38_e4["e4a_online_law_feedback"]["arms"])):
        for an, lst in ad.items():
            for rec in lst:
                dm, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
                d38_p += sum(1 for k in rec["promoted_dag"] if int(k) in dm)
                d38_np += len(rf) + len(iv) + len(un)
                if tg == "E2":
                    e2_38_dm[(an, rec["seed"])] = dm
                elif tg == "E3":
                    e3_38_dm[(an, rec["seed"])] = dm
                dm2, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
                d38_p += sum(1 for k in rec["u_hard_dag"] if int(k) in dm2)
                d38_np += len(rf2) + len(iv2) + len(un2)
    l38_e2_p = l38_e3_p = l38_np = l38_ks = 0
    for an, sd in f38_e2["endogenous_snapshots"].items():
        for er in sd["p16"]:
            te = er["tool_eids"]; ldb = [e2_38_dm[(an, er["seed"])][e] for e in te]
            for lw in er["tier2a_reducing_min"] + er["tier2b_balanced_min"]:
                if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                    l38_ks += 1
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=d_st, max_depth=d_dp, max_ops=d_op)
                if st == VerifyStatus.PROVED:
                    l38_e2_p += 1
                else:
                    l38_np += 1
    for an, lst in f38_e3["endogenous_p32_laws"].items():
        for lr in lst:
            te = lr["tool_eids"]; ldb = [e3_38_dm[(an, lr["seed"])][e] for e in te]
            for lw in lr["tier2a_reducing_min"] + lr["tier2b_balanced_min"]:
                if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                    l38_ks += 1
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=d_st, max_depth=d_dp, max_ops=d_op)
                if st == VerifyStatus.PROVED:
                    l38_e3_p += 1
                else:
                    l38_np += 1
    vc38 = VerifyCache()
    t38_p = t38_np = 0
    for an, lst in f38_e4["e4a_online_law_feedback"]["arms"].items():
        for rec in lst:
            trs = rec["online_trace_records"]
            if not trs:
                continue
            dm, _, _, _ = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
            senvs = []
            for snap in rec["online_law_snapshots"]:
                te = snap["tool_eids"]
                senvs.append((snap["laws"], len(te), [dm[e] for e in te], expand_dag_to_sk(rec["promoted_dag"], te, max_leaves=4096)))
            for tr in trs:
                lws, nt, ldb, lsk = senvs[tr["snapshot_idx"]]
                st_s, _, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"], lws, nt,
                    lemma_db=ldb, lemma_sk=lsk, max_law_steps=d_st, max_law_depth=d_dp, max_law_ops=d_op, cache=vc38,
                )
                if st_s == VerifyStatus.PROVED:
                    t38_p += 1
                else:
                    t38_np += 1
    d1c = reg_e1["historical_separate_reaudit"]["fkc038_d1_diagnostic_node"]
    g38d = [g for g in f38_e3["ground_sub_audits_p32"][d1c["arm"]] if g["seed"] == int(d1c["seed"])][0]
    _, _, _, un_lo = verify_sk_dag_nodes(g38d["audit_dag"], max_steps=d_st, max_depth=int(d1c["low_max_depth"]), max_ops=d_op)
    _, rf_hi, iv_hi, un_hi = verify_sk_dag_nodes(g38d["audit_dag"], max_steps=d_st, max_depth=int(d1c["high_max_depth"]), max_ops=d_op)
    if {x[0] for x in un_lo} != {int(d1c["parent_eid"]), int(d1c["child_eid"])} or rf_hi or iv_hi or un_hi:
        errors.append(f"E1 D1 diagnostic mismatch: un_lo={un_lo} hi={(rf_hi, iv_hi, un_hi)}")

    # Live FKC-036 IPC check
    ipc_p = ipc_np = 0
    with zipfile.ZipFile(p36, "r") as zf36:
        f36_e3 = parse_strict_json(zf36.read("e3.json"))
    for lst in f36_e3["arms"].values():
        for rec in lst:
            p, rf, iv, un = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128, require_principal=False)
            ipc_p += p; ipc_np += len(rf) + len(iv) + len(un)

    # Live FKC-037 archive re-audit
    d37_np = l37_np = t37_np = 0
    d37_p = l37_p = t37_p = 0
    with zipfile.ZipFile(p37, "r") as zf37:
        f37_e2 = parse_strict_json(zf37.read("e2.json"))
        f37_e3 = parse_strict_json(zf37.read("e3.json"))
        f37_e4 = parse_strict_json(zf37.read("e4.json"))
    e3_37_dm = {}
    for tg, ad in (("E2", f37_e2["arms"]), ("E3", f37_e3["arms"]), ("E4", f37_e4["online_law_feedback"]["arms"])):
        for an, lst in ad.items():
            for rec in lst:
                dm, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
                d37_p += max(0, len(dm) - 2); d37_np += len(rf) + len(iv) + len(un)
                if tg == "E3":
                    e3_37_dm[(an, rec["seed"])] = dm
                dm2, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
                d37_p += max(0, len(dm2) - 2); d37_np += len(rf2) + len(iv2) + len(un2)
    for arm, snaps in f37_e3["laws"].items():
        for skey in ("p8", "p16"):
            for lr in snaps.get(skey, []):
                te = lr["tool_eids"]; ldb = [e3_37_dm[(arm, lr["seed"])][e] for e in te]
                for lw in lr["t_min_laws"]:
                    st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=d_st, max_depth=d_dp, max_ops=d_op)
                    if st == VerifyStatus.PROVED:
                        l37_p += 1
                    else:
                        l37_np += 1
    vc37 = VerifyCache()
    for an, lst in f37_e4["online_law_feedback"]["arms"].items():
        for rec in lst:
            trs = rec["online_trace_records"]
            if not trs:
                continue
            dm, _, _, _ = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=d_st, max_depth=d_dp, max_ops=d_op)
            senvs = [
                (sn["laws"], len(sn["tool_eids"]), [dm[e] for e in sn["tool_eids"]], expand_dag_to_sk(rec["promoted_dag"], sn["tool_eids"], max_leaves=4096))
                for sn in rec["online_law_snapshots"]
            ]
            for tr in trs:
                lws, nt, ldb, lsk = senvs[tr["snapshot_idx"]]
                st_s, _, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"], lws, nt,
                    lemma_db=ldb, lemma_sk=lsk, max_law_steps=d_st, max_law_depth=d_dp, max_law_ops=d_op, cache=vc37,
                )
                if st_s == VerifyStatus.PROVED:
                    t37_p += 1
                else:
                    t37_np += 1
    f37_all_np = d37_np + l37_np + t37_np
    a38 = e1["fkc038_reaudit"]
    if (d38_p, l38_e2_p, l38_e3_p, l38_np, l38_ks, t38_p) != (
        a38["dag_nodes"]["proved"], a38["e2_p16_laws_proved"], a38["e3_p32_laws_proved"],
        a38["laws_not_proved"], a38["laws_prim_ks_violations"], a38["e4_online_traces"]["proved"],
    ):
        errors.append("E1 live FKC-038 re-audit counts differ from archived e1.json")
    a37 = e1["fkc037_reaudit"]
    if (d37_p, l37_p, t37_p, f37_all_np) != (
        a37["dag_nodes"]["proved"], a37["e3_laws"]["proved"],
        a37["e4_online_traces"]["proved"], a37["all_artifacts_not_proved"],
    ):
        errors.append("E1 live FKC-037 re-audit counts differ from archived e1.json")
    if ipc_p != e1["fkc036_ipc_reaudit"]["ipc_lemmas"]["proved"]:
        errors.append("E1 live FKC-036 IPC count differs from archived e1.json")
    print(f"[verify/E1] OK-pass checks done | fkc38_dag={d38_p} l2={l38_e2_p} l3={l38_e3_p} t4={t38_p} fkc37={d37_p}/{l37_p}/{t37_p} ipc={ipc_p}")

    # 3. E2 full replay: DAGs, panels, 100% P16 laws (FULL + PERS), weak class, direct mult samples, ground-sub, paired stats, LIVE replay on seed 39019
    e2_pp, e2_pb, e2_up, e2_ub, _ = verify_arm_dags_and_panels("E2", e2["arms"], sk_panels, u_hard_typ, u_hard_untyp, errors)
    e2_alloc_sum = e2_eval_sum = e2_law_p = e2_law_np = e2_law_ks = e2_dm_np = e2_gsamp_ref = 0
    e2_dm_cache = {}
    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        amap = {int(r["seed"]): r for r in e2["arms"][aname]}
        for s, rec in amap.items():
            dm, _, _, _ = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=8000, max_depth=512)
            e2_dm_cache[(aname, s)] = (rec["promoted_dag"], dm)
        for mode in ("FULL_REBUILD", "PERSISTENT_PROPAGATED", "NAIVE_NEW_ONLY"):
            for skey, lst in e2["snapshots"][aname][mode].items():
                for sr in lst:
                    s = int(sr["seed"])
                    e2_alloc_sum += abs(int(sr["cost_ledger"]["sk_eval_allocs"]))
                    e2_eval_sum += abs(int(sr["cost_ledger"]["sk_unique_evals_delta"]))
                    mv = sr["tier1_direct_mult_verify"]
                    e2_dm_np += int(mv["REFUTED"] + mv["INVALID_EVIDENCE"] + mv["UNRESOLVED"])
                    e2_gsamp_ref += int(sr["tier1_ground_sample_verify"]["REFUTED"])
                    if "support_stratification" in sr:
                        ss = sr["support_stratification"]
                        s2 = ss.get("all_sup_ge_2", {})
                        s2_tot = sum(int(v) for v in s2.values())
                        if s2_tot != int(sr.get("sup_ge_2_tested", -1)):
                            errors.append(f"E2/{aname}/{mode}/{skey}/s{s}: sup_ge_2_tested mismatch")
                        if s2_tot > 0:
                            exp_f = round(int(s2.get("REFUTED", 0)) / s2_tot, 6)
                            if abs(exp_f - float(sr["sup_ge_2_refuted_frac"])) > 1e-6:
                                errors.append(f"E2/{aname}/{mode}/{skey}/s{s}: sup_ge_2_refuted_frac mismatch")
                        bs_tot = sum(sum(int(v) for v in d.values()) for d in sr["by_source"].values())
                        if bs_tot != int(sr["conjectures_tested"]):
                            errors.append(f"E2/{aname}/{mode}/{skey}/s{s}: by_source sum != conjectures_tested")
                    dag, dm = e2_dm_cache[(aname, s)]
                    te = sr["tool_eids"]
                    ldb = [dm[e] for e in te]
                    for ml, mr in sr.get("tier1_direct_mult_sample", []):
                        stm, _ = verify_open_equiv_db(ml, mr, ldb, max_steps=6000, max_depth=512)
                        if stm != VerifyStatus.PROVED:
                            errors.append(f"E2/{aname}/{mode}/{skey}/s{s}: direct_mult sample not PROVED")
                    if "tier2a_reducing_min" in sr:
                        all_u_sr = sr["tier2a_reducing_min"] + sr["tier2b_balanced_min"]
                        if (
                            len(sr["tier2a_reducing_min"]) != int(sr["tier2a_reducing_min_count"])
                            or len(sr["tier2b_balanced_min"]) != int(sr["tier2b_balanced_min_count"])
                            or len(all_u_sr) != int(sr["universal_min_total"])
                        ):
                            errors.append(f"E2/{aname}/{mode}/s{s}: archived law list len mismatch")
                        nv_live = {str(k): int(v) for k, v in sorted(Counter(d["nvars"] for d in all_u_sr).items())}
                        if nv_live != sr["universal_min_by_nvars"]:
                            errors.append(f"E2/{aname}/{mode}/s{s}: universal_min_by_nvars mismatch")
                        lsk = expand_dag_to_sk(dag, te, max_leaves=4096)
                        all_sk = all(x is not None for x in lsk)
                        wc_cnt = Counter()
                        for lw in all_u_sr:
                            if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                                e2_law_ks += 1
                            stl, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000, max_depth=512)
                            if stl == VerifyStatus.PROVED:
                                e2_law_p += 1
                            else:
                                e2_law_np += 1
                            wc = classify_law_weak_vs_ext(lw["lhs"], lw["rhs"], lsk) if all_sk else "weak_unresolved"
                            if wc != lw["weak_class"]:
                                errors.append(f"E2/{aname}/{mode}/s{s}: weak_class mismatch")
                            wc_cnt[wc] += 1
                        if (wc_cnt["weak_beta"], wc_cnt["extensional_beta_eta"], wc_cnt["weak_unresolved"]) != (
                            sr["universal_min_weak_beta"], sr["universal_min_ext_beta_eta"], sr["universal_min_weak_unresolved"]
                        ):
                            errors.append(f"E2/{aname}/{mode}/s{s}: weak_class aggregate mismatch")

    # Verify cumulative metrics arithmetic from raw snapshots
    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        snaps_m = e2["snapshots"][aname]
        for si, cm in enumerate(e2["cumulative_metrics"][aname]):
            f_ops = sum(int(snaps_m["FULL_REBUILD"][f"p{p}"][si]["cost_ledger"]["verifier_db_ops_total"]) for p in (4, 8, 12, 16))
            p_ops = sum(int(snaps_m["PERSISTENT_PROPAGATED"][f"p{p}"][si]["cost_ledger"]["verifier_db_ops_total"]) for p in (4, 8, 12, 16))
            if f_ops != cm["full_db_ops_cum"] or p_ops != cm["pers_db_ops_cum"]:
                errors.append(f"E2/{aname}/s{cm['seed']}: cumulative db_ops arithmetic mismatch")
            retro_c = sum(int(snaps_m["PERSISTENT_PROPAGATED"][f"p{p}"][si]["tier1_provenance"]["retroactive_old_experience"]) for p in (8, 12, 16))
            if retro_c != cm["cum_retro_old_only_p8_p12_p16"]:
                errors.append(f"E2/{aname}/s{cm['seed']}: cum_retro arithmetic mismatch")

    e2_gs_p = e2_gs_r = e2_gs_de = 0
    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        for mode in ("FULL_REBUILD", "PERSISTENT_PROPAGATED"):
            smap = {int(r["seed"]): r for r in e2["snapshots"][aname][mode]["p16"]}
            for ga in e2["ground_sub_audits_p16"][aname][mode]:
                s = int(ga["seed"])
                sr = smap[s]
                all_u = sr["tier2a_reducing_min"] + sr["tier2b_balanced_min"]
                gp, gr, _, _, dri, dun = replay_ground_sub(f"E2/{aname}/{mode}/s{s}", ga, all_u, sr["tool_eids"], errors)
                e2_gs_p += gp; e2_gs_r += gr; e2_gs_de += dri + dun

    scm = e2["cumulative_metrics"]["SURVIVAL_RETAIN"]
    _, e2_p_ops = check_paired("E2/ops", e2["paired_stats"]["surv_full_minus_pers_db_ops"], [x["full_db_ops_cum"] for x in scm], [x["pers_db_ops_cum"] for x in scm], errors)
    _, e2_p_wall = check_paired("E2/wall", e2["paired_stats"]["surv_full_minus_pers_wall"], [x["full_wall_cum"] for x in scm], [x["pers_wall_cum"] for x in scm], errors)
    _, e2_p_miss = check_paired("E2/miss_t1", e2["paired_stats"]["surv_p16_pers_minus_naive_active_tier1"], [x["p16_pers_active_tier1"] for x in scm], [x["p16_naive_active_tier1"] for x in scm], errors)

    # LIVE replay of seed 39019 SURVIVAL_RETAIN Tier 1 exact parity + PersistentEndoState JSON round-trip (m-B!)
    rc2 = reg_e2["run_config"]
    ec2 = reg_e2["extraction_config"]
    alloc_2 = int(rc2["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(rc2["allocs_per_period"] * scale)))
    stall_2 = int(rc2["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(rc2["max_consec_cached_eps"] * scale)))
    c_live2 = ProtoMindCore(CoreConfig(
        seed=int(reg_e2["persistent_state_checkpoint_parity"]["seed"]),
        periods=int(rc2["periods"]), horizon=int(rc2["horizon"]),
        allocs_per_period=alloc_2, max_consec_cached_eps=stall_2,
        policy_mode="survival", policy_retain=True,
        policy_retain_decay=float(rc2["policy_retain_decay"]),
        policy_prune_threshold=float(rc2["policy_prune_threshold"]),
        flush_final_batch=bool(rc2["flush_final_batch"]),
        expand=True, extract_mode="compact_rel",
        tool_add_schedule=_scale_sched(rc2["tool_add_schedule"], scale),
        limits=dict(limits),
    ))
    ps_live = PersistentEndoState(
        max_tree_leaves=int(ec2["max_tree_leaves"]), max_pat_size=int(ec2["max_pat_size"]),
        min_shared_support=int(ec2["min_shared_support"]), min_erase_support=int(ec2["min_erase_support"]),
        lgg_bucket_cap=int(ec2["lgg_bucket_cap"]), min_lgg_support=int(ec2["min_lgg_support"]),
        max_lift_vars=int(ec2["max_lift_vars"]), verify_max_steps=int(ec2["verify_max_steps"]),
        verify_max_depth=int(ec2["verify_max_depth"]), verify_max_ops=int(ec2["verify_max_ops"]),
        subsumption_max_steps=int(ec2["subsumption_max_steps"]), propagate_old_edges=True,
    )
    arch_p_rec = [r for r in e2["tier1_parity"]["SURVIVAL_RETAIN"] if int(r["seed"]) == 39019][0]["snapshots"]
    arch_rt_snaps = e2["persistent_state_checkpoint_parity"]["snapshots"]
    live_rt_ok = True
    for p in range(1, int(rc2["periods"]) + 1):
        c_live2.step_period()
        if p in (4, 8, 12, 16):
            ps_live.update(c_live2, verify_direct_mult_all=True, verify_ground_sample_count=0, classify_weak=True)
            t1_sha = sha256_json([[l, r] for l, r in ps_live.active_tier1_sorted()])
            st_sha = sha256_json(strip_clocks(ps_live.to_dict()))
            if t1_sha != arch_p_rec[f"p{p}"]["full_sha256"] or t1_sha != arch_p_rec[f"p{p}"]["pers_sha256"]:
                errors.append(f"E2 live replay s39019 p{p}: Tier 1 SHA mismatch")
                live_rt_ok = False
            if st_sha != arch_rt_snaps[f"p{p}"]["state_sha256"]:
                errors.append(f"E2 live replay s39019 p{p}: PersistentEndoState SHA mismatch")
                live_rt_ok = False
            if p in (4, 8, 12):
                raw = dumps_strict_json(ps_live.to_dict(), separators=(",", ":"))
                ps_live = PersistentEndoState.from_dict(parse_strict_json(raw))
    print(f"[verify/E2] laws_proved={e2_law_p} bad={e2_law_np} gs={e2_gs_p} live_rt={live_rt_ok}")

    # 4. E3a full replay: 100% K2 laws, ground-sub, 100% explanation RewriteTrace proofs via VerifyCache
    e3a = e3["e3a_knowledge_from_knowledge"]
    k2_alloc = k2_eval = k2_p = k2_np = k2_ks = k2_cp_ref = k2_gs_p = k2_gs_r = k2_gs_de = 0
    expl_tr_p = expl_tr_bad = 0
    vc_expl = VerifyCache()
    for aname in ("SURVIVAL_RETAIN", "UNIFORM"):
        bmap = {int(r["seed"]): r for r in e2["snapshots"][aname]["FULL_REBUILD"]["p16"]}
        kmap = {int(r["seed"]): r for r in e3a["k2_results"][aname]}
        for s, kr in kmap.items():
            if s in EXCLUDED_SEEDS:
                errors.append(f"E3a/{aname}: excluded seed {s}")
            k2_alloc += abs(int(kr["cost_ledger"]["sk_eval_allocs"]))
            k2_eval += abs(int(kr["cost_ledger"]["sk_unique_evals_delta"]))
            k2_cp_ref += int(kr["by_operator"]["crit_pair"]["REFUTED"])
            dag, dm = e2_dm_cache[(aname, s)]
            te = kr["tool_eids"]
            ldb = [dm[e] for e in te]
            lsk = expand_dag_to_sk(dag, te, max_leaves=4096)
            all_sk = all(x is not None for x in lsk)
            k2_all_sr = kr["k2a_min_new"] + kr["k2b_min_new"]
            if (
                len(kr["k2a_min_new"]) != int(kr["k2a_min_new_count"])
                or len(kr["k2b_min_new"]) != int(kr["k2b_min_new_count"])
                or len(k2_all_sr) != int(kr["k2_min_new_total"])
                or sum(1 for d in k2_all_sr if d["nvars"] >= 2) != int(kr["k2_min_new_multivar"])
            ):
                errors.append(f"E3a/{aname}/s{s}: K2 law count or multivar mismatch")
            for lw in k2_all_sr:
                if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                    k2_ks += 1
                stl, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000, max_depth=512)
                if stl == VerifyStatus.PROVED:
                    k2_p += 1
                else:
                    k2_np += 1
                wc = classify_law_weak_vs_ext(lw["lhs"], lw["rhs"], lsk) if all_sk else "weak_unresolved"
                if wc != lw["weak_class"]:
                    errors.append(f"E3a/{aname}/s{s}: K2 weak_class mismatch")
        for ga in e3a["ground_sub_audits_k2"][aname]:
            s = int(ga["seed"])
            kr = kmap[s]
            gp, gr, _, _, dri, dun = replay_ground_sub(f"E3a/{aname}/s{s}", ga, kr["k2a_min_new"] + kr["k2b_min_new"], kr["tool_eids"], errors)
            k2_gs_p += gp; k2_gs_r += gr; k2_gs_de += dri + dun
        for ex in e3a["deductive_explanation"][aname]:
            s = int(ex["seed"])
            br = bmap[s]; kr = kmap[s]
            dag, dm = e2_dm_cache[(aname, s)]
            te = br["tool_eids"]
            ldb = [dm[e] for e in te]
            lsk = expand_dag_to_sk(dag, te, max_leaves=4096)
            rsets = {
                "R_T2a": br["tier2a_reducing_min"],
                "R_T2ab": br["tier2a_reducing_min"] + br["tier2b_balanced_min"],
                "R_T2ab_K2": br["tier2a_reducing_min"] + kr["k2a_min_new"] + br["tier2b_balanced_min"] + kr["k2b_min_new"],
            }
            for rname, rules in rsets.items():
                rrec = ex["rule_sets"][rname]
                proofs = rrec["proofs"]
                if len(proofs) != int(rrec["explained_count"]):
                    errors.append(f"E3a/expl/{aname}/s{s}/{rname}: proof count mismatch")
                for prf in proofs:
                    stl, _, _ = verify_rewrite_trace(prf["lhs"], prf["common"], prf["trace_l"], rules, len(te), lemma_db=ldb, lemma_sk=lsk, max_law_depth=512, cache=vc_expl)
                    str_, _, _ = verify_rewrite_trace(prf["rhs"], prf["common"], prf["trace_r"], rules, len(te), lemma_db=ldb, lemma_sk=lsk, max_law_depth=512, cache=vc_expl)
                    if stl == VerifyStatus.PROVED and str_ == VerifyStatus.PROVED:
                        expl_tr_p += 1
                    else:
                        expl_tr_bad += 1
                        errors.append(f"E3a/expl/{aname}/s{s}/{rname}: trace not PROVED")

    sk2 = e3a["k2_results"]["SURVIVAL_RETAIN"]
    uk2 = e3a["k2_results"]["UNIFORM"]
    sex = e3a["deductive_explanation"]["SURVIVAL_RETAIN"]
    mv_gain_d, mv_gain_p = check_paired("E3a/mv_gain", e3a["paired_stats"]["surv_k2_multivar_gain"], [x["combined_min_multivar"] for x in sk2], [x["base_min_multivar"] for x in sk2], errors)
    mv_su_d, mv_su_p = check_paired("E3a/mv_su", e3a["paired_stats"]["surv_minus_unif_enriched_multivar"], [x["combined_min_multivar"] for x in sk2], [x["combined_min_multivar"] for x in uk2], errors)
    ex_d, ex_p = check_paired("E3a/expl", e3a["paired_stats"]["surv_explained_t2ab_k2_minus_t2a"], [x["rule_sets"]["R_T2ab_K2"]["explained_count"] for x in sex], [x["rule_sets"]["R_T2a"]["explained_count"] for x in sex], errors)
    print(f"[verify/E3a] k2_proved={k2_p} bad={k2_np} expl_proofs={expl_tr_p} bad={expl_tr_bad}")

    # 5. E3b full replay: DAGs, panels, 100% online RewriteTraces + bank NF via VerifyCache
    e3b = e3["e3b_online_incremental_feedback"]
    verify_arm_dags_and_panels("E3b", e3b["arms"], sk_panels, u_hard_typ, u_hard_untyp, errors)
    vc_on = VerifyCache()
    on_p = on_np = on_bn_mis = on_ks = 0
    for aname, lst in e3b["arms"].items():
        for rec in lst:
            s = int(rec["seed"])
            trs = rec["online_trace_records"]
            if not trs:
                continue
            dm, rf, iv, un = verify_sk_dag_nodes(rec["trace_bank_dag"], max_steps=8000, max_depth=512)
            if rf or iv or un:
                errors.append(f"E3b/{aname}/s{s}: trace_bank_dag error")
            senvs = []
            for snap in rec["online_law_snapshots"]:
                te = snap["tool_eids"]
                for lw in snap["laws"]:
                    if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                        on_ks += 1
                senvs.append((snap["laws"], len(te), [dm[e] for e in te], expand_dag_to_sk(rec["promoted_dag"], te, max_leaves=4096)))
            for tr in trs:
                lws, nt, ldb, lsk = senvs[tr["snapshot_idx"]]
                st_s, _, _ = verify_rewrite_trace(tr["orig"], tr["rewritten"], tr["trace"], lws, nt, lemma_db=ldb, lemma_sk=lsk, max_law_depth=512, cache=vc_on)
                if st_s == VerifyStatus.PROVED:
                    on_p += 1
                else:
                    on_np += 1
                fi, ai, re_ = int(tr["fi"]), int(tr["ai"]), int(tr["resolved_eid"])
                if fi in dm and ai in dm and re_ in dm:
                    stb, nfb = db_normalize(("a", dm[fi], dm[ai]), max_steps=6000, max_depth=512, max_ops=500000)
                    if stb == VerifyStatus.PROVED and nfb != dm[re_]:
                        on_bn_mis += 1
    if on_np or on_bn_mis or on_ks:
        errors.append(f"E3b online trace failures: np={on_np} bn_mis={on_bn_mis} ks={on_ks}")

    oc3 = reg_e3["e3b_online_incremental_feedback_config"]
    max_gap = 0
    for si, s in enumerate(reg_e3["seeds"]):
        tots = [e3b["arms"][a["name"]][si]["final"]["total_allocs"] for a in oc3["arms"]]
        gap = max(tots) - min(tots)
        max_gap = max(max_gap, gap)
        if gap != int(e3b["total_budget_gaps"][str(s)]):
            errors.append(f"E3b/s{s}: budget gap mismatch")
    fi_ops_d, fi_ops_p = check_paired(
        "E3b/ops", e3b["paired_stats"]["full_minus_incr_theory_db_ops"],
        [r["final"]["endo_verifier_db_ops"] for r in e3b["arms"]["FULL_ENDO_LAW_FB"]],
        [r["final"]["endo_verifier_db_ops"] for r in e3b["arms"]["INCR_ENDO_LAW_FB"]],
        errors,
    )
    _, fi_wall_p = check_paired(
        "E3b/wall", e3b["paired_stats"]["full_minus_incr_theory_wall"],
        [r["final"]["theory_wall_sec"] for r in e3b["arms"]["FULL_ENDO_LAW_FB"]],
        [r["final"]["theory_wall_sec"] for r in e3b["arms"]["INCR_ENDO_LAW_FB"]],
        errors,
    )
    print(f"[verify/E3b] online_traces_proved={on_p} bad={on_np} bn_mis={on_bn_mis} max_gap={max_gap}")

    # 6. E4 full replay: DAGs, panels, Jaccard, P64 endo + K2 laws, ground-sub, paired stats, live checkpoint parity
    ec4 = reg_e4["extended_config"]
    vb4 = ec4["verification_budget"]
    e4_pp, e4_pb, e4_up, e4_ub, e4_b7 = verify_arm_dags_and_panels(
        "E4", e4["arms"], sk_panels, u_hard_typ, u_hard_untyp, errors,
        max_steps=int(vb4["dag_max_steps"]), max_depth=int(vb4["dag_max_depth"]), max_ops=int(vb4["dag_max_ops"]),
    )
    e4_dang = sum(int(r["final"]["dangling_or_cyclic_errors"]) for lst in e4["arms"].values() for r in lst)
    max_spr = 0
    arm_names4 = [a["name"] for a in reg_e4["arms"]]
    for si, s in enumerate(reg_e4["seeds"]):
        eas = [e4["arms"][an][si]["final"]["exec_allocs"] for an in arm_names4]
        sp = max(eas) - min(eas)
        max_spr = max(max_spr, sp)
        if sp != int(e4["per_seed_alloc_spread"][str(s)]):
            errors.append(f"E4/s{s}: alloc_spread mismatch")
        sa, sb = e4_b7[int(s)]["FIXED36_H9_SURV"], e4_b7[int(s)]["NO_REUSE_H21"]
        jl = round(len(sa & sb) / len(sa | sb), 6) if (sa or sb) else 1.0
        ja = e4["jaccard_beyond_sk7_p64"]["per_seed"][str(s)]["FIXED36_H9_SURV__vs__NO_REUSE_H21"]
        if abs(jl - ja) > 1e-6:
            errors.append(f"E4/s{s}: Jaccard mismatch live={jl} arch={ja}")

    p64_lp = p64_lnp = p64_lks = p64_k2p = p64_k2np = 0
    p64_gs_p = p64_gs_r = p64_gs_ri = p64_gs_unr = 0
    for aname in ("FIXED36_H9_SURV", "CONT68_H9_SURV"):
        amap = {int(r["seed"]): r for r in e4["arms"][aname]}
        gmap = {int(g["seed"]): g for g in e4["ground_sub_audits_p64"][aname]}
        kmap = {int(k["seed"]): k for k in e4["k2_p64_laws"][aname]}
        for lr in e4["endogenous_p64_laws"][aname]:
            s = int(lr["seed"])
            dm, _, _, _ = verify_sk_dag_nodes(
                amap[s]["promoted_dag"],
                max_steps=int(vb4["dag_max_steps"]), max_depth=int(vb4["dag_max_depth"]), max_ops=int(vb4["dag_max_ops"]),
            )
            te = lr["tool_eids"]
            ldb = [dm[e] for e in te]
            all_u = lr["tier2a_reducing_min"] + lr["tier2b_balanced_min"]
            for lw in all_u:
                if pat_has_primitive_ks(lw["lhs"], te) or pat_has_primitive_ks(lw["rhs"], te):
                    p64_lks += 1
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=int(vb4["law_max_steps"]), max_depth=int(vb4["law_max_depth"]), max_ops=int(vb4["dag_max_ops"]))
                if st == VerifyStatus.PROVED:
                    p64_lp += 1
                else:
                    p64_lnp += 1
            gp, gr, _, _, dri, dun = replay_ground_sub(f"E4/{aname}/s{s}", gmap[s], all_u, te, errors)
            p64_gs_p += gp; p64_gs_r += gr; p64_gs_ri += dri; p64_gs_unr += dun
            if s in kmap:
                for lw in kmap[s]["k2a_min_new"] + kmap[s]["k2b_min_new"]:
                    st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=int(vb4["law_max_steps"]), max_depth=int(vb4["law_max_depth"]), max_ops=int(vb4["dag_max_ops"]))
                    if st == VerifyStatus.PROVED:
                        p64_k2p += 1
                    else:
                        p64_k2np += 1
    if p64_k2np:
        errors.append(f"E4 P64 K2 laws not proved: {p64_k2np}")

    def vf(an, fld):
        return [r["final"][fld] for r in e4["arms"][an]]

    b7_d, b7_p = check_paired("E4/b7", e4["paired_stats"]["fixed36_p64_vs_p32_beyond_sk7"], vf("FIXED36_H9_SURV", "beyond_sk7"), vf("FIXED36_H9_SURV", "p32_beyond_sk7"), errors)
    uh_d, uh_p = check_paired("E4/uh_32_64", e4["paired_stats"]["fixed36_p64_vs_p32_u_hard"], vf("FIXED36_H9_SURV", "u_hard"), vf("FIXED36_H9_SURV", "p32_u_hard"), errors)
    fu_d, fu_p = check_paired("E4/f36_unif", e4["paired_stats"]["fixed36_vs_unif_p64_u_hard"], vf("FIXED36_H9_SURV", "u_hard"), vf("FIXED36_H9_UNIF", "u_hard"), errors)
    fn_d, fn_p = check_paired("E4/f36_nr", e4["paired_stats"]["fixed36_vs_no_reuse_p64_u_hard"], vf("FIXED36_H9_SURV", "u_hard"), vf("NO_REUSE_H21", "u_hard"), errors)

    # Live 4-split checkpoint parity replay on seed 39019 (3 modes)
    cp_cfg = reg_e4["checkpoint_continuation_parity"]
    cp_exact_live = 0
    if not args.skip_live_e4_ckpt:
        alloc_4 = int(ec4["allocs_per_period"]) if scale >= 1.0 else max(4800, int(round(ec4["allocs_per_period"] * scale)))
        stall_4 = int(ec4["max_consec_cached_eps"]) if scale >= 1.0 else max(500, int(round(ec4["max_consec_cached_eps"] * scale)))
        arm_map4 = {a["name"]: a for a in reg_e4["arms"]}
        splits4 = set(int(x) for x in ec4["checkpoint_splits_after_periods"])
        for aname in cp_cfg["arms_checked"]:
            arm = arm_map4[aname]
            sched = _scale_sched(ec4["tool_schedule_fixed36"] if arm["schedule"] == "fixed36" else ec4["tool_schedule_cont68"], scale)
            c_res = ProtoMindCore(CoreConfig(
                seed=int(cp_cfg["seed"]), periods=int(ec4["periods"]), horizon=int(arm["horizon"]),
                allocs_per_period=alloc_4, max_consec_cached_eps=stall_4,
                policy_mode=arm["policy_mode"], policy_retain=bool(arm["policy_retain"]),
                policy_retain_decay=float(ec4["policy_retain_decay"]),
                policy_prune_threshold=float(ec4["policy_prune_threshold"]),
                flush_final_batch=bool(ec4["flush_final_batch"]),
                expand=bool(arm["expand"]), extract_mode=arm["extract_mode"],
                tool_add_schedule=sched, limits=dict(limits),
            ))
            for p in range(1, int(ec4["periods"]) + 1):
                c_res.step_period()
                if p in splits4:
                    raw = dumps_strict_json(c_res.checkpoint(), separators=(",", ":"))
                    c_res = ProtoMindCore.from_checkpoint(parse_strict_json(raw))
            d_live = sha256_json(strip_clocks(c_res.checkpoint()))
            p_live = c_res.policy_state_digest()
            arch_cp = e4["checkpoint_continuation_parity"][aname]
            ok_cp = (
                d_live == arch_cp["uninterrupted_ckpt_sha256"]
                and d_live == arch_cp["resumed_ckpt_sha256"]
                and p_live == arch_cp["uninterrupted_policy_digest"]
                and p_live == arch_cp["resumed_policy_digest"]
            )
            if ok_cp:
                cp_exact_live += 1
            else:
                errors.append(f"E4 live checkpoint parity mismatch on {aname}")
    else:
        cp_exact_live = sum(1 for v in e4["checkpoint_continuation_parity"].values() if v["exact_parity"])
    print(f"[verify/E4] p64_endo={p64_lp} bad={p64_lnp} k2={p64_k2p} gs={p64_gs_p} ckpt_live={cp_exact_live}/3")

    # 7. Standalone inline recomputation of ALL 11 verdicts (m-B: zero call to fkc039.run!)
    cbr = reg_e1["control_battery"]
    hr = reg_e1["historical_separate_reaudit"]
    a2, a3, a4 = float(reg_e2["alpha"]), float(reg_e3["alpha"]), float(reg_e4["alpha"])

    def _v(conds):
        return "SUPPORTED" if all(conds) else "NOT_SUPPORTED"

    sr_m = sum(1 for k, ev in cbr["semantic_refuted_controls"].items() if live_cb["semantic_refuted"].get(k) == ev)
    ie_m = sum(1 for k, ev in cbr["invalid_evidence_controls"].items() if live_cb["invalid_evidence"].get(k) == ev)
    vs_m = sum(1 for k, ev in cbr["valid_soundness_controls"].items() if live_cb["valid_soundness"].get(k) == ev)
    db_u = sum(1 for k in cbr["divergence_boundary_via_open_equiv_must_be_unresolved"] if live_cb["divergence_boundary"].get(k, {}).get("status") == "UNRESOLVED")
    dr_m = sum(
        1 for k in cbr["diverging_context_rewrites_must_be_nf_unresolved_and_indep_struct_proved_weak"]
        if live_cb["diverging_context_rewrites"].get(k, {}).get("nf_status") == "UNRESOLVED"
        and live_cb["diverging_context_rewrites"].get(k, {}).get("structural_status") == "PROVED"
        and live_cb["diverging_context_rewrites"].get(k, {}).get("structural_reason") == "proved_structural_weak"
    )
    surv_par = sum(1 for r in e2["tier1_parity"]["SURVIVAL_RETAIN"] for sv in r["snapshots"].values() if sv["exact_parity"])
    unif_par = sum(1 for r in e2["tier1_parity"]["UNIFORM"] for sv in r["snapshots"].values() if sv["exact_parity"])

    recomputed = {
        "H1a": _v([
            len(fkc_viols) == 0, len(ver_bad) == 0, lazy_ok,
            live_eq["total_mismatches"] == 0,
            sr_m == 4 and len(live_cb["semantic_refuted"]) == 4,
            ie_m == 18 and len(live_cb["invalid_evidence"]) == 18,
            vs_m == 3 and len(live_cb["valid_soundness"]) == 3,
            db_u == 5 and len(live_cb["divergence_boundary"]) == 5,
            dr_m == 2 and len(live_cb["diverging_context_rewrites"]) == 2,
            m7_fails == 0, ma_ok, d2_ok,
        ]),
        "H1b": _v([
            sha38_ok,
            d38_p == int(hr["fkc038_expected_dag_nodes"]), d38_np == 0,
            l38_e2_p == int(hr["fkc038_expected_e2_p16_laws"]),
            l38_e3_p == int(hr["fkc038_expected_e3_p32_laws"]),
            l38_np == 0, l38_ks == 0,
            t38_p == int(hr["fkc038_expected_e4_traces"]), t38_np == 0,
            sha37_ok, f37_all_np == 0,
            sha36_ok, ipc_p == int(hr["fkc036_expected_ipc_lemmas"]), ipc_np == 0,
        ]),
        "H2a": _v([
            e2_alloc_sum == 0, e2_eval_sum == 0,
            surv_par == 28, unif_par == 28,
            e2_law_np == 0, e2_law_ks == 0,
            e2_dm_np == 0, e2_gsamp_ref == 0,
            e2_gs_de == 0, e2_gs_r == 0,
            live_rt_ok and bool(e2["persistent_state_checkpoint_parity"]["exact_parity"]),
        ]),
        "H2b": _v([
            sum(1 for x in scm if x["db_ops_saved_ratio"] >= 0.30) >= 7,
            e2_p_ops <= a2,
            sum(1 for x in scm if x["wall_saved_ratio"] >= 0.25) >= 6,
            e2_p_wall <= a2,
            sum(1 for x in scm if x["p16_pers_over_full_law_ratio"] >= 0.85) >= 7,
        ]),
        "H2c": _v([
            sum(1 for x in scm if x["cum_retro_old_only_p8_p12_p16"] >= 500) >= 7,
            sum(1 for x in scm if x["p12_to_p16_fixed_tool_retro"] >= 50) >= 7,
            sum(1 for x in scm if x["p16_pers_minus_naive_tier1"] >= 100) >= 7,
            e2_p_miss <= a2,
        ]),
        "H3a": _v([
            k2_alloc == 0, k2_eval == 0,
            sum(1 for r in sk2 if r["k2_min_new_total"] >= 30) >= 7,
            k2_np == 0, k2_ks == 0, k2_cp_ref == 0, k2_gs_de == 0, k2_gs_r == 0,
        ]),
        "H3b": _v([
            sum(1 for d in mv_gain_d if d >= 5) >= 6, mv_gain_p <= a3,
            sum(1 for d in mv_su_d if d >= 1) >= 6, mv_su_p <= a3,
        ]),
        "H3c": _v([
            sum(1 for d in ex_d if d >= 1) >= 6, ex_p <= a3, expl_tr_bad == 0,
        ]),
        "H3d": _v([
            sum(abs(int(r["final"]["theory_allocs"])) for r in e3b["arms"]["INCR_ENDO_LAW_FB"]) == 0,
            sum(1 for r in e3b["arms"]["INCR_ENDO_LAW_FB"] if r["final"]["online_law_evals_saved"] >= 100) >= 6,
            sum(1 for d in fi_ops_d if d >= 1) >= 7, fi_ops_p <= a3, fi_wall_p <= a3,
            all(int(r["final"]["batch_verifier_db_ops"]) > 0 for r in e3b["arms"]["BATCH_LAW_FB_TOTAL_MATCHED"]),
            on_np == 0, on_bn_mis == 0, on_ks == 0,
            max_gap <= int(oc3["budget_parity_tolerance"]),
        ]),
        "H4a": _v([
            cp_exact_live == 3, e4_pb == 0, e4_ub == 0, e4_dang == 0,
            max_spr <= int(ec4["alloc_parity_tolerance"]),
            p64_lnp == 0, p64_lks == 0,
            p64_gs_ri == 0, p64_gs_unr == 0, p64_gs_r == 0,
            sum(1 for d in b7_d if d >= 3000) >= 7, b7_p <= a4,
            sum(1 for s in reg_e4["seeds"] if e4["jaccard_beyond_sk7_p64"]["per_seed"][str(s)]["FIXED36_H9_SURV__vs__NO_REUSE_H21"] < 0.15) >= 7,
            sum(1 for d in fu_d if d >= 6) >= 6, fu_p <= a4,
            sum(1 for d in fn_d if d >= 4) >= 6, fn_p <= a4,
        ]),
        "H4b": _v([
            sum(1 for d in uh_d if d >= 3) >= 6, uh_p <= a4,
        ]),
    }

    for hid, rv in recomputed.items():
        av = verdicts_arch["hypotheses"][hid]["verdict"]
        if rv != av:
            errors.append(f"Verdict mismatch for {hid}: live={rv} arch={av}")

    dt = time.perf_counter() - t0
    n_sup = sum(1 for v in recomputed.values() if v == "SUPPORTED")
    print(f"\n[FKC-039 VERIFY] archive={zp} sha256={z_sha} scale={scale} wall={dt:.1f}s")
    print(f"Recomputed verdicts ({n_sup}/11 SUPPORTED): " + ", ".join(f"{k}={v}" for k, v in recomputed.items()))
    if errors:
        print(f"STATUS: FAIL ({len(errors)} error(s))")
        for e in errors[:40]:
            print("  ERROR:", e)
        sys.exit(1)
    print("STATUS: PASS (0 errors)")


if __name__ == "__main__":
    main()
