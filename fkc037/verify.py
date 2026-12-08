"""Independent verifier for FKC-037 packaged results (zero imports from fkc037.run).

Checks:
  1. Lazy-import isolation (m6): importing `protomind_core.verifier` does not load
     `protomind_core.core` or `protomind_core.sk_engine`.
  2. Static AST isolation: zero `fkc*` imports in `protomind_core/*.py`; stdlib-only
     imports with zero relative imports in `protomind_core/verifier.py`.
  3. Locked registry hashes (`REGISTRATION_SHA256SUMS`) and packaged result hashes
     (`SHA256SUMS`), plus `summary.json` code SHA-256 parity and clean-tree gate
     for full `scale == 1.0` confirmatory runs.
  4. Strict JSON parsing (duplicate-key & NaN/Infinity rejection) on `summary.json`
     and `e1.json`..`e4.json` inside `run.zip`.
  5. Live 4-valued verifier control battery (3 REFUTED, 10 INVALID_EVIDENCE,
     2 divergence UNRESOLVED, 2 diverging rewrites NF-UNRESOLVED + weak PROVED)
     and live read-only re-audit of frozen `fkc036/results/run.zip` (SHA-256 intact).
  6. Independent panel reconstruction (`fkc034.sk_core.build_panels` +
     `fkc035.ipc_stack.hm_infer_canon_key`) and exact recomputation of every
     `u_hard`, `u_hard_typable`, `u_hard_untypable`, `u5_a3`, `u_core`, `u_ext`,
     `beyond_sk7`, and `bank_size` count across all E2, E3, E4 arms & seeds from
     archived `bank_keys` (FKC-036 m5 fix).
  7. 100% independent 4-valued verification of every archived `promoted_dag` and
     `u_hard_dag` (plus exact membership/canonical-key parity with `bank_keys`).
  8. 100% independent verification of E3 P8 & P16 strict `d x d` `t_min_laws`
     (zero K/S atoms, `verify_open_equiv_db == PROVED`, independent weak-vs-ext
     classification counts via `classify_law_weak_vs_ext`).
  9. 100% independent verification of E4 online short-circuit `RewriteTrace`
     records via `verify_rewrite_trace(..., lemma_db, lemma_sk)` and
     `verify_open_equiv_db` (0 REFUTED / 0 INVALID_EVIDENCE).
 10. Independent exact one-sided Wilcoxon signed-rank recomputation, Jaccard
     overlap recomputation, E4 ROI recomputation, and all 8 hypothesis verdicts
     (`H1a`, `H1b`, `H2a`, `H2b`, `H2c`, `H3a`, `H4a`, `H4b`) directly from locked
     registry JSONs.
 11. Optional `--replay`: re-executes `python -B -m fkc037.run --scale <scale>` in
     a temporary directory and asserts clock-stripped byte-identical parity on
     `summary.json` and `e1.json`..`e4.json`.
"""

import argparse
import ast
from collections import Counter
import hashlib
import math
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile

# Step 1: Lazy-import isolation check MUST run before touching core/sk_engine.
from protomind_core import verifier as V

_LAZY_CORE_LOADED = "protomind_core.core" in sys.modules
_LAZY_ENGINE_LOADED = "protomind_core.sk_engine" in sys.modules

VerifyStatus = V.VerifyStatus
classify_law_weak_vs_ext = V.classify_law_weak_vs_ext
dumps_strict_json = V.dumps_strict_json
expand_dag_to_sk = V.expand_dag_to_sk
parse_strict_json = V.parse_strict_json
pat_has_primitive_ks = V.pat_has_primitive_ks
run_control_battery = V.run_control_battery
verify_ipc_lemma_library = V.verify_ipc_lemma_library
verify_open_equiv_db = V.verify_open_equiv_db
verify_rewrite_trace = V.verify_rewrite_trace
verify_sk_dag_nodes = V.verify_sk_dag_nodes

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FKC_DIR = REPO_ROOT / "fkc037"
REG_DIR = FKC_DIR / "registry"
CORE_DIR = REPO_ROOT / "protomind_core"

REGISTRY_FILES = [
    "E1_VERIFIER_V1_1_AND_REAUDIT.json",
    "E2_LEARNING_PRINCIPLE_DECOMPOSITION.json",
    "E3_EXTENDED_STANDALONE_EXPANSION.json",
    "E4_LAW_FEEDBACK_AND_SECONDARY_TRANSFER.json",
]

CLOCK_KEYS = {
    "wall_sec",
    "policy_wall_sec",
    "verify_wall_sec",
    "theory_wall_sec",
    "rewrite_wall_sec",
    "total_wall_sec",
    "clocks_sec",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def parse_sha256sums(path):
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 1)
        if len(parts) != 2:
            raise AssertionError(f"Malformed SHA256SUMS line in {path}: {ln!r}")
        out[parts[1].strip()] = parts[0].strip().lower()
    return out


def strip_clocks(obj):
    if isinstance(obj, dict):
        return {k: strip_clocks(v) for k, v in obj.items() if k not in CLOCK_KEYS}
    if isinstance(obj, list):
        return [strip_clocks(v) for v in obj]
    return obj


def _key_from_json(raw):
    arity, body = raw
    def conv(node):
        if isinstance(node, int):
            return node
        if isinstance(node, list) and len(node) == 3 and node[0] == "L":
            return ("L", int(node[1]), conv(node[2]))
        if isinstance(node, list) and len(node) == 2:
            return (conv(node[0]), conv(node[1]))
        raise AssertionError(f"Malformed canonical key node: {node!r}")
    return (int(arity), conv(body))


def exact_wilcoxon_onesided_gt(diffs):
    """Independent exact one-sided Wilcoxon signed-rank p-value (zeros dropped, avg ties)."""
    nz = [float(d) for d in diffs if d != 0]
    m = len(nz)
    if m == 0:
        return 1.0
    # Average ranks using doubled integer ranks (2 * rank is always an integer)
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks2 = [0] * m
    i = 0
    while i < m:
        j = i
        val = abs(indexed[i][1])
        while j + 1 < m and abs(indexed[j + 1][1]) == val:
            j += 1
        # 1-based positions (i+1)..(j+1); sum of two endpoints equals 2 * avg_rank
        r2 = (i + 1) + (j + 1)
        for k in range(i, j + 1):
            ranks2[indexed[k][0]] = r2
        i = j + 1
    w_obs2 = sum(r2 for d, r2 in zip(nz, ranks2) if d > 0)
    # Exact DP distribution over doubled positive rank sum
    dist = {0: 1}
    for r2 in ranks2:
        nxt = dict(dist)
        for s, cnt in dist.items():
            nxt[s + r2] = nxt.get(s + r2, 0) + cnt
        dist = nxt
    ge = sum(cnt for s, cnt in dist.items() if s >= w_obs2)
    return ge / (1 << m)


def check_paired_stat(name, archived, xs, ys, errors):
    diffs = [a - b for a, b in zip(xs, ys)]
    if archived["diffs"] != diffs:
        errors.append(f"{name}: diffs mismatch archived={archived['diffs']} indep={diffs}")
        return
    med = statistics.median(diffs)
    mean_r = round(statistics.mean(diffs), 4)
    p = exact_wilcoxon_onesided_gt(diffs)
    if abs(archived["median_diff"] - med) > 1e-12:
        errors.append(f"{name}: median_diff mismatch {archived['median_diff']} vs {med}")
    if abs(archived["mean_diff"] - mean_r) > 1e-12:
        errors.append(f"{name}: mean_diff mismatch {archived['mean_diff']} vs {mean_r}")
    if archived["n_gt_0"] != sum(1 for d in diffs if d > 0):
        errors.append(f"{name}: n_gt_0 mismatch")
    if archived["n_ge_0"] != sum(1 for d in diffs if d >= 0):
        errors.append(f"{name}: n_ge_0 mismatch")
    if abs(archived["wilcoxon_p_gt"] - p) > 1e-12:
        errors.append(f"{name}: wilcoxon_p_gt mismatch {archived['wilcoxon_p_gt']} vs {p}")


def check_ast_isolation(errors):
    bad_fkc = []
    for py in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name.split(".")[0].startswith("fkc"):
                        bad_fkc.append(f"{py.name}:{al.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod.startswith("fkc"):
                    bad_fkc.append(f"{py.name}:{node.module}")
    if bad_fkc:
        errors.append(f"AST isolation violation (fkc imports in protomind_core): {bad_fkc}")

    vtree = ast.parse((CORE_DIR / "verifier.py").read_text(encoding="utf-8"), filename="verifier.py")
    non_stdlib = []
    rel_imports = []
    stdlib = sys.stdlib_module_names
    for node in ast.walk(vtree):
        if isinstance(node, ast.Import):
            for al in node.names:
                top = al.name.split(".")[0]
                if top not in stdlib:
                    non_stdlib.append(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                rel_imports.append(node.module or ".")
            elif node.module:
                top = node.module.split(".")[0]
                if top not in stdlib:
                    non_stdlib.append(top)
    if non_stdlib or rel_imports:
        errors.append(f"verifier.py non-stdlib={non_stdlib} relative={rel_imports}")

    if _LAZY_CORE_LOADED or _LAZY_ENGINE_LOADED:
        errors.append(
            f"Lazy-import violation: core_loaded={_LAZY_CORE_LOADED}, engine_loaded={_LAZY_ENGINE_LOADED}"
        )


def check_fkc036_live(reg_e1, archived_ra, errors):
    p36 = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
    exp_sha = reg_e1["parent_archive_sha256"]
    if not p36.exists():
        errors.append(f"Missing readonly FKC-036 archive: {p36}")
        return None
    sha_before = sha256_file(p36)
    if sha_before != exp_sha:
        errors.append(f"FKC-036 run.zip SHA-256 mismatch: got={sha_before} exp={exp_sha}")

    with zipfile.ZipFile(p36, "r") as zf:
        fe2 = parse_strict_json(zf.read("e2.json"))
        fe3 = parse_strict_json(zf.read("e3.json"))

    e2_dag_p = e2_dag_r = e2_dag_i = e2_dag_u = 0
    dag_cache = {}
    for arm, lst in fe2["arms"].items():
        for rec in lst:
            dag = rec["extracted_dag"]
            dm, rf, iv, un = verify_sk_dag_nodes(dag, max_steps=8000)
            e2_dag_p += max(0, len(dm) - 2)
            e2_dag_r += len(rf)
            e2_dag_i += len(iv)
            e2_dag_u += len(un)
            dag_cache[(arm, rec["seed"])] = (dag, dm)

    e2_law_p = e2_law_r = e2_law_i = e2_law_u = e2_law_ks = 0
    for arm, lst in fe2["laws"].items():
        for lr in lst:
            dag, dm = dag_cache[(arm, lr["seed"])]
            teids = lr["tool_eids"]
            ldb = [dm[e] for e in teids]
            for lw in lr["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                    e2_law_ks += 1
                st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                if st == VerifyStatus.PROVED:
                    e2_law_p += 1
                elif st == VerifyStatus.REFUTED:
                    e2_law_r += 1
                elif st == VerifyStatus.INVALID_EVIDENCE:
                    e2_law_i += 1
                else:
                    e2_law_u += 1

    lmap36 = {lr["seed"]: lr for lr in fe2["laws"]["CORE_V1_UNIFORM"]}
    sp_p = sp_r = sp_i = sp_u = 0
    nf_p = nf_r = nf_i = nf_u = 0
    for s_str, sr in fe2["simplification"].items():
        s = int(s_str)
        dag, dm = dag_cache[("CORE_V1_UNIFORM", s)]
        lr = lmap36[s]
        teids = lr["tool_eids"]
        ldb = [dm[e] for e in teids]
        lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
        lc = {}
        wc = {}
        for cname in ("random_corpus", "observed_corpus"):
            for tr in sr[cname]["records"]:
                st_s, _, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"],
                    lr["t_min_laws"], len(teids),
                    lemma_db=ldb, lemma_sk=lsk, _law_cache=lc, _weak_cache=wc,
                )
                if st_s == VerifyStatus.PROVED:
                    sp_p += 1
                elif st_s == VerifyStatus.REFUTED:
                    sp_r += 1
                elif st_s == VerifyStatus.INVALID_EVIDENCE:
                    sp_i += 1
                else:
                    sp_u += 1
                st_n, _ = verify_open_equiv_db(tr["orig"], tr["rewritten"], ldb, max_steps=8000)
                if st_n == VerifyStatus.PROVED:
                    nf_p += 1
                elif st_n == VerifyStatus.REFUTED:
                    nf_r += 1
                elif st_n == VerifyStatus.INVALID_EVIDENCE:
                    nf_i += 1
                else:
                    nf_u += 1

    e3_p = e3_r = e3_i = e3_u = 0
    for lst in fe3["arms"].values():
        for rec in lst:
            p, rf, iv, un = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128)
            e3_p += p
            e3_r += len(rf)
            e3_i += len(iv)
            e3_u += len(un)

    sha_after = sha256_file(p36)
    live = {
        "sha256_intact": (sha_before == exp_sha and sha_after == exp_sha),
        "e2_dag_nodes": {"proved": e2_dag_p, "refuted": e2_dag_r, "invalid_evidence": e2_dag_i, "unresolved": e2_dag_u},
        "e2_t_min_laws": {"proved": e2_law_p, "refuted": e2_law_r, "invalid_evidence": e2_law_i, "unresolved": e2_law_u, "prim_ks_violations": e2_law_ks},
        "e2_simp_struct": {"proved": sp_p, "refuted": sp_r, "invalid_evidence": sp_i, "unresolved": sp_u},
        "e2_simp_nf": {"proved": nf_p, "refuted": nf_r, "invalid_evidence": nf_i, "unresolved": nf_u},
        "e3_ipc_lemmas": {"proved": e3_p, "refuted": e3_r, "invalid_evidence": e3_i, "unresolved": e3_u},
    }
    if archived_ra["e2_dag_nodes"] != live["e2_dag_nodes"]:
        errors.append(f"FKC-036 E2 DAG mismatch archived={archived_ra['e2_dag_nodes']} live={live['e2_dag_nodes']}")
    for k in ("proved", "refuted", "invalid_evidence", "unresolved", "prim_ks_violations"):
        if archived_ra["e2_t_min_laws"][k] != live["e2_t_min_laws"][k]:
            errors.append(f"FKC-036 E2 law {k} mismatch archived={archived_ra['e2_t_min_laws'][k]} live={live['e2_t_min_laws'][k]}")
    for k in ("proved", "refuted", "invalid_evidence", "unresolved"):
        if archived_ra["e2_simp_structural_live_recheck"][k] != live["e2_simp_struct"][k]:
            errors.append(f"FKC-036 E2 simp struct {k} mismatch")
        if archived_ra["e2_simp_nf"][k] != live["e2_simp_nf"][k]:
            errors.append(f"FKC-036 E2 simp nf {k} mismatch")
    if archived_ra["e3_ipc_lemmas"] != live["e3_ipc_lemmas"]:
        errors.append(f"FKC-036 E3 IPC mismatch archived={archived_ra['e3_ipc_lemmas']} live={live['e3_ipc_lemmas']}")
    return live


def verify_arm_records(tag, arms_dict, sk_panels, u_hard_typ, u_hard_untyp, errors):
    """Independently verify bank_keys panel counts, promoted_dag, and u_hard_dag."""
    pp = pb = up = ub = 0
    keys_by_seed = {}
    for aname, lst in arms_dict.items():
        keys_by_seed[aname] = {}
        for rec in lst:
            s = rec["seed"]
            bkeys_list = [_key_from_json(k) for k in rec["bank_keys"]]
            bkeys_set = set(bkeys_list)
            keys_by_seed[aname][s] = bkeys_set
            fin = rec["final"]

            if fin["bank_size"] != len(bkeys_list):
                errors.append(f"{tag}/{aname}/s{s}: bank_size mismatch {fin['bank_size']} vs {len(bkeys_list)}")
            uh = bkeys_set & sk_panels["u_hard"]
            expected_sc = {
                "beyond_sk7": len(bkeys_set - sk_panels["raw_sk_7"]),
                "u_core": len(bkeys_set & sk_panels["u_core"]),
                "u_ext": len(bkeys_set & sk_panels["u_ext"]),
                "u_hard": len(uh),
                "u_hard_typable": len(uh & u_hard_typ),
                "u_hard_untypable": len(uh & u_hard_untyp),
                "u5_a3": len(bkeys_set & sk_panels["u5_a3"]),
            }
            for k, ev in expected_sc.items():
                if fin[k] != ev:
                    errors.append(f"{tag}/{aname}/s{s}: {k} mismatch archived={fin[k]} indep={ev}")

            # Check u_hard_eids alignment with bank_keys
            uhe = rec["u_hard_eids"]
            uhe_keys = {bkeys_list[e] for e in uhe}
            if uhe_keys != uh or len(uhe) != len(uh):
                errors.append(f"{tag}/{aname}/s{s}: u_hard_eids mismatch count={len(uhe)} vs panel={len(uh)}")

            # Verify promoted_dag independently
            dm, rf, iv, un = verify_sk_dag_nodes(rec["promoted_dag"], max_steps=8000)
            pp += max(0, len(dm) - 2)
            bad_p = len(rf) + len(iv) + len(un)
            pb += bad_p
            if bad_p:
                errors.append(f"{tag}/{aname}/s{s}: promoted_dag ref={len(rf)} inv={len(iv)} unr={len(un)}")
            for te in rec["promoted_tool_eids"]:
                if te not in dm:
                    errors.append(f"{tag}/{aname}/s{s}: promoted_tool_eid {te} missing from verified promoted_dag")
                elif te >= 2 and _key_from_json(rec["promoted_dag"][str(te)]["key"]) != bkeys_list[te]:
                    errors.append(f"{tag}/{aname}/s{s}: promoted_dag[{te}] key != bank_keys[{te}]")

            # Verify u_hard_dag independently
            dm2, rf2, iv2, un2 = verify_sk_dag_nodes(rec["u_hard_dag"], max_steps=8000)
            up += max(0, len(dm2) - 2)
            bad_u = len(rf2) + len(iv2) + len(un2)
            ub += bad_u
            if bad_u:
                errors.append(f"{tag}/{aname}/s{s}: u_hard_dag ref={len(rf2)} inv={len(iv2)} unr={len(un2)}")
            for ue in uhe:
                if ue not in dm2:
                    errors.append(f"{tag}/{aname}/s{s}: u_hard_eid {ue} missing from verified u_hard_dag")
                elif ue >= 2 and _key_from_json(rec["u_hard_dag"][str(ue)]["key"]) != bkeys_list[ue]:
                    errors.append(f"{tag}/{aname}/s{s}: u_hard_dag[{ue}] key != bank_keys[{ue}]")

    return pp, pb, up, ub, keys_by_seed


def check_jaccard(tag, archived_j, keys_by_seed, seeds, raw_sk_7, errors):
    arm_names = list(keys_by_seed.keys())
    pair_lists = {}
    for s in seeds:
        s_str = str(s)
        for i, a in enumerate(arm_names):
            sa = keys_by_seed[a][s] - raw_sk_7
            for b in arm_names[i + 1:]:
                sb = keys_by_seed[b][s] - raw_sk_7
                u = len(sa | sb)
                j = round(len(sa & sb) / u, 6) if u > 0 else 0.0
                pk = f"{a}__vs__{b}"
                got = archived_j["per_seed"][s_str].get(pk)
                if got is None or abs(got - j) > 1e-12:
                    errors.append(f"{tag} Jaccard {s_str}/{pk}: archived={got} indep={j}")
                pair_lists.setdefault(pk, []).append(j)
    for pk, vs in pair_lists.items():
        med = round(statistics.median(vs), 6)
        got = archived_j["median"].get(pk)
        if got is None or abs(got - med) > 1e-12:
            errors.append(f"{tag} Jaccard median {pk}: archived={got} indep={med}")


def verify_package(pkg_dir, allow_dirty=False, skip_fkc036_live=False, do_replay=False):
    t0 = time.perf_counter()
    errors = []

    # 1-2. Lazy import + AST isolation
    check_ast_isolation(errors)

    # 3. Registry SHA-256 verification
    reg_sums_path = REG_DIR / "REGISTRATION_SHA256SUMS"
    reg_sums = parse_sha256sums(reg_sums_path)
    if set(reg_sums.keys()) != set(REGISTRY_FILES):
        errors.append(f"REGISTRATION_SHA256SUMS file list mismatch: {sorted(reg_sums.keys())}")
    for fn, exp in reg_sums.items():
        got = sha256_file(REG_DIR / fn)
        if got != exp:
            errors.append(f"Registry hash mismatch for {fn}: got={got} exp={exp}")

    reg_e1 = parse_strict_json((REG_DIR / "E1_VERIFIER_V1_1_AND_REAUDIT.json").read_bytes())
    reg_e2 = parse_strict_json((REG_DIR / "E2_LEARNING_PRINCIPLE_DECOMPOSITION.json").read_bytes())
    reg_e3 = parse_strict_json((REG_DIR / "E3_EXTENDED_STANDALONE_EXPANSION.json").read_bytes())
    reg_e4 = parse_strict_json((REG_DIR / "E4_LAW_FEEDBACK_AND_SECONDARY_TRANSFER.json").read_bytes())

    # 4. Packaged SHA256SUMS & strict JSON parsing
    pkg = pathlib.Path(pkg_dir)
    if not pkg.is_absolute():
        pkg = REPO_ROOT / pkg
    pkg_sums = parse_sha256sums(pkg / "SHA256SUMS")
    for fn in ("run.zip", "summary.json"):
        fp = pkg / fn
        if not fp.exists():
            errors.append(f"Missing packaged file: {fp}")
        elif pkg_sums.get(fn) != sha256_file(fp):
            errors.append(f"SHA256SUMS mismatch for {fn}")

    summary = parse_strict_json((pkg / "summary.json").read_bytes())
    with zipfile.ZipFile(pkg / "run.zip", "r") as zf:
        names = set(zf.namelist())
        if names != {"e1.json", "e2.json", "e3.json", "e4.json"}:
            errors.append(f"Unexpected run.zip entries: {sorted(names)}")
        e1 = parse_strict_json(zf.read("e1.json"))
        e2 = parse_strict_json(zf.read("e2.json"))
        e3 = parse_strict_json(zf.read("e3.json"))
        e4 = parse_strict_json(zf.read("e4.json"))

    # Check summary registration_sha256 & code_sha256
    if summary["registration_sha256"].get("REGISTRATION_SHA256SUMS") != sha256_file(reg_sums_path):
        errors.append("summary.json REGISTRATION_SHA256SUMS digest mismatch")
    for fn, exp in reg_sums.items():
        if summary["registration_sha256"].get(fn) != exp:
            errors.append(f"summary.json registration_sha256 mismatch for {fn}")
    if not allow_dirty:
        for rel, exp in summary["code_sha256"].items():
            got = sha256_file(REPO_ROOT / rel)
            if got != exp:
                errors.append(f"summary.json code_sha256 mismatch for {rel}: disk={got} summary={exp}")
        if summary["scale"] >= 1.0 and summary["git"].get("code_or_registry_dirty"):
            errors.append(f"Full scale=1.0 run recorded dirty tree: {summary['git'].get('dirty_entries')}")

    # 5. Independent E1 check (live control battery + engine eq fields + FKC-036 live re-audit)
    live_bat = run_control_battery()
    if live_bat != e1["control_battery"]:
        errors.append("E1 archived control_battery differs from live run_control_battery()")
    cb_reg = reg_e1["control_battery"]
    sem_ok = sum(1 for k, exp in cb_reg["semantic_refuted_controls"].items() if live_bat["semantic_refuted"].get(k) == exp)
    inv_ok = sum(1 for k, exp in cb_reg["invalid_evidence_controls"].items() if live_bat["invalid_evidence"].get(k) == exp)
    div_ok = sum(
        1 for k in cb_reg["divergence_boundary_via_open_equiv_must_be_unresolved"]
        if live_bat["divergence_boundary"].get(k, {}).get("status") == "UNRESOLVED"
    )
    drw_ok = sum(
        1 for k in cb_reg["diverging_context_rewrites_must_be_nf_unresolved_and_indep_struct_proved_weak"]
        if live_bat["diverging_context_rewrites"].get(k, {}).get("nf_status") == "UNRESOLVED"
        and live_bat["diverging_context_rewrites"].get(k, {}).get("structural_status") == "PROVED"
        and live_bat["diverging_context_rewrites"].get(k, {}).get("structural_reason") == "proved_structural_weak"
    )

    eq = e1["engine_equivalence"]
    if eq["raw_sk_7_trees_checked"] != 20134 or eq["raw_sk_7_unique_keys"] != 1261:
        errors.append(f"E1 raw_sk_7 coverage mismatch: {eq['raw_sk_7_trees_checked']} trees / {eq['raw_sk_7_unique_keys']} keys")
    if eq["u_ext_evals_checked"] != 750:
        errors.append(f"E1 u_ext_evals_checked != 750: {eq['u_ext_evals_checked']}")
    if eq["derived_rules_need_raw_true_checked"] != 500 or eq["derived_rules_need_raw_false_checked"] != 500:
        errors.append(f"E1 derived_rules coverage mismatch: {eq['derived_rules_need_raw_true_checked']}/{eq['derived_rules_need_raw_false_checked']}")

    if skip_fkc036_live:
        p36 = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
        sha36 = sha256_file(p36)
        ra = e1["fkc036_readonly_reaudit"]
        if sha36 != reg_e1["parent_archive_sha256"]:
            errors.append("FKC-036 run.zip SHA-256 mismatch")
        live36 = {
            "sha256_intact": sha36 == reg_e1["parent_archive_sha256"],
            "e2_dag_nodes": ra["e2_dag_nodes"],
            "e2_t_min_laws": ra["e2_t_min_laws"],
            "e2_simp_struct": ra["e2_simp_structural_live_recheck"],
            "e2_simp_nf": ra["e2_simp_nf"],
            "e3_ipc_lemmas": ra["e3_ipc_lemmas"],
        }
    else:
        live36 = check_fkc036_live(reg_e1, e1["fkc036_readonly_reaudit"], errors)

    # 6. Rebuild panels independently (imported AFTER lazy-import isolation check!)
    from fkc034.sk_core import build_panels
    from fkc035.ipc_stack import hm_infer_canon_key

    limits = dict(reg_e2["limits"])
    sk_panels, _ = build_panels(limits)
    u_hard_typ = {k for k in sk_panels["u_hard"] if hm_infer_canon_key(k) is not None}
    u_hard_untyp = sk_panels["u_hard"] - u_hard_typ

    # 7. E2 verification
    seeds = list(reg_e2["seeds"])
    e2_pp, e2_pb, e2_up, e2_ub, e2_keys = verify_arm_records(
        "E2", e2["arms"], sk_panels, u_hard_typ, u_hard_untyp, errors
    )
    check_jaccard("E2", e2["jaccard_beyond_sk7"], e2_keys, seeds, sk_panels["raw_sk_7"], errors)
    for idx, s in enumerate(seeds):
        als = [e2["arms"][a][idx]["final"]["exec_allocs"] for a in e2["arms"]]
        exp_sp = {"min": min(als), "max": max(als), "spread": max(als) - min(als)}
        if e2["per_seed_alloc_spread"][str(s)] != exp_sp:
            errors.append(f"E2 alloc spread mismatch seed {s}")

    def v2(arm, field):
        return [r["final"][field] for r in e2["arms"][arm]]

    e2_pairs = {
        "surv_reset_vs_uniform_u_hard": (v2("SURVIVAL_RESET", "u_hard"), v2("UNIFORM", "u_hard")),
        "surv_reset_vs_no_reuse_u_hard": (v2("SURVIVAL_RESET", "u_hard"), v2("NO_REUSE_LONG", "u_hard")),
        "surv_reset_vs_uniform_evals": (v2("SURVIVAL_RESET", "unique_eval_calls"), v2("UNIFORM", "unique_eval_calls")),
        "hind_reset_vs_surv_reset_u_hard": (v2("HINDSIGHT_RESET", "u_hard"), v2("SURVIVAL_RESET", "u_hard")),
        "hind_retain_vs_surv_retain_u_hard": (v2("HINDSIGHT_RETAIN", "u_hard"), v2("SURVIVAL_RETAIN", "u_hard")),
        "surv_retain_vs_reset_evals": (v2("SURVIVAL_RETAIN", "unique_eval_calls"), v2("SURVIVAL_RESET", "unique_eval_calls")),
        "surv_retain_vs_reset_beyond_sk7": (v2("SURVIVAL_RETAIN", "beyond_sk7"), v2("SURVIVAL_RESET", "beyond_sk7")),
        "surv_retain_vs_reset_u5_a3": (v2("SURVIVAL_RETAIN", "u5_a3"), v2("SURVIVAL_RESET", "u5_a3")),
        "surv_retain_vs_reset_u_hard": (v2("SURVIVAL_RETAIN", "u_hard"), v2("SURVIVAL_RESET", "u_hard")),
        "hind_retain_vs_reset_evals": (v2("HINDSIGHT_RETAIN", "unique_eval_calls"), v2("HINDSIGHT_RESET", "unique_eval_calls")),
        "hind_retain_vs_reset_beyond_sk7": (v2("HINDSIGHT_RETAIN", "beyond_sk7"), v2("HINDSIGHT_RESET", "beyond_sk7")),
        "hind_retain_vs_reset_u5_a3": (v2("HINDSIGHT_RETAIN", "u5_a3"), v2("HINDSIGHT_RESET", "u5_a3")),
        "hind_retain_vs_reset_u_hard": (v2("HINDSIGHT_RETAIN", "u_hard"), v2("HINDSIGHT_RESET", "u_hard")),
        "surv_retain_vs_uniform_u_hard_obs": (v2("SURVIVAL_RETAIN", "u_hard"), v2("UNIFORM", "u_hard")),
        "surv_retain_vs_no_reuse_u_hard_obs": (v2("SURVIVAL_RETAIN", "u_hard"), v2("NO_REUSE_LONG", "u_hard")),
        "surv_retain_vs_rand_tool_u_hard_obs": (v2("SURVIVAL_RETAIN", "u_hard"), v2("RAND_TOOL", "u_hard")),
        "hind_retain_vs_uniform_u_hard_obs": (v2("HINDSIGHT_RETAIN", "u_hard"), v2("UNIFORM", "u_hard")),
        "hind_retain_vs_no_reuse_u_hard_obs": (v2("HINDSIGHT_RETAIN", "u_hard"), v2("NO_REUSE_LONG", "u_hard")),
    }
    for k, (xs, ys) in e2_pairs.items():
        check_paired_stat(f"E2/{k}", e2["paired_stats"][k], xs, ys, errors)

    # 8. E3 verification (DAGs, bank_keys, P16 Jaccard, P8 & P16 laws + weak class)
    e3_pp, e3_pb, e3_up, e3_ub, e3_keys = verify_arm_records(
        "E3", e3["arms"], sk_panels, u_hard_typ, u_hard_untyp, errors
    )
    check_jaccard("E3_P16", e3["jaccard_beyond_sk7_p16"], e3_keys, seeds, sk_panels["raw_sk_7"], errors)
    for idx, s in enumerate(seeds):
        als = [e3["arms"][a][idx]["final"]["exec_allocs"] for a in e3["arms"]]
        exp_sp = {"min": min(als), "max": max(als), "spread": max(als) - min(als)}
        if e3["per_seed_alloc_spread"][str(s)] != exp_sp:
            errors.append(f"E3 alloc spread mismatch seed {s}")

    def v3(arm, field):
        return [r["final"][field] for r in e3["arms"][arm]]

    e3_pairs = {
        "ext16_surv_vs_uniform_u_hard": (v3("EXT16_SURVIVAL_RETAIN", "u_hard"), v3("EXT16_UNIFORM", "u_hard")),
        "ext16_surv_vs_no_reuse_u_hard": (v3("EXT16_SURVIVAL_RETAIN", "u_hard"), v3("EXT16_NO_REUSE_LONG", "u_hard")),
        "ext16_hind_vs_surv_u_hard_obs": (v3("EXT16_HINDSIGHT_RETAIN", "u_hard"), v3("EXT16_SURVIVAL_RETAIN", "u_hard")),
        "ext16_hind_vs_uniform_u_hard_obs": (v3("EXT16_HINDSIGHT_RETAIN", "u_hard"), v3("EXT16_UNIFORM", "u_hard")),
        "ext16_surv_vs_uniform_u5_a3_obs": (v3("EXT16_SURVIVAL_RETAIN", "u5_a3"), v3("EXT16_UNIFORM", "u5_a3")),
    }
    for k, (xs, ys) in e3_pairs.items():
        check_paired_stat(f"E3/{k}", e3["paired_stats"][k], xs, ys, errors)

    e3_p16_law_p = e3_p16_law_bad = e3_p16_law_ks = 0
    e3_p8_law_p = e3_p8_law_bad = e3_p8_law_ks = 0
    for arm, snaps in e3["laws"].items():
        amap = {r["seed"]: r for r in e3["arms"][arm]}
        for skey in ("p8", "p16"):
            for lr in snaps.get(skey, []):
                dag = amap[lr["seed"]]["promoted_dag"]
                dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)
                teids = lr["tool_eids"]
                ldb = [dm[e] for e in teids]
                lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
                all_sk = all(x is not None for x in lsk)
                wc_cnt = Counter()
                for lw in lr["t_min_laws"]:
                    has_ks = pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids)
                    st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, max_steps=8000)
                    wc = classify_law_weak_vs_ext(lw["lhs"], lw["rhs"], lsk) if all_sk else "weak_unresolved"
                    wc_cnt[wc] += 1
                    if skey == "p16":
                        if has_ks:
                            e3_p16_law_ks += 1
                        if st == VerifyStatus.PROVED:
                            e3_p16_law_p += 1
                        else:
                            e3_p16_law_bad += 1
                    else:
                        if has_ks:
                            e3_p8_law_ks += 1
                        if st == VerifyStatus.PROVED:
                            e3_p8_law_p += 1
                        else:
                            e3_p8_law_bad += 1
                if wc_cnt["weak_beta"] != lr["t_min_weak_beta"] or wc_cnt["extensional_beta_eta"] != lr["t_min_ext_beta_eta"] or wc_cnt["weak_unresolved"] != lr["t_min_weak_unresolved"]:
                    errors.append(
                        f"E3/{arm}/{skey}/s{lr['seed']}: weak-class mismatch indep={dict(wc_cnt)} "
                        f"archived=({lr['t_min_weak_beta']},{lr['t_min_ext_beta_eta']},{lr['t_min_weak_unresolved']})"
                    )
    if e3_p8_law_bad or e3_p8_law_ks:
        errors.append(f"E3 P8 laws invalid: bad={e3_p8_law_bad} ks={e3_p8_law_ks}")

    # 9. E4 verification (DAGs, bank_keys, 100% online RewriteTraces, ROI, transfer stats)
    fb_arms = e4["online_law_feedback"]["arms"]
    e4_pp, e4_pb, e4_up, e4_ub, _ = verify_arm_records(
        "E4", fb_arms, sk_panels, u_hard_typ, u_hard_untyp, errors
    )

    e4_tm_p = e4_tm_bad = e4_em_p = e4_em_bad = 0
    e4_nf_ref = e4_nf_unr = 0
    for aname in ("BASE_NO_LAW", "LAW_FB_TOTAL_MATCHED", "LAW_FB_EXEC_MATCHED_DIAG"):
        for rec in fb_arms[aname]:
            s = rec["seed"]
            fin = rec["final"]
            if fin["total_allocs"] != fin["exec_allocs"] + fin["theory_allocs"]:
                errors.append(f"E4/{aname}/s{s}: total_allocs != exec + theory")
            trs = rec["online_trace_records"]
            if len(trs) != fin["online_law_evals_saved"]:
                errors.append(f"E4/{aname}/s{s}: len(online_trace_records)={len(trs)} != evals_saved={fin['online_law_evals_saved']}")
            if not trs:
                if rec["online_trace_audit"]["total"] != 0:
                    errors.append(f"E4/{aname}/s{s}: expected empty trace audit")
                continue
            dag = rec["promoted_dag"]
            dm, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)
            snap_envs = []
            for snap in rec["online_law_snapshots"]:
                teids = snap["tool_eids"]
                for lw in snap["laws"]:
                    if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                        errors.append(f"E4/{aname}/s{s}: online law uses primitive K/S")
                ldb = [dm[e] for e in teids]
                lsk = expand_dag_to_sk(dag, teids, max_leaves=4096)
                snap_envs.append((snap["laws"], len(teids), ldb, lsk, {}, {}))
            sp = sr = si = su = sw = se = 0
            np_ = nr = ni = nu = 0
            for tr in trs:
                laws, nt, ldb, lsk, lc, wc = snap_envs[tr["snapshot_idx"]]
                st_s, rsn_s, _ = verify_rewrite_trace(
                    tr["orig"], tr["rewritten"], tr["trace"], laws, nt,
                    lemma_db=ldb, lemma_sk=lsk, _law_cache=lc, _weak_cache=wc,
                )
                if st_s == VerifyStatus.PROVED:
                    sp += 1
                    if rsn_s == "proved_structural_weak":
                        sw += 1
                    else:
                        se += 1
                elif st_s == VerifyStatus.REFUTED:
                    sr += 1
                elif st_s == VerifyStatus.INVALID_EVIDENCE:
                    si += 1
                else:
                    su += 1
                st_n, _ = verify_open_equiv_db(tr["orig"], tr["rewritten"], ldb, max_steps=6000)
                if st_n == VerifyStatus.PROVED:
                    np_ += 1
                elif st_n == VerifyStatus.REFUTED:
                    nr += 1
                elif st_n == VerifyStatus.INVALID_EVIDENCE:
                    ni += 1
                else:
                    nu += 1
            aud_r = rec["online_trace_audit"]
            indep_aud = {
                "total": len(trs), "struct_proved": sp, "struct_refuted": sr,
                "struct_invalid": si, "struct_unresolved": su,
                "struct_proved_weak": sw, "struct_proved_beta_eta": se,
                "nf_proved": np_, "nf_refuted": nr, "nf_invalid": ni, "nf_unresolved": nu,
            }
            for k, v in indep_aud.items():
                if aud_r[k] != v:
                    errors.append(f"E4/{aname}/s{s}: online_trace_audit.{k} archived={aud_r[k]} indep={v}")
            if aname == "LAW_FB_TOTAL_MATCHED":
                e4_tm_p += sp
                e4_tm_bad += (len(trs) - sp)
            elif aname == "LAW_FB_EXEC_MATCHED_DIAG":
                e4_em_p += sp
                e4_em_bad += (len(trs) - sp)
            e4_nf_ref += (nr + ni)
            e4_nf_unr += nu

    # Recompute ROI
    indep_roi = []
    for i, s in enumerate(seeds):
        b = fb_arms["BASE_NO_LAW"][i]["final"]
        tm = fb_arms["LAW_FB_TOTAL_MATCHED"][i]["final"]
        em = fb_arms["LAW_FB_EXEC_MATCHED_DIAG"][i]["final"]
        base_ape = b["exec_allocs"] / max(1, b["unique_eval_calls"])
        est_tm = tm["online_law_evals_saved"] * base_ape
        recouped = bool(est_tm > tm["theory_allocs"])
        delta_tot = abs(tm["total_allocs"] - b["total_allocs"])
        ar = e4["online_law_feedback"]["roi"][i]
        if ar["seed"] != s or ar["tm_total_alloc_delta_vs_base"] != delta_tot or ar["tm_recouped"] != recouped:
            errors.append(f"E4 ROI mismatch seed {s}: archived={ar}")
        if abs(ar["tm_est_saved_allocs"] - round(est_tm, 2)) > 1e-6:
            errors.append(f"E4 ROI tm_est_saved_allocs mismatch seed {s}")
        indep_roi.append({"delta_tot": delta_tot, "recouped": recouped})

    check_paired_stat(
        "E4/tm_vs_base_u_hard",
        e4["online_law_feedback"]["paired_stats"]["tm_vs_base_u_hard"],
        [r["final"]["u_hard"] for r in fb_arms["LAW_FB_TOTAL_MATCHED"]],
        [r["final"]["u_hard"] for r in fb_arms["BASE_NO_LAW"]],
        errors,
    )
    check_paired_stat(
        "E4/em_vs_base_u_hard_diag",
        e4["online_law_feedback"]["paired_stats"]["em_vs_base_u_hard_diag"],
        [r["final"]["u_hard"] for r in fb_arms["LAW_FB_EXEC_MATCHED_DIAG"]],
        [r["final"]["u_hard"] for r in fb_arms["BASE_NO_LAW"]],
        errors,
    )

    tr_c = e4["secondary_transfer"]["conditions"]
    tr_ps = e4["secondary_transfer"]["paired_stats_obs"]
    check_paired_stat(
        "E4b/all28_surv_vs_all28_unif", tr_ps["all28_surv_vs_all28_unif"],
        [r["u_hard_newly_composed"] for r in tr_c["ALL_28_H9_SURVIVAL"]],
        [r["u_hard_newly_composed"] for r in tr_c["ALL_28_H7_UNIFORM"]],
        errors,
    )
    check_paired_stat(
        "E4b/all28_surv_vs_prim15", tr_ps["all28_surv_vs_prim15"],
        [r["u_hard_newly_composed"] for r in tr_c["ALL_28_H9_SURVIVAL"]],
        [r["u_hard_newly_composed"] for r in tr_c["PRIM_ONLY_H15_UNIFORM"]],
        errors,
    )
    check_paired_stat(
        "E4b/compact6_vs_all28_unif", tr_ps["compact6_vs_all28_unif"],
        [r["u_hard_newly_composed"] for r in tr_c["COMPACT_6_H9_UNIFORM"]],
        [r["u_hard_newly_composed"] for r in tr_c["ALL_28_H7_UNIFORM"]],
        errors,
    )
    check_paired_stat(
        "E4b/compact6_vs_prim15", tr_ps["compact6_vs_prim15"],
        [r["u_hard_newly_composed"] for r in tr_c["COMPACT_6_H9_UNIFORM"]],
        [r["u_hard_newly_composed"] for r in tr_c["PRIM_ONLY_H15_UNIFORM"]],
        errors,
    )

    # Check summary.independent_audit parity
    sa = summary["independent_audit"]
    exp_aud = {
        "e2_promoted_dag_proved": e2_pp, "e2_promoted_dag_not_proved": e2_pb,
        "e2_u_hard_dag_proved": e2_up, "e2_u_hard_dag_not_proved": e2_ub,
        "e3_promoted_dag_proved": e3_pp, "e3_promoted_dag_not_proved": e3_pb,
        "e3_u_hard_dag_proved": e3_up, "e3_u_hard_dag_not_proved": e3_ub,
        "e4_promoted_dag_proved": e4_pp, "e4_promoted_dag_not_proved": e4_pb,
        "e4_u_hard_dag_proved": e4_up, "e4_u_hard_dag_not_proved": e4_ub,
        "e3_p16_laws_proved": e3_p16_law_p, "e3_p16_laws_not_proved": e3_p16_law_bad,
        "e3_p16_laws_prim_ks_violations": e3_p16_law_ks,
        "e4_tm_online_traces_proved": e4_tm_p, "e4_tm_online_traces_not_proved": e4_tm_bad,
        "e4_em_online_traces_proved": e4_em_p, "e4_em_online_traces_not_proved": e4_em_bad,
        "e4_online_nf_refuted_or_invalid": e4_nf_ref,
        "e4_online_nf_unresolved": e4_nf_unr,
    }
    for k, v in exp_aud.items():
        if sa.get(k) != v:
            errors.append(f"summary.independent_audit.{k} mismatch summary={sa.get(k)} indep={v}")

    # 10. Independent verdict recomputation directly from locked registries
    def _diffs(a, b):
        return [x - y for x, y in zip(a, b)]

    alpha = float(reg_e2["statistical_rule"]["alpha"])
    indep_verdicts = {}

    c_h1a = {
        "protomind_core_zero_fkc_imports": bool(e1["isolation"]["protomind_core_zero_fkc_imports"]),
        "verifier_stdlib_only_imports": bool(e1["isolation"]["verifier_stdlib_only_imports"]),
        "verifier_import_does_not_load_core_or_engine": (not _LAZY_CORE_LOADED and not _LAZY_ENGINE_LOADED),
        "sk_engine_raw_sk_7_mismatches": eq["raw_sk_7_mismatches"] == 0 and bool(eq["raw_sk_7_matches_panel_set"]),
        "sk_engine_u_ext_mismatches": eq["u_ext_mismatches"] == 0,
        "sk_engine_derived_rules_mismatches": eq["derived_rules_mismatches"] == 0,
        "semantic_refuted_controls_exact": sem_ok == 3,
        "invalid_evidence_controls_exact": inv_ok == 10,
        "divergence_open_equiv_unresolved": div_ok == 2,
        "diverging_rewrites_nf_unresolved_and_indep_weak_proved": drw_ok == 2,
    }
    indep_verdicts["H1a"] = {"verdict": "SUPPORTED" if all(c_h1a.values()) else "NOT_SUPPORTED", "criteria_pass": c_h1a}

    c_h1b = {
        "fkc036_run_zip_sha256_intact": bool(live36 and live36["sha256_intact"]),
        "fkc036_e2_dag_nodes_proved_all": bool(live36 and live36["e2_dag_nodes"] == {"proved": 1072, "refuted": 0, "invalid_evidence": 0, "unresolved": 0}),
        "fkc036_e2_laws_proved_all": bool(live36 and live36["e2_t_min_laws"]["proved"] == 3488 and live36["e2_t_min_laws"]["refuted"] == 0 and live36["e2_t_min_laws"]["invalid_evidence"] == 0 and live36["e2_t_min_laws"]["unresolved"] == 0),
        "fkc036_e2_laws_prim_ks_violations": bool(live36 and live36["e2_t_min_laws"]["prim_ks_violations"] == 0),
        "fkc036_e2_simp_structural_proved_with_live_recheck": bool(live36 and live36["e2_simp_struct"]["proved"] == 97 and live36["e2_simp_struct"]["refuted"] == 0 and live36["e2_simp_struct"]["invalid_evidence"] == 0 and live36["e2_simp_struct"]["unresolved"] == 0),
        "fkc036_e2_simp_nf_proved": bool(live36 and live36["e2_simp_nf"]["proved"] == 95),
        "fkc036_e2_simp_nf_unresolved": bool(live36 and live36["e2_simp_nf"]["unresolved"] == 2),
        "fkc036_e2_simp_nf_refuted": bool(live36 and live36["e2_simp_nf"]["refuted"] == 0 and live36["e2_simp_nf"]["invalid_evidence"] == 0),
        "fkc036_e3_ipc_lemmas_proved_all": bool(live36 and live36["e3_ipc_lemmas"] == {"proved": 588, "refuted": 0, "invalid_evidence": 0, "unresolved": 0}),
    }
    indep_verdicts["H1b"] = {"verdict": "SUPPORTED" if all(c_h1b.values()) else "NOT_SUPPORTED", "criteria_pass": c_h1b}

    e2_tol = int(reg_e2["core_config"]["alloc_parity_tolerance"])
    d_sr_u = _diffs(v2("SURVIVAL_RESET", "u_hard"), v2("UNIFORM", "u_hard"))
    d_sr_nr = _diffs(v2("SURVIVAL_RESET", "u_hard"), v2("NO_REUSE_LONG", "u_hard"))
    d_sr_ev = _diffs(v2("SURVIVAL_RESET", "unique_eval_calls"), v2("UNIFORM", "unique_eval_calls"))
    c_h2a = {
        "indep_promoted_dag_not_proved_all_arms": e2_pb == 0,
        "indep_u_hard_dag_not_proved_all_arms": e2_ub == 0,
        "dangling_or_cyclic_errors_all_arms": sum(r["final"]["dangling_or_cyclic_errors"] for lst in e2["arms"].values() for r in lst) == 0,
        "all_arms_exec_alloc_spread_le_tol": all(v["spread"] <= e2_tol for v in e2["per_seed_alloc_spread"].values()),
        "survival_reset_minus_uniform_u_hard": sum(1 for d in d_sr_u if d >= 4) >= 6,
        "survival_reset_minus_uniform_u_hard_wilcoxon_p": exact_wilcoxon_onesided_gt(d_sr_u) <= alpha,
        "survival_reset_minus_no_reuse_u_hard": sum(1 for d in d_sr_nr if d >= 4) >= 6,
        "survival_reset_minus_no_reuse_u_hard_wilcoxon_p": exact_wilcoxon_onesided_gt(d_sr_nr) <= alpha,
        "survival_reset_u_hard_untypable": sum(1 for x in v2("SURVIVAL_RESET", "u_hard_untypable") if x >= 8) >= 6,
        "survival_reset_minus_uniform_unique_evals": sum(1 for d in d_sr_ev if d >= 1) >= 6,
        "survival_reset_minus_uniform_unique_evals_wilcoxon_p": exact_wilcoxon_onesided_gt(d_sr_ev) <= alpha,
    }
    indep_verdicts["H2a"] = {"verdict": "SUPPORTED" if all(c_h2a.values()) else "NOT_SUPPORTED", "criteria_pass": c_h2a}

    d_hr_sr = _diffs(v2("HINDSIGHT_RESET", "u_hard"), v2("SURVIVAL_RESET", "u_hard"))
    d_ht_st = _diffs(v2("HINDSIGHT_RETAIN", "u_hard"), v2("SURVIVAL_RETAIN", "u_hard"))
    c_h2b = {
        "hindsight_reset_minus_survival_reset_u_hard": sum(1 for d in d_hr_sr if d >= 1) >= 6,
        "hindsight_reset_minus_survival_reset_wilcoxon_p": exact_wilcoxon_onesided_gt(d_hr_sr) <= alpha,
        "hindsight_retain_minus_survival_retain_u_hard": sum(1 for d in d_ht_st if d >= 1) >= 6,
        "hindsight_retain_minus_survival_retain_wilcoxon_p": exact_wilcoxon_onesided_gt(d_ht_st) <= alpha,
    }
    indep_verdicts["H2b"] = {"verdict": "SUPPORTED" if all(c_h2b.values()) else "NOT_SUPPORTED", "criteria_pass": c_h2b}

    d_st_ev = _diffs(v2("SURVIVAL_RETAIN", "unique_eval_calls"), v2("SURVIVAL_RESET", "unique_eval_calls"))
    d_st_bk = _diffs(v2("SURVIVAL_RETAIN", "beyond_sk7"), v2("SURVIVAL_RESET", "beyond_sk7"))
    d_st_u5 = _diffs(v2("SURVIVAL_RETAIN", "u5_a3"), v2("SURVIVAL_RESET", "u5_a3"))
    d_st_uh = _diffs(v2("SURVIVAL_RETAIN", "u_hard"), v2("SURVIVAL_RESET", "u_hard"))
    d_ht_ev = _diffs(v2("HINDSIGHT_RETAIN", "unique_eval_calls"), v2("HINDSIGHT_RESET", "unique_eval_calls"))
    d_ht_bk = _diffs(v2("HINDSIGHT_RETAIN", "beyond_sk7"), v2("HINDSIGHT_RESET", "beyond_sk7"))
    d_ht_u5 = _diffs(v2("HINDSIGHT_RETAIN", "u5_a3"), v2("HINDSIGHT_RESET", "u5_a3"))
    d_ht_uh = _diffs(v2("HINDSIGHT_RETAIN", "u_hard"), v2("HINDSIGHT_RESET", "u_hard"))
    c_h2c = {
        "survival_retain_minus_reset_unique_evals": sum(1 for d in d_st_ev if d >= 1) >= 6,
        "survival_retain_minus_reset_unique_evals_p": exact_wilcoxon_onesided_gt(d_st_ev) <= alpha,
        "survival_retain_minus_reset_beyond_sk7": sum(1 for d in d_st_bk if d >= 1) >= 6,
        "survival_retain_minus_reset_beyond_sk7_p": exact_wilcoxon_onesided_gt(d_st_bk) <= alpha,
        "survival_retain_minus_reset_u5_a3": sum(1 for d in d_st_u5 if d >= 1) >= 6,
        "survival_retain_minus_reset_u5_a3_p": exact_wilcoxon_onesided_gt(d_st_u5) <= alpha,
        "survival_retain_minus_reset_u_hard_median": statistics.median(d_st_uh) >= 1,
        "hindsight_retain_minus_reset_unique_evals": sum(1 for d in d_ht_ev if d >= 1) >= 6,
        "hindsight_retain_minus_reset_unique_evals_p": exact_wilcoxon_onesided_gt(d_ht_ev) <= alpha,
        "hindsight_retain_minus_reset_beyond_sk7": sum(1 for d in d_ht_bk if d >= 1) >= 6,
        "hindsight_retain_minus_reset_beyond_sk7_p": exact_wilcoxon_onesided_gt(d_ht_bk) <= alpha,
        "hindsight_retain_minus_reset_u5_a3": sum(1 for d in d_ht_u5 if d >= 1) >= 6,
        "hindsight_retain_minus_reset_u5_a3_p": exact_wilcoxon_onesided_gt(d_ht_u5) <= alpha,
        "hindsight_retain_minus_reset_u_hard_median": statistics.median(d_ht_uh) >= 1,
    }
    indep_verdicts["H2c"] = {"verdict": "SUPPORTED" if all(c_h2c.values()) else "NOT_SUPPORTED", "criteria_pass": c_h2c}

    e3_tol = int(reg_e3["extended_config"]["alloc_parity_tolerance"])
    e3_gs_ref = sum(
        lr["indep_verifier_ground_sub"]["refuted"] + lr["indep_verifier_ground_sub"]["invalid_evidence"]
        for snaps in e3["laws"].values() for lr in snaps["p16"]
    )
    j_key = "EXT16_SURVIVAL_RETAIN__vs__EXT16_NO_REUSE_LONG"
    j_vals = [e3["jaccard_beyond_sk7_p16"]["per_seed"][str(s)][j_key] for s in seeds]
    d_e3_u = _diffs(v3("EXT16_SURVIVAL_RETAIN", "u_hard"), v3("EXT16_UNIFORM", "u_hard"))
    d_e3_nr = _diffs(v3("EXT16_SURVIVAL_RETAIN", "u_hard"), v3("EXT16_NO_REUSE_LONG", "u_hard"))
    c_h3a = {
        "checkpoint_parity_exact_all_3_modes": sum(1 for v in e3["checkpoint_continuation_parity"].values() if v["exact_match"]) == 3,
        "indep_promoted_dag_not_proved_all_arms": e3_pb == 0,
        "indep_u_hard_dag_not_proved_all_arms": e3_ub == 0,
        "dangling_or_cyclic_errors_all_arms": sum(r["final"]["dangling_or_cyclic_errors"] for lst in e3["arms"].values() for r in lst) == 0,
        "all_arms_exec_alloc_spread_le_tol": all(v["spread"] <= e3_tol for v in e3["per_seed_alloc_spread"].values()),
        "indep_p16_laws_not_proved": e3_p16_law_bad == 0,
        "indep_p16_laws_prim_ks_violations": e3_p16_law_ks == 0,
        "indep_ground_sub_audit_refuted": e3_gs_ref == 0,
        "jaccard_surv_vs_no_reuse_lt_0_15": sum(1 for j in j_vals if j < 0.15) == 7,
        "ext16_surv_minus_uniform_u_hard": sum(1 for d in d_e3_u if d >= 6) >= 6,
        "ext16_surv_minus_uniform_u_hard_p": exact_wilcoxon_onesided_gt(d_e3_u) <= alpha,
        "ext16_surv_minus_no_reuse_u_hard": sum(1 for d in d_e3_nr if d >= 6) >= 6,
        "ext16_surv_minus_no_reuse_u_hard_p": exact_wilcoxon_onesided_gt(d_e3_nr) <= alpha,
    }
    indep_verdicts["H3a"] = {"verdict": "SUPPORTED" if all(c_h3a.values()) else "NOT_SUPPORTED", "criteria_pass": c_h3a}

    e4_tol = int(reg_e4["online_law_feedback_config"]["alloc_parity_tolerance"])
    tm_sv = [r["final"]["online_law_evals_saved"] for r in fb_arms["LAW_FB_TOTAL_MATCHED"]]
    em_sv = [r["final"]["online_law_evals_saved"] for r in fb_arms["LAW_FB_EXEC_MATCHED_DIAG"]]
    c_h4a = {
        "total_matched_online_traces_not_proved": e4_tm_bad == 0,
        "exec_matched_online_traces_not_proved": e4_em_bad == 0,
        "online_semantic_check_refuted": e4_nf_ref == 0,
        "total_matched_evals_saved": sum(1 for x in tm_sv if x >= 20) >= 6,
        "exec_matched_evals_saved": sum(1 for x in em_sv if x >= 20) >= 6,
        "total_matched_budget_parity_le_tol": all(r["delta_tot"] <= e4_tol for r in indep_roi),
    }
    indep_verdicts["H4a"] = {"verdict": "SUPPORTED" if all(c_h4a.values()) else "NOT_SUPPORTED", "criteria_pass": c_h4a}

    d_tm_b = _diffs(
        [r["final"]["u_hard"] for r in fb_arms["LAW_FB_TOTAL_MATCHED"]],
        [r["final"]["u_hard"] for r in fb_arms["BASE_NO_LAW"]],
    )
    b_uh = (sum(1 for d in d_tm_b if d >= 2) >= 6) and (exact_wilcoxon_onesided_gt(d_tm_b) <= alpha)
    b_rec = sum(1 for r in indep_roi if r["recouped"]) >= 6
    c_h4b = {
        "branch_u_hard": b_uh,
        "branch_alloc_recoup": b_rec,
        "u_hard_gain_or_alloc_recoup": b_uh or b_rec,
    }
    indep_verdicts["H4b"] = {"verdict": "SUPPORTED" if (b_uh or b_rec) else "NOT_SUPPORTED", "criteria_pass": c_h4b}

    if summary["verdicts"] != indep_verdicts:
        for hid in sorted(indep_verdicts.keys()):
            if summary["verdicts"].get(hid) != indep_verdicts[hid]:
                errors.append(f"Verdict mismatch on {hid}: summary={summary['verdicts'].get(hid)} indep={indep_verdicts[hid]}")

    n_sup = sum(1 for v in indep_verdicts.values() if v["verdict"] == "SUPPORTED")
    n_nsup = len(indep_verdicts) - n_sup
    if summary["verdict_counts"] != {"SUPPORTED": n_sup, "NOT_SUPPORTED": n_nsup, "TOTAL": len(indep_verdicts)}:
        errors.append(f"verdict_counts mismatch: {summary['verdict_counts']}")

    # 11. Optional deterministic --replay parity check
    if do_replay:
        scale_val = summary["scale"]
        with tempfile.TemporaryDirectory(prefix="fkc037_replay_") as td:
            cmd = [
                sys.executable, "-B", "-m", "fkc037.run",
                "--scale", str(scale_val),
                "--package", td,
            ]
            cp = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            if cp.returncode != 0:
                errors.append(f"Replay exited {cp.returncode}: {cp.stderr[-400:]}")
            else:
                rpkg = pathlib.Path(td)
                rsum = parse_strict_json((rpkg / "summary.json").read_bytes())
                if dumps_strict_json(strip_clocks(rsum), sort_keys=True) != dumps_strict_json(strip_clocks(summary), sort_keys=True):
                    errors.append("Replay summary.json (clock-stripped) mismatch")
                with zipfile.ZipFile(rpkg / "run.zip", "r") as rzf:
                    for fn, orig in (("e1.json", e1), ("e2.json", e2), ("e3.json", e3), ("e4.json", e4)):
                        robj = parse_strict_json(rzf.read(fn))
                        if dumps_strict_json(strip_clocks(robj), sort_keys=True) != dumps_strict_json(strip_clocks(orig), sort_keys=True):
                            errors.append(f"Replay {fn} (clock-stripped) mismatch")

    dt = round(time.perf_counter() - t0, 3)
    status = "PASS" if not errors else "FAIL"
    print(f"[FKC-037 VERIFY] {status} in {dt}s | scale={summary['scale']} | pkg={pkg}")
    print(
        f"  E1: controls=({sem_ok}/3 REF, {inv_ok}/10 INV, {div_ok}/2 DIV, {drw_ok}/2 DRW) "
        f"lazy_iso={not _LAZY_CORE_LOADED and not _LAZY_ENGINE_LOADED} "
        f"fkc036_live={not skip_fkc036_live}"
    )
    print(
        f"  DAGs proved: E2=({e2_pp} prom, {e2_up} uh) "
        f"E3=({e3_pp} prom, {e3_up} uh) E4=({e4_pp} prom, {e4_up} uh) | bad={e2_pb+e2_ub+e3_pb+e3_ub+e4_pb+e4_ub}"
    )
    print(
        f"  E3 laws: P8={e3_p8_law_p} (bad={e3_p8_law_bad}, ks={e3_p8_law_ks}) "
        f"P16={e3_p16_law_p} (bad={e3_p16_law_bad}, ks={e3_p16_law_ks})"
    )
    print(
        f"  E4 online traces: TM={e4_tm_p} (bad={e4_tm_bad}) EM={e4_em_p} (bad={e4_em_bad}) "
        f"nf_ref={e4_nf_ref} nf_unr={e4_nf_unr}"
    )
    print(f"  Verdicts ({n_sup} SUPPORTED / {n_nsup} NOT_SUPPORTED): " +
          ", ".join(f"{h}={indep_verdicts[h]['verdict']}" for h in sorted(indep_verdicts)))
    if do_replay and not any("Replay" in e for e in errors):
        print("  Replay: BIT-EXACT (clock-stripped) PASS")
    if errors:
        print(f"  ERRORS ({len(errors)}):")
        for e in errors[:30]:
            print(f"    - {e}")
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description="Independent verifier for FKC-037 results.")
    ap.add_argument("--pkg", type=str, default="fkc037/results", help="Directory containing run.zip, summary.json, SHA256SUMS.")
    ap.add_argument("--allow-dirty", action="store_true", help="Skip clean-tree and on-disk code_sha256 check (for smoke runs).")
    ap.add_argument("--skip-fkc036-live", action="store_true", help="Check FKC-036 SHA-256 only without re-auditing its inner payloads.")
    ap.add_argument("--replay", action="store_true", help="Re-run fkc037.run at matching scale and assert clock-stripped exact parity.")
    args = ap.parse_args()
    sys.exit(verify_package(args.pkg, allow_dirty=args.allow_dirty, skip_fkc036_live=args.skip_fkc036_live, do_replay=args.replay))


if __name__ == "__main__":
    main()
