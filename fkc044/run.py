"""FKC-044 runner: coherent construction and revision (Core v1.8.0).

Studies (registered in fkc044/registry/PROTOCOL.json and HYPOTHESES.json):
  E1  integrity, remediation and mechanism-correctness battery on the fixture seed.
  E2  matched experience stream: one feedback-free exploration stream per seed; every registered
      arm's OnlineTheory processes the same observations; theories frozen at the freeze period are
      evaluated on ground relations of observations made after freezing.
  E3  closed-loop development with law feedback into exploration.

python -B -u -m fkc044.run --out-dir <dir> [--pilot [--scale S] [--seeds a,b] [--studies E1,E2,E3]] [--workers N]

Without --pilot the run executes exactly the registered confirmatory seeds and studies at the registered
scale, from a clean tree with a locked registry; with --pilot confirmatory seeds are refused.
"""
import argparse
import ast
import hashlib
import inspect
import json
import multiprocessing as mp
import platform
import random
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import protomind_core  # noqa: E402
from protomind_core import core as C  # noqa: E402
from protomind_core import sk_engine  # noqa: E402
from protomind_core.core import (  # noqa: E402
    AccessibilityGate,
    CoreConfig,
    OnlineTheory,
    PersistentEndoState,
    ProtoMindCore,
    build_entailment_index,
    check_equational_entailment,
    eq_key_str,
    verify_conditional_horn_cert,
    verify_revision_audit_sequence,
)
from protomind_core.verifier import (  # noqa: E402
    VerifyCache,
    VerifyStatus,
    dumps_strict_json,
    pat_has_primitive_ks,
    run_control_battery,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)

PHASE_DIR = REPO / "fkc044"
REG_DIR = PHASE_DIR / "registry"
REG_FILES = ("PROTOCOL.json", "HYPOTHESES.json")
EVAL_BUDGETS = json.loads((REG_DIR / "PROTOCOL.json").read_text(encoding="utf-8"))["evaluator_budgets"]
CODE_FILES = (
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/core.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "fkc044/__init__.py",
    "fkc044/run.py",
    "fkc044/verify.py",
    "fkc044/diagnostics/equiv_digest.py",
)
PER_RUN_CONFIG_FIELDS = (
    "seed",
    "periods",
    "allocs_per_period",
    "law_refresh_periods",
    "online_law_feedback",
    "law_feedback_source",
    "online_theory_mode",
    "coherent_gate",
    "coherent_delta",
    "coherent_schedule",
)
REVISION_MODES = ("revise_v17", "coherent")
OPERATIONAL_DICT_KEYS = (
    "mode",
    "active_red",
    "active_bal",
    "dormant_red",
    "dormant_bal",
    "teids",
    "processed_keys",
    "examined_keys",
    "processed_ground_keys",
    "processed_ref_keys",
    "processed_n_tools",
)
FIVE = ("tested", "proved", "refuted", "invalid", "unresolved")


# --------------------------------------------------------------------------------------------
# Generic utilities
# --------------------------------------------------------------------------------------------

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def jdump(obj):
    return dumps_strict_json(obj, sort_keys=True, separators=(",", ":"))


def load_strict_json(path):
    def _reject(tok):
        raise ValueError(f"Non-finite JSON constant {tok!r} in {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)


def load_registries(require_lock):
    proto = load_strict_json(REG_DIR / "PROTOCOL.json")
    hyps = load_strict_json(REG_DIR / "HYPOTHESES.json")
    hashes = {fn: sha256_file(REG_DIR / fn) for fn in REG_FILES}
    sum_path = REG_DIR / "REGISTRATION_SHA256SUMS"
    locked = False
    if sum_path.exists():
        listed = {}
        for line in sum_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dg, fn = line.split()
                listed[fn] = dg
        locked = all(listed.get(fn) == hashes[fn] for fn in REG_FILES)
        hashes["REGISTRATION_SHA256SUMS"] = sha256_file(sum_path)
    if require_lock and not locked:
        raise RuntimeError("Registration is not locked or REGISTRATION_SHA256SUMS does not match")
    return proto, hyps, hashes, locked


def git_info():
    def _g(*a):
        return subprocess.check_output(["git", *a], cwd=str(REPO), text=True).strip()
    head = _g("rev-parse", "HEAD")
    status = _g("status", "--porcelain")
    dirty = sorted(line[3:] for line in status.splitlines() if line.strip())
    return {"git_head": head, "dirty_files": dirty, "code_or_registry_dirty": bool(dirty)}


def wilcoxon_gt(diffs):
    """Exact one-sided Wilcoxon signed-rank test (H1: median > 0), zero-drop, exact rational mid-ranks."""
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
    ge = 0
    for mask in range(1 << n):
        w = Fraction(0)
        for k in range(n):
            if (mask >> k) & 1:
                w += ranks[k]
        if w >= obs:
            ge += 1
    return float(Fraction(ge, 1 << n))


def directed_test(diffs):
    return {
        "diffs": [round(float(d), 6) for d in diffs],
        "positive": int(sum(1 for d in diffs if d > 0)),
        "ties": int(sum(1 for d in diffs if d == 0)),
        "negative": int(sum(1 for d in diffs if d < 0)),
        "p": round(wilcoxon_gt(diffs), 8),
        "mean_diff": round(float(sum(Fraction(str(d)) for d in diffs) / len(diffs)), 6) if diffs else 0.0,
    }


def pairwise_matrix(arms, values):
    mat = {}
    for a in arms:
        mat[a] = {}
        for b in arms:
            if a != b:
                mat[a][b] = directed_test([x - y for x, y in zip(values[a], values[b])])
    return mat


def eval_criteria(criteria, observed):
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
            ok = val is target
        else:
            ok = val == target
        details[key] = {"expected": target, "observed": val, "ok": bool(ok)}
        all_ok = all_ok and bool(ok)
    return ("SUPPORTED" if all_ok else "NOT_SUPPORTED"), details


def find_missing_boundaries(obj):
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
            for i, it in enumerate(cur):
                _walk(it, f"{pth}[{i}]")

    _walk(obj, "")
    return missing, int(found[0])


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------

def schedule(proto, scale):
    rc = proto["rollout_config"]
    every = int(rc["law_refresh_every"])
    periods = int(rc["periods"]) if scale >= 1.0 else max(2 * every, int(round(int(rc["periods"]) * scale)))
    if periods % every:
        periods = (periods // every + 1) * every
    allocs = max(15000, int(round(int(rc["allocs_per_period"]) * scale)))
    refs = list(range(every, periods + 1, every))
    return periods, allocs, refs, periods - every


def build_cfg(seed, proto, arm, scale, feedback):
    periods, allocs, refs, _ = schedule(proto, scale)
    acfg = proto["arms"][arm]
    kw = dict(proto["core_config_fixed"])
    kw.update(
        seed=int(seed),
        periods=int(periods),
        allocs_per_period=int(allocs),
        law_refresh_periods=list(refs),
        online_law_feedback=bool(feedback),
        law_feedback_source="endogenous_unified" if feedback else "none",
        online_theory_mode=str(acfg["online_theory_mode"]),
        coherent_gate=bool(acfg["coherent_gate"]),
        coherent_delta=bool(acfg["coherent_delta"]),
        coherent_schedule=bool(acfg["coherent_schedule"]),
    )
    return CoreConfig(**kw)


def config_registration_mismatches(proto, cfg):
    d = json.loads(jdump(cfg.to_dict()))
    expected_fields = set(proto["core_config_fixed"]) | set(PER_RUN_CONFIG_FIELDS)
    bad = sorted(set(d) ^ expected_fields)
    for k, v in proto["core_config_fixed"].items():
        if k in d and d[k] != v:
            bad.append(k)
    return bad


def live_function_defaults():
    targets = {
        "ProtoMindCore.expand_equational_knowledge": ProtoMindCore.expand_equational_knowledge,
        "ProtoMindCore.revise_knowledge_state": ProtoMindCore.revise_knowledge_state,
        "ProtoMindCore.discover_scoped_knowledge": ProtoMindCore.discover_scoped_knowledge,
        "PersistentEndoState.__init__": PersistentEndoState.__init__,
        "PersistentEndoState.update": PersistentEndoState.update,
        "PersistentEndoState.refuted_candidates_list": PersistentEndoState.refuted_candidates_list,
        "AccessibilityGate.__init__": AccessibilityGate.__init__,
        "check_equational_entailment": check_equational_entailment,
    }
    out = {}
    for name, fn in targets.items():
        out[name] = {
            p.name: json.loads(jdump(p.default))
            for p in inspect.signature(fn).parameters.values()
            if p.default is not inspect.Parameter.empty
        }
    return out


def make_endo_state(cfg):
    return PersistentEndoState(
        max_tree_leaves=int(cfg.endo_max_tree_leaves),
        max_pat_size=int(cfg.endo_max_pat_size),
        min_shared_support=int(cfg.endo_min_shared_support),
        min_erase_support=int(cfg.endo_min_erase_support),
        lgg_bucket_cap=int(cfg.endo_lgg_bucket_cap),
        min_lgg_support=int(cfg.endo_min_lgg_support),
        max_lift_vars=int(cfg.endo_max_lift_vars),
        subsumption_max_steps=int(cfg.endo_subsumption_max_steps),
        propagate_old_edges=True,
        compact_storage=True,
    )


def acc_params(proto):
    tc = proto["core_config_fixed"]
    return {
        "rw_steps": int(tc["online_revision_rw_steps"]),
        "max_nodes": int(tc["online_revision_phase2_max_nodes"]),
        "max_term_size": int(tc["online_revision_phase2_max_term_size"]),
        "short_steps": int(tc["online_revision_phase2_short_steps"]),
    }


# --------------------------------------------------------------------------------------------
# Witness replay and archive-derived measurements
# --------------------------------------------------------------------------------------------

def _is_balanced_law(l, r):
    return C._psize(l) == C._psize(r)


def replay_steps(start, steps, allowed_keys):
    cur = start
    for st in steps:
        rl, rr = st["rule_lhs"], st["rule_rhs"]
        if eq_key_str(rl, rr) not in allowed_keys:
            return None
        if st.get("direction", "fwd") == "bwd" and not _is_balanced_law(rl, rr):
            return None
        nxt = C._apply_embedded_step(cur, st)
        if nxt is None:
            return None
        cur = nxt
    return cur


def gate_witness_ok(lhs, rhs, cls, wit, w_keys, dormant_keys, short_steps):
    if wit is None:
        return False
    k = eq_key_str(lhs, rhs)
    if cls == "MEMBER":
        return k in w_keys
    if cls == "DORMANT_MEMBER":
        return k in dormant_keys
    if cls in ("J", "EQ"):
        ln = replay_steps(lhs, wit["left_trace"], w_keys)
        rn = replay_steps(rhs, wit["right_trace"], w_keys)
        if ln is None or rn is None:
            return False
        for st in wit["left_trace"] + wit["right_trace"]:
            if not (C._psize(st["rule_rhs"]) < C._psize(st["rule_lhs"])) or st.get("direction", "fwd") != "fwd":
                return False
        if cls == "J":
            return ln == rn and ln == wit["meeting_term"]
        ori = C._orient_law(ln, rn)
        return ori is not None and eq_key_str(ori[0], ori[1]) in w_keys and ln == wit["left_nf"] and rn == wit["right_nf"]
    if cls in ("S", "L"):
        ln = replay_steps(lhs, wit["left_steps"], w_keys)
        rn = replay_steps(rhs, wit["right_steps"], w_keys)
        if ln is None or rn is None or ln != rn or ln != wit["meeting_term"]:
            return False
        n = len(wit["left_steps"]) + len(wit["right_steps"])
        return n <= short_steps if cls == "S" else n > short_steps
    return False


def removal_witness_rules(ev):
    act = ev["action"]
    keys = set()
    if act in ("DELETE_JOINABLE", "DELETE_EQUIVALENT") or act.startswith("MODIFY_"):
        for st in ev.get("left_trace", []) + ev.get("right_trace", []):
            keys.add(eq_key_str(st["rule_lhs"], st["rule_rhs"]))
        if act == "DELETE_EQUIVALENT":
            keys.add(eq_key_str(ev["oriented_lhs"], ev["oriented_rhs"]))
        if act.startswith("MODIFY_"):
            keys.add(eq_key_str(ev["new_lhs"], ev["new_rhs"]))
        return keys
    if act in ("DELETE_ENTAILED_SHORT", "DORMANT_DELETE_NOW_SHORT"):
        for st in ev.get("left_steps", []) + ev.get("right_steps", []):
            keys.add(eq_key_str(st["rule_lhs"], st["rule_rhs"]))
        return keys
    return None


def cycle_keysets(cy):
    return {
        "period": int(cy["period"]),
        "X": set(cy["revision_input_keys"]),
        "Cin": set(cy["carried_in_keys"]),
        "Din": set(cy["dormant_in_keys"]),
        "B": set(cy["base_keys"]),
        "A": set(cy["active_out_keys"]),
        "D": set(cy["dormant_out_keys"]),
        "W": set(cy["expansion_input_keys"]),
    }


def churn_metrics(cycles, removal_wits):
    removed = {}
    last_wit = {}
    per = []
    tot = Counter()
    for cy in sorted(cycles, key=lambda c: c["period"]):
        new = cy["X"] - cy["Cin"]
        c = Counter()
        for k in new:
            if k in removed:
                c["base" if k in cy["B"] else "derived"] += 1
                wk = last_wit.get(k)
                if wk is None:
                    c["witness_unrecorded"] += 1
                elif wk <= cy["W"]:
                    c["witness_intact"] += 1
                else:
                    c["witness_broken"] += 1
        after = cy["A"] | cy["D"]
        c["same_cycle_removed_new"] = len(new - after)
        c["new_materialised"] = len(new)
        per.append({"period": cy["period"], **{k: int(c[k]) for k in (
            "base", "derived", "witness_intact", "witness_broken", "witness_unrecorded",
            "same_cycle_removed_new", "new_materialised")}})
        tot.update(c)
        wits = removal_wits.get(cy["period"], {})
        for k in (cy["Cin"] | cy["X"] | cy["Din"]) - after:
            removed[k] = cy["period"]
            if k in wits:
                last_wit[k] = wits[k]
            else:
                last_wit.pop(k, None)
        for k in after:
            removed.pop(k, None)
    return {
        "per_cycle": per,
        "rematerialised_total": int(tot["base"] + tot["derived"]),
        "rematerialised_base": int(tot["base"]),
        "rematerialised_derived": int(tot["derived"]),
        "witness_intact": int(tot["witness_intact"]),
        "witness_broken": int(tot["witness_broken"]),
        "witness_unrecorded": int(tot["witness_unrecorded"]),
        "same_cycle_removed_new": int(tot["same_cycle_removed_new"]),
        "new_materialised": int(tot["new_materialised"]),
    }


def law_shape_stats(laws):
    if not laws:
        return {"n": 0, "mean_size": None, "nvars_hist": {}, "multivar_share": None}
    sizes = [C._psize(d["lhs"]) + C._psize(d["rhs"]) for d in laws]
    nv = Counter(len(C.pat_vars(d["lhs"]) | C.pat_vars(d["rhs"])) for d in laws)
    return {
        "n": len(laws),
        "mean_size": round(sum(sizes) / len(sizes), 6),
        "nvars_hist": {str(k): int(v) for k, v in sorted(nv.items())},
        "multivar_share": round(sum(v for k, v in nv.items() if k >= 2) / len(laws), 6),
    }


class AuditCollector:
    """Writes every audit blob to the archive and derives measurements from the archived bytes."""

    def __init__(self, zf, prefix, core_ref, ldb_cache, acc):
        self.zf = zf
        self.prefix = prefix
        self.core_ref = core_ref
        self.ldb_cache = ldb_cache
        self.acc = acc
        self.cycles = []
        self.removal_wits = {}
        self.counts = Counter()
        self.integrity = Counter()
        self.mod_examples = []
        self.examined = Counter()
        self.snapshots = []

    def _ldb(self, teids):
        key = tuple(int(e) for e in teids)
        if key not in self.ldb_cache:
            core = self.core_ref[0]
            dag = core.export_minimal_dag(list(key))
            dbm, ref, inv, unr = verify_sk_dag_nodes(dag, **EVAL_BUDGETS["tool_dag"])
            if ref or inv or unr:
                raise RuntimeError("tool DAG failed verification")
            self.ldb_cache[key] = [dbm[e] for e in key]
        return self.ldb_cache[key]

    def __call__(self, kind, period, blob):
        if type(blob) is not bytes:
            self.integrity["non_bytes_audit_blobs"] += 1
            blob = bytes(blob)
        self.zf.writestr(f"{self.prefix}/P{int(period):02d}_{kind}.json", blob)
        self.counts[kind] += 1
        self.counts["bytes"] += len(blob)
        obj = json.loads(blob)
        if kind == "cycle":
            self._on_cycle(obj)
        elif kind == "revision":
            self._on_revision(int(period), obj)
        elif kind == "snapshot":
            self._on_snapshot(obj)
        elif kind == "trace":
            self.counts["trace_records"] += len(obj)
        del obj

    def _on_snapshot(self, s):
        teids = s["tool_eids"]
        for lw in s["laws"]:
            if lw.get("status") != VerifyStatus.PROVED.value or pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                self.integrity["snapshot_non_proved_or_ks"] += 1
        for key in ("status_5key_cum", "theory_5key_cum"):
            v = s[key]
            if v["tested"] != v["proved"] + v["refuted"] + v["invalid"] + v["unresolved"]:
                self.integrity["snapshot_5key_mismatch"] += 1
        self.snapshots.append({"period": s["period"], "laws": len(s["laws"]), "carried_out": s["carried_laws_out_count"],
                               "dormant_out": s["dormant_laws_out_count"]})

    def _on_cycle(self, cy):
        ks = cycle_keysets(cy)
        self.cycles.append(ks)
        short = int(self.acc["short_steps"])
        for b in cy["base_gate"]:
            self.integrity["base_gate_decisions"] += 1
            if b["class"] != "NONE":
                self.integrity["base_gate_witnesses"] += 1
                if not gate_witness_ok(b["lhs"], b["rhs"], b["class"], b["witness"], ks["Cin"], ks["Din"], short):
                    self.integrity["gate_witness_failures"] += 1
        for g in cy["expansion"]["gate"]["witness_samples"]:
            self.integrity["expansion_gate_witnesses"] += 1
            if not gate_witness_ok(g["lhs"], g["rhs"], g["class"], g["witness"], ks["W"], ks["Din"], short):
                self.integrity["gate_witness_failures"] += 1
        if not set(cy["processed_keys_out"]) <= (ks["A"] & ks["W"]) and cy["flags"]["delta"]:
            self.integrity["processed_not_subset"] += 1
        if not set(cy["examined_keys_out"]) <= ks["A"]:
            self.integrity["examined_not_subset"] += 1
        teids = cy["tool_eids"]
        for lw in cy["expansion"]["new_min"]:
            if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                self.integrity["ks_in_new_laws"] += 1
        missing, found = find_missing_boundaries({"cycle": cy})
        self.integrity["accounting_boundary_missing"] += len(missing)
        self.integrity["accounting_boundary_found"] += found

    def _on_revision(self, period, aud):
        ldb = self._ldb(aud["tool_eids"])
        vs = verify_revision_audit_sequence(aud, ldb, aud["tool_eids"], verify_modified=True)
        self.integrity["revision_cycles"] += 1
        self.integrity["revision_witness_failures"] += len(vs["witness_failures"])
        self.integrity["revision_modified_reproof_failures"] += int(vs["mod_reproof_failures"])
        self.integrity["revision_bad_epistemic"] += int(vs["bad_epistemic"])
        self.integrity["revision_final_state_mismatch"] += 0 if vs["exact_match"] else 1
        self.integrity["deleted_keys_in_operational"] += len(vs["leaked_deleted"])
        if aud["entailment_mode"] != "2_valued_bounded_no_cm":
            self.integrity["entailment_mode_label_violations"] += 1
        wits = {}
        for ev in aud["decision_log"]:
            act = ev["action"]
            if act == "REACTIVATE_NOT_ENTAILED":
                self.integrity["stale_reactivation_label"] += 1
            if ev.get("entailment_status") == "NOT_ENTAILED_ESTABLISHED" or act == "MAINTAIN_INDEPENDENT_CM":
                self.integrity["entailment_mode_label_violations"] += 1
            if ev.get("epistemic_status") in ("REFUTED", "INVALID_EVIDENCE"):
                self.integrity["theorems_labeled_refuted_or_invalid"] += 1
            wk = removal_witness_rules(ev)
            if wk is not None:
                wits[eq_key_str(ev["orig_lhs"], ev["orig_rhs"])] = wk
            if act.startswith("MODIFY_") and len(self.mod_examples) < 40:
                self.mod_examples.append({
                    "period": period,
                    "action": act,
                    "orig": [ev["orig_lhs"], ev["orig_rhs"]],
                    "new": [ev["new_lhs"], ev["new_rhs"]],
                    "revision_parents": ev.get("revision_parents"),
                })
        sc = aud["summary_counts"]
        self.examined["examined"] += int(sc.get("phase2_examined", 0))
        self.examined["skipped_previously_examined"] += int(sc.get("phase2_skipped_previously_examined", 0))
        self.examined["deferred_budget"] += int(sc.get("phase2_deferred_budget", 0))
        self.removal_wits[period] = wits
        missing, found = find_missing_boundaries({"revision": aud})
        self.integrity["accounting_boundary_missing"] += len(missing)
        self.integrity["accounting_boundary_found"] += found


def theory_wall(th):
    return round(float(th.ledger["refresh_wall_sec"]) - float(th.audit_ledger["audit_emit_wall_sec"]), 6)


def theory_vops(th):
    return int(th.ledger["expansion_verifier_db_ops"]) + int(th.ledger["revision_verifier_db_ops"])


def audit_coverage_violations(th, col, revision_arm, expected_cycles=None):
    """Every executed refresh produced exactly one cycle audit (and one revision audit in revision arms)."""
    n = int(th.ledger["cycles"])
    bad = int(n < 1)
    bad += int(col.counts["cycle"] != n)
    bad += int(col.counts["revision"] != (n if revision_arm else 0))
    bad += int(int(col.integrity["revision_cycles"]) != (n if revision_arm else 0))
    if expected_cycles is not None:
        bad += int(n != int(expected_cycles))
    return bad


def hit_count_keys_outside_theory(core):
    th = core.online_theory
    held = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in th.active_red + th.active_bal + th.dormant_red + th.dormant_bal}
    return sum(1 for k in core.online_law_hit_counts if k not in held)


def core_operational_bytes(core):
    return len(jdump({
        "online_theory": core.online_theory.operational_dict(),
        "online_law_hit_counts": core.online_law_hit_counts,
        "online_law_snapshot": core.online_law_snapshot,
    }).encode("utf-8"))


def operational_law_integrity(th):
    bad = 0
    teids = th.teids
    for lw in th.active_red + th.active_bal + th.dormant_red + th.dormant_bal:
        if lw.get("status") != VerifyStatus.PROVED.value or pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
            bad += 1
    return bad


# --------------------------------------------------------------------------------------------
# Prospective evaluation (E2)
# --------------------------------------------------------------------------------------------

def edge_ground_map(raw_edges, rep_tree, tool_eids, max_pat_size):
    gk_edges = {}
    gk_pair = {}
    for fi, ai, eid in raw_edges:
        rf, ra, re_ = rep_tree.get(int(fi)), rep_tree.get(int(ai)), rep_tree.get(int(eid))
        if rf is None or ra is None or re_ is None:
            continue
        lt = [rf, ra]
        if lt == re_ or C._psize(lt) > int(max_pat_size) or C._psize(re_) > int(max_pat_size):
            continue
        ori = C._orient_law(lt, re_)
        if ori is None or ori[2] != 0:
            continue
        ol, or_, _nv = ori
        if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
            continue
        gk = eq_key_str(ol, or_)
        gk_edges.setdefault(gk, []).append([int(fi), int(ai), int(eid)])
        gk_pair.setdefault(gk, [ol, or_])
    return gk_edges, gk_pair


def classify_new_ground(old_edges, old_rep, new_edges, new_rep, tool_eids, max_pat_size):
    old_set = {(int(a), int(b), int(c)) for a, b, c in old_edges}
    old_map, _ = edge_ground_map(old_edges, old_rep, tool_eids, max_pat_size)
    new_map, new_pair = edge_ground_map(new_edges, new_rep, tool_eids, max_pat_size)
    all_new, mixed, old_only = {}, {}, {}
    for gk in sorted(new_map):
        if gk in old_map:
            continue
        uniq = sorted({(int(a), int(b), int(c)) for a, b, c in new_map[gk]})
        n_old = sum(1 for e in uniq if e in old_set)
        rec = {"pair": new_pair[gk], "edges": [list(e) for e in uniq]}
        if n_old == 0:
            all_new[gk] = rec
        elif n_old == len(uniq):
            old_only[gk] = rec
        else:
            mixed[gk] = rec
    return set(old_map), all_new, mixed, old_only


def evaluate_frozen(frozen, eval_items, acc):
    g_r = AccessibilityGate(frozen["active_red"], [], **acc)
    g_all = AccessibilityGate(frozen["active_red"], frozen["active_bal"], **acc)
    join_r, accx = [], []
    by_class = Counter()
    for it in eval_items:
        gl, gr = it["lhs"], it["rhs"]
        c1, w1 = g_r.classify(gl, gr, with_witness=True)
        if c1 in ("MEMBER", "J"):
            join_r.append({"key": it["key"], "class": c1, "witness": w1})
        c2, w2 = g_all.classify(gl, gr, with_witness=True)
        by_class[c2] += 1
        if c2 in ("MEMBER", "J", "EQ", "S", "L"):
            accx.append({"key": it["key"], "class": c2, "witness": w2})
    n = len(eval_items)
    return {
        "n_eval": n,
        "join_r_count": len(join_r),
        "acc_count": len(accx),
        "join_r_rate": round(len(join_r) / n, 8) if n else 0.0,
        "acc_rate": round(len(accx) / n, 8) if n else 0.0,
        "acc_by_class": {k: int(v) for k, v in sorted(by_class.items())},
        "join_r_explained": join_r,
        "acc_explained": accx,
    }


def run_e2_seed(seed, proto, scale, zf):
    t_all = time.perf_counter()
    periods, _allocs, refs, freeze = schedule(proto, scale)
    arms = list(proto["e2"]["arms"])
    acc = acc_params(proto)
    stream = ProtoMindCore(build_cfg(seed, proto, "STREAM", scale, feedback=False))
    endo = make_endo_state(stream.cfg)
    theories = {a: OnlineTheory(build_cfg(seed, proto, a, scale, feedback=False)) for a in arms}
    core_ref = [stream]
    ldb_cache = {}
    collectors = {a: AuditCollector(zf, f"e2/{a}", core_ref, ldb_cache, acc) for a in arms}
    per_cycle = {a: [] for a in arms}
    frozen = {}
    frozen_sha = {}
    snap_old = None
    refresh_log = []
    endo_wall = 0.0
    eval_demand_calls = [0]
    orig_ev_c, orig_ev_s = C.eval_demand, sk_engine.eval_demand
    in_refresh = [False]

    def _ev(*a, **k):
        if in_refresh[0]:
            eval_demand_calls[0] += 1
        return orig_ev_c(*a, **k)

    C.eval_demand = _ev
    sk_engine.eval_demand = _ev
    try:
        for p in range(1, periods + 1):
            stream.step_period()
            if p in refs and len(stream.promoted_tool_eids) >= 4:
                t0 = time.perf_counter()
                eres = endo.update(stream, verify_direct_mult_all=False, verify_ground_sample_count=0,
                                   classify_weak=False, accumulate_ledger=True, measure_state_bytes=True)
                endo_wall += time.perf_counter() - t0
                refresh_log.append({
                    "period": p,
                    "n_tools": len(eres["tool_eids"]),
                    "base_reducing": len(eres["tier2a_reducing_min"]),
                    "base_balanced": len(eres["tier2b_balanced_min"]),
                })
                for a in arms:
                    th = theories[a]
                    in_refresh[0] = True
                    _sr, cyc = th.refresh(stream, endo, eres, p, audit_sink=collectors[a])
                    in_refresh[0] = False
                    opd = th.operational_dict()
                    if tuple(sorted(opd)) != tuple(sorted(OPERATIONAL_DICT_KEYS)):
                        collectors[a].integrity["operational_dict_key_mismatch"] += 1
                    op_blob = jdump(opd).encode("utf-8")
                    per_cycle[a].append({
                        "period": p,
                        "active": len(th.active_red) + len(th.active_bal),
                        "active_red": len(th.active_red),
                        "active_bal": len(th.active_bal),
                        "dormant": len(th.dormant_red) + len(th.dormant_bal),
                        "op_bytes": len(op_blob),
                        "metadata_counts": th.counts(),
                        "revision_input": int(cyc["revision_input_count"]),
                        "gate_not_materialised": int(cyc["gate_not_materialised"]),
                        "base_gate_not_materialised": int(cyc["base_gate_not_materialised"]),
                        "theory_wall_cum": theory_wall(th),
                        "theory_vops_cum": theory_vops(th),
                    })
                    if p == freeze:
                        zf.writestr(f"e2/{a}/frozen_P{p:02d}.json", op_blob)
                        frozen_sha[a] = sha256_bytes(op_blob)
                        frozen[a] = json.loads(op_blob)
                if p == freeze:
                    snap_old = {
                        "edges": [[int(x), int(y), int(e)] for (x, y), e in sorted(stream.app_cache.items()) if e is not None],
                        "rep": {int(k): v for k, v in endo.rep_tree.items()},
                        "teids": [int(e) for e in stream.promoted_tool_eids],
                        "core_ground_keys": sorted(f"{a}=={b}" for a, b in set(endo.gk_pair) | set(endo.gk_refcount)),
                    }
    finally:
        C.eval_demand, sk_engine.eval_demand = orig_ev_c, orig_ev_s
    if snap_old is None or len(frozen) != len(arms):
        raise RuntimeError(f"seed {seed}: freeze period {freeze} produced no frozen theories")

    new_edges = [[int(x), int(y), int(e)] for (x, y), e in sorted(stream.app_cache.items()) if e is not None]
    new_rep = {int(k): v for k, v in endo.rep_tree.items()}
    teids_end = [int(e) for e in stream.promoted_tool_eids]
    max_pat = int(stream.cfg.endo_max_pat_size)
    old_gks, all_new, mixed, old_only = classify_new_ground(snap_old["edges"], snap_old["rep"], new_edges, new_rep, teids_end, max_pat)
    eval_items = [{"key": k, "lhs": all_new[k]["pair"][0], "rhs": all_new[k]["pair"][1], "edges": all_new[k]["edges"]}
                  for k in sorted(all_new)]
    ev_cfg = proto["e2"]["evaluation"]
    dag_end = stream.export_minimal_dag(teids_end)
    dbm_end, *_ = verify_sk_dag_nodes(dag_end, **EVAL_BUDGETS["tool_dag"])
    ldb_end = [dbm_end[e] for e in teids_end]
    rp_rng = random.Random(int(seed) + int(ev_cfg["reproof_sample_seed_offset"]))
    rp_idx = sorted(rp_rng.sample(range(len(eval_items)), min(int(ev_cfg["reproof_sample_size"]), len(eval_items))))
    reproof_fail = 0
    for i in rp_idx:
        st, _ = verify_open_equiv_db(eval_items[i]["lhs"], eval_items[i]["rhs"], ldb_end, **EVAL_BUDGETS["prospective_reproof"])
        if st != VerifyStatus.PROVED:
            st, _ = verify_open_equiv_db(eval_items[i]["lhs"], eval_items[i]["rhs"], ldb_end, **EVAL_BUDGETS["tool_dag"])
        if st != VerifyStatus.PROVED:
            reproof_fail += 1
    core_seen = set(snap_old["core_ground_keys"])
    key_leak = sum(1 for it in eval_items if it["key"] in core_seen)
    zf.writestr("e2/prospective_inputs.json", jdump({
        "freeze_period": freeze,
        "old_edges": snap_old["edges"],
        "old_rep": {str(k): v for k, v in sorted(snap_old["rep"].items())},
        "old_teids": snap_old["teids"],
        "core_ground_keys_at_freeze": snap_old["core_ground_keys"],
        "new_edges": new_edges,
        "new_rep": {str(k): v for k, v in sorted(new_rep.items())},
        "new_teids": teids_end,
        "max_pat_size": max_pat,
        "eval_keys": [it["key"] for it in eval_items],
        "reproof_sample_indices": rp_idx,
    }).encode("utf-8"))

    arm_res = {}
    for a in arms:
        th = theories[a]
        col = collectors[a]
        ev = evaluate_frozen(frozen[a], eval_items, acc)
        zf.writestr(f"e2/{a}/prospective.json", jdump(ev).encode("utf-8"))
        final_blob = jdump(th.to_dict()).encode("utf-8")
        zf.writestr(f"e2/{a}/final.json", final_blob)
        ch = churn_metrics(col.cycles, col.removal_wits)
        active_laws = th.active_red + th.active_bal
        integ = dict(col.integrity)
        integ["operational_law_violations"] = operational_law_integrity(th)
        integ["audit_coverage_violations"] = audit_coverage_violations(
            th, col, proto["arms"][a]["online_theory_mode"] in REVISION_MODES, expected_cycles=len(refresh_log))
        arm_res[a] = {
            "cycles": per_cycle[a],
            "final_active": len(active_laws),
            "final_dormant": len(th.dormant_red) + len(th.dormant_bal),
            "final_inventory": len(active_laws) + len(th.dormant_red) + len(th.dormant_bal),
            "final_op_bytes": per_cycle[a][-1]["op_bytes"],
            "peak_revision_input": int(th.ledger["peak_revision_input"]),
            "peak_active": int(th.ledger["peak_active"]),
            "theory_wall_sec": theory_wall(th),
            "theory_vops": theory_vops(th),
            "ledger": th.to_dict()["ledger"],
            "audit_ledger": dict(th.audit_ledger),
            "churn": ch,
            "frozen_sha256": frozen_sha[a],
            "frozen_active": len(frozen[a]["active_red"]) + len(frozen[a]["active_bal"]),
            "prospective": {k: ev[k] for k in ("n_eval", "join_r_count", "acc_count", "join_r_rate", "acc_rate", "acc_by_class")},
            "phase2": dict(col.examined),
            "audit_counts": dict(col.counts),
            "integrity": integ,
            "law_shape_final": law_shape_stats(active_laws),
            "modification_examples": col.mod_examples,
        }
    return {
        "seed": int(seed),
        "periods": periods,
        "freeze_period": freeze,
        "refresh_log": refresh_log,
        "stream_discovered_unique": len(stream.discovered),
        "endo_wall_sec": round(endo_wall, 4),
        "eval_set": {
            "all_edges_new": len(all_new),
            "mixed_edges": len(mixed),
            "old_edges_only": len(old_only),
            "key_leakage": int(key_leak),
            "core_ground_keys_at_freeze": len(core_seen),
            "core_ground_keys_in_evaluator_old_map": len(core_seen & old_gks),
            "reproof_sampled": len(rp_idx),
            "reproof_failures": int(reproof_fail),
        },
        "theory_eval_demand_calls": int(eval_demand_calls[0]),
        "arms": arm_res,
        "wall_sec": round(time.perf_counter() - t_all, 3),
    }


def run_e3_seed(seed, proto, scale, zf):
    t_all = time.perf_counter()
    acc = acc_params(proto)
    out = {}
    for a in proto["e3"]["arms"]:
        t0 = time.perf_counter()
        core = ProtoMindCore(build_cfg(seed, proto, a, scale, feedback=True))
        col = AuditCollector(zf, f"e3/{a}", [core], {}, acc)
        core.audit_sink = col
        core.run_all_periods()
        th = core.online_theory
        integ = dict(col.integrity)
        integ["operational_law_violations"] = operational_law_integrity(th)
        integ["audit_coverage_violations"] = audit_coverage_violations(
            th, col, proto["arms"][a]["online_theory_mode"] in REVISION_MODES)
        integ["snapshot_coverage_violations"] = int(len(col.snapshots) != int(th.ledger["cycles"]))
        integ["hit_count_keys_outside_theory"] = (
            hit_count_keys_outside_theory(core) if proto["arms"][a]["online_theory_mode"] == "coherent" else 0)
        integ["dangling_or_cyclic_errors"] = int(core.dangling_or_cyclic_errors)
        overshoot = 0
        for rec in core.period_logs:
            if int(rec["exec_allocs_cum"]) > int(rec["period_target_cap"]):
                overshoot += 1
        integ["budget_overshoot"] = overshoot
        zf.writestr(f"e3/{a}/final.json", jdump(th.to_dict()).encode("utf-8"))
        zf.writestr(f"e3/{a}/period_logs.json", jdump(C._strip_wall_clock(core.period_logs)).encode("utf-8"))
        active_laws = th.active_red + th.active_bal
        out[a] = {
            "discovered_unique": len(core.discovered),
            "final_active": len(active_laws),
            "final_dormant": len(th.dormant_red) + len(th.dormant_bal),
            "final_inventory": len(active_laws) + len(th.dormant_red) + len(th.dormant_bal),
            "final_op_bytes": core_operational_bytes(core),
            "peak_revision_input": int(th.ledger["peak_revision_input"]),
            "peak_active": int(th.ledger["peak_active"]),
            "theory_wall_sec": theory_wall(th),
            "theory_vops": theory_vops(th),
            "ledger": th.to_dict()["ledger"],
            "audit_ledger": dict(th.audit_ledger),
            "churn": churn_metrics(col.cycles, col.removal_wits),
            "online_law_hits": int(core.online_law_hits),
            "online_law_evals_saved": int(core.online_law_evals_saved),
            "online_law_hits_by_source": {str(k): int(v) for k, v in sorted(core.online_law_hits_by_source.items())},
            "snapshots": col.snapshots,
            "online_law_hit_count_keys": len(core.online_law_hit_counts),
            "phase2": dict(col.examined),
            "audit_counts": dict(col.counts),
            "integrity": integ,
            "law_shape_final": law_shape_stats(active_laws),
            "state_digest": core.state_digest(),
            "wall_sec": round(time.perf_counter() - t0, 3),
        }
    return {"seed": int(seed), "arms": out, "wall_sec": round(time.perf_counter() - t_all, 3)}


def run_seed_worker(args):
    seed, proto, scale, out_dir, studies = args
    zpath = Path(out_dir) / f"seed_{seed}.zip"
    res = {"seed": int(seed)}
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        if "E2" in studies:
            res["e2"] = run_e2_seed(seed, proto, scale, zf)
            print(f"[E2] seed={seed} done wall={res['e2']['wall_sec']}s", flush=True)
        if "E3" in studies:
            res["e3"] = run_e3_seed(seed, proto, scale, zf)
            print(f"[E3] seed={seed} done wall={res['e3']['wall_sec']}s", flush=True)
        zf.writestr("seed_result.json", jdump(res).encode("utf-8"))
    return res


# --------------------------------------------------------------------------------------------
# E1
# --------------------------------------------------------------------------------------------

def _control_battery_counts():
    bat = run_control_battery()
    exp_valid = {
        "ipc_valid_non_principal_instance_m4": ("PROVED", "proved_instance"),
        "infer_witness_forged_proved_law_rejected_m1": ("UNRESOLVED", "no_single_step_witness_found"),
        "deep_dag_node_resolved_high_max_depth_d1": ("PROVED", "proved_within_depth"),
    }
    passed = (
        sum(1 for v in bat["semantic_refuted"].values() if v.get("status") == "REFUTED")
        + sum(1 for v in bat["invalid_evidence"].values() if v.get("status") == "INVALID_EVIDENCE")
        + sum(1 for k, (es, er) in exp_valid.items() if bat["valid_soundness"].get(k) == {"status": es, "reason": er})
        + sum(1 for v in bat["divergence_boundary"].values() if v.get("status") == "UNRESOLVED")
        + sum(
            1 for v in bat["diverging_context_rewrites"].values()
            if v.get("nf_status") == "UNRESOLVED" and v.get("structural_status") == "PROVED"
            and v.get("structural_reason") == "proved_structural_weak"
        )
    )
    total = sum(len(bat[k]) for k in ("semantic_refuted", "invalid_evidence", "valid_soundness",
                                       "divergence_boundary", "diverging_context_rewrites"))
    return int(passed), int(total)


def _fkc_imports_in_core():
    n = 0
    for pyf in sorted((REPO / "protomind_core").glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Import):
                n += sum(1 for al in nd.names if al.name.startswith("fkc"))
            elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.startswith("fkc"):
                n += 1
    return n


def _keys_containing(obj, needle):
    hits = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if needle in str(k):
                hits += 1
            hits += _keys_containing(v, needle)
    elif isinstance(obj, list):
        for v in obj:
            hits += _keys_containing(v, needle)
    return hits


def _entailment_index_equivalence(sr_laws, bal_laws, rng, n_queries, acc):
    srp = [(d["lhs"], d["rhs"]) for d in sr_laws]
    balp = [(d["lhs"], d["rhs"]) for d in bal_laws]
    sides = [x for pr in srp + balp for x in pr]
    queries = list(srp + balp)
    for _ in range(int(n_queries)):
        queries.append((rng.choice(sides), rng.choice(sides)))
    mism = 0
    for allow in (False, True):
        idx = build_entailment_index(srp, balp, allow_expanding_steps=allow)
        for l, r in queries:
            kw = dict(max_nodes=acc["max_nodes"], max_term_size=acc["max_term_size"], fwd_rewrite_steps=acc["rw_steps"], allow_expanding_steps=allow)
            a = check_equational_entailment(l, r, srp, balp, **kw)
            b = check_equational_entailment(l, r, srp, balp, index=idx, **kw)
            if jdump(a) != jdump(b):
                mism += 1
    mismatch_raises = False
    try:
        check_equational_entailment([0, 1], 1, srp, balp, allow_expanding_steps=True, index=build_entailment_index(srp, balp, False))
    except ValueError:
        mismatch_raises = True
    return mism, 2 * len(queries), mismatch_raises


def _v17_equivalence(seed, scale, work_dir, parent_commit):
    root = Path(work_dir) / "v17_export"
    zpath = Path(work_dir) / "v17_export.zip"
    subprocess.check_call(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", "-o", str(zpath),
                           parent_commit, "protomind_core", "fkc043/registry"], cwd=str(REPO))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    script = PHASE_DIR / "diagnostics" / "equiv_digest.py"
    results = {}
    for arm in ("FRESH", "RAW", "REVISE"):
        digs = {}
        for tag, rt in (("v17", root), ("v18", REPO)):
            outp = Path(work_dir) / f"equiv_{tag}_{arm}.json"
            subprocess.check_call([sys.executable, "-B", str(script), str(rt), arm, str(seed), str(scale), str(outp)],
                                  cwd=str(REPO), stdout=subprocess.DEVNULL)
            digs[tag] = json.loads(outp.read_text(encoding="utf-8"))
        diffs = sorted(k for k in digs["v17"] if k != "core_version" and digs["v17"][k] != digs["v18"].get(k))
        results[arm] = {"diff_fields": diffs, "v17_version": digs["v17"]["core_version"],
                        "v18_version": digs["v18"]["core_version"],
                        "revision_cycles": len(digs["v18"]["revision_cycles"])}
    return results


def run_e1(proto, out_dir):
    t0 = time.perf_counter()
    e1 = proto["e1"]
    fseed = int(proto["seeds"]["e1_fixture"])
    scale = float(e1["scale"])
    acc = acc_params(proto)
    obs = {}
    rec = {}
    pm = REPO / "protomind_core"
    obs["core_version_ok"] = bool(
        protomind_core.__version__ == proto["core_version_target"]
        and ProtoMindCore.VERSION == proto["core_version_target"]
        and C.__doc__.splitlines()[0].startswith(f"ProtoMindCore v{proto['core_version_target']}")
        and f"(v{proto['core_version_target']})" in protomind_core.__doc__
    )
    obs["sk_engine_pinned_ok"] = sha256_file(pm / "sk_engine.py") == e1["pinned_sha256"]["sk_engine.py"]
    obs["verifier_pinned_ok"] = sha256_file(pm / "verifier.py") == e1["pinned_sha256"]["verifier.py"]
    obs["core_fkc_imports_eq"] = _fkc_imports_in_core()
    lazy = subprocess.check_output([sys.executable, "-B", "-c",
                                    "import sys, protomind_core.verifier; print('protomind_core.core' in sys.modules, 'protomind_core.sk_engine' in sys.modules)"],
                                   cwd=str(REPO), text=True).strip()
    obs["verifier_lazy_import_ok"] = lazy == "False False"
    passed, total = _control_battery_counts()
    obs["control_battery_failures_eq"] = total - passed
    obs["control_battery_total_ge"] = total
    db_ks, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})
    st_raw, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache={})

    class _SubCache(VerifyCache):
        pass

    st_sub, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[db_ks[0]], cache=_SubCache())
    obs["verifycache_forgery_rejected"] = bool(st_raw == VerifyStatus.INVALID_EVIDENCE and st_sub == VerifyStatus.INVALID_EVIDENCE)

    cfg_bad = []
    for arm in proto["arms"]:
        for fb in (False, True):
            cfg_bad += [f"{arm}:{b}" for b in config_registration_mismatches(proto, build_cfg(fseed, proto, arm, 1.0, fb))]
    obs["config_registration_mismatches_eq"] = len(cfg_bad)
    rec["config_registration_mismatches"] = cfg_bad
    live_def = live_function_defaults()
    def_bad = sorted(f"{fn}.{p}" for fn in set(live_def) | set(proto["function_defaults"])
                     for p in set(live_def.get(fn, {})) | set(proto["function_defaults"].get(fn, {}))
                     if live_def.get(fn, {}).get(p, "<missing>") != proto["function_defaults"].get(fn, {}).get(p, "<missing>"))
    obs["function_default_mismatches_eq"] = len(def_bad)
    rec["function_default_mismatches"] = def_bad

    # Fixture closed-loop runs (feedback on)
    zpath = Path(out_dir) / "e1_fixture.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        cfg_coh = build_cfg(fseed, proto, "COHERENT", scale, True)
        core_a = ProtoMindCore(cfg_coh)
        col_a = AuditCollector(zf, "coherent", [core_a], {}, acc)
        delta_checks = Counter()
        orig_expand = core_a.expand_equational_knowledge
        last_delta = {}

        def expand_spy(*a, **k):
            res = orig_expand(*a, **k)
            last_delta["d"] = res["delta"]
            return res

        core_a.expand_equational_knowledge = expand_spy
        orig_refresh = core_a.online_theory.refresh
        ev_calls = [0]
        in_ref = [False]
        orig_ev_c, orig_ev_s = C.eval_demand, sk_engine.eval_demand

        def _ev(*a, **k):
            if in_ref[0]:
                ev_calls[0] += 1
            return orig_ev_c(*a, **k)

        def refresh_spy(*a, **k):
            in_ref[0] = True
            try:
                res = orig_refresh(*a, **k)
            finally:
                in_ref[0] = False
            th = core_a.online_theory
            d = last_delta["d"]
            act = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in th.active_red + th.active_bal}
            delta_checks["cycles"] += 1
            if th.processed_ground_keys != set(d["ground_keys_eligible"]):
                delta_checks["ground_mismatch"] += 1
            if th.processed_ref_keys != set(d["ref_keys_eligible"]):
                delta_checks["ref_mismatch"] += 1
            if th.processed_n_tools != int(d["n_tools"]):
                delta_checks["ntools_mismatch"] += 1
            if not th.processed_keys <= act or not th.examined_keys <= act:
                delta_checks["subset_violation"] += 1
            if tuple(sorted(th.operational_dict())) != tuple(sorted(OPERATIONAL_DICT_KEYS)):
                delta_checks["operational_key_mismatch"] += 1
            return res

        core_a.online_theory.refresh = refresh_spy
        core_a.audit_sink = col_a
        C.eval_demand = _ev
        sk_engine.eval_demand = _ev
        try:
            core_a.run_all_periods()
        finally:
            C.eval_demand, sk_engine.eval_demand = orig_ev_c, orig_ev_s
        dig_a = core_a.state_digest()

        core_b = ProtoMindCore(build_cfg(fseed, proto, "COHERENT", scale, True))
        core_b.run_all_periods()
        dig_b = core_b.state_digest()

        ck_period = int(e1["checkpoint_period"])
        core_c = ProtoMindCore(build_cfg(fseed, proto, "COHERENT", scale, True))
        while core_c.completed_periods < ck_period:
            core_c.step_period()
        ck = json.loads(jdump(core_c.checkpoint()))
        core_c2 = ProtoMindCore.from_checkpoint(ck)
        core_c2.run_all_periods()
        dig_c = core_c2.state_digest()

        core_v = ProtoMindCore(build_cfg(fseed, proto, "REVISE_V17", scale, True))
        col_v = AuditCollector(zf, "revise_v17", [core_v], {}, acc)
        core_v.audit_sink = col_v
        core_v.run_all_periods()

        th = core_a.online_theory
        rng = random.Random(fseed + int(e1["index_equivalence_seed_offset"]))
        idx_mis, idx_total, idx_raise = _entailment_index_equivalence(th.active_red, th.active_bal, rng, int(e1["index_equivalence_random_queries"]), acc)
        obs["entailment_index_mismatches_eq"] = idx_mis
        obs["entailment_index_queries_ge"] = idx_total
        obs["entailment_index_mismatch_raises"] = bool(idx_raise)

        ia, iv = col_a.integrity, col_v.integrity
        obs["audit_isolation_digest_equal"] = bool(dig_a == dig_b)
        obs["audit_blobs_received_ge"] = int(sum(col_a.counts[k] for k in ("cycle", "revision", "snapshot", "trace")))
        obs["audit_non_bytes_blobs_eq"] = int(ia["non_bytes_audit_blobs"] + iv["non_bytes_audit_blobs"])
        ck_a = core_a.checkpoint()
        obs["checkpoint_record_fields_eq"] = int(sum(_keys_containing(ck_a, n) for n in ("audit", "snapshots", "trace_record")))
        obs["hit_count_keys_outside_theory_eq"] = int(hit_count_keys_outside_theory(core_a))
        obs["audit_coverage_violations_eq"] = int(
            audit_coverage_violations(core_a.online_theory, col_a, True)
            + audit_coverage_violations(core_v.online_theory, col_v, True)
            + int(len(col_a.snapshots) != int(core_a.online_theory.ledger["cycles"]))
            + int(len(col_v.snapshots) != int(core_v.online_theory.ledger["cycles"]))
        )
        obs["checkpoint_roundtrip_digest_equal"] = bool(dig_c == dig_a)
        obs["theory_eval_demand_calls_eq"] = int(ev_calls[0])
        obs["metadata_invariant_violations_eq"] = int(
            delta_checks["ground_mismatch"] + delta_checks["ref_mismatch"] + delta_checks["ntools_mismatch"]
            + delta_checks["subset_violation"] + delta_checks["operational_key_mismatch"]
            + ia["processed_not_subset"] + ia["examined_not_subset"]
        )
        obs["metadata_checked_cycles_ge"] = int(delta_checks["cycles"])
        obs["gate_witness_failures_eq"] = int(ia["gate_witness_failures"])
        obs["gate_witnesses_checked_ge"] = int(ia["base_gate_witnesses"] + ia["expansion_gate_witnesses"])
        obs["revision_witness_failures_eq"] = int(
            ia["revision_witness_failures"] + iv["revision_witness_failures"]
            + ia["revision_modified_reproof_failures"] + iv["revision_modified_reproof_failures"]
            + ia["revision_final_state_mismatch"] + iv["revision_final_state_mismatch"]
            + ia["revision_bad_epistemic"] + iv["revision_bad_epistemic"]
        )
        obs["revision_cycles_checked_ge"] = int(ia["revision_cycles"] + iv["revision_cycles"])
        obs["deleted_keys_in_operational_eq"] = int(ia["deleted_keys_in_operational"] + iv["deleted_keys_in_operational"])
        obs["label_violations_eq"] = int(
            ia["stale_reactivation_label"] + iv["stale_reactivation_label"]
            + ia["entailment_mode_label_violations"] + iv["entailment_mode_label_violations"]
            + ia["theorems_labeled_refuted_or_invalid"] + iv["theorems_labeled_refuted_or_invalid"]
        )
        missing = ia["accounting_boundary_missing"] + iv["accounting_boundary_missing"]
        found = ia["accounting_boundary_found"] + iv["accounting_boundary_found"]
        m2, f2 = find_missing_boundaries({"a": core_a.cost_ledger(), "v": core_v.cost_ledger()})
        obs["accounting_boundary_missing_eq"] = int(missing + len(m2))
        obs["accounting_boundary_found_ge"] = int(found + f2)

        # Scoped knowledge (MAJ-2): every certificate archived and verified, with non-vacuity
        refuted = core_a._online_endo_state.refuted_candidates_list()
        sres = core_a.discover_scoped_knowledge(refuted)
        teids = [int(e) for e in sres["tool_eids"]]
        dag = core_a.export_minimal_dag(teids)
        dbm, *_ = verify_sk_dag_nodes(dag, **EVAL_BUDGETS["tool_dag"])
        ldb = [dbm[e] for e in teids]
        bd_map = {eq_key_str(b["lhs"], b["rhs"]): [int(g) for g in b.get("domain_proved", ())] for b in sres["bounded_domain"]}
        horn_fail = 0
        for cert in sres["conditional_horn"]:
            ok, _ = verify_conditional_horn_cert(cert, ldb, **EVAL_BUDGETS["scoped_certificate"])
            if not ok or list(cert["antecedent_domain_proved"]) != bd_map.get(eq_key_str(*cert["antecedent"]), None):
                horn_fail += 1
        ig_fail = 0
        for lw in sres["image_guarded_universal"]:
            st, _ = verify_open_equiv_db(lw["lhs"], lw["rhs"], ldb, **EVAL_BUDGETS["scoped_certificate"])
            if st != VerifyStatus.PROVED:
                ig_fail += 1
        bd_fail = 0
        for b in sres["bounded_domain"]:
            for g in b.get("domain_proved", ()):
                l = C._subst_pat_int(b["lhs"], {0: int(g)})
                r = C._subst_pat_int(b["rhs"], {0: int(g)})
                st, _ = verify_open_equiv_db(l, r, ldb, **EVAL_BUDGETS["scoped_certificate"])
                if st != VerifyStatus.PROVED:
                    bd_fail += 1
        zf.writestr("scoped_knowledge.json", jdump({k: sres[k] for k in (
            "tool_eids", "bounded_domain", "image_guarded_universal", "conditional_horn",
            "bounded_domain_count", "image_guarded_universal_count", "conditional_horn_count", "status_5key")}).encode("utf-8"))
        obs["scoped_archive_count_mismatch_eq"] = int(
            (len(sres["bounded_domain"]) != sres["bounded_domain_count"])
            + (len(sres["image_guarded_universal"]) != sres["image_guarded_universal_count"])
            + (len(sres["conditional_horn"]) != sres["conditional_horn_count"])
        )
        obs["scoped_certificate_failures_eq"] = int(horn_fail + ig_fail + bd_fail)
        obs["conditional_horn_certificates_ge"] = int(len(sres["conditional_horn"]))
        rec["scoped_counts"] = {k: int(sres[k]) for k in ("bounded_domain_count", "image_guarded_universal_count", "conditional_horn_count")}
        rec["fixture"] = {
            "coherent_state_digest": dig_a,
            "coherent_no_sink_state_digest": dig_b,
            "coherent_checkpoint_roundtrip_digest": dig_c,
            "revise_v17_state_digest": core_v.state_digest(),
            "coherent_ledger": core_a.online_theory.to_dict()["ledger"],
            "revise_v17_ledger": core_v.online_theory.to_dict()["ledger"],
            "coherent_snapshots": col_a.snapshots,
            "revise_v17_snapshots": col_v.snapshots,
            "coherent_integrity": dict(ia),
            "revise_v17_integrity": dict(iv),
        }

    with tempfile.TemporaryDirectory(prefix="fkc044_e1_", dir=str(out_dir)) as wd:
        eqv = _v17_equivalence(fseed, scale, wd, proto["parent_commit"])
    obs["v17_equivalence_diff_fields_eq"] = int(sum(len(v["diff_fields"]) for v in eqv.values()))
    obs["v17_equivalence_revision_cycles_ge"] = int(eqv["REVISE"]["revision_cycles"])
    rec["v17_equivalence"] = eqv
    wall = round(time.perf_counter() - t0, 3)
    return {"observed": obs, "records": rec, "wall_sec": wall}


# --------------------------------------------------------------------------------------------
# Hypotheses
# --------------------------------------------------------------------------------------------

def _arr(results, study, arm, field):
    out = []
    for r in results:
        v = r[study]["arms"][arm]
        for part in field.split("."):
            v = v[part]
        out.append(v)
    return out


def integrity_totals(results, studies):
    tot = Counter()
    per_seed_found = []
    for r in results:
        found = 0
        for st in studies:
            if st not in r:
                continue
            for a, ar in r[st]["arms"].items():
                for k, v in ar["integrity"].items():
                    tot[k] += int(v)
                found += int(ar["integrity"].get("accounting_boundary_found", 0))
        if "e2" in r:
            tot["e2_key_leakage"] += r["e2"]["eval_set"]["key_leakage"]
            tot["e2_reproof_failures"] += r["e2"]["eval_set"]["reproof_failures"]
            tot["e2_theory_eval_demand_calls"] += r["e2"]["theory_eval_demand_calls"]
        per_seed_found.append(found)
    return tot, per_seed_found


def evaluate_hypotheses(hyps, proto, e1, results, scale, seeds, manifest):
    e2_arms = list(proto["e2"]["arms"])
    e3_arms = list(proto["e3"]["arms"])
    obs = {}
    tests = {}
    ni = proto["statistics"]["non_inferiority"]

    # H1: integrity of all studies
    o1 = dict(e1["observed"]) if e1 else {}
    tot, found = integrity_totals(results, ("e2", "e3"))
    o1.update({
        "studies_gate_witness_failures_eq": int(tot["gate_witness_failures"]),
        "studies_gate_witnesses_checked_ge": int(tot["base_gate_witnesses"] + tot["expansion_gate_witnesses"]),
        "studies_revision_failures_eq": int(tot["revision_witness_failures"] + tot["revision_modified_reproof_failures"]
                                            + tot["revision_final_state_mismatch"] + tot["revision_bad_epistemic"]),
        "studies_revision_cycles_checked_ge": int(tot["revision_cycles"]),
        "studies_deleted_keys_in_operational_eq": int(tot["deleted_keys_in_operational"]),
        "studies_label_violations_eq": int(tot["stale_reactivation_label"] + tot["entailment_mode_label_violations"]
                                           + tot["theorems_labeled_refuted_or_invalid"]),
        "studies_metadata_violations_eq": int(tot["processed_not_subset"] + tot["examined_not_subset"]
                                              + tot["operational_dict_key_mismatch"]),
        "studies_law_violations_eq": int(tot["operational_law_violations"] + tot["ks_in_new_laws"]
                                         + tot["snapshot_non_proved_or_ks"] + tot["snapshot_5key_mismatch"]),
        "studies_runtime_violations_eq": int(tot["dangling_or_cyclic_errors"] + tot["budget_overshoot"]
                                             + tot["non_bytes_audit_blobs"] + tot["e2_theory_eval_demand_calls"]),
        "studies_prospective_leakage_eq": int(tot["e2_key_leakage"] + tot["e2_reproof_failures"]),
        "studies_audit_coverage_violations_eq": int(tot["audit_coverage_violations"] + tot["snapshot_coverage_violations"]),
        "studies_hit_count_keys_outside_theory_eq": int(tot["hit_count_keys_outside_theory"]),
        "studies_accounting_boundary_missing_eq": int(tot["accounting_boundary_missing"]),
        "studies_accounting_boundary_found_min_per_seed_ge": int(min(found) if found else 0),
        "registered_seeds_and_scale_ok": bool(sorted(seeds) == sorted(proto["seeds"]["confirmatory"]) and scale == float(proto["scale"]["confirmatory"])),
        "registration_locked_and_clean": bool(manifest["registration_locked"] and not manifest["code_or_registry_dirty"]),
    })
    obs["H1"] = o1

    # H2: mechanism check, witness-intact rematerialisation (E2)
    coh, v17, raw = "COHERENT", "REVISE_V17", "RAW"
    t2 = directed_test([b - a for a, b in zip(_arr(results, "e2", coh, "churn.witness_intact"),
                                              _arr(results, "e2", v17, "churn.witness_intact"))])
    tests["H2_v17_minus_coherent_witness_intact_rematerialised"] = t2
    obs["H2"] = {"fewer_witness_intact_than_v17_seeds_ge": t2["positive"], "fewer_witness_intact_than_v17_p_lt": t2["p"]}

    # H3: sustainable inventory and compute (E2)
    inv_c = _arr(results, "e2", coh, "final_inventory")
    t3a = directed_test([b - a for a, b in zip(inv_c, _arr(results, "e2", v17, "final_inventory"))])
    t3b = directed_test([b - a for a, b in zip(inv_c, _arr(results, "e2", raw, "final_inventory"))])
    t3c = directed_test([b - a for a, b in zip(_arr(results, "e2", coh, "theory_wall_sec"), _arr(results, "e2", v17, "theory_wall_sec"))])
    tests.update({"H3_v17_minus_coherent_inventory": t3a, "H3_raw_minus_coherent_inventory": t3b,
                  "H3_v17_minus_coherent_theory_wall": t3c})
    obs["H3"] = {
        "smaller_inventory_than_v17_seeds_ge": t3a["positive"], "smaller_inventory_than_v17_p_lt": t3a["p"],
        "smaller_inventory_than_raw_seeds_ge": t3b["positive"], "smaller_inventory_than_raw_p_lt": t3b["p"],
        "lower_theory_wall_than_v17_seeds_ge": t3c["positive"], "lower_theory_wall_than_v17_p_lt": t3c["p"],
    }

    # H4: non-inferior prospective explanation (E2)
    d_rate = float(ni["prospective_rate_margin"])
    o4 = {}
    for metric in ("join_r_rate", "acc_rate"):
        cv = _arr(results, "e2", coh, f"prospective.{metric}")
        for comp in (raw, v17):
            xv = _arr(results, "e2", comp, f"prospective.{metric}")
            t = directed_test([Fraction(str(a)) - Fraction(str(b)) + Fraction(str(d_rate)) for a, b in zip(cv, xv)])
            tag = f"{metric}_vs_{comp.lower()}"
            tests[f"H4_{tag}"] = t
            o4[f"{tag}_ni_seeds_ge"] = t["positive"]
            o4[f"{tag}_ni_p_lt"] = t["p"]
    obs["H4"] = o4

    # H5: closed loop (E3)
    o5 = {}
    if all("e3" in r for r in results):
        inv3 = _arr(results, "e3", coh, "final_inventory")
        for comp in (v17, raw):
            t = directed_test([b - a for a, b in zip(inv3, _arr(results, "e3", comp, "final_inventory"))])
            tests[f"H5_{comp.lower()}_minus_coherent_inventory"] = t
            o5[f"smaller_inventory_than_{comp.lower()}_seeds_ge"] = t["positive"]
            o5[f"smaller_inventory_than_{comp.lower()}_p_lt"] = t["p"]
        d_rel = Fraction(str(ni["discovery_relative_margin"]))
        dc = _arr(results, "e3", coh, "discovered_unique")
        for comp in (raw, v17):
            xv = _arr(results, "e3", comp, "discovered_unique")
            t = directed_test([Fraction(a) - Fraction(b) + d_rel * Fraction(b) for a, b in zip(dc, xv)])
            tests[f"H5_discovery_ni_vs_{comp.lower()}"] = t
            o5[f"discovery_ni_vs_{comp.lower()}_seeds_ge"] = t["positive"]
            o5[f"discovery_ni_vs_{comp.lower()}_p_lt"] = t["p"]
    obs["H5"] = o5

    verdicts = {}
    details = {}
    for hid, hdef in hyps["hypotheses"].items():
        v, det = eval_criteria(hdef["pass_criteria"], obs.get(hid, {}))
        verdicts[hid] = v
        details[hid] = det

    e2_metrics = proto["e2"]["pairwise_metrics"]
    matrices = {"E2": {}, "E3": {}}
    for m in e2_metrics:
        matrices["E2"][m] = pairwise_matrix(e2_arms, {a: _arr(results, "e2", a, m) for a in e2_arms})
    if all("e3" in r for r in results):
        for m in proto["e3"]["pairwise_metrics"]:
            matrices["E3"][m] = pairwise_matrix(e3_arms, {a: _arr(results, "e3", a, m) for a in e3_arms})
    return {"observed": obs, "tests": tests, "verdicts": verdicts, "details": details, "pairwise": matrices}


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--seeds", type=str, default=None)
    ap.add_argument("--studies", type=str, default="E1,E2,E3")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    proto, hyps, reg_hashes, locked = load_registries(require_lock=not args.pilot)
    gi = git_info()
    scale = float(proto["scale"]["confirmatory"]) if args.scale is None else float(args.scale)
    conf = [int(s) for s in proto["seeds"]["confirmatory"]]
    if args.pilot:
        seeds = [int(s) for s in (args.seeds.split(",") if args.seeds else proto["seeds"]["pilot"])]
        if set(seeds) & set(conf):
            raise SystemExit("Pilot runs must not use confirmatory seeds")
        mode = "PILOT_NON_CONFIRMATORY"
    else:
        if args.seeds is not None or args.scale is not None or args.studies != "E1,E2,E3":
            raise SystemExit("--seeds, --scale and --studies are pilot-only; a confirmatory run uses the registered values")
        seeds = conf
        if gi["code_or_registry_dirty"]:
            raise SystemExit(f"Refusing confirmatory run with a dirty tree: {gi['dirty_files']}")
        mode = "CONFIRMATORY"
    studies = [s.strip() for s in args.studies.split(",") if s.strip()]
    workers = int(args.workers or proto["execution"]["workers"])
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "phase": "FKC-044",
        "run_mode": mode,
        "core_version": protomind_core.__version__,
        "started": started,
        "scale": scale,
        "seeds": seeds,
        "studies": studies,
        "workers": workers,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "registration_locked": bool(locked),
        "registry_sha256": reg_hashes,
        "code_sha256": {f: sha256_file(REPO / f) for f in CODE_FILES if (REPO / f).exists()},
        **gi,
    }
    print(f"[FKC-044] mode={mode} seeds={seeds} scale={scale} studies={studies} workers={workers}", flush=True)
    e1 = None
    if "E1" in studies:
        e1 = run_e1(proto, out_dir)
        print(f"[E1] wall={e1['wall_sec']}s observed={e1['observed']}", flush=True)
    results = []
    seed_studies = [s for s in studies if s in ("E2", "E3")]
    if seed_studies:
        jobs = [(s, proto, scale, str(out_dir), seed_studies) for s in seeds]
        if workers > 1:
            with mp.get_context("spawn").Pool(processes=min(workers, len(jobs))) as pool:
                results = pool.map(run_seed_worker, jobs, chunksize=1)
        else:
            results = [run_seed_worker(j) for j in jobs]
    hyp = evaluate_hypotheses(hyps, proto, e1, results, scale, seeds, manifest) if ("E2" in seed_studies and results) else None
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["wall_sec"] = round(time.perf_counter() - t0, 3)
    summary = {"manifest": manifest, "e1": e1, "seeds": results, "hypotheses": hyp}
    (out_dir / "summary.json").write_text(dumps_strict_json(summary, indent=1, sort_keys=True), encoding="utf-8")
    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (out_dir / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in files), encoding="utf-8")
    if hyp:
        print("[FKC-044] verdicts:", json.dumps(hyp["verdicts"], sort_keys=True), flush=True)
    print(f"[FKC-044] done wall={manifest['wall_sec']}s out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
