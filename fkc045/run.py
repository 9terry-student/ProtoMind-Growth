"""FKC-045 runner: autonomous knowledge retention and accessibility (Core v1.9.0).

Studies (registered in fkc045/registry/PROTOCOL.json and HYPOTHESES.json):
  E1  integrity battery on the fixture seed (pins, registration, audit separation, checkpoint round trip,
      witness replays, scoped knowledge, Core v1.8.0 behavioural equivalence, experience-coverage reference).
  E2  matched experience stream: one feedback-free exploration stream per seed; every registered arm's
      OnlineTheory processes the same observations; theories frozen at the freeze period are evaluated on
      ground relations of observations made after freezing.
  E3  closed-loop development with law feedback into exploration.

python -B -u -m fkc045.run --out-dir <dir> [--pilot [--scale S] [--seeds a,b] [--studies E1,E2,E3]] [--workers N]

Without --pilot the run executes exactly the registered confirmatory seeds and studies at the registered
scale, from a clean tree with a locked registry; with --pilot confirmatory seeds are refused.
Phase-independent helpers are imported from the frozen FKC-044 runner (fkc044/run.py, hash in the manifest).
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import protomind_core  # noqa: E402
from protomind_core import core as C  # noqa: E402
from protomind_core import sk_engine  # noqa: E402
from protomind_core.core import (  # noqa: E402
    CoreConfig,
    OnlineTheory,
    ProtoMindCore,
    eq_key_str,
    verify_conditional_horn_cert,
    verify_revision_audit_sequence,
)
from protomind_core.verifier import (  # noqa: E402
    VerifyCache,
    VerifyStatus,
    dumps_strict_json,
    pat_has_primitive_ks,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)
from fkc044 import run as R44  # noqa: E402

PHASE_DIR = REPO / "fkc045"
REG_DIR = PHASE_DIR / "registry"
REG_FILES = ("PROTOCOL.json", "HYPOTHESES.json")
EVAL_BUDGETS = json.loads((REG_DIR / "PROTOCOL.json").read_text(encoding="utf-8"))["evaluator_budgets"]
CODE_FILES = (
    "protomind_core/__init__.py",
    "protomind_core/__main__.py",
    "protomind_core/core.py",
    "protomind_core/sk_engine.py",
    "protomind_core/verifier.py",
    "fkc044/run.py",
    "fkc044/verify.py",
    "fkc044/registry/PROTOCOL.json",
    "fkc045/__init__.py",
    "fkc045/run.py",
    "fkc045/verify.py",
    "fkc045/anatomy.py",
    "fkc045/diagnostics/equiv_digest.py",
)
ARM_FIELDS = (
    "online_theory_mode",
    "coherent_gate",
    "coherent_delta",
    "coherent_schedule",
    "coherent_base_reconsider",
    "coherent_retention",
    "online_revision_phase2_order",
    "online_revision_enable_phase2",
)
PER_RUN_CONFIG_FIELDS = (
    "seed",
    "periods",
    "allocs_per_period",
    "law_refresh_periods",
    "online_law_feedback",
    "law_feedback_source",
) + ARM_FIELDS
REVISION_MODES = ("revise_v17", "coherent")
OPERATIONAL_DICT_KEYS = R44.OPERATIONAL_DICT_KEYS
EXPERIENCE_ACTIONS = ("MAINTAIN_EXECUTABLE_EXPERIENCE", "REACTIVATE_EXECUTABLE_EXPERIENCE")
ZIP_DATE = (1980, 1, 1, 0, 0, 0)

jdump = R44.jdump
sha256_bytes = R44.sha256_bytes
sha256_file = R44.sha256_file
directed_test = R44.directed_test
pairwise_matrix = R44.pairwise_matrix
eval_criteria = R44.eval_criteria
find_missing_boundaries = R44.find_missing_boundaries
schedule = R44.schedule
acc_params = R44.acc_params
make_endo_state = R44.make_endo_state


# --------------------------------------------------------------------------------------------
# Registration, configuration and byte-stable output
# --------------------------------------------------------------------------------------------

def load_registries(require_lock):
    proto = R44.load_strict_json(REG_DIR / "PROTOCOL.json")
    hyps = R44.load_strict_json(REG_DIR / "HYPOTHESES.json")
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
    )
    for f in ARM_FIELDS:
        kw[f] = acfg[f]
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
    return R44.live_function_defaults()


def zwrite(zf, name, data):
    if type(data) is not bytes:
        raise TypeError(f"archive member {name} must be bytes")
    zi = zipfile.ZipInfo(name, date_time=ZIP_DATE)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o644 << 16
    zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def jbytes(obj):
    return jdump(obj).encode("utf-8")


# --------------------------------------------------------------------------------------------
# Audit collection and archive-derived measurements
# --------------------------------------------------------------------------------------------

def gate_record_ok(lhs, rhs, cls, wit, pool_keys, dormant_keys, acc, pool_red=None, base_pairs=None, experience_keys=None):
    """Replay a gate decision witness. Class U: the candidate is reducing, its class-S entailment replays
    within short_steps on the gate pool, its experience witness is recomputed on the canonical reducing pool
    with the candidate added, and the witnessed relation belongs to the cycle's experience."""
    if cls != "U":
        return R44.gate_witness_ok(lhs, rhs, cls, wit, pool_keys, dormant_keys, int(acc["short_steps"]))
    if wit is None or not (C._psize(rhs) < C._psize(lhs)) or not isinstance(wit.get("entailment"), dict):
        return False
    k = eq_key_str(lhs, rhs)
    if k in pool_keys or k in dormant_keys:
        return False
    pool_sr = C._canonical_sr_pairs([tuple(p) for p in pool_red], base_pairs)
    steps = int(acc["rw_steps"])
    if pool_sr:
        nf = C._make_rw_nf(pool_sr)
        ln, rn = nf(lhs, steps), nf(rhs, steps)
    else:
        ln, rn = lhs, rhs
    if ln == rn:
        return False
    ori = C._orient_law(ln, rn)
    if ori is not None and eq_key_str(ori[0], ori[1]) in pool_keys:
        return False
    if not R44.gate_witness_ok(lhs, rhs, "S", wit["entailment"], pool_keys, dormant_keys, int(acc["short_steps"])):
        return False
    if eq_key_str(wit["relation_lhs"], wit["relation_rhs"]) not in experience_keys:
        return False
    rules = C._canonical_sr_pairs(pool_sr + [(lhs, rhs)], base_pairs)
    return C._experience_witness_check(wit, rules, k, "add", steps) == "ok"


class AuditCollector:
    """Writes every audit blob to the archive and derives measurements from the archived bytes."""

    def __init__(self, zf, prefix, core_ref, ldb_cache, acc, experience_expected):
        self.zf = zf
        self.prefix = prefix
        self.core_ref = core_ref
        self.ldb_cache = ldb_cache
        self.acc = acc
        self.experience_expected = bool(experience_expected)
        self.cycles = []
        self.cycle_records = []
        self.removal_wits = {}
        self.counts = Counter()
        self.integrity = Counter()
        self.mod_examples = []
        self.examined = Counter()
        self.snapshots = []
        self.experience_keys = {}
        self.justified = {}
        self.new_min_parents = {}
        self.u_admissions = {}
        self.pending_relations = {}
        self.last_cycle = None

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
        zwrite(self.zf, f"{self.prefix}/P{int(period):02d}_{kind}.json", blob)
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
        p = int(cy["period"])
        ks = R44.cycle_keysets(cy)
        self.cycles.append(ks)
        acc = self.acc
        exp_on = bool(cy["flags"]["experience"])
        if exp_on != self.experience_expected:
            self.integrity["experience_flag_mismatch"] += 1
        exp_keys = {eq_key_str(a, b) for a, b in cy["experience"]} if exp_on else set()
        bpairs = {tuple(k.split("==")) for k in cy["base_keys"]}
        base_pool = cy["base_gate_pool_red"] if exp_on else []
        exp_pool = cy["expansion_pool_red"] if exp_on else []
        u_adm = {}
        just = set()
        for b in cy["base_gate"]:
            self.integrity["base_gate_decisions"] += 1
            if b["class"] == "NONE":
                continue
            if b["class"] == "U":
                self.integrity["experience_witnesses"] += 1
                k = eq_key_str(b["lhs"], b["rhs"])
                if not gate_record_ok(b["lhs"], b["rhs"], "U", b["witness"], ks["Cin"], ks["Din"], acc, base_pool, bpairs, exp_keys):
                    self.integrity["experience_witness_failures"] += 1
                u_adm[k] = eq_key_str(b["witness"]["relation_lhs"], b["witness"]["relation_rhs"])
                just.add(k)
                continue
            self.integrity["base_gate_witnesses"] += 1
            if not gate_record_ok(b["lhs"], b["rhs"], b["class"], b["witness"], ks["Cin"], ks["Din"], acc):
                self.integrity["gate_witness_failures"] += 1
        for g in cy["expansion"]["gate"]["witness_samples"]:
            self.integrity["expansion_gate_witnesses"] += 1
            if not gate_record_ok(g["lhs"], g["rhs"], g["class"], g["witness"], ks["W"], ks["Din"], acc):
                self.integrity["gate_witness_failures"] += 1
        for g in cy["expansion"]["gate"]["experience_decisions"]:
            self.integrity["experience_decisions"] += 1
            if g["class"] == "U":
                self.integrity["experience_witnesses"] += 1
                k = eq_key_str(g["lhs"], g["rhs"])
                if not gate_record_ok(g["lhs"], g["rhs"], "U", g["witness"], ks["W"], ks["Din"], acc, exp_pool, bpairs, exp_keys):
                    self.integrity["experience_witness_failures"] += 1
                u_adm[k] = eq_key_str(g["witness"]["relation_lhs"], g["witness"]["relation_rhs"])
                just.add(k)
        if exp_on:
            self.experience_keys[p] = exp_keys
            if not {eq_key_str(l, r) for l, r in base_pool} <= ks["Cin"] or not {eq_key_str(l, r) for l, r in exp_pool} <= ks["W"]:
                self.integrity["experience_pool_mismatch"] += 1
            self._check_relations(p)
        if not set(cy["processed_keys_out"]) <= (ks["A"] & ks["W"]) and cy["flags"]["delta"]:
            self.integrity["processed_not_subset"] += 1
        if not set(cy["examined_keys_out"]) <= ks["A"]:
            self.integrity["examined_not_subset"] += 1
        teids = cy["tool_eids"]
        for lw in cy["expansion"]["new_min"]:
            if pat_has_primitive_ks(lw["lhs"], teids) or pat_has_primitive_ks(lw["rhs"], teids):
                self.integrity["ks_in_new_laws"] += 1
        self.new_min_parents[p] = [(eq_key_str(lw["lhs"], lw["rhs"]), list(lw["parent_keys"])) for lw in cy["expansion"]["new_min"]]
        self.u_admissions[p] = u_adm
        self.justified.setdefault(p, set()).update(just)
        self.last_cycle = cy
        missing, found = find_missing_boundaries({"cycle": cy})
        self.integrity["accounting_boundary_missing"] += len(missing)
        self.integrity["accounting_boundary_found"] += found

    def _on_revision(self, period, aud):
        ldb = self._ldb(aud["tool_eids"])
        vs = verify_revision_audit_sequence(aud, ldb, aud["tool_eids"], verify_modified=True)
        self.integrity["revision_cycles"] += 1
        exp_fail = sum(1 for _i, msg in vs["witness_failures"] if "experience" in str(msg))
        self.integrity["experience_witness_failures"] += exp_fail
        self.integrity["revision_witness_failures"] += len(vs["witness_failures"]) - exp_fail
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
            if act in EXPERIENCE_ACTIONS:
                self.integrity["experience_witnesses"] += 1
                self.justified.setdefault(period, set()).add(eq_key_str(ev["orig_lhs"], ev["orig_rhs"]))
                w = ev["experience_witness"]
                self.pending_relations.setdefault(period, []).append(eq_key_str(w["relation_lhs"], w["relation_rhs"]))
            wk = R44.removal_witness_rules(ev)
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
        self.examined["maintain_executable_experience"] += int(sc.get("phase2_maintain_executable_experience", 0))
        self.examined["reactivate_executable_experience"] += int(sc.get("phase3_reactivate_executable_experience", 0))
        self.removal_wits[period] = wits
        missing, found = find_missing_boundaries({"revision": aud})
        self.integrity["accounting_boundary_missing"] += len(missing)
        self.integrity["accounting_boundary_found"] += found
        if period in self.experience_keys:
            self._check_relations(period)

    def _check_relations(self, period):
        """Every revision experience witness relation must belong to the cycle's experience."""
        for rk in self.pending_relations.pop(period, ()):
            if rk not in self.experience_keys[period]:
                self.integrity["experience_witness_failures"] += 1

    def finalized_integrity(self):
        """Integrity counters after the run; a revision experience witness never matched to a cycle experience fails."""
        out = dict(self.integrity)
        out["experience_witness_failures"] = int(out.get("experience_witness_failures", 0)) + sum(
            len(v) for v in self.pending_relations.values())
        return out

    def experience_measures(self, active_keys_at, until_period, justified_name):
        """Secondary ERE diagnostics from the archived audits (measurement_definitions)."""
        cum = set()
        downstream = 0
        for p in sorted(self.new_min_parents):
            if p > until_period:
                break
            cum |= self.justified.get(p, set())
            downstream += sum(1 for _k, parents in self.new_min_parents[p] if cum.intersection(parents))
        ever = set()
        for p, s in self.justified.items():
            if p <= until_period:
                ever |= s
        return {justified_name: len(ever & set(active_keys_at)), "downstream_of_experience": int(downstream)}

    def experience_readmissions(self):
        removed = {}
        out = Counter()
        for cy in sorted(self.cycles, key=lambda c: c["period"]):
            p = cy["period"]
            new = cy["X"] - cy["Cin"]
            for k in new:
                if k in removed and k in self.u_admissions.get(p, {}):
                    rel = self.u_admissions[p][k]
                    out["experience_old" if rel in self.experience_keys.get(removed[k], set()) else "experience_new"] += 1
            after = cy["A"] | cy["D"]
            for k in (cy["Cin"] | cy["X"] | cy["Din"]) - after:
                removed[k] = p
            for k in after:
                removed.pop(k, None)
        return {"experience_new": int(out["experience_new"]), "experience_old": int(out["experience_old"])}


def theory_wall(th):
    return R44.theory_wall(th)


def theory_vops(th):
    return R44.theory_vops(th)


def endo_state_bytes(endo):
    return len(jdump(endo.to_dict()).encode("utf-8"))


# --------------------------------------------------------------------------------------------
# E2 and E3
# --------------------------------------------------------------------------------------------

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
    collectors = {a: AuditCollector(zf, f"e2/{a}", core_ref, ldb_cache, acc,
                                    proto["arms"][a]["coherent_retention"] == "experience") for a in arms}
    per_cycle = {a: [] for a in arms}
    frozen = {}
    frozen_sha = {}
    frozen_inventory = {}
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
                    "active_ground_relations": len(endo.active_tier1_keys()),
                })
                for a in arms:
                    th = theories[a]
                    in_refresh[0] = True
                    _sr, cyc = th.refresh(stream, endo, eres, p, audit_sink=collectors[a])
                    in_refresh[0] = False
                    opd = th.operational_dict()
                    if tuple(sorted(opd)) != tuple(sorted(OPERATIONAL_DICT_KEYS)):
                        collectors[a].integrity["operational_dict_key_mismatch"] += 1
                    op_blob = jbytes(opd)
                    inv = len(th.active_red) + len(th.active_bal) + len(th.dormant_red) + len(th.dormant_bal)
                    per_cycle[a].append({
                        "period": p,
                        "active": len(th.active_red) + len(th.active_bal),
                        "active_red": len(th.active_red),
                        "active_bal": len(th.active_bal),
                        "dormant": len(th.dormant_red) + len(th.dormant_bal),
                        "inventory": inv,
                        "op_bytes": len(op_blob),
                        "metadata_counts": th.counts(),
                        "revision_input": int(cyc["revision_input_count"]),
                        "gate_not_materialised": int(cyc["gate_not_materialised"]),
                        "base_gate_not_materialised": int(cyc["base_gate_not_materialised"]),
                        "theory_wall_cum": theory_wall(th),
                        "theory_vops_cum": theory_vops(th),
                    })
                    if p == freeze:
                        zwrite(zf, f"e2/{a}/frozen_P{p:02d}.json", op_blob)
                        frozen_sha[a] = sha256_bytes(op_blob)
                        frozen[a] = json.loads(op_blob)
                        frozen_inventory[a] = inv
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
    old_gks, all_new, mixed, old_only = R44.classify_new_ground(snap_old["edges"], snap_old["rep"], new_edges, new_rep, teids_end, max_pat)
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
    eval_keys = {it["key"] for it in eval_items}
    key_leak = sum(1 for it in eval_items if it["key"] in core_seen)
    exp_seen = set()
    for a in arms:
        for p, ks in collectors[a].experience_keys.items():
            if p <= freeze:
                exp_seen |= ks
    exp_leak = len(eval_keys & exp_seen)
    zwrite(zf, "e2/prospective_inputs.json", jbytes({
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
    }))

    arm_res = {}
    for a in arms:
        th = theories[a]
        col = collectors[a]
        ev = R44.evaluate_frozen(frozen[a], eval_items, acc)
        zwrite(zf, f"e2/{a}/prospective.json", jbytes(ev))
        zwrite(zf, f"e2/{a}/final.json", jbytes(th.to_dict()))
        ch = R44.churn_metrics(col.cycles, col.removal_wits)
        active_laws = th.active_red + th.active_bal
        integ = col.finalized_integrity()
        integ["operational_law_violations"] = R44.operational_law_integrity(th)
        integ["audit_coverage_violations"] = R44.audit_coverage_violations(
            th, col, proto["arms"][a]["online_theory_mode"] in REVISION_MODES, expected_cycles=len(refresh_log))
        final_inv = len(active_laws) + len(th.dormant_red) + len(th.dormant_bal)
        res = {
            "cycles": per_cycle[a],
            "final_active": len(active_laws),
            "final_dormant": len(th.dormant_red) + len(th.dormant_bal),
            "final_inventory": final_inv,
            "freeze_inventory": int(frozen_inventory[a]),
            "late_growth": int(final_inv - frozen_inventory[a]),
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
            "law_shape_final": R44.law_shape_stats(active_laws),
            "modification_examples": col.mod_examples,
        }
        if theories[a].experience_on:
            frozen_keys = [eq_key_str(lw["lhs"], lw["rhs"]) for lw in frozen[a]["active_red"] + frozen[a]["active_bal"]]
            res["experience"] = dict(col.experience_measures(frozen_keys, freeze, "experience_justified_at_freeze"),
                                     **col.experience_readmissions())
        arm_res[a] = res
    return {
        "seed": int(seed),
        "periods": periods,
        "freeze_period": freeze,
        "refresh_log": refresh_log,
        "stream_discovered_unique": len(stream.discovered),
        "endo_wall_sec": round(endo_wall, 4),
        "endo_state_bytes": endo_state_bytes(endo),
        "eval_set": {
            "all_edges_new": len(all_new),
            "mixed_edges": len(mixed),
            "old_edges_only": len(old_only),
            "key_leakage": int(key_leak),
            "experience_leakage": int(exp_leak),
            "experience_keys_at_or_before_freeze": len(exp_seen),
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
        c0 = time.process_time()
        core = ProtoMindCore(build_cfg(seed, proto, a, scale, feedback=True))
        col = AuditCollector(zf, f"e3/{a}", [core], {}, acc, proto["arms"][a]["coherent_retention"] == "experience")
        core.audit_sink = col
        core.run_all_periods()
        run_cpu = time.process_time() - c0
        th = core.online_theory
        integ = col.finalized_integrity()
        integ["operational_law_violations"] = R44.operational_law_integrity(th)
        integ["audit_coverage_violations"] = R44.audit_coverage_violations(
            th, col, proto["arms"][a]["online_theory_mode"] in REVISION_MODES)
        integ["snapshot_coverage_violations"] = int(len(col.snapshots) != int(th.ledger["cycles"]))
        integ["hit_count_keys_outside_theory"] = (
            R44.hit_count_keys_outside_theory(core) if proto["arms"][a]["online_theory_mode"] == "coherent" else 0)
        integ["dangling_or_cyclic_errors"] = int(core.dangling_or_cyclic_errors)
        overshoot = 0
        for rec in core.period_logs:
            if int(rec["exec_allocs_cum"]) > int(rec["period_target_cap"]):
                overshoot += 1
        integ["budget_overshoot"] = overshoot
        zwrite(zf, f"e3/{a}/final.json", jbytes(th.to_dict()))
        zwrite(zf, f"e3/{a}/period_logs.json", jbytes(C._strip_wall_clock(core.period_logs)))
        active_laws = th.active_red + th.active_bal
        op_bytes = R44.core_operational_bytes(core)
        e_bytes = endo_state_bytes(core._online_endo_state)
        res = {
            "discovered_unique": len(core.discovered),
            "discovered_nonprimitive": len(core.discovered) - 2,
            "final_active": len(active_laws),
            "final_dormant": len(th.dormant_red) + len(th.dormant_bal),
            "final_inventory": len(active_laws) + len(th.dormant_red) + len(th.dormant_bal),
            "final_op_bytes": op_bytes,
            "endo_state_bytes": e_bytes,
            "total_op_bytes": op_bytes + e_bytes,
            "peak_revision_input": int(th.ledger["peak_revision_input"]),
            "peak_active": int(th.ledger["peak_active"]),
            "theory_wall_sec": theory_wall(th),
            "theory_vops": theory_vops(th),
            "run_process_sec": round(run_cpu, 3),
            "ledger": th.to_dict()["ledger"],
            "audit_ledger": dict(th.audit_ledger),
            "churn": R44.churn_metrics(col.cycles, col.removal_wits),
            "online_law_hits": int(core.online_law_hits),
            "online_law_evals_saved": int(core.online_law_evals_saved),
            "online_law_hits_by_source": {str(k): int(v) for k, v in sorted(core.online_law_hits_by_source.items())},
            "snapshots": col.snapshots,
            "online_law_hit_count_keys": len(core.online_law_hit_counts),
            "phase2": dict(col.examined),
            "audit_counts": dict(col.counts),
            "integrity": integ,
            "law_shape_final": R44.law_shape_stats(active_laws),
            "state_digest": core.state_digest(),
            "wall_sec": round(time.perf_counter() - t0, 3),
        }
        if th.experience_on:
            ever_just = set().union(*col.justified.values()) if col.justified else set()
            just_hits = {k: int(v) for k, v in core.online_law_hit_counts.items() if k in ever_just}
            res["experience"] = dict(
                col.experience_measures([eq_key_str(lw["lhs"], lw["rhs"]) for lw in active_laws], int(core.cfg.periods),
                                        "experience_justified_final"),
                experience_justified_hits=int(sum(just_hits.values())),
                experience_justified_laws_with_hits=int(sum(1 for v in just_hits.values() if v > 0)),
                **col.experience_readmissions())
        out[a] = res
    return {"seed": int(seed), "arms": out, "wall_sec": round(time.perf_counter() - t_all, 3)}


def _write_progress(path, seed, used, limit):
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_bytes(jbytes({"seed": int(seed), "process_sec": round(used, 3), "limit_sec": round(limit, 3),
                                "exceeded": bool(used > limit)}))
        os.replace(tmp, path)
    except OSError:
        # Termination must not depend on the record: on Windows the replace can fail while another process holds the file.
        pass


def _cpu_watchdog(path, seed, c0, limit, interval, stop):
    while not stop.wait(interval):
        used = time.process_time() - c0
        _write_progress(path, seed, used, limit)
        if used > limit:
            os._exit(3)


def run_seed_worker(args):
    seed, proto, scale, out_dir, studies, limit = args
    c0 = time.process_time()
    progress = Path(out_dir) / "progress" / f"cpu_{seed}.json"
    stop = threading.Event()
    watchdog = threading.Thread(target=_cpu_watchdog, daemon=True,
                                args=(progress, seed, c0, limit, float(proto["execution"]["watchdog_interval_sec"]), stop))
    watchdog.start()
    zpath = Path(out_dir) / f"seed_{seed}.zip"
    res = {"seed": int(seed)}
    try:
        with zipfile.ZipFile(zpath, "w") as zf:
            if "E2" in studies:
                res["e2"] = run_e2_seed(seed, proto, scale, zf)
                print(f"[E2] seed={seed} done wall={res['e2']['wall_sec']}s", flush=True)
            if "E3" in studies:
                res["e3"] = run_e3_seed(seed, proto, scale, zf)
                print(f"[E3] seed={seed} done wall={res['e3']['wall_sec']}s", flush=True)
            res["seed_process_sec"] = round(time.process_time() - c0, 3)
            zwrite(zf, "seed_result.json", jbytes(res))
    finally:
        stop.set()
        watchdog.join()
    used = time.process_time() - c0
    if used > limit:
        _write_progress(progress, seed, used, limit)
        os._exit(3)
    return res


# --------------------------------------------------------------------------------------------
# E1
# --------------------------------------------------------------------------------------------

def _v18_equivalence(seed, scale, work_dir, parent_commit):
    root = Path(work_dir) / "v18_export"
    zpath = Path(work_dir) / "v18_export.zip"
    subprocess.check_call(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", "-o", str(zpath),
                           parent_commit, "protomind_core", "fkc044/registry"], cwd=str(REPO))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    script = PHASE_DIR / "diagnostics" / "equiv_digest.py"
    arms = ("RAW", "REVISE_V17", "COHERENT", "COHERENT_NO_GATE", "COHERENT_NO_DELTA", "COHERENT_NO_SCHEDULE")
    jobs = [(arm, tag, rt) for arm in arms for tag, rt in (("v18", root), ("v19", REPO))]

    def _one(job):
        arm, tag, rt = job
        outp = Path(work_dir) / f"equiv_{tag}_{arm}.json"
        subprocess.check_call([sys.executable, "-B", str(script), str(rt), arm, str(seed), str(scale), str(outp)],
                              cwd=str(REPO), stdout=subprocess.DEVNULL)
        return job, json.loads(outp.read_text(encoding="utf-8"))

    digs = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for (arm, tag, _rt), d in ex.map(_one, jobs):
            digs[(arm, tag)] = d
    results = {}
    for arm in arms:
        a, b = digs[(arm, "v18")], digs[(arm, "v19")]
        diffs = sorted(k for k in a if k not in ("core_version", "process_sec") and a[k] != b.get(k))
        results[arm] = {"diff_fields": diffs, "v18_version": a["core_version"], "v19_version": b["core_version"],
                        "revision_cycles": len(b["revision_sha"])}
    return results, round(sum(float(d["process_sec"]) for d in digs.values()), 3)


def _coverage_reference(core, collector, e1, rng):
    """Compare _ExperienceCoverage with fresh-normaliser references on the final ERE fixture theory."""
    th = core.online_theory
    cy = collector.last_cycle
    bkeys = {tuple(k.split("==")) for k in cy["base_keys"]}
    red = sorted(th.active_red, key=lambda x: C._revision_law_sort_key(x, bkeys))
    pairs = [(d["lhs"], d["rhs"]) for d in red]
    rel = list(core._online_endo_state.active_tier1_sorted())
    steps = int(core.cfg.online_revision_rw_steps)

    def _joined(rule_pairs):
        if not rule_pairs:
            return [a == b for a, b in rel]
        nf = C._make_rw_nf(rule_pairs)
        return [nf(a, steps) == nf(b, steps) for a, b in rel]

    base = _joined(pairs)
    mism = 0
    probes = 0
    records = []
    cov = C._ExperienceCoverage(pairs, rel, steps)
    for i in range(len(pairs)):
        wo = pairs[:i] + pairs[i + 1:]
        j_wo = _joined(wo)
        ref = any(b and not w for b, w in zip(base, j_wo))
        got_rm = cov.contributes_remove(i) is not None
        cov_wo = C._ExperienceCoverage(wo, rel, steps)
        got_add = cov_wo.contributes_add(pairs[i][0], pairs[i][1], i) is not None
        ref_add = any(b and not w for b, w in zip(base, j_wo))
        probes += 2
        if got_rm != ref:
            mism += 1
            records.append({"probe": "remove", "law": list(pairs[i]), "got": got_rm, "ref": ref})
        if got_add != ref_add:
            mism += 1
            records.append({"probe": "add", "law": list(pairs[i]), "got": got_add, "ref": ref_add})
    pool = [(g["lhs"], g["rhs"]) for g in cy["expansion"]["gate"]["experience_decisions"]]
    rule_priorities = [C._revision_law_sort_key(d, bkeys) for d in red]
    n_rand = min(int(e1["coverage_reference_random_add_probes"]), len(pool))
    sample = rng.sample(pool, n_rand)
    import bisect
    for l, r in sample:
        prio = bisect.bisect_left(rule_priorities, C._revision_law_sort_key({"lhs": l, "rhs": r}, bkeys))
        aug = pairs[:prio] + [(l, r)] + pairs[prio:]
        ref = any(not before and after for before, after in zip(base, _joined(aug)))
        got = cov.contributes_add(l, r, prio) is not None
        probes += 1
        if got != ref:
            mism += 1
            records.append({"probe": "random_add", "law": [l, r], "got": got, "ref": ref})
    return {"mismatches": int(mism), "probes": int(probes), "theory_reducing": len(pairs), "relations": len(rel),
            "random_add_probes": len(sample), "mismatch_records": records[:50]}


def run_e1(proto, out_dir):
    t0 = time.perf_counter()
    c0 = time.process_time()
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
    obs["core_fkc_imports_eq"] = R44._fkc_imports_in_core()
    lazy = subprocess.check_output([sys.executable, "-B", "-c",
                                    "import sys, protomind_core.verifier; print('protomind_core.core' in sys.modules, 'protomind_core.sk_engine' in sys.modules)"],
                                   cwd=str(REPO), text=True).strip()
    obs["verifier_lazy_import_ok"] = lazy == "False False"
    passed, total = R44._control_battery_counts()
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

    zpath = Path(out_dir) / "e1_fixture.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        core_a = ProtoMindCore(build_cfg(fseed, proto, "ERE", scale, True))
        col_a = AuditCollector(zf, "ere", [core_a], {}, acc, True)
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

        core_b = ProtoMindCore(build_cfg(fseed, proto, "ERE", scale, True))
        core_b.run_all_periods()
        dig_b = core_b.state_digest()

        ck_period = int(e1["checkpoint_period"])
        core_c = ProtoMindCore(build_cfg(fseed, proto, "ERE", scale, True))
        while core_c.completed_periods < ck_period:
            core_c.step_period()
        ck = json.loads(jdump(core_c.checkpoint()))
        core_c2 = ProtoMindCore.from_checkpoint(ck)
        core_c2.run_all_periods()
        dig_c = core_c2.state_digest()

        core_v = ProtoMindCore(build_cfg(fseed, proto, "REVISE_V17", scale, True))
        col_v = AuditCollector(zf, "revise_v17", [core_v], {}, acc, False)
        core_v.audit_sink = col_v
        core_v.run_all_periods()

        th = core_a.online_theory
        rng = random.Random(fseed + int(e1["index_equivalence_seed_offset"]))
        idx_mis, idx_total, idx_raise = R44._entailment_index_equivalence(th.active_red, th.active_bal, rng, int(e1["index_equivalence_random_queries"]), acc)
        obs["entailment_index_mismatches_eq"] = idx_mis
        obs["entailment_index_queries_ge"] = idx_total
        obs["entailment_index_mismatch_raises"] = bool(idx_raise)

        cref = _coverage_reference(core_a, col_a, e1, random.Random(fseed + int(e1["coverage_reference_seed_offset"])))
        zwrite(zf, "coverage_reference.json", jbytes(cref))
        obs["coverage_reference_mismatches_eq"] = int(cref["mismatches"])
        obs["coverage_reference_probes_ge"] = int(cref["probes"])

        ia, iv = Counter(col_a.finalized_integrity()), Counter(col_v.finalized_integrity())
        obs["audit_isolation_digest_equal"] = bool(dig_a == dig_b)
        obs["audit_blobs_received_ge"] = int(sum(col_a.counts[k] for k in ("cycle", "revision", "snapshot", "trace")))
        obs["audit_non_bytes_blobs_eq"] = int(ia["non_bytes_audit_blobs"] + iv["non_bytes_audit_blobs"])
        ck_a = core_a.checkpoint()
        obs["checkpoint_record_fields_eq"] = int(sum(R44._keys_containing(ck_a, n) for n in ("audit", "snapshots", "trace_record")))
        obs["hit_count_keys_outside_theory_eq"] = int(R44.hit_count_keys_outside_theory(core_a))
        obs["audit_coverage_violations_eq"] = int(
            R44.audit_coverage_violations(core_a.online_theory, col_a, True)
            + R44.audit_coverage_violations(core_v.online_theory, col_v, True)
            + int(len(col_a.snapshots) != int(core_a.online_theory.ledger["cycles"]))
            + int(len(col_v.snapshots) != int(core_v.online_theory.ledger["cycles"]))
        )
        obs["checkpoint_roundtrip_digest_equal"] = bool(dig_c == dig_a)
        obs["theory_eval_demand_calls_eq"] = int(ev_calls[0])
        obs["metadata_invariant_violations_eq"] = int(
            delta_checks["ground_mismatch"] + delta_checks["ref_mismatch"] + delta_checks["ntools_mismatch"]
            + delta_checks["subset_violation"] + delta_checks["operational_key_mismatch"]
            + ia["processed_not_subset"] + ia["examined_not_subset"] + ia["experience_pool_mismatch"]
            + ia["experience_flag_mismatch"] + iv["experience_flag_mismatch"]
        )
        obs["metadata_checked_cycles_ge"] = int(delta_checks["cycles"])
        obs["gate_witness_failures_eq"] = int(ia["gate_witness_failures"])
        obs["gate_witnesses_checked_ge"] = int(ia["base_gate_witnesses"] + ia["expansion_gate_witnesses"])
        obs["experience_witness_failures_eq"] = int(ia["experience_witness_failures"])
        obs["experience_witnesses_checked_ge"] = int(ia["experience_witnesses"])
        obs["revision_witness_failures_eq"] = int(
            ia["revision_witness_failures"] + iv["revision_witness_failures"]
            + ia["revision_modified_reproof_failures"] + iv["revision_modified_reproof_failures"]
            + ia["revision_final_state_mismatch"] + iv["revision_final_state_mismatch"]
            + ia["revision_bad_epistemic"] + iv["revision_bad_epistemic"]
            + iv["experience_witness_failures"]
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
        zwrite(zf, "scoped_knowledge.json", jbytes({k: sres[k] for k in (
            "tool_eids", "bounded_domain", "image_guarded_universal", "conditional_horn",
            "bounded_domain_count", "image_guarded_universal_count", "conditional_horn_count", "status_5key")}))
        obs["scoped_archive_count_mismatch_eq"] = int(
            (len(sres["bounded_domain"]) != sres["bounded_domain_count"])
            + (len(sres["image_guarded_universal"]) != sres["image_guarded_universal_count"])
            + (len(sres["conditional_horn"]) != sres["conditional_horn_count"])
        )
        obs["scoped_certificate_failures_eq"] = int(horn_fail + ig_fail + bd_fail)
        obs["conditional_horn_certificates_ge"] = int(len(sres["conditional_horn"]))
        rec["scoped_counts"] = {k: int(sres[k]) for k in ("bounded_domain_count", "image_guarded_universal_count", "conditional_horn_count")}
        rec["coverage_reference"] = {k: v for k, v in cref.items() if k != "mismatch_records"}
        rec["fixture"] = {
            "ere_state_digest": dig_a,
            "ere_no_sink_state_digest": dig_b,
            "ere_checkpoint_roundtrip_digest": dig_c,
            "revise_v17_state_digest": core_v.state_digest(),
            "ere_ledger": core_a.online_theory.to_dict()["ledger"],
            "revise_v17_ledger": core_v.online_theory.to_dict()["ledger"],
            "ere_snapshots": col_a.snapshots,
            "revise_v17_snapshots": col_v.snapshots,
            "ere_integrity": dict(ia),
            "revise_v17_integrity": dict(iv),
        }

    with tempfile.TemporaryDirectory(prefix="fkc045_e1_", dir=str(out_dir)) as wd:
        eqv, eqv_process = _v18_equivalence(fseed, scale, wd, proto["parent_commit"])
    obs["v18_equivalence_diff_fields_eq"] = int(sum(len(v["diff_fields"]) for v in eqv.values()))
    obs["v18_equivalence_revision_cycles_ge"] = int(eqv["REVISE_V17"]["revision_cycles"])
    rec["v18_equivalence"] = eqv
    return {"observed": obs, "records": rec, "wall_sec": round(time.perf_counter() - t0, 3),
            "process_sec": round(time.process_time() - c0 + eqv_process, 3),
            "v18_equivalence_subprocess_sec": eqv_process}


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
            for _a, ar in r[st]["arms"].items():
                for k, v in ar["integrity"].items():
                    tot[k] += int(v)
                found += int(ar["integrity"].get("accounting_boundary_found", 0))
        if "e2" in r:
            tot["e2_key_leakage"] += r["e2"]["eval_set"]["key_leakage"]
            tot["e2_experience_leakage"] += r["e2"]["eval_set"]["experience_leakage"]
            tot["e2_reproof_failures"] += r["e2"]["eval_set"]["reproof_failures"]
            tot["e2_theory_eval_demand_calls"] += r["e2"]["theory_eval_demand_calls"]
        per_seed_found.append(found)
    return tot, per_seed_found


def _rate_diffs(a_vals, b_vals, margin=0):
    return [Fraction(str(a)) - Fraction(str(b)) + Fraction(str(margin)) for a, b in zip(a_vals, b_vals)]


def _put(obs_h, tests, name, prefix, t):
    tests[name] = t
    obs_h[f"{prefix}_seeds_ge"] = t["positive"]
    obs_h[f"{prefix}_p_lt"] = t["p"]


def evaluate_hypotheses(hyps, proto, e1, results, scale, seeds, manifest):
    e2_arms = list(proto["e2"]["arms"])
    e3_arms = list(proto["e3"]["arms"])
    obs = {}
    tests = {}
    ni = proto["statistics"]["non_inferiority"]
    d_rate = ni["prospective_rate_margin"]
    has_e3 = all("e3" in r for r in results)

    o1 = dict(e1["observed"]) if e1 else {}
    tot, found = integrity_totals(results, ("e2", "e3"))
    o1.update({
        "studies_gate_witness_failures_eq": int(tot["gate_witness_failures"]),
        "studies_gate_witnesses_checked_ge": int(tot["base_gate_witnesses"] + tot["expansion_gate_witnesses"]),
        "studies_experience_witness_failures_eq": int(tot["experience_witness_failures"]),
        "studies_experience_witnesses_checked_ge": int(tot["experience_witnesses"]),
        "studies_revision_failures_eq": int(tot["revision_witness_failures"] + tot["revision_modified_reproof_failures"]
                                            + tot["revision_final_state_mismatch"] + tot["revision_bad_epistemic"]),
        "studies_revision_cycles_checked_ge": int(tot["revision_cycles"]),
        "studies_deleted_keys_in_operational_eq": int(tot["deleted_keys_in_operational"]),
        "studies_label_violations_eq": int(tot["stale_reactivation_label"] + tot["entailment_mode_label_violations"]
                                           + tot["theorems_labeled_refuted_or_invalid"]),
        "studies_metadata_violations_eq": int(tot["processed_not_subset"] + tot["examined_not_subset"]
                                              + tot["operational_dict_key_mismatch"] + tot["experience_pool_mismatch"]
                                              + tot["experience_flag_mismatch"]),
        "studies_law_violations_eq": int(tot["operational_law_violations"] + tot["ks_in_new_laws"]
                                         + tot["snapshot_non_proved_or_ks"] + tot["snapshot_5key_mismatch"]),
        "studies_runtime_violations_eq": int(tot["dangling_or_cyclic_errors"] + tot["budget_overshoot"]
                                             + tot["non_bytes_audit_blobs"] + tot["e2_theory_eval_demand_calls"]),
        "studies_prospective_leakage_eq": int(tot["e2_key_leakage"] + tot["e2_reproof_failures"]),
        "studies_experience_leakage_eq": int(tot["e2_experience_leakage"]),
        "studies_audit_coverage_violations_eq": int(tot["audit_coverage_violations"] + tot["snapshot_coverage_violations"]),
        "studies_hit_count_keys_outside_theory_eq": int(tot["hit_count_keys_outside_theory"]),
        "studies_accounting_boundary_missing_eq": int(tot["accounting_boundary_missing"]),
        "studies_accounting_boundary_found_min_per_seed_ge": int(min(found) if found else 0),
        "studies_eval_set_min_per_seed_ge": int(min(int(r["e2"]["arms"]["ERE"]["prospective"]["n_eval"]) for r in results)),
        "registered_seeds_and_scale_ok": bool(sorted(seeds) == sorted(proto["seeds"]["confirmatory"]) and scale == float(proto["scale"]["confirmatory"])),
        "registration_locked_and_clean": bool(manifest["registration_locked"] and not manifest["code_or_registry_dirty"]),
    })
    obs["H1"] = o1

    def e2(arm, field):
        if field in ("prospective.join_r_rate", "prospective.acc_rate"):
            cnt = field.split(".")[1].replace("_rate", "_count")
            out = []
            for r in results:
                pr = r["e2"]["arms"][arm]["prospective"]
                n = int(pr["n_eval"])
                out.append(Fraction(int(pr[cnt]), n) if n else Fraction(0))
            return out
        return _arr(results, "e2", arm, field)

    o2 = {}
    _put(o2, tests, "H2_v17_minus_ere_witness_intact", "fewer_witness_intact_than_v17",
         directed_test([b - a for a, b in zip(e2("ERE", "churn.witness_intact"), e2("REVISE_V17", "churn.witness_intact"))]))
    obs["H2"] = o2

    o3 = {}
    _put(o3, tests, "H3_ere_minus_coh18_join_r", "higher_join_r_than_coh18",
         directed_test(_rate_diffs(e2("ERE", "prospective.join_r_rate"), e2("COH18", "prospective.join_r_rate"))))
    _put(o3, tests, "H3_ere_minus_coh18_acc_ni", "acc_ni_vs_coh18",
         directed_test(_rate_diffs(e2("ERE", "prospective.acc_rate"), e2("COH18", "prospective.acc_rate"), d_rate)))
    obs["H3"] = o3

    o4 = {}
    for metric in ("join_r_rate", "acc_rate"):
        for comp in ("RAW", "REVISE_V17"):
            tag = f"{metric}_vs_{comp.lower()}_ni"
            _put(o4, tests, f"H4_{tag}", tag,
                 directed_test(_rate_diffs(e2("ERE", f"prospective.{metric}"), e2(comp, f"prospective.{metric}"), d_rate)))
    obs["H4"] = o4

    o5 = {}
    for comp in ("REVISE_V17", "RAW"):
        _put(o5, tests, f"H5_e2_{comp.lower()}_minus_ere_inventory", f"e2_smaller_inventory_than_{comp.lower()}",
             directed_test([b - a for a, b in zip(e2("ERE", "final_inventory"), e2(comp, "final_inventory"))]))
    if has_e3:
        for comp in ("REVISE_V17", "RAW"):
            _put(o5, tests, f"H5_e3_{comp.lower()}_minus_ere_inventory", f"e3_smaller_inventory_than_{comp.lower()}",
                 directed_test([b - a for a, b in zip(_arr(results, "e3", "ERE", "final_inventory"),
                                                      _arr(results, "e3", comp, "final_inventory"))]))
    obs["H5"] = o5

    o6, o7 = {}, {}
    if has_e3:
        d_rel = Fraction(str(ni["discovery_relative_margin"]))
        de = _arr(results, "e3", "ERE", "discovered_unique")
        for comp in ("COH18", "REVISE_V17"):
            xv = _arr(results, "e3", comp, "discovered_unique")
            _put(o6, tests, f"H6_discovery_ni_vs_{comp.lower()}", f"discovery_ni_vs_{comp.lower()}",
                 directed_test([Fraction(a) - Fraction(b) + d_rel * Fraction(b) for a, b in zip(de, xv)]))
        _put(o7, tests, "H7_ere_minus_coh18_evals_saved", "more_evals_saved_than_coh18",
             directed_test([a - b for a, b in zip(_arr(results, "e3", "ERE", "online_law_evals_saved"),
                                                  _arr(results, "e3", "COH18", "online_law_evals_saved"))]))
    obs["H6"] = o6
    obs["H7"] = o7

    o8 = {}
    _put(o8, tests, "H8_ere_minus_no_phase2_join_r", "higher_join_r_than_no_phase2",
         directed_test(_rate_diffs(e2("ERE", "prospective.join_r_rate"), e2("COH18_NO_PHASE2", "prospective.join_r_rate"))))
    _put(o8, tests, "H8_no_phase2_minus_ere_frozen_active", "fewer_frozen_active_than_no_phase2",
         directed_test([b - a for a, b in zip(e2("ERE", "frozen_active"), e2("COH18_NO_PHASE2", "frozen_active"))]))
    obs["H8"] = o8

    attribution = {
        "A1": ("COH18_NO_GATE", "COH18", "no_gate_higher_join_r"),
        "A2": ("COH18_BASE_EXEMPT", "COH18", "base_exempt_higher_join_r"),
        "A3": ("COH18_NO_MEMORY", "COH18", "no_memory_higher_join_r"),
        "A4": ("COH18_NO_PHASE2", "COH18", "no_phase2_higher_join_r"),
        "A5": ("COH18", "COH18_SMALLEST_FIRST", "largest_first_higher_join_r"),
    }
    for hid, (a_arm, b_arm, prefix) in attribution.items():
        oa = {}
        _put(oa, tests, f"{hid}_{a_arm.lower()}_minus_{b_arm.lower()}_join_r", prefix,
             directed_test(_rate_diffs(e2(a_arm, "prospective.join_r_rate"), e2(b_arm, "prospective.join_r_rate"))))
        obs[hid] = oa

    criteria_outcomes = {}
    details = {}
    for hid, hdef in hyps["hypotheses"].items():
        v, det = eval_criteria(hdef["pass_criteria"], obs.get(hid, {}))
        criteria_outcomes[hid] = v
        details[hid] = det
    prereq = hyps["prerequisite_policy"]
    verdicts = {hid: (v if hid == prereq["hypothesis"] or criteria_outcomes[prereq["hypothesis"]] == "SUPPORTED"
                      else prereq["withheld_label"]) for hid, v in criteria_outcomes.items()}
    by_kind = {}
    for hid, hdef in hyps["hypotheses"].items():
        by_kind.setdefault(hdef["kind"], {})[hid] = verdicts[hid]

    matrices = {"E2": {}, "E3": {}}
    for m in proto["e2"]["pairwise_metrics"]:
        matrices["E2"][m] = pairwise_matrix(e2_arms, {a: e2(a, m) for a in e2_arms})
    if has_e3:
        for m in proto["e3"]["pairwise_metrics"]:
            matrices["E3"][m] = pairwise_matrix(e3_arms, {a: _arr(results, "e3", a, m) for a in e3_arms})
    return {"observed": obs, "tests": tests, "criteria_outcomes": criteria_outcomes, "verdicts": verdicts,
            "verdicts_by_kind": by_kind, "details": details, "pairwise": matrices}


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
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"Output directory {out_dir} is not empty; the archive must contain only this run's files")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "phase": "FKC-045",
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
        "code_sha256": {f: sha256_file(REPO / f) for f in CODE_FILES},
        **gi,
    }
    print(f"[FKC-045] mode={mode} seeds={seeds} scale={scale} studies={studies} workers={workers}", flush=True)
    e1 = None
    if "E1" in studies:
        e1 = run_e1(proto, out_dir)
        print(f"[E1] wall={e1['wall_sec']}s observed={e1['observed']}", flush=True)
    results = []
    seed_studies = [s for s in studies if s in ("E2", "E3")]
    if seed_studies:
        e1_sec = float(e1["process_sec"]) if e1 else 0.0
        limit = (float(proto["execution"]["cpu_budget_ceiling_sec"]) - e1_sec) / len(seeds)
        manifest["seed_process_limit_sec"] = round(limit, 3)
        prog = out_dir / "progress"
        prog.mkdir(exist_ok=False)
        jobs = [(s, proto, scale, str(out_dir), seed_studies, limit) for s in seeds]
        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
                results = list(ex.map(run_seed_worker, jobs))
        except BrokenProcessPool as exc:
            recs = []
            for p in sorted(prog.glob("cpu_*.json")):
                try:
                    recs.append(json.loads(p.read_bytes()))
                except (OSError, ValueError):
                    recs.append({"file": p.name, "unreadable": True})
            readable = [float(r["process_sec"]) for r in recs if "process_sec" in r]
            (out_dir / "ATTEMPT_CANCELLED.json").write_bytes(jbytes({
                "reason": f"{type(exc).__name__}: {exc}",
                "e1_process_sec": e1_sec,
                "seed_progress_records": recs,
                "seeds_without_record": sorted(set(seeds) - {int(r["seed"]) for r in recs if "seed" in r}),
                "recorded_process_sec_total": round(e1_sec + sum(readable), 3),
                "manifest": manifest,
            }))
            raise SystemExit("[FKC-045] attempt cancelled; partial accounting in ATTEMPT_CANCELLED.json")
        for pattern in ("cpu_*.json", "cpu_*.tmp"):
            for p in prog.glob(pattern):
                p.unlink()
        prog.rmdir()
    hyp = evaluate_hypotheses(hyps, proto, e1, results, scale, seeds, manifest) if ("E2" in seed_studies and results) else None
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["wall_sec"] = round(time.perf_counter() - t0, 3)
    manifest["process_sec_total"] = round(sum(float(r["seed_process_sec"]) for r in results)
                                          + (float(e1["process_sec"]) if e1 else 0.0), 3)
    summary = {"manifest": manifest, "e1": e1, "seeds": results, "hypotheses": hyp}
    (out_dir / "summary.json").write_bytes(dumps_strict_json(summary, indent=1, sort_keys=True).encode("utf-8"))
    names = ["summary.json"] + (["e1_fixture.zip"] if e1 else []) + [f"seed_{s}.zip" for s in seeds if seed_studies]
    (out_dir / "SHA256SUMS").write_bytes("".join(f"{sha256_file(out_dir / n)}  {n}\n" for n in sorted(names)).encode("utf-8"))
    if hyp:
        print("[FKC-045] verdicts:", json.dumps(hyp["verdicts_by_kind"], sort_keys=True), flush=True)
    print(f"[FKC-045] done wall={manifest['wall_sec']}s process={manifest['process_sec_total']}s out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
