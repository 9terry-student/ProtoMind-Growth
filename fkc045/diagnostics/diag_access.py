"""FKC-045 exploratory diagnosis of the FKC-044 accessibility trade-off (post hoc; not confirmatory).

Runs the FKC-044 E2 open-loop protocol (one feedback-free exploration stream per seed, every arm's
OnlineTheory refreshes from the same base laws; theories frozen at the freeze period are evaluated on
ground relations of edges first observed after freezing) with single-factor ablations of Core v1.8.0
coherent mode, and traces the fate of the reducing laws that comparator theories use for the `join_r`
explanations the coherent theory lacks.

usage: python -B -u fkc045/diagnostics/diag_access.py <out_dir> <seeds comma-separated> [scale] [workers] [arms]
"""
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from protomind_core import core as C  # noqa: E402
from protomind_core.core import AccessibilityGate, CoreConfig, OnlineTheory, ProtoMindCore, eq_key_str  # noqa: E402

PROTO44 = json.loads((REPO / "fkc044" / "registry" / "PROTOCOL.json").read_text(encoding="utf-8"))

COH = dict(online_theory_mode="coherent", coherent_gate=True, coherent_delta=True, coherent_schedule=True,
           coherent_base_reconsider=True)
ARMS = {
    "RAW": dict(online_theory_mode="raw"),
    "REVISE_V17": dict(online_theory_mode="revise_v17"),
    "COH18": dict(COH),
    "G0": dict(COH, coherent_gate=False),
    "B0": dict(COH, coherent_base_reconsider=False),
    "G0B0": dict(COH, coherent_gate=False, coherent_base_reconsider=False),
    "M0": dict(COH, coherent_schedule=False),
    "M0X": dict(COH, coherent_schedule=False, online_revision_phase2_max_cands=None),
    "M1X": dict(COH, online_revision_phase2_max_cands=None),
    "SF": dict(COH, online_revision_phase2_order="smallest_first"),
    "D0": dict(COH, coherent_delta=False),
    "P2OFF": dict(COH, online_revision_enable_phase2=False),
    "U": dict(COH, coherent_retention="use_relative"),
    "E": dict(COH, coherent_retention="experience"),
}
REFERENCE = "COH18"
LOST_VS = ("REVISE_V17", "RAW", "G0", "B0", "G0B0", "M0", "M0X", "P2OFF", "U", "E")
EXT = dict(max_nodes=600, max_term_size=18, fwd_rewrite_steps=12)


def schedule(scale):
    rc = PROTO44["rollout_config"]
    every = int(rc["law_refresh_every"])
    periods = int(rc["periods"]) if scale >= 1.0 else max(2 * every, int(round(int(rc["periods"]) * scale)))
    if periods % every:
        periods = (periods // every + 1) * every
    allocs = max(15000, int(round(int(rc["allocs_per_period"]) * scale)))
    return periods, allocs, list(range(every, periods + 1, every)), periods - every


def build_cfg(seed, scale, arm_kw):
    periods, allocs, refs, _ = schedule(scale)
    kw = dict(PROTO44["core_config_fixed"])
    kw.update(seed=int(seed), periods=periods, allocs_per_period=allocs, law_refresh_periods=refs,
              online_law_feedback=False, law_feedback_source="none")
    kw.update(arm_kw)
    return CoreConfig(**kw)


def acc_params():
    tc = PROTO44["core_config_fixed"]
    return {"rw_steps": int(tc["online_revision_rw_steps"]), "max_nodes": int(tc["online_revision_phase2_max_nodes"]),
            "max_term_size": int(tc["online_revision_phase2_max_term_size"]),
            "short_steps": int(tc["online_revision_phase2_short_steps"])}


REC = {"log": None, "period": None}
_orig_classify = AccessibilityGate.classify


def _classify_rec(self, lhs, rhs, with_witness=False):
    cls, wit = _orig_classify(self, lhs, rhs, with_witness)
    if REC["log"] is not None:
        REC["log"].append((REC["period"], eq_key_str(lhs, rhs), cls + ("/red" if C._psize(rhs) < C._psize(lhs) else "/bal")))
    return cls, wit


AccessibilityGate.classify = _classify_rec


class Sink:
    def __init__(self):
        self.events = {}
        self.cycles = []

    def _ev(self, k, rec):
        self.events.setdefault(k, []).append(rec)

    def __call__(self, kind, period, blob):
        if kind == "revision":
            aud = json.loads(blob)
            for ev in aud["decision_log"]:
                ok = eq_key_str(ev["orig_lhs"], ev["orig_rhs"])
                nk = eq_key_str(ev["new_lhs"], ev["new_rhs"]) if "new_lhs" in ev else None
                self._ev(ok, (int(period), "rev", ev["action"], nk))
        elif kind == "cycle":
            cy = json.loads(blob)
            self.cycles.append({
                "period": int(period),
                "carried_in": set(cy["carried_in_keys"]),
                "dormant_in": set(cy["dormant_in_keys"]),
                "revision_input": set(cy["revision_input_keys"]),
                "active_out": set(cy["active_out_keys"]),
                "dormant_out": set(cy["dormant_out_keys"]),
                "base": set(cy["base_keys"]),
            })


def rematerialised(cycles):
    removed = set()
    n = 0
    for cy in cycles:
        n += len((cy["revision_input"] - cy["carried_in"]) & removed)
        held = cy["active_out"] | cy["dormant_out"]
        for k in cy["carried_in"] | cy["revision_input"] | cy["dormant_in"]:
            if k in held:
                removed.discard(k)
            else:
                removed.add(k)
    return n


def classify_keys(red, bal, items, acc):
    g_r = AccessibilityGate(red, [], **acc)
    g_a = AccessibilityGate(red, bal, **acc)
    out = {}
    for it in items:
        c1, w1 = _orig_classify(g_r, it["lhs"], it["rhs"], True)
        c2, _ = _orig_classify(g_a, it["lhs"], it["rhs"], False)
        rules = []
        if c1 == "J":
            rules = sorted({eq_key_str(s["rule_lhs"], s["rule_rhs"]) for s in w1["left_trace"] + w1["right_trace"]})
        out[it["key"]] = {"jr": c1, "acc": c2, "j_rules": rules}
    return out


def law_fate(k, sink, gate_log, freeze):
    last = None
    for p, kk, cls in gate_log:
        if kk == k and p <= freeze and cls.split("/")[0] in C.GATE_NOT_MATERIALISED:
            last = (p, "gate_withheld", cls)
    for p, _kind, act, nk in sink.events.get(k, ()):
        if p <= freeze and (last is None or p >= last[0]):
            last = (p, "revision", act)
    ever_input = any(k in cy["revision_input"] for cy in sink.cycles if cy["period"] <= freeze)
    if last is None:
        return "never_in_revision_input" if not ever_input else "in_input_dropped_by_construction"
    return f"{last[1]}:{last[2]}"


def run_seed(args):
    seed, scale, arm_names, out_dir = args
    t_all = time.perf_counter()
    periods, _a, refs, freeze = schedule(scale)
    acc = acc_params()
    stream = ProtoMindCore(build_cfg(seed, scale, dict(online_theory_mode="fresh")))
    endo = C.PersistentEndoState(
        max_tree_leaves=int(stream.cfg.endo_max_tree_leaves), max_pat_size=int(stream.cfg.endo_max_pat_size),
        min_shared_support=int(stream.cfg.endo_min_shared_support), min_erase_support=int(stream.cfg.endo_min_erase_support),
        lgg_bucket_cap=int(stream.cfg.endo_lgg_bucket_cap), min_lgg_support=int(stream.cfg.endo_min_lgg_support),
        max_lift_vars=int(stream.cfg.endo_max_lift_vars), subsumption_max_steps=int(stream.cfg.endo_subsumption_max_steps),
        propagate_old_edges=True, compact_storage=True)
    theories = {a: OnlineTheory(build_cfg(seed, scale, ARMS[a])) for a in arm_names}
    sinks = {a: Sink() for a in arm_names}
    gate_logs = {a: [] for a in arm_names}
    per_cycle = {a: [] for a in arm_names}
    frozen = {}
    snap_old = None
    for p in range(1, periods + 1):
        stream.step_period()
        if p in refs and len(stream.promoted_tool_eids) >= 4:
            eres = endo.update(stream, verify_direct_mult_all=False, verify_ground_sample_count=0,
                               classify_weak=False, accumulate_ledger=True, measure_state_bytes=True)
            for a in arm_names:
                th = theories[a]
                REC["log"], REC["period"] = gate_logs[a], p
                th.refresh(stream, endo, eres, p, audit_sink=sinks[a])
                REC["log"] = None
                per_cycle[a].append({"period": p, "active_red": len(th.active_red), "active_bal": len(th.active_bal),
                                     "dormant": len(th.dormant_red) + len(th.dormant_bal),
                                     "theory_wall_cum": round(th.ledger["refresh_wall_sec"] - th.audit_ledger["audit_emit_wall_sec"], 4)})
                if p == freeze:
                    frozen[a] = json.loads(C.dumps_strict_json(th.operational_dict()))
            if p == freeze:
                snap_old = {
                    "edges": [[int(x), int(y), int(e)] for (x, y), e in sorted(stream.app_cache.items()) if e is not None],
                    "rep": {int(k): v for k, v in endo.rep_tree.items()},
                }
    from fkc044.run import classify_new_ground  # noqa: E402
    new_edges = [[int(x), int(y), int(e)] for (x, y), e in sorted(stream.app_cache.items()) if e is not None]
    new_rep = {int(k): v for k, v in endo.rep_tree.items()}
    teids_end = [int(e) for e in stream.promoted_tool_eids]
    _old, all_new, _m, _o = classify_new_ground(snap_old["edges"], snap_old["rep"], new_edges, new_rep, teids_end,
                                               int(stream.cfg.endo_max_pat_size))
    items = [{"key": k, "lhs": all_new[k]["pair"][0], "rhs": all_new[k]["pair"][1]} for k in sorted(all_new)]
    n = len(items)
    cls = {a: classify_keys(frozen[a]["active_red"], frozen[a]["active_bal"], items, acc) for a in arm_names}
    arms_out = {}
    for a in arm_names:
        th = theories[a]
        cnt = Counter(v["acc"] for v in cls[a].values())
        jr = sum(1 for v in cls[a].values() if v["jr"] in ("MEMBER", "J"))
        acx = sum(1 for v in cls[a].values() if v["acc"] in ("MEMBER", "J", "EQ", "S", "L"))
        acts = Counter()
        for evs in sinks[a].events.values():
            for p, _k, act, _nk in evs:
                if p <= freeze:
                    acts[act] += 1
        gcnt = Counter(c for p, _k, c in gate_logs[a] if p <= freeze)
        arms_out[a] = {
            "frozen_red": len(frozen[a]["active_red"]), "frozen_bal": len(frozen[a]["active_bal"]),
            "frozen_dormant": len(frozen[a]["dormant_red"]) + len(frozen[a]["dormant_bal"]),
            "final_inventory": len(th.active_red) + len(th.active_bal) + len(th.dormant_red) + len(th.dormant_bal),
            "join_r": jr, "acc": acx, "join_r_rate": round(jr / n, 6) if n else 0.0, "acc_rate": round(acx / n, 6) if n else 0.0,
            "acc_by_class": dict(sorted(cnt.items())),
            "revision_actions_to_freeze": dict(sorted(acts.items())),
            "gate_classes_to_freeze": dict(sorted(gcnt.items())),
            "theory_wall_sec": round(th.ledger["refresh_wall_sec"] - th.audit_ledger["audit_emit_wall_sec"], 3),
            "rematerialised": rematerialised(sinks[a].cycles),
            "cycles": per_cycle[a],
        }
    ref = REFERENCE
    ref_red = frozen[ref]["active_red"]
    ref_bal = frozen[ref]["active_bal"]
    ref_keys = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in ref_red + ref_bal}
    ref_dorm = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in frozen[ref]["dormant_red"] + frozen[ref]["dormant_bal"]}
    g_ref_all = AccessibilityGate(ref_red, ref_bal, **acc)
    by_key = {it["key"]: it for it in items}
    lost = {}
    for x in LOST_VS:
        if x not in arm_names:
            continue
        xred = {eq_key_str(lw["lhs"], lw["rhs"]): lw for lw in frozen[x]["active_red"]}
        lost_keys = [k for k in sorted(cls[x]) if cls[x][k]["jr"] in ("MEMBER", "J") and cls[ref][k]["jr"] not in ("MEMBER", "J")]
        gained = sum(1 for k in cls[x] if cls[ref][k]["jr"] in ("MEMBER", "J") and cls[x][k]["jr"] not in ("MEMBER", "J"))
        ref_acc = Counter(cls[ref][k]["acc"] for k in lost_keys)
        fates = Counter()
        missing_class = Counter()
        suff = 0
        missing_all = set()
        rows = []
        for k in lost_keys:
            miss = [r for r in cls[x][k]["j_rules"] if r not in ref_keys]
            missing_all.update(miss)
            aug = AccessibilityGate(ref_red + [xred[r] for r in miss if r in xred], [], **acc)
            c_aug, _ = _orig_classify(aug, by_key[k]["lhs"], by_key[k]["rhs"], False)
            if c_aug in ("MEMBER", "J"):
                suff += 1
            rows.append({"key": k, "ref_acc": cls[ref][k]["acc"], "missing": miss, "restored_by_missing": c_aug in ("MEMBER", "J")})
        for r in sorted(missing_all):
            lw = xred.get(r)
            if lw is None:
                missing_class["not_reducing_in_comparator"] += 1
                continue
            if r in ref_dorm:
                fates["dormant_in_reference"] += 1
            else:
                fates[law_fate(r, sinks[ref], gate_logs[ref], freeze)] += 1
            c_r, _ = _orig_classify(g_ref_all, lw["lhs"], lw["rhs"], False)
            missing_class[c_r] += 1
        ext = Counter()
        cm = Counter()
        if x == "REVISE_V17":
            all_pairs = [(lw["lhs"], lw["rhs"]) for lw in ref_red + ref_bal]
            red_pairs = [(lw["lhs"], lw["rhs"]) for lw in ref_red]
            bal_pairs = [(lw["lhs"], lw["rhs"]) for lw in ref_bal]
            idx_ext = C.build_entailment_index(red_pairs, bal_pairs, allow_expanding_steps=False)
            for row in rows:
                if row["ref_acc"] != "NONE":
                    continue
                it = by_key[row["key"]]
                res = C.check_equational_entailment(it["lhs"], it["rhs"], red_pairs, bal_pairs, enable_countermodel=False,
                                                    index=idx_ext, **EXT)
                if res["status"] == "ENTAILED_VERIFIED":
                    ext["entailed_extended_budget"] += 1
                    row["extended"] = "ENTAILED"
                    continue
                w = C._find_finite_magma_2_countermodel(it["lhs"], it["rhs"], all_pairs, max_bt=4000, max_vars=5)
                if w is not None:
                    cm["not_entailed_magma2_countermodel"] += 1
                    row["extended"] = "NOT_ENTAILED_CM"
                else:
                    cm["unresolved"] += 1
                    row["extended"] = "UNRESOLVED"
        lost[x] = {
            "lost_join_r": len(lost_keys), "gained_join_r": gained,
            "reference_acc_class_of_lost": dict(sorted(ref_acc.items())),
            "restored_by_adding_missing_laws": suff,
            "missing_laws": len(missing_all),
            "missing_law_fate_in_reference": dict(sorted(fates.items())),
            "missing_law_access_class_in_reference": dict(sorted(missing_class.items())),
            "lost_none_extended": dict(sorted(ext.items())),
            "lost_none_countermodel": dict(sorted(cm.items())),
            "rows": rows[:400],
        }
    res = {"seed": int(seed), "scale": scale, "freeze": freeze, "n_eval": n, "arms": arms_out, "lost_vs_reference": lost,
           "wall_sec": round(time.perf_counter() - t_all, 2)}
    Path(out_dir, f"diag_{seed}.json").write_text(json.dumps(res, sort_keys=True, indent=1), encoding="utf-8")
    print(f"seed={seed} done wall={res['wall_sec']}s n_eval={n}", flush=True)
    return seed


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in sys.argv[2].split(",")]
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else len(seeds)
    arm_names = sys.argv[5].split(",") if len(sys.argv) > 5 else list(ARMS)
    if REFERENCE not in arm_names:
        raise SystemExit("reference arm missing")
    jobs = [(s, scale, arm_names, str(out_dir)) for s in seeds]
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for _ in pool.imap_unordered(run_seed, jobs):
            pass


if __name__ == "__main__":
    main()
