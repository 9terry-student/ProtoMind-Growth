"""Behavioural digest of one closed-loop run, for comparing Core v1.8.0 control modes with v1.7.0.

Usage: python -B equiv_digest.py <repo_root> <arm> <seed> <scale> <out_json>
  arm in {FRESH, RAW, REVISE}; <repo_root> is a checkout/export containing protomind_core and
  fkc043/registry. Works with Core v1.7.0 (online_carry_derived_laws/online_revision_mode) and
  v1.8.0 (online_theory_mode).
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

from protomind_core import CoreConfig, ProtoMindCore, __version__  # noqa: E402
from protomind_core.core import eq_key_str  # noqa: E402

ARM, SEED, SCALE, OUT = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5])
LABEL_MAP = {"REACTIVATE_NOT_ENTAILED": "REACTIVATE_NOT_PROVED_ENTAILED_2VAL"}


def h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def strip_wall(obj):
    if isinstance(obj, dict):
        return {k: strip_wall(v) for k, v in obj.items() if "wall" not in k}
    if isinstance(obj, list):
        return [strip_wall(x) for x in obj]
    return obj


reg = json.loads((ROOT / "fkc043" / "registry" / "E4_CONTINUOUS_CYCLIC_DEVELOPMENT.json").read_text(encoding="utf-8"))
rc = reg["rollout_config"]
oc = reg["online_revision_config_for_auto_arm"]
periods = int(rc["periods"]) if SCALE >= 1.0 else max(8, int(round(rc["periods"] * SCALE)))
if periods % int(rc["law_refresh_every"]):
    periods = ((periods // int(rc["law_refresh_every"])) + 1) * int(rc["law_refresh_every"])
allocs = max(15000, int(round(int(rc["allocs_per_period"]) * SCALE)))
kw = dict(
    seed=SEED, horizon=rc["horizon"], periods=periods, allocs_per_period=allocs,
    tool_add_schedule=list(rc["tool_add_schedule"]), max_consec_cached_eps=rc["max_consec_cached_eps"],
    extract_mode=rc["extract_mode"], policy_mode=rc["policy_mode"], policy_retain=rc["policy_retain"],
    policy_retain_decay=rc["policy_retain_decay"], policy_prune_threshold=rc["policy_prune_threshold"],
    online_law_feedback=True, law_feedback_source="endogenous_unified",
    online_unified_max_rounds=rc["online_unified_max_rounds"], online_rewrite_max_steps=rc["online_rewrite_max_steps"],
    online_eval_uncached_rewrite=rc["online_eval_uncached_rewrite"],
    law_refresh_periods=list(range(rc["law_refresh_every"], periods + 1, rc["law_refresh_every"])),
    online_revision_rw_steps=oc["online_revision_rw_steps"], online_revision_enable_phase2=oc["online_revision_enable_phase2"],
    online_revision_phase2_max_cands=oc["online_revision_phase2_max_cands"], online_revision_phase2_max_nodes=oc["online_revision_phase2_max_nodes"],
    online_revision_phase2_max_term_size=oc["online_revision_phase2_max_term_size"], online_revision_phase2_short_steps=oc["online_revision_phase2_short_steps"],
    online_revision_phase2_enable_cm=oc["online_revision_phase2_enable_cm"], online_revision_max_observed_terms=oc["online_revision_max_observed_terms"],
    online_revision_verify_max_steps=oc["online_revision_verify_max_steps"], online_revision_verify_max_depth=oc["online_revision_verify_max_depth"],
    online_revision_verify_max_ops=oc["online_revision_verify_max_ops"], limits=dict(rc["limits"]),
)
v18 = hasattr(CoreConfig(), "online_theory_mode")
if v18:
    kw["online_theory_mode"] = {"FRESH": "fresh", "RAW": "raw", "REVISE": "revise_v17"}[ARM]
else:
    kw["online_carry_derived_laws"] = ARM != "FRESH"
    kw["online_revision_mode"] = "autonomous" if ARM == "REVISE" else "none"
core = ProtoMindCore(CoreConfig(**kw))
rev_audits, snapshots, trace_records = [], [], []


def sink(kind, period, blob):
    obj = json.loads(blob)
    if kind == "revision":
        rev_audits.append(obj)
    elif kind == "snapshot":
        snapshots.append(obj)
    elif kind == "trace":
        trace_records.extend(obj)


if v18:
    core.audit_sink = sink
core.run_all_periods()
if not v18:
    rev_audits = list(core.online_revision_audit)
    snapshots = list(core.online_law_snapshots)
    trace_records = list(core.online_trace_records)
    active = core._online_carried_red + core._online_carried_bal
    dormant = core._online_dormant_red + core._online_dormant_bal
else:
    active = core.online_theory.active_red + core.online_theory.active_bal
    dormant = core.online_theory.dormant_red + core.online_theory.dormant_bal

snaps = [
    {
        "period": s["period"],
        "laws_sha": h([[lw["lhs"], lw["rhs"], lw.get("source"), bool(lw.get("revised", False))] for lw in s["laws"]]),
        "n_laws": len(s["laws"]),
        "carried_in": s["carried_laws_in_count"],
        "carried_out": s["carried_laws_out_count"],
        "dormant_out": s["dormant_laws_out_count"],
        "tool_eids": s["tool_eids"],
    }
    for s in snapshots
]
plog_keys = ("period", "exec_allocs_cum", "discovered_unique_cum", "bank_size_cum", "online_law_hits_delta",
             "online_law_evals_saved_delta", "online_laws_active", "promoted_count_cum", "episodes_cum")
rev = []
for a in rev_audits:
    acts = [LABEL_MAP.get(ev["action"], ev["action"]) for ev in a["decision_log"]]
    rev.append({
        "actions_sha": h(acts),
        "n_events": len(acts),
        "deleted_sha": h(sorted(a["deleted_keys"])),
        "out_sr_sha": h(a["output_sr_keys"]),
        "out_bal_sha": h(a["output_bal_keys"]),
        "out_dorm_sha": h(a["output_dorm_sr_keys"] + a["output_dorm_bal_keys"]),
        "input_sha": h(a["input_sr"] + a["input_bal"]),
        "witness_sha": h([strip_wall({k: v for k, v in ev.items() if k != "action"}) for ev in a["decision_log"]]),
    })
res = {
    "core_version": __version__,
    "arm": ARM,
    "seed": SEED,
    "scale": SCALE,
    "discovered_unique": len(core.discovered),
    "discovered_sha": h(core.discovered),
    "period_logs": [{k: p[k] for k in plog_keys} for p in core.period_logs],
    "snapshots": snaps,
    "trace_records_sha": h(strip_wall(trace_records)),
    "online_law_hits": core.online_law_hits,
    "hit_counts_sha": h(sorted(core.online_law_hit_counts.items())),
    "revision_cycles": rev,
    "final_active_sha": h(sorted(eq_key_str(lw["lhs"], lw["rhs"]) for lw in active)),
    "final_dormant_sha": h(sorted(eq_key_str(lw["lhs"], lw["rhs"]) for lw in dormant)),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8")
print("DIGEST", __version__, ARM, SEED, res["discovered_unique"], res["final_active_sha"][:12], flush=True)
