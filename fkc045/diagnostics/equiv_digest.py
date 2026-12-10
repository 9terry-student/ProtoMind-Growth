"""Behavioural digest of one closed-loop run of a FKC-044 arm, for comparing the working Core with Core v1.8.0.

usage: python -B equiv_digest.py <repo_root> <arm> <seed> <scale> <out_json>
  <repo_root> is a checkout/export containing protomind_core and fkc044/registry; arm is a FKC-044 arm
  (RAW, REVISE_V17, COHERENT, COHERENT_NO_GATE, COHERENT_NO_DELTA, COHERENT_NO_SCHEDULE). On a Core that has
  `coherent_base_reconsider`, the FKC-044 `COHERENT_NO_GATE` bundle sets it to false (v1.8.0 exempted base laws
  from Phase 2 whenever the gate was off).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

from protomind_core import CoreConfig, ProtoMindCore, __version__  # noqa: E402
from protomind_core.core import eq_key_str  # noqa: E402

ARM, SEED, SCALE, OUT = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5])


def h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


CONFIG_ECHO_KEYS = {
    "flags",
    "phase2_schedule",
    "phase2_order",
    "phase2_examined_memory",
    "experience_count",
    "experience",
    "base_gate_pool_red",
    "expansion_pool_red",
    "revision_base_keys",
    "experience_decisions",
    "phase2_maintain_executable_experience",
    "phase3_reactivate_executable_experience",
}


def strip_wall(obj):
    if isinstance(obj, dict):
        return {k: strip_wall(v) for k, v in obj.items() if "wall" not in k and k not in CONFIG_ECHO_KEYS}
    if isinstance(obj, list):
        return [strip_wall(x) for x in obj]
    return obj


proto = json.loads((ROOT / "fkc044" / "registry" / "PROTOCOL.json").read_text(encoding="utf-8"))
rc = proto["rollout_config"]
every = int(rc["law_refresh_every"])
periods = int(rc["periods"]) if SCALE >= 1.0 else max(2 * every, int(round(int(rc["periods"]) * SCALE)))
if periods % every:
    periods = (periods // every + 1) * every
allocs = max(15000, int(round(int(rc["allocs_per_period"]) * SCALE)))
acfg = proto["arms"][ARM]
kw = dict(proto["core_config_fixed"])
kw.update(seed=SEED, periods=periods, allocs_per_period=allocs, law_refresh_periods=list(range(every, periods + 1, every)),
          online_law_feedback=True, law_feedback_source="endogenous_unified",
          online_theory_mode=acfg["online_theory_mode"], coherent_gate=acfg["coherent_gate"],
          coherent_delta=acfg["coherent_delta"], coherent_schedule=acfg["coherent_schedule"])
if hasattr(CoreConfig(), "coherent_base_reconsider"):
    kw["coherent_base_reconsider"] = bool(acfg["coherent_gate"])
core = ProtoMindCore(CoreConfig(**kw))
blobs = {"cycle": [], "revision": [], "snapshot": [], "trace": []}


def sink(kind, period, blob):
    blobs[kind].append(strip_wall(json.loads(blob)))


core.audit_sink = sink
core.run_all_periods()
th = core.online_theory
plog_keys = ("period", "exec_allocs_cum", "discovered_unique_cum", "bank_size_cum", "online_law_hits_delta",
             "online_law_evals_saved_delta", "online_laws_active", "promoted_count_cum", "episodes_cum")
res = {
    "core_version": __version__,
    "arm": ARM,
    "seed": SEED,
    "scale": SCALE,
    "discovered_unique": len(core.discovered),
    "discovered_sha": h(core.discovered),
    "period_logs": [{k: p[k] for k in plog_keys} for p in core.period_logs],
    "cycle_sha": [h(b) for b in blobs["cycle"]],
    "revision_sha": [h(b) for b in blobs["revision"]],
    "snapshot_sha": [h(b) for b in blobs["snapshot"]],
    "trace_sha": h(blobs["trace"]),
    "online_law_hits": core.online_law_hits,
    "hit_counts_sha": h(sorted(core.online_law_hit_counts.items())),
    "final_active_sha": h(sorted(eq_key_str(lw["lhs"], lw["rhs"]) for lw in th.active_red + th.active_bal)),
    "final_dormant_sha": h(sorted(eq_key_str(lw["lhs"], lw["rhs"]) for lw in th.dormant_red + th.dormant_bal)),
    "examined_sha": h(sorted(th.examined_keys)),
    "processed_sha": h(sorted(th.processed_keys)),
    "process_sec": round(time.process_time(), 3),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8")
print("DIGEST", __version__, ARM, SEED, res["discovered_unique"], res["final_active_sha"][:12], flush=True)
