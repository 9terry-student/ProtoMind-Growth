"""Independent role execution backends for Antigravity Continuous Autonomous Research."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional

from .core import (
    APPROVED_AUTONOMOUS_OPERATIONS, append_error_log, atomic_write_json, canonical, digest,
    load_json, once_write_json, sha_file, utc_now_iso,
)
from .isolation import inspect_source
from .ports.v101_diagnostics import DiagnosticPort, get_diagnostic_port
from .inquiry import POLICY as INQUIRY_POLICY
from .seed_protocol import DIRECTOR_FIELDS, DIRECTOR_INSTRUCTIONS
from .slots import (
    AwaitingAgentTurn,
    PM_ROLE_SCHEMAS,
    RoleSlotLedger,
    RESPONSE_INVALID,
    classify_slot_failure_v2,
    verify_response_repair_authorization,
    code_prompt,
    blind_research_reviewer_prompt,
    blind_reviewer_port_id,
    validate_role_response,
)


class RoleBackend(ABC):
    """Defines strictly separated Director, Executor, Adversarial Reviewer, and Critic roles."""

    backend_mode: str = "ANTIGRAVITY_AUTONOMOUS"
    telemetry_mode: str = "OBSERVED"
    execution_provenance: str = "DETERMINISTIC_SCRIPTED_BACKEND"
    uses_slot_ledger: bool = False

    @abstractmethod
    def director_turn(self, job_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate the next falsifiable scientific proposal from current memory and open hypotheses."""

    @abstractmethod
    def executor_turn(
        self,
        job_dir: Path,
        proposal: Dict[str, Any],
        port: DiagnosticPort,
        *,
        input_schema_summary: Optional[Dict[str, Any]] = None,
        repair_error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Implement standalone pure-Python analysis code matching `port.contract`."""

    @abstractmethod
    def reviewer_turn(
        self,
        job_dir: Path,
        proposal: Dict[str, Any],
        port: DiagnosticPort,
        executor_source: str,
        *,
        input_schema_summary: Optional[Dict[str, Any]] = None,
        repair_error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Adversarially inspect `executor_source` (NEVER seeing Executor counts/results) and author
        an independently structured recomputation script."""

    def critic_turn(
        self,
        job_dir: Path,
        *,
        proposal: Dict[str, Any],
        metrics: Dict[str, Any],
        reviewer_feedback: Dict[str, Any],
        posthoc_evaluation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Interpret verified results strictly under preregistered falsifier rules."""
        return {
            "assessment": "INCONCLUSIVE",
            "interpretation": f"Verified diagnostic metrics for {proposal.get('hypothesis_id')} within frozen baseline scope.",
            "counterexamples": [],
            "theory_update": "Diagnostic statistics verified numerically; causal/new-architecture transfer remains unconfirmed until authorized training runs.",
            "next_experiment": reviewer_feedback.get("next_question") or proposal.get("unresolved", ""),
            "limitations": [reviewer_feedback.get("limitations", "Post-hoc frozen diagnostic only.")],
        }


_EXECUTOR_SOURCES: Dict[str, str] = {
    "v101_event_summary_v1": """import hashlib
import json
import sys

path = sys.argv[1]
expected = sys.argv[2]
with open(path, "rb") as fh:
    raw = fh.read()
actual = hashlib.sha256(raw).hexdigest()
if actual != expected:
    raise RuntimeError("INPUT_SHA_MISMATCH")
data = json.loads(raw.decode("utf-8"))

runs = data["runs"]
eligible = 0
successes = 0
gate_events = 0
gate_approved = 0
missing_spec = 0
growth_runs = 0
for run in runs:
    if run["condition"] != "growth":
        continue
    growth_runs += 1
    for plan in run["plans"]:
        if plan["eligible"]:
            eligible += 1
            if plan["success"]:
                successes += 1
    for ev in run["events"]:
        gate_events += 1
        if ev["approved"]:
            gate_approved += 1
        if not ev["has_spec"]:
            missing_spec += 1

print(json.dumps({
    "input_sha256": actual,
    "metrics": {
        "run_count": len(runs),
        "growth_runs": growth_runs,
        "eligible": eligible,
        "successes": successes,
        "gate_events": gate_events,
        "gate_approved": gate_approved,
        "missing_spec": missing_spec,
    },
}, sort_keys=True))
""",
    "v101_regime_interference_v1": """import hashlib
import json
import sys

path = sys.argv[1]
expected = sys.argv[2]
with open(path, "rb") as fh:
    raw = fh.read()
actual = hashlib.sha256(raw).hexdigest()
if actual != expected:
    raise RuntimeError("INPUT_SHA_MISMATCH")
data = json.loads(raw.decode("utf-8"))

def eval_hinge(points, th):
    if not points:
        return False, 0.0
    yy = [p["y"] * p["y"] for p in points]
    mse_before = sum(yy) / len(points)
    phis = [max(0.0, p["u"] - th) for p in points]
    denom = sum(v * v for v in phis)
    if denom <= 1e-8:
        return False, 0.0
    c_hat = sum(v * p["y"] for v, p in zip(phis, points)) / denom
    err = [(p["y"] - c_hat * v) ** 2 for p, v in zip(points, phis)]
    mse_after = sum(err) / len(points)
    red = (mse_before - mse_after) / max(1e-12, mse_before)
    return red >= 0.80, c_hat

records = data["records"]
approved = 0
pool_pass = 0
reg_pass = 0
non_old_total = 0
non_old_pool_pass = 0
non_old_reg_pass = 0
pool_ratios = []
reg_ratios = []

for rec in records:
    if rec["actually_approved_ep112"]:
        approved += 1
    th = rec["true_th"]
    tc = rec["true_c"]
    pts_all = rec["fit_points"]
    pts_reg = [p for p in pts_all if p["in_active_phase"]]
    ok_p, cp = eval_hinge(pts_all, th)
    ok_r, cr = eval_hinge(pts_reg, th)
    if ok_p:
        pool_pass += 1
    if ok_r:
        reg_pass += 1
    if rec["phase"] != "old":
        non_old_total += 1
        if ok_p:
            non_old_pool_pass += 1
        if ok_r:
            non_old_reg_pass += 1
    if abs(tc) > 0.0:
        if any(p["u"] > th for p in pts_all):
            pool_ratios.append(round(cp / tc, 6))
        if any(p["u"] > th for p in pts_reg):
            reg_ratios.append(round(cr / tc, 6))

def median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return round(s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m]), 6)

mean_pr = round(sum(pool_ratios) / len(pool_ratios), 6) if pool_ratios else 0.0
mean_rr = round(sum(reg_ratios) / len(reg_ratios), 6) if reg_ratios else 0.0
med_pe = median([abs(r - 1.0) for r in pool_ratios])
med_re = median([abs(r - 1.0) for r in reg_ratios])
print(json.dumps({
    "input_sha256": actual,
    "metrics": {
        "total_relations": len(records),
        "actually_approved": approved,
        "pooled_fit_pass_80pct": pool_pass,
        "active_regime_fit_pass_80pct": reg_pass,
        "non_old_total": non_old_total,
        "non_old_pooled_pass_80pct": non_old_pool_pass,
        "non_old_active_regime_pass_80pct": non_old_reg_pass,
        "mean_pooled_slope_ratio": mean_pr,
        "mean_active_regime_slope_ratio": mean_rr,
        "median_pooled_abs_slope_rel_err": med_pe,
        "median_active_regime_abs_slope_rel_err": med_re,
    },
}, sort_keys=True))
""",
    "v101_support_planning_v1": """import hashlib
import json
import sys

path = sys.argv[1]
expected = sys.argv[2]
with open(path, "rb") as fh:
    raw = fh.read()
actual = hashlib.sha256(raw).hexdigest()
if actual != expected:
    raise RuntimeError("INPUT_SHA_MISMATCH")
data = json.loads(raw.decode("utf-8"))

fit_ok = 0
hold_ok = 0
zero_act = 0
for r in data["relations"]:
    fr = r["fit_reg"]
    hr = r["hold_reg"]
    if fr["rows"] >= 12 and fr["active"] >= 3 and fr["inactive"] >= 2 and fr["spread"] >= 0.15:
        fit_ok += 1
    if hr["rows"] >= 8 and hr["active"] >= 3 and hr["inactive"] >= 2 and hr["spread"] >= 0.15:
        hold_ok += 1
    if fr["active"] == 0:
        zero_act += 1

non_unreach = 0
elig = 0
l_succ = 0
o_succ = 0
gaps = []
for p in data["plans"]:
    if p["tag"] != "unreachable":
        non_unreach += 1
    if p["eligible"]:
        elig += 1
        if p["learner_success"]:
            l_succ += 1
        if p["oracle_success"]:
            o_succ += 1
        gaps.append(p["learner_error"] - p["oracle_error"])

mean_gap = round(sum(gaps) / len(gaps), 6) if gaps else 0.0
print(json.dumps({
    "input_sha256": actual,
    "metrics": {
        "total_relations": len(data["relations"]),
        "fit_reg_support_ok": fit_ok,
        "hold_reg_support_ok": hold_ok,
        "zero_active_fit_reg": zero_act,
        "non_unreachable_plans": non_unreach,
        "eligible_plans": elig,
        "learner_eligible_successes": l_succ,
        "oracle_eligible_successes": o_succ,
        "mean_eligible_oracle_gap": mean_gap,
    },
}, sort_keys=True))
""",
}

# Independently structured Reviewer scripts (different expressions & accumulation)
_REVIEWER_SOURCES: Dict[str, str] = {
    "v101_event_summary_v1": """import collections
import hashlib
import json
import sys

with open(sys.argv[1], "rb") as stream:
    payload = stream.read()
digest_hex = hashlib.sha256(payload).hexdigest()
if digest_hex != sys.argv[2]:
    raise ValueError("Digest verification failed")
doc = json.loads(payload)
counts = collections.Counter()
counts["run_count"] = len(doc["runs"])
for item in [r for r in doc["runs"] if r.get("condition") == "growth"]:
    counts["growth_runs"] += 1
    elig_plans = [p for p in item["plans"] if p["eligible"]]
    counts["eligible"] += len(elig_plans)
    counts["successes"] += sum(1 for p in elig_plans if p["success"])
    counts["gate_events"] += len(item["events"])
    counts["gate_approved"] += sum(1 for e in item["events"] if e["approved"])
    counts["missing_spec"] += sum(1 for e in item["events"] if not e["has_spec"])

out = {k: counts[k] for k in ("run_count", "growth_runs", "eligible", "successes", "gate_events", "gate_approved", "missing_spec")}
print(json.dumps({"input_sha256": digest_hex, "metrics": out}, sort_keys=True))
""",
    "v101_regime_interference_v1": """import hashlib
import json
import math
import sys

with open(sys.argv[1], "rb") as stream:
    blob = stream.read()
sha_hex = hashlib.sha256(blob).hexdigest()
if sha_hex != sys.argv[2]:
    raise ValueError("Digest verification failed")
doc = json.loads(blob)

def fit_stats(obs, thresh):
    n = len(obs)
    if n == 0:
        return (False, 0.0, False)
    s_yy = 0.0
    s_pp = 0.0
    s_py = 0.0
    has_pos = False
    for pt in obs:
        u = pt["u"]
        y = pt["y"]
        s_yy += y * y
        if u > thresh:
            has_pos = True
            d = u - thresh
            s_pp += d * d
            s_py += d * y
    if s_pp <= 1e-8:
        return (False, 0.0, has_pos)
    slope = s_py / s_pp
    s_err = 0.0
    for pt in obs:
        d = pt["u"] - thresh if pt["u"] > thresh else 0.0
        r = pt["y"] - slope * d
        s_err += r * r
    mse0 = s_yy / n
    mse1 = s_err / n
    frac = (mse0 - mse1) / max(1e-12, mse0)
    return (frac >= 0.80, slope, has_pos)

summary = {
    "total_relations": 0,
    "actually_approved": 0,
    "pooled_fit_pass_80pct": 0,
    "active_regime_fit_pass_80pct": 0,
    "non_old_total": 0,
    "non_old_pooled_pass_80pct": 0,
    "non_old_active_regime_pass_80pct": 0,
}
pr = []
rr = []
for entry in doc["records"]:
    summary["total_relations"] += 1
    if entry["actually_approved_ep112"]:
        summary["actually_approved"] += 1
    th = entry["true_th"]
    tc = entry["true_c"]
    all_pts = entry["fit_points"]
    act_pts = [x for x in all_pts if x["in_active_phase"] is True]
    ok_all, c_all, act_all = fit_stats(all_pts, th)
    ok_act, c_act, act_reg = fit_stats(act_pts, th)
    summary["pooled_fit_pass_80pct"] += int(ok_all)
    summary["active_regime_fit_pass_80pct"] += int(ok_act)
    if entry["phase"] != "old":
        summary["non_old_total"] += 1
        summary["non_old_pooled_pass_80pct"] += int(ok_all)
        summary["non_old_active_regime_pass_80pct"] += int(ok_act)
    if math.fabs(tc) > 0.0:
        if act_all:
            pr.append(round(c_all / tc, 6))
        if act_reg:
            rr.append(round(c_act / tc, 6))

def calc_median(xs):
    if not xs:
        return 0.0
    ordered = sorted(xs)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return round(ordered[mid], 6)
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 6)

summary["mean_pooled_slope_ratio"] = round(sum(pr) / len(pr), 6) if pr else 0.0
summary["mean_active_regime_slope_ratio"] = round(sum(rr) / len(rr), 6) if rr else 0.0
summary["median_pooled_abs_slope_rel_err"] = calc_median([math.fabs(x - 1.0) for x in pr])
summary["median_active_regime_abs_slope_rel_err"] = calc_median([math.fabs(x - 1.0) for x in rr])
print(json.dumps({"input_sha256": sha_hex, "metrics": summary}, sort_keys=True))
""",
    "v101_support_planning_v1": """import collections
import hashlib
import json
import sys

with open(sys.argv[1], "rb") as stream:
    raw_bytes = stream.read()
sha_hex = hashlib.sha256(raw_bytes).hexdigest()
if sha_hex != sys.argv[2]:
    raise ValueError("Digest verification failed")
doc = json.loads(raw_bytes)

def passes_support(bucket, min_rows):
    return (
        bucket["rows"] >= min_rows
        and bucket["active"] >= 3
        and bucket["inactive"] >= 2
        and bucket["spread"] >= 0.15
    )

tally = collections.Counter()
tally["total_relations"] = len(doc["relations"])
for rel in doc["relations"]:
    tally["fit_reg_support_ok"] += int(passes_support(rel["fit_reg"], 12))
    tally["hold_reg_support_ok"] += int(passes_support(rel["hold_reg"], 8))
    if rel["fit_reg"]["active"] == 0:
        tally["zero_active_fit_reg"] += 1

diffs = []
for item in doc["plans"]:
    if item["tag"] != "unreachable":
        tally["non_unreachable_plans"] += 1
    if item["eligible"]:
        tally["eligible_plans"] += 1
        tally["learner_eligible_successes"] += int(item["learner_success"])
        tally["oracle_eligible_successes"] += int(item["oracle_success"])
        diffs.append(item["learner_error"] - item["oracle_error"])

metrics = {
    "total_relations": tally["total_relations"],
    "fit_reg_support_ok": tally["fit_reg_support_ok"],
    "hold_reg_support_ok": tally["hold_reg_support_ok"],
    "zero_active_fit_reg": tally["zero_active_fit_reg"],
    "non_unreachable_plans": tally["non_unreachable_plans"],
    "eligible_plans": tally["eligible_plans"],
    "learner_eligible_successes": tally["learner_eligible_successes"],
    "oracle_eligible_successes": tally["oracle_eligible_successes"],
    "mean_eligible_oracle_gap": round(sum(diffs) / len(diffs), 6) if diffs else 0.0,
}
print(json.dumps({"input_sha256": sha_hex, "metrics": metrics}, sort_keys=True))
""",
}


class AntigravityAutonomousBackend(RoleBackend):
    """Deterministic Linux-native scientific diagnostic Director/Executor/Reviewer backend."""

    backend_mode = "ANTIGRAVITY_DETERMINISTIC_DIAGNOSTIC_BACKEND"
    telemetry_mode = "OBSERVED"

    def __init__(self, *, emit_candidate_architecture_after_diagnostics: bool = True) -> None:
        self.emit_candidate_architecture_after_diagnostics = emit_candidate_architecture_after_diagnostics

    def director_turn(self, job_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        completed_ports = set(context.get("completed_ports", []))
        completed_ids = set(context.get("completed_hypothesis_ids", []))
        memory = context.get("memory", {})
        baseline_commit = context["baseline_commit"]

        candidates: List[Dict[str, Any]] = [
            {
                "port_id": "v101_event_summary_v1",
                "hypothesis_id": "H02-EVENT-SUMMARY",
                "parent_hypothesis_id": "v101-failure",
                "operation": "stored_evidence_diagnostic",
                "authority_id": "PM-USER-20261116-DIAGNOSTIC",
                "training": False,
                "oracle_to_model": False,
                "new_gradient": False,
                "external_data": False,
                "gpu": False,
                "baseline_commit": baseline_commit,
                "question": "What are exact growth eligible tasks, successes, gate approval count, and missing_spec rejections across all 50 frozen v101 confirmation runs up to ep 112?",
                "evidence": "Historical summary reports 9/40 eligible, 0% unseen success, 4/35 relation discovery.",
                "competing_hypotheses": "H1: gate rejects before spec fit (missing_spec dominates) vs H2: spec is fitted cleanly but fails hold_support/hold_gain.",
                "mechanism": "Frozen confirmation run logs record each gate attempt spec and hold outcome across ep <= 112.",
                "falsifier": "If approved >= 15/35 or missing_spec == 0 on unapproved slots, missing-spec dominance is falsified.",
                "implementation": "v101_event_summary_v1",
                "data_split": "Read-only frozen results/v101_confirmation/runs/*.json split evaluated at ep=112",
                "controls": "Report run_count across all 50 runs (10 conditions) separately from growth diagnostics.",
                "ablations": "None (read-only raw log aggregation).",
                "independent_validation": "Adversarial Reviewer writes independent counter without seeing Executor counts.",
                "resources": "cpu=1, read-only JSON scan < 5s",
                "success": "Bit-exact match between Executor and Independent Reviewer counts.",
                "failure": "Any count mismatch or integrity failure.",
                "unresolved": "Event summary cannot isolate regime mixing vs support starvation.",
            },
            {
                "port_id": "v101_regime_interference_v1",
                "hypothesis_id": "H03-REGIME-INTERFERENCE",
                "parent_hypothesis_id": "H02-EVENT-SUMMARY",
                "operation": "posthoc_evaluator_diagnostic",
                "authority_id": "PM-USER-20261116-DIAGNOSTIC",
                "training": False,
                "oracle_to_model": False,
                "new_gradient": False,
                "external_data": False,
                "gpu": False,
                "baseline_commit": baseline_commit,
                "question": "Does pooling fit episodes across inactive and active phases attenuate learned slopes and collapse MSE reduction below 80% for A/B/C relations?",
                "evidence": f"Memory revisions={memory.get('revisions', 0)}; learner.grow_v101 uses full self.fit spanning old(16)/A(32)/B(32)/C(32).",
                "competing_hypotheses": "H1 (Regime Interference): inactive-phase y=0 dilution causes pooled 1D hinge fit failure while active-phase fit passes >= 80% MSE reduction vs H2 (Noisy/Unidentifiable Residuals): even single-regime fit fails.",
                "mechanism": "When a slot is exercised in active u > th outside the phase where the causal relation exists, true residual y=0 pulls OLS slope c toward p_active * c_true and inflates residual MSE.",
                "falsifier": "If active_regime_fit_pass_80pct <= pooled_fit_pass_80pct on non-old relations, regime interference is falsified as a primary bottleneck.",
                "implementation": "v101_regime_interference_v1",
                "data_split": "Frozen ep 0..111 fit episodes ((ep+1)%4 != 0) from 5 growth experience_s*.npz files; evaluator truth used post-hoc only.",
                "controls": "Compare pooled vs active-phase-restricted fit identically using same 80% reduction bar and true relation thresholds.",
                "ablations": "Stratify old relations (active in all phases) vs non-old A/B/C/B_mid/B_branch/D_conv relations.",
                "independent_validation": "Adversarial Reviewer independently fits pooled vs single-regime OLS slopes without seeing Executor metrics.",
                "resources": "cpu=1, frozen experience_s*.npz post-hoc audit",
                "success": "Quantifies pooled vs active-regime pass counts and slope attenuation ratio with bit-exact agreement.",
                "failure": "Any discrepancy with independent reviewer recomputation.",
                "unresolved": "Single-regime separability does not yet measure downstream active-support starvation.",
            },
            {
                "port_id": "v101_support_planning_v1",
                "hypothesis_id": "H01-H05-H06-SUPPORT-PLANNING",
                "parent_hypothesis_id": "H03-REGIME-INTERFERENCE",
                "operation": "posthoc_evaluator_diagnostic",
                "authority_id": "PM-USER-20261116-DIAGNOSTIC",
                "training": False,
                "oracle_to_model": False,
                "new_gradient": False,
                "external_data": False,
                "gpu": False,
                "baseline_commit": baseline_commit,
                "question": "Even within active phases, how often do downstream relations (C, B_branch, D_conv) fail hold/fit active support thresholds, and what is the evaluator-oracle vs learner planning error gap on eligible tasks?",
                "evidence": "Phase isolation disables upstream A during phase B and disables B_mid during phase C, starving downstream inputs above threshold.",
                "competing_hypotheses": "H1 (Support & Upstream Starvation): active-phase hold_reg support passes < 10/35 and zero-active slots occur vs H2 (Pure Planning Failure): support suffices and only rollout fails.",
                "mechanism": "Sequential single-phase isolation breaks upstream activation chains; hold split (1/4 of 32=8 eps) fails active>=3 & inactive>=2 & spread>=0.15.",
                "falsifier": "If hold_reg_support_ok >= 25/35 and zero_active_fit_reg == 0, upstream support starvation is falsified.",
                "implementation": "v101_support_planning_v1",
                "data_split": "Frozen ep 0..111 fit vs hold splits + frozen ep 112 blind compositional evaluation suite (40 compositional + 5 unreachable).",
                "controls": "Include unreachable negative control separation and oracle replay under identical disabled relation sets.",
                "ablations": "Measure fit_reg vs hold_reg separately alongside eligible oracle gap.",
                "independent_validation": "Adversarial Reviewer recomputes support gate flags and eligible oracle error gaps independently.",
                "resources": "cpu=1, frozen evaluator replay",
                "success": "Bit-exact independent match quantifying support starvation and learner-oracle error gap.",
                "failure": "Mismatch against independent recomputation.",
                "unresolved": "Testing new architecture fixes requires explicit training/gradient authorization.",
            },
        ]

        for cand in candidates:
            if cand["port_id"] not in completed_ports and cand["hypothesis_id"] not in completed_ids:
                job_dir.mkdir(parents=True, exist_ok=True)
                once_write_json(job_dir / "PROPOSAL_DIRECTIVE.json", {"selected_port": cand["port_id"]})
                return cand

        # Once approved diagnostics complete, propose the scientifically derived next architecture!
        # Because it requires new architecture implementation/training (`training=True`), AuthorityGate
        # will cleanly classify it as `WAIT_AUTHORITY` and preserve the design without bypassing authority.
        return {
            "hypothesis_id": "H-V011-REGIME-CHANGEPOINT-ARCH",
            "parent_hypothesis_id": "H01-H05-H06-SUPPORT-PLANNING",
            "operation": "candidate_v011_regime_architecture",
            "authority_id": "PM-USER-20261116-DIAGNOSTIC",
            "training": True,
            "oracle_to_model": False,
            "new_gradient": True,
            "external_data": False,
            "gpu": False,
            "baseline_commit": baseline_commit,
            "question": "Does regime-consistent context segmentation (CUSUM/change-point weighted sliding fit) + boundary-seeking curiosity exploration recover A/B/C/B_mid/B_branch/D_conv composition without oracle hints?",
            "evidence": "Completed diagnostics show pooling inactive regimes drops residual fit pass rate dramatically and upstream phase isolation starves downstream active support.",
            "competing_hypotheses": "H1: Regime-gated discovery + active boundary probing raises full relation recall and compositional task success while keeping all_pairs false discovery near 0 vs H2: Continual forgetting or false-positive gates degrade compositional generalization.",
            "mechanism": "Separate prediction residual stability by local context/window before hinge fitting; preserve discovered relations across phase switches without overwriting active heads; direct exploratory rollouts toward high-uncertainty boundary regions of candidate slots.",
            "falsifier": "If unseen compositional task success on blind seeds stays < 20% or all_pairs false discovery exceeds 10% across confirmation seeds, reject mechanism.",
            "implementation": "track_b_v011 candidate (awaiting authority before training/evaluation execution)",
            "data_split": "Development seeds: 3. Blind development only with no oracle to learner/planner.",
            "dev_seed_count": 3,
            "controls": "v101_growth baseline, no_gate, all_pairs, no_preserve, no_plan_use.",
            "ablations": "Regime-windowing only vs boundary probing only vs combined.",
            "independent_validation": "Adversarial Reviewer audits gradient ownership (sgd_head isolation) and blind seed separation.",
            "resources": "cpu (multi-seed confirmation run once authorized)",
            "success": "Relation recall > 75% including A/B/C hierarchy and compositional unseen success > 50%.",
            "failure": "Null improvement or spurious gate approvals.",
            "unresolved": "Requires explicit user authorization for new training / track_b_v011 protocol.",
        }

    def executor_turn(
        self,
        job_dir: Path,
        proposal: Dict[str, Any],
        port: DiagnosticPort,
        *,
        input_schema_summary: Optional[Dict[str, Any]] = None,
        repair_error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        src = _EXECUTOR_SOURCES[port.port_id]
        inspect_source(src)
        return {
            "summary": f"Executor pure-Python diagnostic implementation for {port.port_id} ({proposal['hypothesis_id']})",
            "python_source": src,
        }

    def reviewer_turn(
        self,
        job_dir: Path,
        proposal: Dict[str, Any],
        port: DiagnosticPort,
        executor_source: str,
        *,
        input_schema_summary: Optional[Dict[str, Any]] = None,
        repair_error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Adversarial inspection of Executor code WITHOUT seeing Executor's numeric outputs.
        inspect_source(executor_source)
        lowered = executor_source.lower()
        if any(tok in lowered for tok in ("blindworld", "track_b", "oracle_to_model", "torch", "optimizer")):
            return {
                "verdict": "REJECTED",
                "findings": "Potential evaluator/model/oracle import detected inside executor source.",
                "limitations": "Aborted prior to recomputation.",
                "python_source": _REVIEWER_SOURCES[port.port_id],
                "next_question": proposal["unresolved"],
            }

        review_src = _REVIEWER_SOURCES[port.port_id]
        inspect_source(review_src)
        return {
            "verdict": "VERIFIED_DIAGNOSTIC",
            "findings": (
                f"Static AST inspection passed ({len(executor_source)} bytes); no private attributes, "
                f"oracle leakage, training loops, or hardcoded metrics detected for {port.port_id}."
            ),
            "limitations": (
                "Post-hoc diagnostic on frozen baseline confirmation data only; "
                "does not constitute new architecture confirmation or alter training authority."
            ),
            "python_source": review_src,
            "next_question": proposal["unresolved"],
        }


class SimulatedTestProviderBackend(RoleBackend):
    """Fault-injection & workflow test double strictly marked SIMULATED_TEST_ONLY."""

    backend_mode = "SIMULATED_TEST_PROVIDER"
    telemetry_mode = "SIMULATED"
    execution_provenance = "SIMULATED_TEST_ONLY"

    def __init__(self, *, fault_mode: Optional[str] = None) -> None:
        self.fault_mode = fault_mode

    def director_turn(self, job_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        if self.fault_mode == "CODEX_QUOTA":
            raise RuntimeError("CODEX_QUOTA:EXHAUSTED:simulated_test_fault")
        if self.fault_mode == "ORDINARY_USAGE_DENIED":
            raise RuntimeError("ORDINARY_USAGE_DENIED:simulated_test_fault")
        if self.fault_mode == "UNKNOWN_OUTCOME":
            once_write_json(job_dir / "INTENT.json", {"simulated_test": True, "no_resend": True})
            raise RuntimeError("UNKNOWN_OUTCOME:simulated_unconfirmed_disconnect")
        if self.fault_mode == "TRANSIENT_FAILURE":
            raise RuntimeError("TRANSIENT_FAILURE:simulated_503")
        return AntigravityAutonomousBackend().director_turn(job_dir, context)

    def executor_turn(
        self,
        job_dir: Path,
        proposal: Dict[str, Any],
        port: DiagnosticPort,
        *,
        input_schema_summary: Optional[Dict[str, Any]] = None,
        repair_error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return AntigravityAutonomousBackend().executor_turn(job_dir, proposal, port)

    def reviewer_turn(
        self,
        job_dir: Path,
        proposal: Dict[str, Any],
        port: DiagnosticPort,
        executor_source: str,
        *,
        input_schema_summary: Optional[Dict[str, Any]] = None,
        repair_error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        res = AntigravityAutonomousBackend().reviewer_turn(job_dir, proposal, port, executor_source)
        if self.fault_mode == "REVIEW_MISMATCH":
            # Corrupt reviewer output deterministically to verify integrity rejection.
            res["python_source"] = res["python_source"].replace("len(doc[\"runs\"])", "999")
        return res


class AntigravitySubagentBackend(RoleBackend):
    """ContraMamba-equivalent slot-ledger adapter for real Antigravity AI Subagents.

    Uses immutable UUID slots (`RoleSlotLedger`):
    - Writes `REQUEST.json`, `PROMPT.md`, `OUTPUT_SCHEMA.json`, and `INTENT.json`.
    - If `RESULT_CAPSULE.json` is already committed for this binding (submitted by a real
      Antigravity `invoke_subagent` turn), verifies integrity and returns the structured JSON.
    - If `FAILURE.json` exists, triages via `classify_slot_failure_v2` without resending.
    - If `INTENT.json` exists with neither result nor failure, pauses cleanly with
      `AwaitingAgentTurn` so the Antigravity orchestrator (`/goal` or interactive session)
      executes the isolated subagent and commits the signed capsule.
    """

    backend_mode = "ANTIGRAVITY_AI_SUBAGENT_SLOTS"
    telemetry_mode = "OBSERVED"
    execution_provenance = "LIVE_ANTIGRAVITY_AI_SUBAGENT"
    uses_slot_ledger = True
    expire_pending_intents = True
    reviewer_receives_executor_source = True
    supports_scientific_hold = False

    def __init__(
        self,
        research_root: Path,
        *,
        slot_timeout_seconds: float = 600.0,
        max_slot_attempts: int = 3,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.research_root = Path(research_root)
        self.slots = RoleSlotLedger(self.research_root)
        self.slot_timeout_seconds = float(slot_timeout_seconds)
        self.max_slot_attempts = int(max_slot_attempts)
        self._clock: Callable[[], float] = clock or time.time

    def _resolve_slot_dir(self, binding: Dict[str, Any]) -> Path:
        slot_id = str(binding["slot_id"])
        slots_root = self.slots.slots_dir.resolve()
        slot = (slots_root / slot_id).resolve()
        if slot.parent != slots_root or slot.name != slot_id:
            raise RuntimeError("INTEGRITY_FAILURE:role binding is outside the selected slots directory")
        return slot

    def _allocate_and_bind(
        self,
        *,
        job_dir: Path,
        binding_path: Path,
        attempts_path: Path,
        cycle_id: str,
        role: str,
        request: Dict[str, Any],
        prompt: str,
        schema: Dict[str, Any],
        attempt: int,
    ) -> Path:
        slot = self.slots.allocate(
            cycle_id=cycle_id,
            role=role,
            request=request,
            provenance={"backend": self.backend_mode, "agent_id": "antigravity"},
            attempt=attempt,
            timeout_seconds=self.slot_timeout_seconds,
        )
        binding_doc = {
            "slot_id": slot.name,
            "slot_dir": str(slot),
            "role": role,
            "cycle_id": cycle_id,
            "attempt": attempt,
            "timeout_seconds": self.slot_timeout_seconds,
        }
        atomic_write_json(binding_path, binding_doc)
        attempts = load_json(attempts_path) if attempts_path.exists() else {"role": role, "cycle_id": cycle_id, "attempts": []}
        attempts["attempts"].append({**binding_doc, "allocated_at": utc_now_iso()})
        atomic_write_json(attempts_path, attempts)
        (slot / "PROMPT.md").write_text(prompt + "\n", encoding="utf-8", newline="\n")
        once_write_json(slot / "OUTPUT_SCHEMA.json", schema)
        return slot

    def _run_slot_turn(
        self,
        *,
        job_dir: Path,
        cycle_id: str,
        role: str,
        prompt: str,
        source_meta: Dict[str, Any],
        schema_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        job_dir.mkdir(parents=True, exist_ok=True)
        binding_path = job_dir / f"{role}-slot-binding.json"
        attempts_path = job_dir / f"{role}-slot-attempts.json"
        schema = schema_override or PM_ROLE_SCHEMAS[role]
        request = {
            "prompt": prompt,
            "source": source_meta,
            "output_schema": schema,
        }
        if binding_path.exists():
            binding = load_json(binding_path)
            slot = self._resolve_slot_dir(binding)
            job = self.slots.verify_slot_binding(slot)
            if job["cycle_id"] != cycle_id or job["role"] != role:
                raise RuntimeError("INTEGRITY_FAILURE:role binding mismatch")
            persisted = load_json(slot / "REQUEST.json")
            if persisted.get("source") != source_meta or persisted.get("output_schema") != schema:
                raise RuntimeError("INTEGRITY_FAILURE:SLOT_REQUEST_CHANGED_ON_RESUME")
            current_attempt = int(binding.get("attempt") or load_json(slot / "job.json").get("attempt", 1))
        else:
            current_attempt = 1
            slot = self._allocate_and_bind(
                job_dir=job_dir,
                binding_path=binding_path,
                attempts_path=attempts_path,
                cycle_id=cycle_id,
                role=role,
                request=request,
                prompt=prompt,
                schema=schema,
                attempt=current_attempt,
            )

        capsule_path = slot / "RESULT_CAPSULE.json"
        if capsule_path.exists():
            cap = self.slots.load_verified_result(slot)
            once_write_json(
                job_dir / f"{role}-SLOT_RECEIPT.json",
                {
                    "slot_id": slot.name,
                    "attempt": current_attempt,
                    "execution_provenance": cap.get("execution_provenance"),
                    "subagent_conversation_id": cap.get("subagent_conversation_id"),
                    "response_sha256": cap.get("response_sha256"),
                    "ledger_hash": cap.get("ledger_hash"),
                },
            )
            return cap["response"]

        timed_out, timeout_reason = False, ""
        if self.expire_pending_intents:
            timed_out, timeout_reason = self.slots.is_timed_out(
                slot,
                now=self._clock(),
                default_timeout_seconds=self.slot_timeout_seconds,
            )
        failure_path = slot / "FAILURE.json"
        if timed_out and not failure_path.exists():
            self.slots.record_failure(
                slot,
                category="SUBAGENT_TIMEOUT",
                message=timeout_reason,
                confirmed_failure=True,
                details={"attempt": current_attempt, "role": role, "cycle_id": cycle_id},
            )
            append_error_log(
                self.research_root,
                stage=role.upper(),
                category="SUBAGENT_TIMEOUT",
                error=timeout_reason,
                cycle_id=cycle_id,
                slot_id=slot.name,
                details={"attempt": current_attempt},
            )

        if failure_path.exists():
            triaged = classify_slot_failure_v2(slot)
            cat = str(triaged.get("category", "TRANSIENT_FAILURE"))
            non_retryable = {"CODEX_QUOTA", "ORDINARY_USAGE_DENIED", "PAID_GATE_BLOCKED", "UNKNOWN_OUTCOME", "INTEGRITY_FAILURE"}
            if cat in non_retryable:
                raise RuntimeError(f"{cat}:slot_{slot.name}")
            if current_attempt < self.max_slot_attempts:
                next_attempt = current_attempt + 1
                retry_prompt = (
                    prompt
                    + f"\nPreviousAttemptFailure={canonical({'attempt': current_attempt, 'slot_id': slot.name, 'category': cat, 'message': triaged.get('message', '')})}"
                )
                retry_req = {"prompt": retry_prompt, "source": source_meta, "output_schema": schema}
                if cat == RESPONSE_INVALID:
                    authorization = verify_response_repair_authorization(slot, triaged)
                    retry_req["response_repair_of"] = authorization
                    retry_req["prompt"] += (
                        "\nRepairAuthorization=" + canonical(authorization) +
                        "\nThe previous completed response failed transport validation and was never executed. "
                        "Produce a new valid implementation in this separate repair role. Keep the original "
                        "hypothesis, registered design, and inputs fixed. Use only the Supervisor's existing "
                        "research runner isolation. Do not import or call subprocess, inspect, os or tempfile, "
                        "dynamically compile Python, or allocate seeds. Verify Python syntax before returning source. "
                        "If the input is ineligible under the preregistration, the code must stop before any experiment "
                        "and must not relax the design or its thresholds."
                    )
                    retry_prompt = retry_req["prompt"]
                slot = self._allocate_and_bind(
                    job_dir=job_dir,
                    binding_path=binding_path,
                    attempts_path=attempts_path,
                    cycle_id=cycle_id,
                    role=role,
                    request=retry_req,
                    prompt=retry_prompt,
                    schema=schema,
                    attempt=next_attempt,
                )
                self.slots.claim_intent(slot, execution_mode=self.execution_provenance)
                raise AwaitingAgentTurn(slot_id=slot.name, role=role, slot_dir=slot, cycle_id=cycle_id)
            raise RuntimeError(f"TRANSIENT_FAILURE:subagent_max_attempts_exceeded:{role}:slot_{slot.name}")

        intent_path = slot / "INTENT.json"
        if not intent_path.exists():
            self.slots.claim_intent(slot, execution_mode=self.execution_provenance)

        raise AwaitingAgentTurn(slot_id=slot.name, role=role, slot_dir=slot, cycle_id=cycle_id)

    def director_turn(self, job_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        from .p18_contract import (
            CANONICAL_RESEARCH_DOMAINS,
            FUNCTIONAL_CAPABILITIES,
            INITIALIZATION_REGIMES,
            PRIOR_KNOWLEDGE_INVENTORY_KEYS,
            PROVENANCE_CATEGORIES,
            SELECTION_RATIONALE_KEYS,
            VERIFICATION_DOMAINS,
            build_director_selection_context,
            is_p18_goal_active,
        )

        cycle_id = job_dir.parent.parent.name
        goal = context.get("goal", {}) or {}
        p18_active = is_p18_goal_active(goal)
        selection_brief = context.get("p18_selection_brief") or build_director_selection_context(
            memory=context.get("memory", {}) or {},
            done_records=context.get("completed_cycle_records", ()) or (),
            goal=goal,
        )
        enriched_context = {**context, "p18_selection_brief": selection_brief}

        schema_override: Optional[Dict[str, Any]] = None
        if p18_active:
            schema_override = {
                "required": list(PM_ROLE_SCHEMAS["director"]["required"])
                + [
                    "research_domain",
                    "functional_capability_tested",
                    "verification_domain",
                    "initialization_regime",
                    "hypothesis_origin",
                    "external_knowledge_transfer",
                    "independent_core_discovery_claim",
                    "prior_knowledge_inventory",
                    "selection_rationale",
                ],
                "prior_knowledge_inventory_required": list(PRIOR_KNOWLEDGE_INVENTORY_KEYS),
                "selection_rationale_required": list(SELECTION_RATIONALE_KEYS),
                "enums": {
                    "functional_capability_tested": list(FUNCTIONAL_CAPABILITIES),
                    "verification_domain": list(VERIFICATION_DOMAINS),
                    "initialization_regime": list(INITIALIZATION_REGIMES),
                    "provenance_categories": list(PROVENANCE_CATEGORIES),
                    "canonical_research_domains": list(CANONICAL_RESEARCH_DOMAINS),
                },
            }

        prompt = (
            "You are the independent AI-Edison (ProtoMind-Growth research project) Director operating under Charter P01-P18.\n"
            "Target intelligence model name: AI-Edison. Existing infrastructure & research project identifier: ProtoMind-Growth (keep all schema keys like PROTOMIND_CORE_GENERATED and protomind_core_generated_artifacts unchanged).\n"
            "Inspect ResearchMemory, GOAL.json (Autonomous Scientific Theory Creation objective), Authority Scope "
            "(PM-USER-20261116-CONTINUOUS-AUTONOMOUS and PM-USER-20261116-DIAGNOSTIC), prior falsifications, and p18_selection_brief.\n"
            "Top-level objective (P18): develop AI-Edison, a nonlinguistic intelligence capable of autonomously forming, testing, revising, and extending novel concepts, representations, explanatory theories, and scientific or mathematical knowledge through environmental interaction, internal reasoning, thought experiments, and formally verifiable inference, without injecting human scientific answers as learned knowledge.\n"
            "CRITICAL P18 SELECTION RULES:\n"
            "1. Existing learning principle, architecture, and compositional generalization work are PRECURSOR MECHANISM studies; intermediate metrics (relation discovery, MSE, memory growth, planning rate, compositional generalization) are intermediate validations, NOT ultimate success criteria.\n"
            "2. Do NOT treat cells, Router, World Model, Mamba, Transformer, hinge, LUT, latent representations, or gradient learning, nor AI-Newton's Theory Base or physical DSL, as mandatory final architectures; treat AI-Newton / AI-Edison concepts as competing hypotheses and adopt simpler alternatives or new paradigms if evidence favors them.\n"
            "3. On repeated failures/stagnation, STOP meaningless reruns of identical failed settings and do NOT automatically add complexity; isolate bottlenecks via high-information-gain comparative experiments targeting Core's autonomous discovery capabilities (A-F), falsification/counterexample reuse (never storing false hypotheses as true core knowledge), verification/FDR soundness, active inquiry, and deduplication/representation expansion.\n"
            "4. Distinguish EMPIRICAL vs FORMAL vs HYBRID verification strictly, specify initialization_regime (COLD_START / ACCUMULATED_KNOWLEDGE / EXTERNALLY_INITIALIZED), full prior_knowledge_inventory (7 keys), selection_rationale (7 keys), and NEVER reclassify an external Director-chosen problem as PROTOMIND_CORE_GENERATED.\n"
            "5. For PM-USER-20261116-CONTINUOUS-AUTONOMOUS, ALWAYS include a structured `gradient_ownership_contract` dict with keys `trainable_modules`, `frozen_modules` (strictly disjoint), `forbidden_gradient_paths`, `update_rule`, and `verification_method`.\n"
            "Never modify Codex/ContraMamba, never expose oracle truth or external-agent solved answers to independent Core discovery paths (`oracle_to_model: false`), never mutate frozen baseline a5c9713 or Cycles 1-10, never reuse frozen v0.10.1 confirmation seeds, and never use paid/API/quota bypass.\n"
            f"Context={canonical(enriched_context)}"
        )
        if "constitution_revision" in goal:
            prompt += "\n" + INQUIRY_POLICY
        empirical_succession = (context.get("scientific_succession") or {}).get("schema") == "pm_empirical_integrity_succession_v1"
        if empirical_succession:
            prompt += (
                "\nPreregister a fresh blinded development validation following the held cycle. Preserve the "
                "supported_replay_contract verbatim so the Supervisor can verify raw observations. Use a new hypothesis_id "
                "and required_parent_hypothesis_id as parent_hypothesis_id. State a new preregistered claim about independent "
                "reproducibility under corrected reviewer isolation. Any disclosed seeds or results from the held run "
                "are ineligible. Use EMPIRICAL, EXTERNALLY_INITIALIZED, EXTERNAL_RESEARCH_AGENT, "
                "independent_core_discovery_claim=false, LOCAL_CPU_DEVELOPMENT_ONLY, no training and no tensor updates. "
                "Use 24 fresh development seeds and the prespecified sign test, minimum_wins=17, min_effect=0, "
                "alpha=0.05, alternative_win_probability=0.8, and minimum_power=0.8. "
                "Do not allocate seeds or request confirmation."
            )
        elif context.get("required_parent_hypothesis_id"):
            prompt += (
                "\nPreregister a new, distinct falsifiable hypothesis in response to the predecessor's evidence. "
                "Use required_parent_hypothesis_id exactly as parent_hypothesis_id. "
                "Set a new hypothesis_id, design controls and distinguish the competing mechanisms. "
                "Do not repeat the previous experiment or change its thresholds."
            )
        if (context.get("scientific_succession") or {}).get("schema") == "pm_objective_prereg_review_succession_v1":
            prompt += (
                "\nBefore proposing another externally supplied ranking comparison, prioritize a precursor "
                "to self-generated questions in E0, a small deterministic state-transition world. "
                "Consider a numeric representation of competing predictions from unexplained observations, "
                "a measurable internal inquiry signal, and an intervention with matched controls. "
                "Record the E0 option, which observable causal path it tests, and why you selected it or "
                "deferred it in selection_rationale.e0_self_question_priority (a nonempty string). "
                "If the only supported contract measures externally supplied rankings, justify a precise, "
                "distinct precursor and its opportunity cost, or set scientific_hold_reason. "
                "Track the externally chosen question separately from genuine Core-generated evidence."
            )
        if (context.get("scientific_succession") or {}).get("schema") in {
            "pm_program_preexecution_succession_v1", "pm_program_post_prereg_rejection_succession_v1",
        }:
            prompt += (
                "\nProgram selection: specify the scientific bottleneck, the difference in prediction or "
                "intervention, the simplest equal-budget control, the claim and its limits, and why the "
                "supported protocol can answer it. Describe the expected contribution to independent Core "
                "inquiry in selection_rationale. A queued contract-development task grants no seed or "
                "execution authority. Do not re-propose the held mapping under a new name."
            )
        audited_inference = (context.get("scientific_succession") or {}).get("seed_inference_required")
        if audited_inference:
            prompt += (
                "\nThe isolated seed audit supports prospective use of the existing deterministic replay with "
                "finite-population calibration. For a runnable proposal set seed_inference to " + audited_inference +
                ", define a strict-win fraction over the frozen eligible seed population, and use power-of-two "
                "moduli. Describe how a matched Core-originated E0 question intervention contributes to "
                "independently verified and reusable knowledge in selection_rationale.e0_self_question_priority. "
                "The open E0 development task has no formal approval. If the available contract cannot identify "
                "that effect, set scientific_hold_reason and identify the missing E0 measurement or contract. "
                "Do not offer another external ranking comparison as a substitute."
            )
        if context.get("scientific_succession") and not empirical_succession:
            prompt += (
                "\nThe held slot is permanently excluded. The reserved preregistration and synthetic results "
                "are background only. Preregister a different local CPU development hypothesis, "
                "set execution_scope to LOCAL_CPU_DEVELOPMENT_ONLY, and use only fresh development seeds "
                "issued by the Supervisor. Do not request formal confirmation, existing seeds or seed custody."
            )
        if context.get("require_development_protocol"):
            prompt += "\n" + DIRECTOR_INSTRUCTIONS
            schema_override = dict(schema_override or PM_ROLE_SCHEMAS["director"])
            schema_override["required"] = [*schema_override["required"], *DIRECTOR_FIELDS]
        if self.supports_scientific_hold:
            prompt += (
                "\nFor continuous research, use one exact operation from this authority allowlist: "
                + ", ".join(sorted(APPROVED_AUTONOMOUS_OPERATIONS)) + ". "
                "Use descriptive nonempty strings for each prior_knowledge_inventory and selection_rationale value. "
                "Do not use nested JSON objects as values in those two dictionaries. "
                "Use only local CPU, set external_data and gpu false, and specify a positive numeric "
                "budget_ceiling.preregistered_budget_seconds. If training or new_gradient is true, "
                "gradient_ownership_contract.trainable_modules must be a nonempty list of unique concrete module names "
                "whose parameters or symbolic state are updated and can be verified by before/after hashes. "
                "A fitted symbolic module is still mutable even without autograd. Keep the trainable, frozen, "
                "and forbidden lists disjoint. Use an empty trainable list only if both training and new_gradient are false.\n"
                "If the proposed effect is non-identifiable or the controls cannot distinguish the claim, "
                "include a nonempty scientific_hold_reason explaining why. "
                "The Supervisor retains the proposal and stops before input or seed allocation."
            )
        return self._run_slot_turn(
            job_dir=job_dir,
            cycle_id=cycle_id,
            role="director",
            prompt=prompt,
            source_meta={
                "cycle_id": cycle_id,
                "baseline_commit": context.get("baseline_commit"),
                "memory_sha256": digest(context.get("memory", {})),
                "goal_sha256": digest(goal),
                **({"constitution_revision": goal["constitution_revision"]["revision"]}
                   if "constitution_revision" in goal else {}),
                "p18_required": p18_active,
                **({"require_development_protocol": True} if context.get("require_development_protocol") else {}),
                **({"parent_hypothesis_id": context["required_parent_hypothesis_id"]}
                   if context.get("required_parent_hypothesis_id") else {}),
                **({"succession_sha256": digest(context["scientific_succession"])}
                   if context.get("scientific_succession") else {}),
            },
            schema_override=schema_override,
        )

    def executor_turn(
        self,
        job_dir: Path,
        proposal: Dict[str, Any],
        port: Any,
        *,
        input_schema_summary: Optional[Dict[str, Any]] = None,
        repair_error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cycle_id = job_dir.parent.parent.name
        is_research = bool(getattr(port, "research_mode", False))
        contracts = {
            "port_id": port.port_id,
            "operation": port.operation,
            "research_mode": is_research,
            "cpu_contract": port.contract,
            "input_schema": input_schema_summary or port.input_schema_desc,
            "unit_checkpointing": (
                "Resumable arm x seed checkpointing is supported via UnitCheckpointStore & report_research_progress in pm_autonomous.research_runner; "
                "completed hash-verified units must not be re-executed, and scripts must emit real semantic step/unit progress into PROGRESS.json rather than bare heartbeats."
            ),
        }
        prompt = code_prompt(proposal, contracts, "executor", repair_error=repair_error)
        return self._run_slot_turn(
            job_dir=job_dir,
            cycle_id=cycle_id,
            role="executor",
            prompt=prompt,
            source_meta={
                "cycle_id": cycle_id,
                "port_id": port.port_id,
                "proposal_sha256": digest(proposal),
                "repair_of": (repair_error or {}).get("original_code_sha256"),
            },
        )

    def reviewer_turn(
        self,
        job_dir: Path,
        proposal: Dict[str, Any],
        port: Any,
        executor_source: str,
        *,
        input_schema_summary: Optional[Dict[str, Any]] = None,
        repair_error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cycle_id = job_dir.parent.parent.name
        is_research = bool(getattr(port, "research_mode", False))
        contracts = {
            "port_id": port.port_id,
            "operation": port.operation,
            "research_mode": is_research,
            "cpu_contract": port.contract,
            "input_schema": input_schema_summary or port.input_schema_desc,
            "unit_checkpointing": (
                "Independent Reviewer shares the same progress-monitored, resumable execution runner (no fixed 300s kill on advancing work); "
                "use UnitCheckpointStore & report_research_progress in pm_autonomous.research_runner for resumable arm x seed verification."
            ),
        }
        if is_research:
            contracts["port_id"] = blind_reviewer_port_id(proposal)
            prompt = blind_research_reviewer_prompt(proposal)
        else:
            prompt = code_prompt(proposal, contracts, "reviewer", repair_error=repair_error)
            if self.reviewer_receives_executor_source:
                prompt += "\nExecutorSourceForStaticAuditOnly=" + executor_source
            prompt += "\nIndependently verify invariants from raw input JSON and return VERIFIED_DIAGNOSTIC or REJECTED."
        return self._run_slot_turn(
            job_dir=job_dir,
            cycle_id=cycle_id,
            role="reviewer",
            prompt=prompt,
            source_meta={
                "cycle_id": cycle_id,
                "port_id": contracts["port_id"],
                "proposal_sha256": digest(proposal),
                "executor_source_sha256": digest(executor_source),
                "repair_of": (repair_error or {}).get("original_code_sha256"),
            },
        )

    def partition_review_turn(self, job_dir: Path, proposal: dict, lock: dict, *, facts=None) -> dict:
        from .partition_runtime import REVIEW_SCHEMA, STRUCTURED_REVIEW_SCHEMA, review_prompt, review_source

        cycle_id = job_dir.parent.parent.name
        return self._run_slot_turn(
            job_dir=job_dir, cycle_id=cycle_id, role="reviewer",
            prompt=review_prompt(proposal, lock, facts), source_meta=review_source(proposal, lock, cycle_id, facts),
            schema_override=STRUCTURED_REVIEW_SCHEMA if facts is not None else REVIEW_SCHEMA,
        )

    def critic_turn(
        self,
        job_dir: Path,
        *,
        proposal: Dict[str, Any],
        metrics: Dict[str, Any],
        reviewer_feedback: Dict[str, Any],
        posthoc_evaluation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from .p18_contract import (
            CYCLE_OUTCOME_CLASSES,
            DISCOVERY_TIERS,
            STRUCTURED_REPORT_FIELDS,
        )

        cycle_id = job_dir.parent.parent.name
        p18_required = proposal.get("authority_id") == "PM-USER-20261116-CONTINUOUS-AUTONOMOUS"
        schema_override: Optional[Dict[str, Any]] = None
        if p18_required:
            schema_override = {
                "required": list(PM_ROLE_SCHEMAS["critic"]["required"])
                + list(STRUCTURED_REPORT_FIELDS)
                + ["cycle_outcome_classification", "discovery_tier", "theory_comparison_basis"],
                "enums": {
                    "cycle_outcome_classification": list(CYCLE_OUTCOME_CLASSES),
                    "discovery_tier": list(DISCOVERY_TIERS),
                },
            }

        prompt = (
            "You are the independent AI-Edison (ProtoMind-Growth research project) Scientific Critic operating under Charter P01-P18.\n"
            "Interpret ONLY the independently verified results strictly under the preregistered falsifier.\n"
            "Identify causal mechanisms, counterexamples, ablations, theory revisions (including deprecating falsified theories), inference limits, and the concrete next hypothesis/experiment.\n"
            "P18 CRITIC RULES:\n"
            "- Populate ALL 14 structured report fields (scientific_question, prior_knowledge_inventory, hypothesis_origin, core_generated_discoveries, competing_explanations, functional_capability_tested, causal_evidence, novel_prediction_evidence, formal_verification_evidence, falsification_result, capability_progress, information_gain, compute_and_interaction_cost, next_research_implications).\n"
            "- Inside `causal_evidence`, ALWAYS separate `internal_model_interventions` from `environment_interventions`.\n"
            "- Strictly separate formal mathematical proof (axioms & inference rules) from empirical natural-world validation; NEVER claim empirical natural law from formal deduction alone.\n"
            "- Novelty, parsimony, and elegance do NOT replace accuracy/verification; NEVER report equivalent explanatory power as verified scientific superiority (`theory_comparison_basis`).\n"
            "- Classify `cycle_outcome_classification` into one of the 6 P18 categories and `discovery_tier` accurately; NEVER classify external knowledge transfer or externally initialized runs as independent Core discovery.\n"
            + canonical(
                {
                    "proposal": proposal,
                    "verified_metrics": metrics,
                    "posthoc_evaluation": posthoc_evaluation,
                    "reviewer_findings": reviewer_feedback.get("findings"),
                    "reviewer_limitations": reviewer_feedback.get("limitations"),
                    "supervisor_verification": reviewer_feedback.get("supervisor_verification"),
                }
            )
        )
        return self._run_slot_turn(
            job_dir=job_dir,
            cycle_id=cycle_id,
            role="critic",
            prompt=prompt,
            source_meta={
                "cycle_id": cycle_id,
                "proposal_sha256": digest(proposal),
                "metrics_sha256": digest(metrics),
                "p18_required": p18_required,
            },
            schema_override=schema_override,
        )


class CodexSlotBackend(AntigravitySubagentBackend):
    """Use the same research namespace and slot ledger for externally supplied Codex turns."""

    backend_mode = "CODEX_RESEARCH_SLOTS"
    execution_provenance = "LIVE_CODEX_SLOT_AGENT"
    # Dispatch duration is measured by the external runner, not by time in the pending queue.
    expire_pending_intents = False
    reviewer_receives_executor_source = False
    supports_scientific_hold = True

