"""Phase A Read-Only Forensic Audit of v7 G8 Failure (Unaffected Law Retention Decomposition).

Strictly read-only analysis of untouched v7 confirmation results (CONFIRMATION_RESULT_V7.json)
and deterministic read-only replay of untouched core_v7_2 on the 43 known-unaffected worlds.
NEVER modifies v7 files and NEVER uses v7 confirmation seeds for v8 candidate tuning!

Separates the 4 requested phenomena across all 43 known unaffected laws:
  1. Functional preservation (exact_discovered_post == True, low MSE, preserved goal planning).
  2. Semantic structure preservation (same sensor, sign, cut within 0.25 of true cut).
  3. Unnecessary revision (revision incremented without any real shift on this law) — split into
     benign unnecessary revision vs functional damage.
  4. Functional damage / wrongful retraction (valid rule replaced/retracted, hurting MSE or goals).
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.worlds import ProceduralInquiryWorld  # noqa: E402
from p18_v7.core_v7_2 import SelfInquiryCoreV7, deliver_question_v7  # noqa: E402
from p18_v7.runner_v7 import _evaluate_goal_reuse, _evaluate_heldout  # noqa: E402

V7_RESULT_PATH = REPO_ROOT / "p18_v7/artifacts/CONFIRMATION_RESULT_V7.json"
OUT_PATH = REPO_ROOT / "p18_v8/artifacts/phase_a_v7_g8_forensics.json"


def replay_unaffected_law_forensics(seed: int) -> Dict[str, Any]:
    w = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
    heldout_p1 = w.generate_heldout_eval_set(n_states=40)
    goal_tasks = w.generate_goal_tasks(n_tasks=20)
    w_p2_ref = w.clone()
    w_p2_ref.trigger_regime_shift()
    heldout_p2 = w_p2_ref.generate_heldout_eval_set(n_states=40)

    c = SelfInquiryCoreV7(w.WIDTH, w.ACTIONS)
    draw_rng = random.Random(seed ^ 0x2468ACE0)
    draws = [draw_rng.randrange(w.ACTIONS) for _ in range(175)]

    obs = w.reset(unbiased=False)
    for st in range(115):
        if st > 0 and st % 10 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st, generate=True)
        e, _ = deliver_question_v7("A", p, st, w.WIDTH, w.ACTIONS)
        d = c.act(policy="A", draw=draws[st], effective=e)
        obs = w.step(d["action"])
        c.observe(obs)

    ev1 = _evaluate_heldout(c, w, heldout_p1)
    unaff_name = "law2" if w.shifted_law_name == "law1" else "law1"
    unaff_law = w.law2 if unaff_name == "law2" else w.law1
    unaff_claim = f"{unaff_law.action}:{unaff_law.target}"
    rule_before = copy.deepcopy(c.knowledge.get(unaff_claim))
    was_known = ev1["laws"][unaff_name]["exact_discovered"]
    mse_before = ev1["laws"][unaff_name]["mse_routed"]
    cut_err_before = ev1["laws"][unaff_name]["cut_error"]
    goal_before = _evaluate_goal_reuse(c, w, goal_tasks)["ALLOW"]["success_rate"]

    # Phase 2 replay with fine-grained unaffected-law event tracking
    w.trigger_regime_shift()
    obs = w.reset(unbiased=False)
    unaff_ce_events: List[Dict[str, Any]] = []
    unaff_updates: List[Dict[str, Any]] = []
    for off in range(60):
        st = 115 + off
        if off > 0 and off % 10 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st, generate=True)
        e, _ = deliver_question_v7("A", p, st, w.WIDTH, w.ACTIONS)
        d = c.act(policy="A", draw=draws[st], effective=e)
        nxt = w.step(d["action"])
        u = c.observe(nxt)
        for ce in u["counterexamples"]:
            if ce["claim"] == unaff_claim:
                learned_cut = rule_before["cut"] if rule_before else 0.0
                unaff_ce_events.append({
                    "step": st,
                    "offset": off,
                    "err_sq": ce["err_sq"],
                    "obs_sensor": ce["obs_sensor"],
                    "learned_cut_before": round(learned_cut, 4),
                    "true_cut": round(unaff_law.cut, 4),
                    "dist_to_learned_cut": round(abs(ce["obs_sensor"] - learned_cut), 4),
                    "dist_to_true_cut": round(abs(ce["obs_sensor"] - unaff_law.cut), 4),
                    "between_learned_and_true_cut": bool(
                        min(learned_cut, unaff_law.cut) <= ce["obs_sensor"] <= max(learned_cut, unaff_law.cut)
                    ),
                    "trigger": d["selected_trigger"],
                    "decision_mode": d["decision_mode"],
                })
        for uu in u["updates"]:
            if uu["claim"] == unaff_claim:
                unaff_updates.append({
                    "step": st,
                    "event": uu["event"],
                    "revision_kind": uu.get("revision_kind"),
                    "revision": uu["revision"],
                    "trigger": d["selected_trigger"],
                })
        obs = nxt

    ev2 = _evaluate_heldout(c, w, heldout_p2)
    rule_after = copy.deepcopy(c.knowledge.get(unaff_claim))
    functional_retained = bool(was_known and ev2["laws"][unaff_name]["exact_discovered"])
    mse_after = ev2["laws"][unaff_name]["mse_routed"]
    cut_err_after = ev2["laws"][unaff_name]["cut_error"]
    # Evaluate goal performance on the pre-shift world (isolating unaffected law's goal utility!)
    goal_after = _evaluate_goal_reuse(c, w_p2_ref, w_p2_ref.generate_goal_tasks(n_tasks=20))["ALLOW"]["success_rate"]

    semantic_retained = bool(
        was_known
        and rule_after is not None
        and rule_after.get("status", "ACTIVE") != "RETRACTED"
        and rule_after["sensor"] == unaff_law.sensor
        and ((unaff_law.delta_high - unaff_law.delta_low) * (rule_after["delta"][1] - rule_after["delta"][0])) > 0
        and abs(rule_after["cut"] - unaff_law.cut) <= 0.25
    )
    rev_changed = bool(
        rule_before is not None
        and (rule_after is None or rule_before["revision"] != rule_after["revision"])
    )
    strict_v7_retained = bool(functional_retained and not rev_changed)

    if not was_known:
        category = "NOT_KNOWN_IN_P1"
    elif strict_v7_retained:
        category = "1_STRICT_AND_FUNCTIONAL_RETAINED"
    elif functional_retained and rev_changed:
        category = "2_UNNECESSARY_REVISION_ONLY_FUNCTIONALLY_INTACT"
    elif not functional_retained and not rev_changed:
        category = "3_FUNCTIONAL_DRIFT_WITHOUT_REVISION"
    else:
        category = "4_FUNCTIONAL_DAMAGE_OR_WRONGFUL_REVISION"

    return {
        "seed": seed,
        "shift_kind": w.shift_kind,
        "unaff_law_name": unaff_name,
        "unaff_claim": unaff_claim,
        "was_known": was_known,
        "strict_v7_retained": strict_v7_retained,
        "functional_retained": functional_retained,
        "semantic_retained": semantic_retained,
        "revision_changed": rev_changed,
        "category": category,
        "mse_before": mse_before,
        "mse_after": mse_after,
        "mse_delta": round(mse_after - mse_before, 6),
        "cut_err_before": cut_err_before,
        "cut_err_after": cut_err_after,
        "goal_before_p1": goal_before,
        "goal_after_p2": goal_after,
        "before_summary": {
            "sensor": rule_before["sensor"], "cut": round(rule_before["cut"], 4),
            "revision": rule_before["revision"], "status": rule_before["status"],
        } if rule_before else None,
        "after_summary": {
            "sensor": rule_after["sensor"], "cut": round(rule_after["cut"], 4),
            "revision": rule_after["revision"], "status": rule_after["status"],
            "revision_kind": rule_after.get("revision_kind"),
        } if rule_after else None,
        "true_unaff": {"sensor": unaff_law.sensor, "cut": round(unaff_law.cut, 4)},
        "unaff_ce_events": unaff_ce_events,
        "unaff_updates": unaff_updates,
    }


def main() -> None:
    res = json.loads(V7_RESULT_PATH.read_text(encoding="utf-8"))
    rows = res["main_60_worlds"]["per_world"]
    known_seeds = [
        w["seed"] for w in rows
        if w["arms"]["A"]["phase2_refutation"]["unaffected_law_was_known"]
    ]
    print(f"[Phase A] Replaying {len(known_seeds)} known-unaffected worlds from v7 Main-60 (read-only)...", flush=True)

    forensics = [replay_unaffected_law_forensics(s) for s in known_seeds]
    from collections import Counter
    cats = Counter(f["category"] for f in forensics)
    n = len(forensics)
    strict_cnt = sum(1 for f in forensics if f["strict_v7_retained"])
    func_cnt = sum(1 for f in forensics if f["functional_retained"])
    sem_cnt = sum(1 for f in forensics if f["semantic_retained"])
    unnec_rev_cnt = sum(1 for f in forensics if f["revision_changed"])
    benign_rev_cnt = cats["2_UNNECESSARY_REVISION_ONLY_FUNCTIONALLY_INTACT"]
    dmg_cnt = cats["4_FUNCTIONAL_DAMAGE_OR_WRONGFUL_REVISION"] + cats["3_FUNCTIONAL_DRIFT_WITHOUT_REVISION"]

    summary = {
        "schema": "pm_p18_v8_phase_a_g8_forensics_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_v7_result": "p18_v7/artifacts/CONFIRMATION_RESULT_V7.json",
        "n_known_unaffected_worlds": n,
        "strict_v7_retained": f"{strict_cnt}/{n} ({strict_cnt/n:.4f})",
        "functional_retained": f"{func_cnt}/{n} ({func_cnt/n:.4f})",
        "semantic_retained": f"{sem_cnt}/{n} ({sem_cnt/n:.4f})",
        "unnecessary_revision_total": f"{unnec_rev_cnt}/{n} ({unnec_rev_cnt/n:.4f})",
        "unnecessary_revision_benign_intact": f"{benign_rev_cnt}/{n} ({benign_rev_cnt/n:.4f})",
        "functional_damage_or_loss": f"{dmg_cnt}/{n} ({dmg_cnt/n:.4f})",
        "category_counts": dict(cats),
        "failed_strict_cases": [f for f in forensics if not f["strict_v7_retained"]],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== PHASE A: v7 G8 FORENSIC DECOMPOSITION (n=43 known unaffected laws) ===")
    for k in (
        "strict_v7_retained",
        "functional_retained",
        "semantic_retained",
        "unnecessary_revision_total",
        "unnecessary_revision_benign_intact",
        "functional_damage_or_loss",
    ):
        print(f"  {k:36s}: {summary[k]}")
    print("  Category counts:", dict(cats))

    print("\n=== ALL 8 NON-STRICT CASES (CAUSAL TRACE) ===")
    for f in summary["failed_strict_cases"]:
        print(
            f"\nSeed {f['seed']} ({f['shift_kind']}, unaff={f['unaff_law_name']}={f['unaff_claim']}) -> {f['category']}\n"
            f"  true={f['true_unaff']} | before={f['before_summary']} (mse={f['mse_before']:.4f}, cutE={f['cut_err_before']}) "
            f"| after={f['after_summary']} (mse={f['mse_after']:.4f}, cutE={f['cut_err_after']})\n"
            f"  updates={f['unaff_updates']}\n"
            f"  CE events ({len(f['unaff_ce_events'])}): {f['unaff_ce_events'][:4]}"
        )


if __name__ == "__main__":
    main()
