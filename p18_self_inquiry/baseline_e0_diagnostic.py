"""Iteration 0: Read-only empirical diagnostic of existing pm_autonomous.e0_inquiry_core.InquiryCore.

Quantifies the five structural bottlenecks of the baseline InquiryCore without modifying or
re-running the official held E0 protocol:
  1. Content blindness (A_CONTENT vs A): changing competing predictions never changes actions.
  2. Indistinguishability from raw prediction-error policy (A vs F) on E0-style worlds.
  3. Noise-chasing / false-positive vulnerability on aleatoric noise environments (E1-style).
  4. Refutation blindness (RQ4): frozen knowledge never updates after a regime shift.
  5. Passive / zero-steering reuse (RQ5): knowledge is never used to steer to untested conditions.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pm_autonomous.e0_inquiry_core import InquiryCore, digest  # noqa: E402
from track_b_origin.environment import World  # noqa: E402


def _make_content_perturbed_question(q: dict) -> dict:
    """Perturb competing prediction & rule content while keeping interventions fixed (A_CONTENT)."""
    pooled, conditional = q["predictions"]
    perturbed_rule = copy.deepcopy(q["rule"])
    perturbed_rule["delta"] = [perturbed_rule["delta"][1], perturbed_rule["delta"][0]]
    perturbed_rule["cut"] = perturbed_rule["cut"] + 0.5
    return {
        **q,
        "predictions": [pooled, pooled + (pooled - conditional)],
        "rule": perturbed_rule,
        "source": "CONTENT_PERTURBED_CONTROL",
    }


def _make_form_perturbed_question(q: dict) -> dict:
    """Perturb surface wording and key order only (A_FORM)."""
    return {
        "wording": "Reordered diagnostic representation of the same competing forecast.",
        **dict(reversed(list(q.items()))),
    }


def diagnose_e0_core() -> dict:
    # 1. Warmup on Origin E0 using fresh diagnostic seeds (disjoint from E0 protocol 1200..1505)
    core = InquiryCore(width=6, actions=5)
    step = 0
    for block in range(12):
        w = World("E0", seed=710000 + block)
        obs = w.reset().tolist()
        for _ in range(10):
            draw = (3 * step + block) % 5
            core.prepare(obs=obs, step=step, generate=False)
            dec = core.act(policy="E", draw=draw, effective=None)
            nxt = w.step(dec["action"]).tolist()
            core.observe(nxt)
            obs = nxt
            step += 1
    common = core.checkpoint()

    # Paired decision probes across 16 fresh diagnostic seeds
    diffs = {"B": 0, "C": 0, "D": 0, "E": 0, "F": 0, "A_FORM": 0, "A_CONTENT": 0}
    generated_count = 0
    repeated_same_side = 0
    rng = random.Random(2026112101)
    for idx in range(16):
        w = World("E0", seed=711000 + idx)
        obs = w.reset().tolist()
        draw = rng.randrange(5)
        probe_core = InquiryCore.restore(copy.deepcopy(common))
        prep = probe_core.prepare(obs=obs, step=step + idx, generate=True)
        q = prep["selected"]
        if q is None:
            continue
        generated_count += 1
        # Check whether the selected question's local_side was ALREADY confirmed in receipts
        prev_sides = common["receipts"].get(q["key"], {}).get("sides", [])
        if q["local_side"] in prev_sides:
            repeated_same_side += 1

        actions = {}
        for arm in ("A", "B", "C", "D", "E", "F", "A_FORM", "A_CONTENT"):
            c = InquiryCore.restore(copy.deepcopy(common))
            d = c.prepare(obs=obs, step=step + idx, generate=True)
            sel = d["selected"]
            if arm == "A":
                eff, pol = sel, "A"
            elif arm == "B":
                eff, pol = None, "B"
            elif arm == "C":
                alts = [x for x in d["questions"] if x["interventions"] != sel["interventions"]]
                eff = max(alts, key=lambda x: x["score"]) if alts else {**sel, "interventions": [(sel["interventions"][0] + 1) % 5]}
                pol = "C"
            elif arm == "D":
                eff, pol = {"source": "EXTERNAL_FIXED_CONTROL", "interventions": [0], "target": 0}, "D"
            elif arm == "E":
                eff, pol = None, "E"
            elif arm == "F":
                eff, pol = None, "F"
            elif arm == "A_FORM":
                eff, pol = _make_form_perturbed_question(sel), "A"
            elif arm == "A_CONTENT":
                eff, pol = _make_content_perturbed_question(sel), "A"
            res = c.act(policy=pol, draw=draw, effective=eff)
            actions[arm] = res["action"]
        for arm in diffs:
            if actions[arm] != actions["A"]:
                diffs[arm] += 1

    # 2. Refutation blindness test: once a rule is promoted, flip the world sign and observe 40 steps
    c_ref = InquiryCore(width=6, actions=5)
    t = 0
    for block in range(15):
        w = World("E0", seed=712000 + block)
        obs = w.reset().tolist()
        for _ in range(10):
            dec = c_ref.decide(obs=obs, step=t, policy="A", draw=t % 5)
            nxt = w.step(dec["action"]).tolist()
            c_ref.observe(nxt)
            obs = nxt
            t += 1
    rules_before_shift = copy.deepcopy(c_ref.knowledge)
    rev_before_shift = c_ref.revision
    # Now invert the delta on ALL known (action, target) pairs for 40 steps (extreme counterexample!)
    refutation_errors = []
    for k in range(40):
        w = World("E0", seed=713000 + k)
        obs = w.reset().tolist()
        dec = c_ref.decide(obs=obs, step=t, policy="A", draw=k % 5)
        a = dec["action"]
        nxt = w.step(a).tolist()
        # Flip the sign of delta on any known target for this action
        for claim, rule in rules_before_shift.items():
            ra, rt = rule["action"], rule["target"]
            if ra == a:
                delta = nxt[rt] - obs[rt]
                nxt[rt] = obs[rt] - delta  # complete sign inversion!
                pred_val = dec["predictions"]["routed"][a][rt]
                refutation_errors.append((nxt[rt] - pred_val) ** 2)
        c_ref.observe(nxt)
        t += 1
    known_rules_revised = sum(
        c_ref.knowledge.get(claim) != rule for claim, rule in rules_before_shift.items()
    )

    # 3. Pure-noise false-positive / noise-chasing test
    rng_np = np.random.default_rng(714000)
    c_noise = InquiryCore(width=6, actions=5)
    noise_questions = 0
    noise_action4_picks = 0
    obs = rng_np.uniform(-1, 1, 6).tolist()
    for step_i in range(120):
        pol = "E" if step_i < 40 else "A"
        dec = c_noise.decide(obs=obs, step=step_i, policy=pol, draw=step_i % 5)
        a = dec["action"]
        if step_i >= 40:
            if dec["selected_id"] is not None:
                noise_questions += 1
            if a == 4:
                noise_action4_picks += 1
        # Action 0..3 have small deterministic drift; Action 4 injects pure zero-mean Gaussian noise!
        nxt = [0.8 * v for v in obs]
        if a < 4:
            nxt[a] += 0.2
        else:
            nxt[5] += float(rng_np.normal(0.0, 0.9))
        c_noise.observe(nxt)
        obs = nxt

    return {
        "schema": "pm_p18_iter0_e0_baseline_diagnostic_v1",
        "baseline_core_module": "pm_autonomous.e0_inquiry_core.InquiryCore",
        "warmup_rules_learned": len(common["knowledge"]),
        "warmup_samples": len(common["samples"]),
        "paired_probes": generated_count,
        "action_differences_from_A": diffs,
        "repeated_already_tested_side_probes": repeated_same_side,
        "refutation_test": {
            "rules_before_shift": len(rules_before_shift),
            "revision_before_shift": rev_before_shift,
            "revision_after_shift": c_ref.revision,
            "known_rules_revised_after_40_counterexamples": known_rules_revised,
            "mean_squared_error_on_inverted_rules": mean(refutation_errors) if refutation_errors else None,
        },
        "noise_trap_test": {
            "post_warmup_steps": 80,
            "questions_generated_on_pure_noise": noise_questions,
            "action4_pure_noise_picks": noise_action4_picks,
            "false_positive_rules_promoted_on_noise": [
                k for k, r in c_noise.knowledge.items() if r["action"] == 4
            ],
        },
        "diagnosed_root_causes": [
            "CONTENT_BLIND_ACT: act() ignores effective['predictions'], rule, and evidence; blindly reads effective['interventions'][0] -> A_CONTENT diff == 0.",
            "MYOPIC_ERROR_EQUIVALENCE: score ~ |conditional - pooled| mirrors recent prediction-error variance -> A vs F overlap.",
            "NO_EPISTEMIC_VS_ALEATORIC_GATE: in-sample split gap accepts pure zero-mean Gaussian noise -> noise chasing & false rule promotion.",
            "FROZEN_KNOWLEDGE_NO_REFUTATION: if old is not None: continue permanently blocks revision after counterexamples -> 0% recovery.",
            "ZERO_ACTIVE_STEERING_REUSE: Core never simulates actions with self.knowledge to steer into untested/disagreement regions.",
        ],
    }


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    report = diagnose_e0_core()
    out_path = REPO_ROOT / "p18_self_inquiry/artifacts/iter0_e0_baseline_diagnostic.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
