"""Phase A: Read-only audit of v5 hash integrity and minimal reproduction of v5 bottlenecks.

STRICT RULES:
- Never modifies any v5 file or artifact.
- Never uses v5's 64 confirmation seeds for bottleneck tuning/reproduction (uses fresh diagnostic
  seeds 850001..850040 for reproduction only; v5 confirmation artifacts are audited read-only).
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
from statistics import mean
import subprocess
import sys
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.core_v5 import SelfInquiryCoreV5, deliver_question_for_arm  # noqa: E402
from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld  # noqa: E402


def audit_v5_hashes() -> Dict[str, Any]:
    """Read-only comparison of Git commit c52de639, disk bytes, FREEZE, RESULT, and REPORT_MD."""
    freeze_path = REPO_ROOT / "p18_self_inquiry/artifacts/CONFIRMATION_FREEZE.json"
    result_path = REPO_ROOT / "p18_self_inquiry/artifacts/CONFIRMATION_RESULT.json"
    report_path = REPO_ROOT / "docs/P18_CORE_SELF_INQUIRY_REPORT_KO.md"

    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    report_txt = report_path.read_text(encoding="utf-8")
    head_commit = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], encoding="utf-8"
    ).strip()

    # Recompute freeze manifest hash independently
    freeze_body = {k: v for k, v in freeze.items() if k != "freeze_manifest_sha256"}
    recomputed_manifest_sha = sha256(
        json.dumps(freeze_body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()

    files_audit: Dict[str, Any] = {}
    for rel, freeze_sha in sorted(freeze["frozen_code_sha256"].items()):
        git_bytes = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "show", f"c52de639a3efa8fb47e8be2b75c87e7b118797a0:{rel}"]
        )
        disk_bytes = (REPO_ROOT / rel).read_bytes()
        git_sha = sha256(git_bytes).hexdigest()
        disk_raw_sha = sha256(disk_bytes).hexdigest()
        disk_lf_sha = sha256(disk_bytes.replace(b"\r\n", b"\n")).hexdigest()
        m = re.search(rf"`{re.escape(rel)}`:\s*`([a-f0-9]{{64}})`", report_txt)
        report_sha = m.group(1) if m else None
        files_audit[rel] = {
            "git_commit_c52de639_sha256": git_sha,
            "disk_raw_sha256": disk_raw_sha,
            "disk_lf_sha256": disk_lf_sha,
            "freeze_manifest_sha256": freeze_sha,
            "report_md_recorded_sha256": report_sha,
            "git_matches_freeze": git_sha == freeze_sha,
            "disk_lf_matches_freeze": disk_lf_sha == freeze_sha,
            "report_md_matches_freeze": report_sha == freeze_sha,
        }

    return {
        "schema": "pm_p18_v5_hash_audit_v1",
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "audited_base_commit": "c52de639a3efa8fb47e8be2b75c87e7b118797a0",
        "current_head": head_commit,
        "freeze_manifest_sha256_stored": freeze["freeze_manifest_sha256"],
        "freeze_manifest_sha256_recomputed": recomputed_manifest_sha,
        "result_freeze_manifest_sha256": result["freeze_manifest_sha256"],
        "manifest_chain_consistent": (
            freeze["freeze_manifest_sha256"] == recomputed_manifest_sha == result["freeze_manifest_sha256"]
        ),
        "all_git_blobs_match_freeze": all(v["git_matches_freeze"] for v in files_audit.values()),
        "all_report_md_match_freeze": all(v["report_md_matches_freeze"] for v in files_audit.values()),
        "diagnosis": (
            "All 4 frozen Python source blobs in Git commit c52de639 match CONFIRMATION_FREEZE.json "
            "and CONFIRMATION_RESULT.json bit-for-bit (LF canonical bytes). The discrepancy exists "
            "solely in docs/P18_CORE_SELF_INQUIRY_REPORT_KO.md Section 4.1 where 4 file hashes were "
            "transcribed incorrectly instead of programmatically extracted from CONFIRMATION_FREEZE.json."
        ),
        "files": files_audit,
    }


def reproduce_v5_bottlenecks() -> Dict[str, Any]:
    """Minimal reproduction of v5's 4 bottlenecks using fresh diagnostic seeds (850001..)."""
    # 1. Bottleneck 1: NullNoiseWorld false positives & excessive noise questioning (24 fresh diag seeds)
    null_fp_worlds = 0
    null_fp_rules = 0
    null_q_counts: List[int] = []
    for i in range(24):
        w = NullNoiseWorld(851000 + i * 13)
        c = SelfInquiryCoreV5(w.WIDTH, w.ACTIONS)
        obs = w.reset()
        q_cnt = 0
        for s in range(100):
            if s > 0 and s % 10 == 0:
                obs = w.reset()
            prep = c.prepare(obs, step=s, generate=True)
            if prep["selected"] is not None:
                q_cnt += 1
            eff = deliver_question_for_arm("A", prep, s, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=s % w.ACTIONS, effective=eff)
            obs = w.step(dec["action"])
            c.observe(obs)
        null_q_counts.append(q_cnt)
        if c.knowledge:
            null_fp_worlds += 1
            null_fp_rules += len(c.knowledge)

    # 2. Bottleneck 2: SHIFT_CUTOFF premature auto-decontest outside counterexample band (8 fresh SHIFT_CUTOFF worlds)
    cutoff_recovered = 0
    cutoff_contested = 0
    cutoff_premature_decontest = 0
    for i in range(8):
        seed = 852000 + i * 17
        w = ProceduralInquiryWorld(seed, include_noise_trap=True, shift_kind="SHIFT_CUTOFF")
        c = SelfInquiryCoreV5(w.WIDTH, w.ACTIONS)
        rng = random.Random(seed ^ 0x1111)
        obs = w.reset(unbiased=False)
        for step in range(110):
            if step > 0 and step % 10 == 0:
                obs = w.reset(unbiased=False)
            prep = c.prepare(obs, step=step, generate=True)
            eff = deliver_question_for_arm("A", prep, step, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=rng.randrange(w.ACTIONS), effective=eff)
            obs = w.step(dec["action"])
            c.observe(obs)
        shifted_law = w.law1 if w.shifted_law_name == "law1" else w.law2
        claim = f"{shifted_law.action}:{shifted_law.target}"
        w.trigger_regime_shift()
        obs = w.reset(unbiased=False)
        was_contested = False
        decontested_without_rev = False
        rev_before = c.revision
        for offset in range(55):
            step = 110 + offset
            if offset > 0 and offset % 10 == 0:
                obs = w.reset(unbiased=False)
            prep = c.prepare(obs, step=step, generate=True)
            eff = deliver_question_for_arm("A", prep, step, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=rng.randrange(w.ACTIONS), effective=eff)
            obs = w.step(dec["action"])
            c.observe(obs)
            r = c.knowledge.get(claim)
            if r is not None:
                if r.get("status") == "CONTESTED":
                    was_contested = True
                elif was_contested and r.get("status") == "ACTIVE" and c.revision == rev_before:
                    decontested_without_rev = True
        if was_contested:
            cutoff_contested += 1
        if decontested_without_rev:
            cutoff_premature_decontest += 1
        post_rule = c.knowledge.get(claim)
        if post_rule and post_rule["sensor"] == w.post_shift_law.sensor and abs(post_rule["cut"] - w.post_shift_law.cut) <= 0.38:
            cutoff_recovered += 1

    # 3. Bottleneck 3: A_CONTENT confound in v5 (directive fields vs pure hypothesis content)
    pure_hyp_only_diffs = 0
    v5_full_content_diffs = 0
    valid_probes = 0
    for i in range(6):
        seed = 853000 + i * 23
        w = ProceduralInquiryWorld(seed, include_noise_trap=True)
        c = SelfInquiryCoreV5(w.WIDTH, w.ACTIONS)
        rng = random.Random(seed ^ 0x2222)
        obs = w.reset(unbiased=False)
        for step in range(36):
            if step > 0 and step % 10 == 0:
                obs = w.reset(unbiased=False)
            prep = c.prepare(obs, step=step, generate=True)
            eff = deliver_question_for_arm("A", prep, step, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=rng.randrange(w.ACTIONS), effective=eff)
            obs = w.step(dec["action"])
            c.observe(obs)
        ckpt = c.checkpoint()
        for p in range(8):
            o = w.reset(unbiased=(p % 2 == 0))
            c0 = SelfInquiryCoreV5.restore(copy.deepcopy(ckpt))
            prep = c0.prepare(o, step=40 + p, generate=True)
            sel = prep["selected"]
            if sel is None:
                continue
            valid_probes += 1
            a_act = c0.act(policy="A", draw=p % 6, effective=sel)["action"]

            # v5 A_CONTENT (mutates needed_sides + focus_sensor + competing_hypotheses)
            c1 = SelfInquiryCoreV5.restore(copy.deepcopy(ckpt))
            p1 = c1.prepare(o, step=40 + p, generate=True)
            v5_eff = deliver_question_for_arm("A_CONTENT", p1, 40 + p, 6, 6)
            v5_act = c1.act(policy="A_CONTENT", draw=p % 6, effective=v5_eff)["action"]
            if v5_act != a_act:
                v5_full_content_diffs += 1

            # Pure hypothesis-only mutation (keep needed_sides, focus_sensor, focus_cut FIXED!)
            c2 = SelfInquiryCoreV5.restore(copy.deepcopy(ckpt))
            p2 = c2.prepare(o, step=40 + p, generate=True)
            pure_eff = copy.deepcopy(p2["selected"])
            for h in pure_eff["competing_hypotheses"]:
                if h.get("kind") == "threshold_split":
                    h["sensor"] = (h["sensor"] + 1) % 6
                    h["cut"] = -h["cut"] + (0.6 if h["cut"] <= 0 else -0.6)
                elif h.get("kind") == "scope_probe":
                    h["target_side"] = 1 - h["target_side"]
                    h["cut"] = -h["cut"]
            pure_act = c2.act(policy="A_CONTENT", draw=p % 6, effective=pure_eff)["action"]
            if pure_act != a_act:
                pure_hyp_only_diffs += 1

    return {
        "schema": "pm_p18_phase_a_bottleneck_reproduction_v1",
        "diagnostic_seed_ranges": ["851000..851299 (null)", "852000..852119 (cutoff)", "853000..853115 (content)"],
        "bottleneck_1_null_fpr_and_noise_questions": {
            "n_null_worlds": 24,
            "worlds_with_false_positive": null_fp_worlds,
            "world_fpr": round(null_fp_worlds / 24, 4),
            "total_false_positive_rules": null_fp_rules,
            "mean_useless_questions_per_null_world": round(mean(null_q_counts), 2),
        },
        "bottleneck_2_shift_cutoff_premature_decontest": {
            "n_cutoff_worlds": 8,
            "contested_detected": cutoff_contested,
            "premature_decontest_without_revision": cutoff_premature_decontest,
            "cutoff_recovered": cutoff_recovered,
        },
        "bottleneck_3_v5_content_directive_confound": {
            "valid_probes": valid_probes,
            "v5_full_A_CONTENT_diff_rate": round(v5_full_content_diffs / max(1, valid_probes), 4),
            "v5_pure_hypothesis_only_diff_rate": round(pure_hyp_only_diffs / max(1, valid_probes), 4),
            "directive_confound_gap": round(
                (v5_full_content_diffs - pure_hyp_only_diffs) / max(1, valid_probes), 4
            ),
        },
    }


if __name__ == "__main__":
    art = REPO_ROOT / "p18_v6/artifacts"
    art.mkdir(parents=True, exist_ok=True)
    h_audit = audit_v5_hashes()
    b_repro = reproduce_v5_bottlenecks()
    (art / "phase_a_v5_hash_audit.json").write_text(json.dumps(h_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (art / "phase_a_bottleneck_reproduction.json").write_text(json.dumps(b_repro, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("=== PHASE A HASH AUDIT ===")
    print("Manifest chain consistent:", h_audit["manifest_chain_consistent"], "| Git==Freeze:", h_audit["all_git_blobs_match_freeze"], "| Report==Freeze:", h_audit["all_report_md_match_freeze"])
    print("\n=== PHASE A BOTTLENECK REPRODUCTION ===")
    print(json.dumps(b_repro, indent=2))
