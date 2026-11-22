"""Phase 4-5: Power Analysis, Pre-Registered Protocol Freeze, and Fresh 63-Bit Seed Draw for Track B v0.10.8."""
import argparse
from datetime import datetime, timezone
import json
import secrets
import subprocess
from pathlib import Path

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, file_hash
from tools.v108_dev_benchmark import all_prior_excluded_seeds_v108
from tools.v108_experiment import (
    V108_CODE_FILES,
    V108_PROBE_RESETS_BUDGET,
    V108_PROBE_STEPS_BUDGET,
    V108_VERSION,
    v108_code_digest,
)


def _git_head():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip()


def write_freeze(n_worlds=64):
    excluded = all_prior_excluded_seeds_v108(include_dev=True)
    dev_v2_path = ROOT / 'results/v108_development/v108_dev_benchmark_v2.json'
    dev_v2_sha = file_hash(dev_v2_path) if dev_v2_path.exists() else None
    phase_a_path = ROOT / 'results/v108_phase_a/sgd_head_causal_ablation.json'
    phase_a_sha = file_hash(phase_a_path) if phase_a_path.exists() else None

    freeze = dict(
        version=V108_VERSION,
        utc=datetime.now(timezone.utc).isoformat(),
        git_commit_pre_freeze=_git_head(),
        v108_code_sha256=v108_code_digest(),
        v101_code_sha256=code_digest(),
        files={rel: file_hash(ROOT / rel) for rel in V108_CODE_FILES},
        phase_a_audit_sha256=phase_a_sha,
        dev_v2_sha256=dev_v2_sha,
        design=dict(
            independent_unit='environment_seed',
            n_confirmation_worlds=int(n_worlds),
            expansion_rule='If eligible G4 twin worlds < 24 OR eligible G0 ABC worlds < 30 at N=64, expand once to N=80 using fresh disjoint seeds.',
            learner_default='S1_no_aux_sgd (NoAuxSGDLearner: 0 aux params, 0 dummy SGD updates, 12/12 bit-exact with frozen growth)',
            schedule_168_eps='old(16)->A(32)->B(32)->C(32)->ABC(16)->old(16)->AB(6)->BC(6)->old(6)->ABC(6)',
            total_online_transitions=2688,
            probe_steps_budget=V108_PROBE_STEPS_BUDGET,
            probe_resets_budget=V108_PROBE_RESETS_BUDGET,
            p5_control_rule='P5_matched_budget_probe receives identical pre-specified (8 steps, 2 resets) cap completely independent of P4 runtime outputs (zero cross-policy info flow); P5_yoked_diagnostic is recorded as secondary diagnostic only.',
            policies=['P0_always_on', 'P1_current_gate', 'P2_reachability_fallback', 'P3_exec_feedback', 'P4_pre_action_validity', 'P5_matched_budget_probe'],
            benchmarks=['G0_preservation', 'G1_ghost_conflict', 'G2_partial_overlap', 'G3_rapid_switch', 'G4_identifiability_twins', 'H5_memory_vs_use'],
            decision_metrics_separated=['Pre-Action Decision (open-loop)', 'Probe-Assisted Decision', 'Closed-Loop Recovery', 'Post-Learning Performance'],
        ),
        power_analysis=dict(
            basis='v108_dev_benchmark_v2 (N=10 fresh dev worlds)',
            g1_ghost_conflict=dict(expected_elig_worlds=64, dev_delta_p4_vs_p0='+0.75', expected_power='>0.9999 (alpha=0.05 Holm)'),
            g2_partial_overlap=dict(expected_elig_worlds='58-64', dev_delta_p4_vs_p0='+0.46 to +0.74', expected_power='>0.9999'),
            g4_identifiability_twins_h3=dict(expected_elig_worlds='~32 (50% yield)', dev_delta_p4_vs_p5_prespec='+0.184 (+0.211 OL)', expected_power='>0.95 at n>=28'),
            g0_preservation_h4_ni=dict(expected_elig_abc_worlds='~43 (67% yield)', expected_elig_old_worlds='~54 (85% yield)', ni_margin=-0.05, expected_power='>0.95 (one-sided alpha=0.025)'),
            p3_exec_feedback_rescue=dict(expected_elig_worlds=64, dev_delta_p3_vs_p0='+0.05 to +0.16', expected_power='>0.95'),
        ),
        preregistered_hypotheses=dict(
            H1_pre_action_validity='P4 reduces pre-action dormant-relation usage (pre_action_ghost_used) and raises pre-action open-loop accuracy vs P0 across G1/G2/G3 (Holm-Bonferroni p_holm < 0.05).',
            H2_ghost_conflict_success='P4 improves real goal success vs P0 and P3 on G1 (old@144), G2 (AB@150, BC@156), and G3 (rapid old@162) (Holm p_holm < 0.05); P3 vs P0 rescue also tested with Holm correction.',
            H3_matched_budget_causal='On G4 Identifiability Twins under identical pre-specified probe budget cap (<=8 steps, <=2 resets, independent of P4), P4_probe_assisted beats P5_matched_budget_probe on success and pre-action OL accuracy (Holm p_holm < 0.05) while using <= probe steps.',
            H4_regression_safety_ni='P4 preserves P0 success on G0 ZS ABC@112, Post ABC@128, Revisit OLD@144, and Rapid ABC@168 within non-inferiority margin delta_NI = -0.05 (95% CI lower > -0.05, one-sided ni_p < 0.025).',
            H5_identifiability_and_memory_use='(a) On G4 twins, 0-probe OL respects <=50% ceiling while P4_probe_assisted significantly raises OL accuracy (p < 0.05) and separates identifiable vs unidentifiable cases; (b) flipping validity ONLY (weights intact) sharply lowers G1 success while removing/shuffling memory collapses ABC to 0%.',
            H6_resource_efficiency='Full cost transparency (probe steps/resets, total env actions, online/planning CPU, 0.0s aux SGD, peak RSS); P4 uses significantly fewer probe steps than P5 full cap on G4 while outperforming P5.',
        ),
        n_excluded_prior_seeds=len(excluded),
        excluded_prior_seeds=excluded,
    )
    out = ROOT / 'docs/v108_confirmation_freeze.json'
    write_json(out, freeze)
    print(f"Wrote freeze {out} (freeze_sha256={file_hash(out)}, v108_code_sha256={freeze['v108_code_sha256']}, excluded={len(excluded)})")


def draw_seeds(n_worlds=64):
    freeze_path = ROOT / 'docs/v108_confirmation_freeze.json'
    freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
    assert freeze['v108_code_sha256'] == v108_code_digest(), 'Code changed since freeze! Re-freeze before drawing seeds.'
    excluded = set(int(x) for x in freeze['excluded_prior_seeds'])
    drawn = []
    drawn_set = set()
    while len(drawn) < n_worlds:
        cand = secrets.randbits(63)
        if cand < 10**12 or cand in excluded or cand in drawn_set:
            continue
        drawn.append(int(cand))
        drawn_set.add(int(cand))
    payload = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        frozen_commit=_git_head(),
        freeze_sha256=file_hash(freeze_path),
        frozen_v108_code_sha256=freeze['v108_code_sha256'],
        method=f'secrets.randbits(63), lower bound 10^12, strictly disjoint from all {len(excluded)} prior seeds, zero inspection or replacement',
        total_seeds=len(drawn),
        seeds=drawn,
    )
    out = ROOT / 'docs/v108_confirmation_seeds.json'
    write_json(out, payload)
    print(f"Drew {len(drawn)} fresh 63-bit confirmation seeds -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=('freeze', 'draw'))
    ap.add_argument('--n', type=int, default=64)
    args = ap.parse_args()
    if args.action == 'freeze':
        write_freeze(n_worlds=args.n)
    else:
        draw_seeds(n_worlds=args.n)


if __name__ == '__main__':
    main()
