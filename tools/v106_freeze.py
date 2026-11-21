"""Two separate invocations for ProtoMind Track B v0.10.6 pre-registered confirmation:
1) `freeze`: freeze code, tools, protocol, Phase 3 power analysis, primary/secondary
   hypotheses, Holm-Bonferroni FWER, non-inferiority margins, safety criteria, and
   verification scope into docs/v106_confirmation_freeze.json.
2) `seeds`: after committing the freeze file, draw 48 fresh 63-bit confirmation seeds
   strictly disjoint from all 135 prior seeds (v0.10.1..v0.10.5 + v0.10.6 dev).
"""
import argparse
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, code_files, file_hash
from tools.v105_freeze import _all_excluded_seeds as _v105_excluded_93
from tools.v106_dev_studies import V106_DEV_SEEDS
from tools.v106_experiment import (
    V106_VERSION,
    STUDY_A_CONDITIONS,
    STUDY_B_ONPOL_CONDITIONS,
    STUDY_D2_CONDITIONS,
    MULTI_SWITCH_SCHEDULE,
)


def _all_excluded_135_seeds():
    s93 = _v105_excluded_93()
    s32 = json.loads((ROOT / 'docs/v105_confirmation_seeds.json').read_text())['seeds']
    return list(s93) + list(s32) + list(V106_DEV_SEEDS)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['freeze', 'seeds'])
    a = p.parse_args()
    freeze = ROOT / 'docs/v106_confirmation_freeze.json'
    seedfile = ROOT / 'docs/v106_confirmation_seeds.json'
    excluded = _all_excluded_135_seeds()
    assert len(excluded) == 135 and len(set(excluded)) == 135, f'expected 135 unique prior seeds, got {len(excluded)}'

    if a.action == 'freeze':
        assert not freeze.exists() and not seedfile.exists(), 'v106 freeze already exists'
        assert not git('status', '--porcelain'), 'commit development and tools before freezing'
        dev_path = ROOT / 'results/v106_development/dev_studies_complete.json'
        assert dev_path.exists(), 'v106 development results missing'

        tools_list = [
            ROOT / 'tools/v104_experiment.py',
            ROOT / 'tools/v105_experiment.py',
            ROOT / 'tools/v106_dev_studies.py',
            ROOT / 'tools/v106_experiment.py',
            ROOT / 'tools/v106_verify.py',
            ROOT / 'tools/v106_freeze.py',
        ]
        result = dict(
            version=V106_VERSION,
            utc=datetime.now(timezone.utc).isoformat(),
            implementation_commit=git('rev-parse', 'HEAD'),
            code_sha256=code_digest(),
            primary_candidate='A1_blind_recent_fit',
            gate_hyperparameters=dict(
                mode='blind_recent_fit',
                recent_n=4,
                decay=0.40,
                act_thresh=0.05,
                min_energy=0.003,
                on_alpha=0.55,
                off_alpha=0.25,
                on_ratio=0.55,
                off_ratio=1.15,
                cadence=1,
            ),
            study_a_conditions=list(STUDY_A_CONDITIONS),
            study_b_onpol_conditions=list(STUDY_B_ONPOL_CONDITIONS),
            study_d2_conditions=list(STUDY_D2_CONDITIONS),
            multi_switch_schedule=[list(x) for x in MULTI_SWITCH_SCHEDULE],
            files={str(fp.relative_to(ROOT)).replace('\\', '/'): file_hash(fp) for fp in code_files() + tools_list},
            bootstrap={f'model{i}.pt': file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{i}.pt') for i in range(5)},
            development_results_sha256=file_hash(dev_path),
            excluded_prior_seeds_count=len(excluded),
            excluded_prior_seeds=excluded,
            excluded_domain='All seeds < 10^12 plus all 135 prior seeds (v0.10.1..v0.10.5 dev/conf/followup + 10 v0.10.6 dev).',
            total_confirmation_seeds=48,
            study_a_ctrl_seed_slice=36,
            study_b_onpol_seed_slice=18,
            study_d2_seed_slice=48,
            power_and_sample_size=dict(
                independent_unit='Environment seed (N=36 for Study A/B-Controlled/C, seeds[:18] for Study B-On-Policy, N=48 full fresh seeds for Study D2). Never treat relations or tasks within a world as independent environments.',
                study_a_power='From 10 fresh v0.10.6 dev seeds: old144 log10((mse+1e-6)/(base+1e-6)) mean=-1.695 SD=0.541 (d=-3.13), absolute old144 diff mean=-0.00404 SD=0.00484 (d=-0.83), A1 vs A2a old144 log10 diff mean=-0.600 SD=0.650, A1 vs A2a abc128 diff mean=-0.00567 SD=0.00732. At N=36 with Holm-Bonferroni alpha=0.025, power is >99.9% on log10 old144, 99.7% on absolute old144 diff, >99.9% vs A2a old144, and 99.2% vs A2a abc128.',
                study_d2_power='From v0.10.5 Study B (N=16): empirical paired SD(no_chain@75% - balanced@100% R_zs)=0.1767. With one-sided NI margin=-0.050 and alpha=0.025, N=48 yields 50% power at true diff=0.00, 65% at +0.01, and 78% at +0.02. If CI lower bound <= -0.050, D2 will be honestly declared INCONCLUSIVE rather than expanding post-hoc.',
                expansion_rule='If Study A (seeds[:36]) yields fewer than 16 strictly eligible ABC compositional environments, blindly extend Study A to the remaining 12 pre-drawn seeds (seeds[36:48]) without inspecting outcomes.',
            ),
            pre_registered_hypotheses=dict(
                H1_old_regime_mse_reduction=dict(
                    metric='Study A (N=36, identical stream) paired env-level old MSE @144: log10((mse+1e-6)/(ref+1e-6)) AND absolute diff for A1_blind_recent_fit vs A0_always_on and vs A2a_stale_random_fit (Holm-Bonferroni across 2 pairs)',
                    support='A1 beats BOTH A0 and A2a with mean log10 ratio <= -0.30 (>=2x reduction vs A0), absolute old144 diff < 0 vs A0, and Holm-adjusted perm_p < 0.05 on both pairs.',
                    falsification='A1 fails to reduce old144 MSE vs A0 or fails to beat context-removed A2a at p_holm < 0.05.',
                ),
                H2_new_knowledge_preservation=dict(
                    metric='Study A (N=36) non-inferiority of A1 vs A0 on R@112 (margin -3.0%p), R@128 (margin -3.0%p), Retention 128->144 (>=0.95), and ABC MSE @128 upper non-inferiority (upper margin +0.0010) plus superiority over A2a and A2b on ABC MSE @128',
                    support='R@112 and R@128 NI supported (95% CI low > -0.03, ni_p < 0.025), Retention >= 0.95, ABC MSE @128 upper NI supported (95% CI high < +0.0010, ni_p < 0.025) AND A1 < A2a, A2b (p < 0.05).',
                    falsification='Any NI margin violated or A1 causes excessive False Deactivation pushing ABC MSE @128 CI high >= +0.0010.',
                ),
                H3_goal_solving_and_revisit_reuse=dict(
                    metric='Study A (N=36) ZS ABC success, Post ABC success, OLD 0-learning revisit@128 and revisit@144 success, plus causal controls (remove/shuffle ABC == 0.00; remove_old_slot OLD <= 0.05)',
                    support='A1 preserves ZS & Post ABC goal success identically to A0, achieves >= 0.90 on eligible OLD revisit goals (0-learning@128 and @144), and causal memory-removal controls collapse to <= 0.05 (ABC controls == 0.00).',
                    falsification='Goal solving degrades vs A0 or causal removal controls fail to collapse.',
                ),
                H4_multi_switch_and_on_policy=dict(
                    metric='Study B-Controlled (N=36, ep 176) and Study B-On-Policy (N=18, ep 144/160/176): old176 log10 reduction vs always_on, Retention 128->176 >= 0.95, and whether B_onpol_gated_probe reduces multi-switch starvation (abc160 / old176) vs B_onpol_gated without hurting R@112',
                    support='Significant old176 log10 reduction (p < 0.05) and Ret 128->176 >= 0.95 in both Controlled and On-Policy; probe benefit tested honestly (reported as SUPPORTED / INCONCLUSIVE / FALSIFIED based on perm_p < 0.05).',
                ),
                H5_planning_stage_gate_diagnostic=dict(
                    metric='Study C (N=36) on A1_blind_recent_fit: ZS@112, Post@128, ABC@160, OLD@144 comparing always_on vs apply_nonplan_gate vs reachability_fallback',
                    support='Tests whether naive apply_nonplan_gate degrades ZS/Post ABC composition while reachability_fallback and always_on preserve both ABC composition and OLD revisit goals.',
                ),
                H6_d2_same_seed_sample_efficiency=dict(
                    metric='Study D2 (N=48 fresh seeds) paired R_zs NI: mscep_nsp_no_chain@75%(1,728) - balanced_pair_explore@100%(2,304) with margin -0.050',
                    support='95% CI lower bound > -0.050 AND one-sided NI perm_p < 0.025 with strictly fewer transitions and lower total CPU.',
                    falsification='CI upper bound < 0 with mean <= -0.050 (inferior), or CI lower bound <= -0.050 -> INCONCLUSIVE.',
                ),
            ),
            safety_gates=dict(
                fit_hold_disjoint='100% required for both learner.events and BlindContextualGate.audit_fit_only_ids',
                zero_self_transitions='0 required across all non-self policies including ContextProbeExplorer',
                unreachable_false_success='0.00 required',
                causal_controls='remove and shuffle == 0.00 on ABC; remove_old_slot <= 0.05 on OLD',
                weights_preserved='net.blocks never zeroed/deleted by contextual gate; retention_128_144 >= 0.95',
            ),
            cpu_and_resume_policy='OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, max_workers<=2, checkpointing every 16 episodes with SHA-256 verification.',
            policy='No retrospective changes to code, hyperparameters, seeds, margins, or SAP after seed draw; all failures, counterexamples, and inconclusive results preserved.',
        )
        write_json(freeze, result)
        print(json.dumps(dict(freeze=str(freeze), sha256=file_hash(freeze), code_sha256=result['code_sha256'])))
    else:
        assert freeze.exists() and not seedfile.exists(), 'freeze missing or seeds already drawn'
        f = json.loads(freeze.read_text())
        assert f['code_sha256'] == code_digest(), 'code digest changed after freeze'
        for name, digest in f['files'].items():
            assert file_hash(ROOT / name) == digest, f'file modified: {name}'
        assert not git('status', '--porcelain'), 'commit freeze file before seed generation'
        head = git('rev-parse', 'HEAD')
        seeds = []
        while len(seeds) < f['total_confirmation_seeds']:
            seed = secrets.randbits(63)
            if 10 ** 12 <= seed < 2 ** 63 - 2000000 and seed not in excluded and seed not in seeds:
                seeds.append(seed)
        result = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            frozen_commit=head,
            freeze_sha256=file_hash(freeze),
            frozen_code_sha256=f['code_sha256'],
            method='secrets.randbits(63), lower bound 10^12, disjoint from all 135 prior seeds, no world inspection or replacement',
            total_seeds=len(seeds),
            study_a_ctrl_slice=f['study_a_ctrl_seed_slice'],
            study_b_onpol_slice=f['study_b_onpol_seed_slice'],
            study_d2_slice=f['study_d2_seed_slice'],
            seeds=seeds,
        )
        write_json(seedfile, result)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
