"""Two separate invocations for ProtoMind Track B v0.10.7 pre-registered confirmation:
1) `freeze`: freeze code, tools, protocol, Phase 4 mean & tail-failure power analysis,
   pre-registered H1..H6 hypotheses, Holm-Bonferroni FWER, margins, and safety gates
   into docs/v107_confirmation_freeze.json.
2) `seeds`: after committing the freeze file, draw 48 fresh 63-bit confirmation seeds
   strictly disjoint from all 193 prior seeds (v0.10.1..v0.10.6 + 10 v0.10.7 dev).
"""
import argparse
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, code_files, file_hash
from tools.v106_freeze import _all_excluded_135_seeds
from tools.v107_dev_suite import V107_DEV_SEEDS, EXTENDED_SCHEDULE_208
from tools.v107_experiment import V107_VERSION, V107_CONDITIONS


def _all_excluded_193_seeds():
    s135 = _all_excluded_135_seeds()
    s48 = json.loads((ROOT / 'docs/v106_confirmation_seeds.json').read_text())['seeds']
    return list(s135) + list(s48) + list(V107_DEV_SEEDS)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['freeze', 'seeds'])
    a = p.parse_args()
    freeze = ROOT / 'docs/v107_confirmation_freeze.json'
    seedfile = ROOT / 'docs/v107_confirmation_seeds.json'
    excluded = _all_excluded_193_seeds()
    assert len(excluded) == 193 and len(set(excluded)) == 193, f'expected 193 unique prior seeds, got {len(excluded)}'

    if a.action == 'freeze':
        assert not freeze.exists() and not seedfile.exists(), 'v107 freeze already exists'
        assert not git('status', '--porcelain'), 'commit development and tools before freezing'
        dev_v2 = ROOT / 'results/v107_development/v107_dev_rolling_budget_v2.json'
        assert dev_v2.exists(), 'v107 v2 development results missing'

        tools_list = [
            ROOT / 'tools/v104_experiment.py',
            ROOT / 'tools/v105_experiment.py',
            ROOT / 'tools/v106_dev_studies.py',
            ROOT / 'tools/v106_experiment.py',
            ROOT / 'tools/v107_dev_suite.py',
            ROOT / 'tools/v107_experiment.py',
            ROOT / 'tools/v107_verify.py',
            ROOT / 'tools/v107_freeze.py',
        ]
        result = dict(
            version=V107_VERSION,
            utc=datetime.now(timezone.utc).isoformat(),
            implementation_commit=git('rev-parse', 'HEAD'),
            code_sha256=code_digest(),
            primary_candidate='A3_targeted',
            conditions=list(V107_CONDITIONS),
            schedule_208=[list(x) for x in EXTENDED_SCHEDULE_208],
            targeted_verifier_hyperparameters=dict(
                stale_fit_eps_off=7,
                stale_fit_eps_on=9,
                act_thresh=0.05,
                min_active_margin=0.06,
                max_ep_targets=2,
                window_eps=16,
                max_probes_per_window=5,
                shift_cooldown_eps=4,
                target_bonus=18.0,
                max_steered_steps_per_ep=4,
            ),
            files={str(fp.relative_to(ROOT)).replace('\\', '/'): file_hash(fp) for fp in code_files() + tools_list},
            bootstrap={f'model{i}.pt': file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{i}.pt') for i in range(5)},
            dev_v2_sha256=file_hash(dev_v2),
            excluded_prior_seeds_count=len(excluded),
            excluded_prior_seeds=excluded,
            excluded_domain='All seeds < 10^12 plus all 193 prior seeds (v0.10.1..v0.10.6 dev/conf/followup + 10 v0.10.7 dev).',
            confirmation_seed_count=48,
            power_and_tail_risk_analysis=dict(
                independent_unit='Environment seed (N=48 independent worlds). Never treat relations or tasks within a world as independent environments.',
                mean_power_at_N48='From 10 fresh v0.10.7 dev seeds (Holm alpha=0.025): H1 probe_eps A3 vs A2 power >99.9% (mean -68.1, SD 20.9); H1 old144 log10R A3 vs A4 power 93.5% (mean -0.322, SD 0.593); H1 old144 log10R A3 vs A1 power 98.9% (mean -0.403, SD 0.616); H2 ABC128 upper NI (+0.0010) power >99.9% (mean -0.000081, SD 0.000257); H3 old144 log10R A3 vs A0 power >99.9% (mean -1.652, SD 0.739); H5 AB186/old208 log10R vs A0 power 96.4% / >99.9%.',
                tail_failure_detection_power='Severe ABC@128 False Deactivation defined as (ABC128_policy - ABC128_A0) > +0.005. At N=48, probability of detecting >=1 severe failure is 91.5% if true rate=5%, 76.8% if 3%, 98.2% if 8%. Zero observed severe failures yields Clopper-Pearson 95% upper bound < 6.0%.',
                expansion_rule='If N=48 yields fewer than 24 strictly eligible ABC compositional environments, blindly append one pre-committed block of +16 fresh 63-bit seeds without inspecting outcomes.',
            ),
            pre_registered_hypotheses=dict(
                H1_targeted_verification=dict(
                    metric='N=48 paired env comparisons (Holm-Bonferroni across 3 primary tests): (a) probe_episodes A3 < A2_broad_probe; (b) old144 log10R A3 < A4_matched_random (same budget, no targeting); (c) old144 log10R A3 < A1_recent_fit; plus non-inferiority of A3 vs A2 on old144 log10R (upper margin +0.30).',
                    support='A3 uses significantly fewer probe episodes than A2 (p_holm < 0.05), achieves lower old144 log10 MSE than BOTH A4_matched_random AND A1_recent_fit (p_holm < 0.05), and meets NI vs A2 on old144 log10R.',
                    falsification='Fails to reduce probe cost vs A2 or fails to beat matched-budget random control A4 at p_holm < 0.05.',
                ),
                H2_abc_safety=dict(
                    metric='N=48 paired ABC@128 MSE upper non-inferiority (A3_targeted - A0_always_on, pre-registered upper margin +0.0010, alpha=0.025) + R@112 & R@128 NI (margin -3.0%p) + Retention 128->208 >= 0.95 + tail risk audit (max, p90, severe FD count > +0.005).',
                    support='ABC@128 upper NI supported (95% CI high < +0.0010 AND ni_p < 0.025), R@112 & R@128 NI supported, Retention >= 0.95, and severe FD count <= 1/48.',
                    falsification='ABC@128 95% CI high >= +0.0010 or R@112/128 NI fails.',
                ),
                H3_old_knowledge_reuse=dict(
                    metric='N=48 paired old144 & old176 log10R (A3 vs A0) + 0-learning OLD revisit@128, OLD@144, OLD@176, OLD@208 goal success + causal controls (ABC remove/shuffle == 0.00; OLD remove_old <= 0.05).',
                    support='A3 reduces old144 & old176 log10 MSE <= -0.80 vs A0 (p < 0.05), achieves >= 0.90 on eligible OLD revisit goals, and causal removal controls collapse to <= 0.05.',
                ),
                H4_planning_safety=dict(
                    metric='Study C across N=48 on A0 and A3: Open-loop ZS vs C0_always_on vs C1_apply_nonplan_gate vs C2_reachability_fallback vs C3_exec_feedback on ABC@112, ABC@128, OLD@144, OLD@176.',
                    support='C3_exec_feedback preserves 100% of C0_always_on ZS/Post ABC compositional success (zero regressions vs C0) while reducing or eliminating phantom-relation failures on OLD revisit (strictly fewer failures than C0, zero regressions on OLD).',
                    falsification='C3_exec_feedback causes net regressions on ZS/Post ABC or OLD goals.',
                ),
                H5_partial_overlap_generalization=dict(
                    metric='N=48 paired log10 MSE reduction (A3 vs A0, Holm-Bonferroni across 3 regimes) on irregular-length partial-overlap AB@186 (10 eps), BC@198 (12 eps), and old@208 (10 eps), plus Ret(128->208) >= 0.95.',
                    support='All three mean log10 diffs < 0 with p_holm < 0.05 and Ret(128->208) >= 0.95.',
                ),
                H6_resource_efficiency=dict(
                    metric='N=48 paired online_cpu_seconds (explore + train + gate/verify; excludes Study C eval) A3 vs A2_broad_probe and A3 vs A0_always_on, plus peak RSS MB and steered actions fraction.',
                    support='A3 uses significantly less probe/online compute than A2_broad_probe (p < 0.05) and <= +10% online CPU vs A0_always_on.',
                ),
            ),
            safety_gates=dict(
                fit_hold_disjoint='100% required for learner.events and BlindContextualGate.audit_fit_only_ids',
                zero_self_transitions='0 required across all 240 runs',
                rolling_probe_budget='<= 5 probe episodes in any 16-ep rolling window verified on probe_log',
                causal_controls='ABC remove/shuffle == 0.00; OLD remove_old <= 0.05; unreachable == 0.00',
                a0_a1_identical_streams='Bit-identical experience_sha256 verified on all 48 seeds',
            ),
            cpu_and_resume_policy='OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, max_workers<=2, checkpointing every 16 episodes with SHA-256 verification.',
            policy='No retrospective changes to code, hyperparameters, seeds, margins, or SAP after seed draw; all counterexamples and inconclusive/failed outcomes preserved.',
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
        while len(seeds) < f['confirmation_seed_count']:
            seed = secrets.randbits(63)
            if 10 ** 12 <= seed < 2 ** 63 - 2000000 and seed not in excluded and seed not in seeds:
                seeds.append(seed)
        result = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            frozen_commit=head,
            freeze_sha256=file_hash(freeze),
            frozen_code_sha256=f['code_sha256'],
            method='secrets.randbits(63), lower bound 10^12, disjoint from all 193 prior seeds, no world inspection or replacement',
            total_seeds=len(seeds),
            seeds=seeds,
        )
        write_json(seedfile, result)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
