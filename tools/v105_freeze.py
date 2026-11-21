"""Two separate invocations for ProtoMind v0.10.5 pre-registered confirmation (Studies A & B):
1) `freeze`: freeze code, tools, protocol, non-inferiority margin, power analysis, Holm-Bonferroni SAP.
2) `seeds`: draw 32 completely fresh 63-bit confirmation seeds strictly disjoint from all 93 prior seeds.
"""
import argparse
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, code_files, file_hash
from tools.v104_freeze import EXPOSED_AND_PRIOR_SEEDS as PRIOR_49_SEEDS
from tools.v105_experiment import V105_CONDITIONS
from tools.v105_study_cd_dev import V105_DEV_SEEDS


def _all_excluded_seeds():
    v104_conf = json.loads((ROOT / 'docs/v104_confirmation_seeds.json').read_text())['seeds']
    v104_se = json.loads((ROOT / 'results/v104_sample_efficiency/seeds.json').read_text())['seeds']
    return list(PRIOR_49_SEEDS) + list(v104_conf) + list(v104_se) + list(V105_DEV_SEEDS)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['freeze', 'seeds'])
    a = p.parse_args()
    freeze = ROOT / 'docs/v105_confirmation_freeze.json'
    seedfile = ROOT / 'docs/v105_confirmation_seeds.json'
    excluded = _all_excluded_seeds()
    assert len(excluded) == 93 and len(set(excluded)) == 93, f'expected 93 unique prior seeds, got {len(excluded)}'

    if a.action == 'freeze':
        assert not freeze.exists() and not seedfile.exists(), 'v105 freeze already exists'
        assert not git('status', '--porcelain'), 'commit development before freezing'
        cd_diag = ROOT / 'results/v105_development/study_cd_diagnostics.json'
        assert cd_diag.exists(), 'v105 development diagnostics missing'

        tools_list = [
            ROOT / 'tools/v104_experiment.py',
            ROOT / 'tools/v105_experiment.py',
            ROOT / 'tools/v105_verify.py',
            ROOT / 'tools/v105_freeze.py',
        ]
        result = dict(
            version='v0.10.5-minimal-ce',
            utc=datetime.now(timezone.utc).isoformat(),
            implementation_commit=git('rev-parse', 'HEAD'),
            code_sha256=code_digest(),
            primary_candidate='mscep_nsp_no_chain',
            conditions=list(V105_CONDITIONS),
            files={str(fp.relative_to(ROOT)).replace('\\', '/'): file_hash(fp) for fp in code_files() + tools_list},
            bootstrap={f'model{i}.pt': file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{i}.pt') for i in range(5)},
            development_diagnostics_sha256=file_hash(cd_diag),
            excluded_prior_seeds_count=len(excluded),
            excluded_prior_seeds=excluded,
            excluded_domain='All seeds below 10^12 plus all 93 prior seeds (v0.10.1..v0.10.4 dev/conf/followup + v0.10.5 dev).',
            study_a_seed_count=32,
            study_b_matched_seed_slice=16,
            power_and_sample_size=dict(
                independent_unit='Environment seed (N=32 independent worlds for Study A; exact first 16 seeds seeds[:16] matched across 50%/75%/100% budgets for Study B). Never treat 7*N relations as independent worlds.',
                non_inferiority_margin=-0.05,
                margin_justification='v0.10.4 empirical paired SD(no_chain - no_self_pump) was 0.0833 on R@112 and 0.1034 on R@128 (pooled conservative sigma=0.095). A -5.0%p margin equals 0.35 relations out of 7 per world (<0.5 relation/world) and is strictly smaller than the +7.7%p gain over balanced_pair_explore.',
                power_calculation='One-sided non-inferiority alpha=0.025 (95% two-sided CI lower bound > -0.05) with sigma=0.095 at true diff=0.00 requires N=29 for 80% power and N=33 for 85% power. N=32 yields ~84% power at diff=0.00 (>93% at diff=+0.01), >99% power for superiority over balanced_pair_explore, ~90% power over passive_random, and ~18-20 expected eligible environments.',
                expansion_rule='If Study A yields fewer than 12 eligible environments in the initial 32 seeds, append one pre-committed blind block of +12 fresh 63-bit seeds without inspecting outcomes.',
                compositional_power_caveat='Zero-shot compositional tasks have ~10% per-task eligibility (~60% env eligibility), so compositional success is a secondary endpoint reported with explicit sample-size/power caveats; 0-eligible envs are recorded as null/missing.',
            ),
            pre_registered_study_a=dict(
                P1_non_inferiority_vs_no_self_pump=dict(
                    metric='Paired env-level R@112 and R@128 difference: mscep_nsp_no_chain - mscep_no_self_pump (N=32)',
                    support='95% paired bootstrap CI lower bound > -0.050 AND one-sided NI permutation p < 0.025 on BOTH R@112 and R@128.',
                    falsification='Either R@112 or R@128 95% CI upper bound < 0 with mean diff <= -0.050 (confirmed inferiority), or non-inferiority fails (CI lower bound <= -0.050 -> inconclusive/not established).',
                ),
                P2_compute_reduction_vs_no_self_pump=dict(
                    metric='Paired env-level explore_cpu_seconds and total_cpu_seconds (process_time, N=32)',
                    support='Both mean diffs < 0 with two-sided paired permutation p < 0.05.',
                    falsification='mscep_nsp_no_chain uses >= mscep_no_self_pump CPU.',
                ),
                P3_superiority_vs_baselines_holm=dict(
                    metric='Paired env-level R@112 vs passive_random and balanced_pair_explore (N=32, Holm-Bonferroni FWER across 2 pairs)',
                    support='Both mean diffs > 0 with Holm-Bonferroni adjusted two-sided permutation p_holm < 0.05.',
                    falsification='Fails to beat either baseline at p_holm < 0.05.',
                ),
                S1_safety_and_causal_gate=dict(
                    support='false_slot_approval_rate <= 0.02; precision_112 >= 0.95; retention_128_144 >= 0.95; self_transitions == 0; causal remove/shuffle controls == 0.00; unreachable_false_success == 0.00.',
                ),
            ),
            pre_registered_study_b=dict(
                B1_same_seed_75pct_non_inferiority_vs_balanced_100pct=dict(
                    metric='Exact same-seed (seeds[:16], N=16) paired diff: mscep_nsp_no_chain@75%(1,728) - balanced_pair_explore@100%(2,304) on R_zs',
                    support='95% paired bootstrap CI lower bound > -0.050 and one-sided NI perm_p < 0.025, with strictly fewer transitions (1,728 vs 2,304) and lower total CPU.',
                ),
                B2_same_seed_low_budget_superiority=dict(
                    metric='Exact same-seed (N=16) paired R_zs diff: mscep_nsp_no_chain vs passive_random at 50% (1,152) and 75% (1,728) budgets (Holm-Bonferroni across 2 budgets)',
                    support='Both mean diffs > 0 with Holm-adjusted perm_p < 0.05.',
                ),
            ),
            cpu_and_resume_policy='OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, max_workers<=2, seed-interleaved execution, checkpointing every 16 episodes with SHA-256 verification.',
            policy='No changes to code, criteria, seeds, or analysis after seed draw; retain all worlds, 0-eligible environments, and failures without replacement.',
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
        while len(seeds) < f['study_a_seed_count']:
            seed = secrets.randbits(63)
            if 10 ** 12 <= seed < 2 ** 63 - 2000000 and seed not in excluded and seed not in seeds:
                seeds.append(seed)
        result = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            frozen_commit=head,
            freeze_sha256=file_hash(freeze),
            frozen_code_sha256=f['code_sha256'],
            method='secrets.randbits(63), lower bound 10^12, disjoint from all 93 prior seeds, no world inspection or replacement',
            study_a_count=len(seeds),
            study_b_matched_slice=f['study_b_matched_seed_slice'],
            seeds=seeds,
        )
        write_json(seedfile, result)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
