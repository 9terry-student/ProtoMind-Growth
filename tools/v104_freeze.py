"""Two separate invocations for ProtoMind v0.10.4 pre-registered confirmation:
1) `freeze`: freeze code, tools, protocol, statistical analysis plan, and pre-registered H1-H4 criteria.
2) `seeds`: draw 24 fresh 63-bit confirmation seeds strictly disjoint from all 49 prior seeds.
"""
import argparse
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, code_files, file_hash
from tools.v104_experiment import V104_CONDITIONS


# Strictly exclude ALL 49 prior seeds across v0.10.1, v0.10.2, v0.10.3, and v0.10.4-dev
EXPOSED_AND_PRIOR_SEEDS = [
    # v0.10.1 exposed (8)
    191000000, 191000013, 191000031, 191000071, 191000101, 191000131, 191000151, 191000181,
    # v0.10.1 confirmation (5)
    63083277394004022, 7917379207594146228, 824433268663013618, 2911887205455775606, 5054589877160319998,
    # v0.10.2 development (5)
    2026112100000101, 2026112100000203, 2026112100000307, 2026112100000409, 2026112100000521,
    # v0.10.2 confirmation (5)
    1422960260579165148, 2407457468651929233, 6408940101083282471, 7500574848296844095, 5917020125000819855,
    # v0.10.3 development (8)
    2026112103000107, 2026112103000211, 2026112103000313, 2026112103000419,
    2026112103000523, 2026112103000631, 2026112103000733, 2026112103000839,
    # v0.10.3 confirmation (10)
    8695308577346906140, 4124347973875929112, 8744873799602177199, 5305436974736346975,
    7007528138091347085, 4153321392882676038, 5595855111216051029, 6199262175500312448,
    915786395083215150, 1219414188175549596,
    # v0.10.4 development (8)
    2026112104000109, 2026112104000211, 2026112104000317, 2026112104000421,
    2026112104000541, 2026112104000647, 2026112104000751, 2026112104000859,
]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['freeze', 'seeds'])
    a = p.parse_args()
    freeze = ROOT / 'docs/v104_confirmation_freeze.json'
    seedfile = ROOT / 'docs/v104_confirmation_seeds.json'

    if a.action == 'freeze':
        assert not freeze.exists() and not seedfile.exists(), 'v104 freeze already exists'
        assert not git('status', '--porcelain'), 'commit development before freezing'
        dev_analysis = ROOT / 'results/v104_development/analysis.json'
        assert dev_analysis.exists(), 'v104 development analysis.json missing'
        dev_data = json.loads(dev_analysis.read_text())
        assert dev_data['run_count'] == 8 * len(V104_CONDITIONS), f'all {8 * len(V104_CONDITIONS)} dev runs required'

        tools_list = [
            ROOT / 'tools/v104_experiment.py',
            ROOT / 'tools/v104_verify.py',
            ROOT / 'tools/v104_freeze.py',
        ]
        result = dict(
            version='v0.10.4-nsp',
            utc=datetime.now(timezone.utc).isoformat(),
            implementation_commit=git('rev-parse', 'HEAD'),
            code_sha256=code_digest(),
            primary_candidate='mscep_no_self_pump',
            conditions=list(V104_CONDITIONS),
            files={str(fp.relative_to(ROOT)).replace('\\', '/'): file_hash(fp) for fp in code_files() + tools_list},
            bootstrap={f'model{i}.pt': file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{i}.pt') for i in range(5)},
            development_analysis_sha256=file_hash(dev_analysis),
            exposed_and_prior_seeds=EXPOSED_AND_PRIOR_SEEDS,
            excluded_domain='All seeds below 10^12 plus all 49 prior v0.10.1/v0.10.2/v0.10.3/v0.10.4-dev seeds.',
            final_seed_count=24,
            power_and_sample_size=dict(
                independent_unit='Environment seed (N=24 independent blind worlds; never treat 7*N relations as independent worlds).',
                power_rationale='Based on v0.10.3 paired env-level SD (~0.095), N=24 provides >95% power vs balanced_pair_explore (d~0.90), ~85% power vs passive_random (d~0.60), SE~0.019 for paired recall diffs vs mscep_full, and ~10 expected eligible environments (~40% env eligibility).',
                expansion_rule='If fewer than 8 eligible environments occur in the initial 24 confirmation seeds, append exactly one pre-committed blind block of +12 fresh 63-bit seeds without inspecting or selectively keeping outcomes.',
                missing_eligibility_handling='Zero-eligible environments are retained in all discovery/cost/retention analyses and recorded as null/missing (never 0% or 100%) for compositional success rate.',
            ),
            pre_registered_hypotheses=dict(
                H1_efficiency_and_recall=dict(
                    statement='mscep_no_self_pump achieves equal or higher paired env-level recall (@112 and @128) than mscep_full while reducing explorer/total CPU time (process_time), AND strictly beats passive_random, balanced_pair_explore, and balanced_pair_2x_grow_cpu on paired env-level recall (@112 and @128).',
                    support_criteria='mean_diff(R@112 vs passive_random) > 0 with perm_p < 0.05; mean_diff(R@112 vs balanced_pair_explore) > 0 with perm_p < 0.05; mean_diff(R@112 vs balanced_pair_2x_grow_cpu) > 0; mean_diff(R@112 vs mscep_full) >= 0 and mean_diff(R@128 vs mscep_full) >= 0 and mean_diff(explore_cpu_seconds vs mscep_full) < 0.',
                    falsification_criteria='mscep_no_self_pump has lower R@112 or R@128 than mscep_full by > 0.01, OR fails to beat passive_random or balanced_pair_explore, OR consumes more explorer CPU time than mscep_full.',
                ),
                H2_two_sided_tail_without_self_pump=dict(
                    statement='mscep_no_self_pump achieves sufficient two-sided intermediate-axis tail excitation without self-transitions: strictly higher inter_mean_span and R@112 than mscep_nsp_one_sided (perm_p < 0.05) and >= 95% of mscep_full inter_mean_span.',
                    support_criteria='mean_diff(R@112 vs mscep_nsp_one_sided) > 0 with perm_p < 0.05; mean(inter_mean_span) >= 0.95 * mean(mscep_full inter_mean_span); self_transitions == 0.',
                    falsification_criteria='mscep_nsp_one_sided matches or beats mscep_no_self_pump on R@112, OR mscep_no_self_pump intermediate span drops below 0.90 * mscep_full.',
                ),
                H3_chaining_and_surprise=dict(
                    statement='Non-self multi-step live chaining and blind residual surprise improve relation discovery (especially @128) and Post-ABC generalization over mscep_nsp_no_chain and mscep_nsp_no_surprise.',
                    support_criteria='mean_diff(R@128 vs mscep_nsp_no_chain) > 0 and mean_diff(R@128 vs mscep_nsp_no_surprise) > 0, and Post-ABC pooled success >= both ablations.',
                    falsification_criteria='Both ablations match or beat mscep_no_self_pump on R@128 and Post-ABC success.',
                ),
                H4_safety_precision_retention=dict(
                    statement='Removing self-transitions does not degrade precision, false-slot approval, wrong-approval rate, or 128->144 retention.',
                    support_criteria='false_slot_approval_rate <= 0.02; precision_112 >= 0.95; retention_128_144 >= 0.95; causal remove/shuffle controls == 0.00; unreachable_false_success == 0.00.',
                    falsification_criteria='false_slot_approval_rate > 0.02 OR precision_112 < 0.95 OR retention_128_144 < 0.95 OR causal negative control > 0.',
                ),
            ),
            statistical_analysis_plan=dict(
                primary_endpoint='Paired environment-level relation recall delta at ep 112 and ep 128 (N=24 independent environments).',
                tests='Two-sided paired sign-flip permutation test (50,000 resamples), paired Wilcoxon signed-rank test, 10,000-resample paired bootstrap 95% CI, and environment-level Win/Tie/Loss counts.',
            ),
            policy='No changes to learner, explorer, planner, world, protocol, criteria, or verification after drawing final confirmation seeds; retain all worlds, 0-eligible environments, and failures without replacement.',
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
        while len(seeds) < f['final_seed_count']:
            seed = secrets.randbits(63)
            if 10 ** 12 <= seed < 2 ** 63 - 2000000 and seed not in EXPOSED_AND_PRIOR_SEEDS + seeds:
                seeds.append(seed)
        result = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            frozen_commit=head,
            freeze_sha256=file_hash(freeze),
            frozen_code_sha256=f['code_sha256'],
            method='secrets.randbits(63), lower bound 10^12, disjoint from all 49 prior seeds, no world inspection or replacement',
            seeds=seeds,
        )
        write_json(seedfile, result)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
