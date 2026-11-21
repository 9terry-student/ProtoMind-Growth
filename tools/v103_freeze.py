"""Two separate invocations for v0.10.3 confirmation:
1) `freeze`: freeze code, tools, protocol, and dev evidence before drawing confirmation seeds.
2) `seeds`: draw 10 completely fresh 63-bit confirmation seeds disjoint from all prior seeds.
"""
import argparse
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, code_files, file_hash
from tools.v103_experiment import V103_CONDITIONS


# Strictly exclude ALL prior v0.10.1, v0.10.2 (dev + conf), and v0.10.3 dev seeds
EXPOSED_AND_PRIOR_SEEDS = [
    # v0.10.1 exposed
    191000000, 191000013, 191000031, 191000071, 191000101, 191000131, 191000151, 191000181,
    # v0.10.1 confirmation
    63083277394004022, 7917379207594146228, 824433268663013618, 2911887205455775606, 5054589877160319998,
    # v0.10.2 development
    2026112100000101, 2026112100000203, 2026112100000307, 2026112100000409, 2026112100000521,
    # v0.10.2 confirmation (NEVER reused for v0.10.3 dev or confirmation)
    1422960260579165148, 2407457468651929233, 6408940101083282471, 7500574848296844095, 5917020125000819855,
    # v0.10.3 development
    2026112103000107, 2026112103000211, 2026112103000313, 2026112103000419,
    2026112103000523, 2026112103000631, 2026112103000733, 2026112103000839,
]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['freeze', 'seeds'])
    a = p.parse_args()
    freeze = ROOT / 'docs/v103_confirmation_freeze.json'
    seedfile = ROOT / 'docs/v103_confirmation_seeds.json'

    if a.action == 'freeze':
        assert not freeze.exists() and not seedfile.exists(), 'v103 freeze already exists'
        assert not git('status', '--porcelain'), 'commit development before freezing'
        dev_bench = ROOT / 'results/v103_dev_bench_v2.json'
        assert dev_bench.exists(), 'v103 development benchmark missing'
        tools_list = [
            ROOT / 'tools/v103_experiment.py',
            ROOT / 'tools/v103_verify.py',
            ROOT / 'tools/v103_freeze.py',
        ]
        result = dict(
            version='v0.10.3-mscep',
            utc=datetime.now(timezone.utc).isoformat(),
            implementation_commit=git('rev-parse', 'HEAD'),
            code_sha256=code_digest(),
            conditions=list(V103_CONDITIONS),
            files={str(fp.relative_to(ROOT)).replace('\\', '/'): file_hash(fp) for fp in code_files() + tools_list},
            bootstrap={f'model{i}.pt': file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{i}.pt') for i in range(5)},
            development_bench_sha256=file_hash(dev_bench),
            exposed_and_prior_seeds=EXPOSED_AND_PRIOR_SEEDS,
            excluded_domain='All seeds below 10^12 plus all v0.10.1 exposed/confirmation, v0.10.2 dev/confirmation, and v0.10.3 dev seeds.',
            final_seed_count=10,
            falsification_criteria=dict(
                primary_recall_beat_passive_random=True,
                primary_recall_beat_balanced_pair=True,
                primary_recall_beat_balanced_2x_grow_cpu=True,
                max_false_slot_approval_rate=0.02,
                min_retention_128_144=0.95,
                causal_controls_remove_shuffle_zero_success=True,
            ),
            policy='No changes to learner, explorer, planner, world, protocol, criteria or verification after drawing final seeds; retain all worlds, 0-eligible environments, and failures without replacement.',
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
            method='secrets.randbits(63), lower bound 10^12, disjoint from all v0.10.1/v0.10.2/v0.10.3-dev seeds, no world inspection or replacement',
            seeds=seeds,
        )
        write_json(seedfile, result)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
