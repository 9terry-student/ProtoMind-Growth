"""Two separate invocations: freeze+publish first; draw fresh confirmation seeds only afterwards."""
import argparse
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from track_b_origin.persistence import write_json
from track_b_v101.experiment import CONDITIONS, ROOT, code_digest, code_files, file_hash

EXPOSED = [
    191000000, 191000013, 191000031, 191000071, 191000101, 191000131, 191000151, 191000181,
    63083277394004022, 7917379207594146228, 824433268663013618, 2911887205455775606, 5054589877160319998,
    2026112100000101, 2026112100000203, 2026112100000307, 2026112100000409, 2026112100000521,
]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['freeze', 'seeds'])
    a = p.parse_args()
    freeze = ROOT / 'docs/v102_confirmation_freeze.json'
    seedfile = ROOT / 'docs/v102_confirmation_seeds.json'
    if a.action == 'freeze':
        assert not freeze.exists() and not seedfile.exists(), 'v102 freeze already exists'
        assert not git('status', '--porcelain'), 'commit development before freezing'
        analysis = ROOT / 'results/v102_development/analysis.json'
        dev = json.loads(analysis.read_text())
        assert dev['run_count'] == 5 * len(CONDITIONS), f'all {5 * len(CONDITIONS)} development runs required'
        tools = [ROOT / 'tools' / f'v101_{name}.py' for name in ('analyze', 'verify')] + [ROOT / 'tools/v102_freeze.py']
        result = dict(
            version='v0.10.2-blind-pure-window-cv',
            utc=datetime.now(timezone.utc).isoformat(),
            implementation_commit=git('rev-parse', 'HEAD'),
            code_sha256=code_digest(),
            files={str(p.relative_to(ROOT)).replace('\\', '/'): file_hash(p) for p in code_files() + tools},
            bootstrap={f'model{i}.pt': file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{i}.pt') for i in range(5)},
            development_analysis_sha256=file_hash(analysis),
            exposed_seeds=EXPOSED,
            excluded_domain='All seeds below 10^12 plus all prior v0.10.1 exposed/confirmation seeds and all v0.10.2 development seeds.',
            final_seed_count=5,
            policy='No changes to learner, planner, world, protocol, criteria or analysis after drawing final seeds; retain all worlds and failures.',
        )
        write_json(freeze, result)
        print(json.dumps(dict(freeze=str(freeze), sha256=file_hash(freeze), code_sha256=result['code_sha256'])))
    else:
        assert freeze.exists() and not seedfile.exists(), 'freeze missing or seeds already drawn'
        f = json.loads(freeze.read_text())
        assert f['code_sha256'] == code_digest(), 'code digest changed after freeze'
        for name, digest in f['files'].items():
            assert file_hash(ROOT / name) == digest, name
        assert not git('status', '--porcelain'), 'commit freeze file before seed generation'
        head = git('rev-parse', 'HEAD')
        seeds = []
        while len(seeds) < f['final_seed_count']:
            seed = secrets.randbits(63)
            if 10 ** 12 <= seed < 2 ** 63 - 2000000 and seed not in EXPOSED + seeds:
                seeds.append(seed)
        result = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            frozen_commit=head,
            freeze_sha256=file_hash(freeze),
            frozen_code_sha256=f['code_sha256'],
            method='secrets.randbits(63), lower bound 10^12, disjoint from all prior and development seeds, no world inspection or replacement',
            seeds=seeds,
        )
        write_json(seedfile, result)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
