"""Two separate invocations: freeze+publish first; draw seeds only afterwards."""
import argparse
import hashlib
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, code_files, file_hash

EXPOSED=[191000000,191000013,191000031,191000071,191000101,191000131,191000151,191000181]


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','seeds'])
    a=p.parse_args()
    freeze=ROOT/'docs/v101_confirmation_freeze.json'
    seedfile=ROOT/'docs/v101_confirmation_seeds.json'
    if a.action=='freeze':
        assert not freeze.exists() and not seedfile.exists(), 'freeze already exists'
        assert not git('status','--porcelain'), 'commit development before freezing'
        analysis=ROOT/'results/v101_development/analysis.json'
        dev=json.loads(analysis.read_text())
        assert dev['run_count']==20, 'all development conditions required'
        tools=[ROOT/'tools'/f'v101_{name}.py' for name in ('analyze','freeze','verify','report')]
        result=dict(version='v0.10.1-blind-2',utc=datetime.now(timezone.utc).isoformat(),
                    implementation_commit=git('rev-parse','HEAD'),code_sha256=code_digest(),
                    files={str(p.relative_to(ROOT)).replace('\\','/'):file_hash(p) for p in code_files()+tools},
                    bootstrap={f'model{i}.pt':file_hash(ROOT/'evidence/v09/checkpoints'/f'model{i}.pt') for i in range(5)},
                    development_analysis_sha256=file_hash(analysis),exposed_v101_seeds=EXPOSED,
                    excluded_domain='All seeds below 10^12 plus any exposed seeds. Historical experiments use small integer seeds.',
                    final_seed_count=5,policy='No changes to learner, planner, world, protocol, criteria or analysis after drawing final seeds; retain all worlds and failures.')
        write_json(freeze,result)
        print(json.dumps(dict(freeze=str(freeze),sha256=file_hash(freeze),code_sha256=result['code_sha256'])))
    else:
        assert freeze.exists() and not seedfile.exists(), 'freeze missing or seeds already drawn'
        f=json.loads(freeze.read_text())
        assert f['code_sha256']==code_digest()
        for name,digest in f['files'].items():
            assert file_hash(ROOT/name)==digest, name
        assert not git('status','--porcelain'), 'publish clean freeze commit before seed generation'
        branch=git('branch','--show-current')
        head=git('rev-parse','HEAD')
        remote=git('ls-remote','origin','refs/heads/'+branch).split()[0]
        assert head==remote, 'freeze commit has not been pushed'
        assert any(r['stage']=='protocol_frozen' and r['drive_readback_verified'] for r in json.loads((ROOT/'docs/v101_backup_receipts.json').read_text())['stages']), 'back up frozen protocol before drawing seeds'
        seeds=[]
        while len(seeds)<f['final_seed_count']:
            seed=secrets.randbits(63)
            if 10**12<=seed<2**63-2000000 and seed not in EXPOSED+seeds:
                seeds.append(seed)
        result=dict(utc=datetime.now(timezone.utc).isoformat(),frozen_commit=head,freeze_sha256=file_hash(freeze),
                    frozen_code_sha256=f['code_sha256'],method='secrets.randbits(63), lower bound 10^12, no world inspection or replacement',seeds=seeds)
        write_json(seedfile,result)
        print(json.dumps(result))


if __name__=='__main__':
    main()
