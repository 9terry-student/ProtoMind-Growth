"""Extract a stage ZIP into a fresh Git-free directory and verify every entry."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile
from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True)
    p.add_argument('--verify-confirmation',action='store_true')
    a=p.parse_args()
    archive=ROOT/'dist/v101'/f'ProtoMind_v101_{a.stage}.zip'
    manifest=json.loads(archive.with_suffix('.manifest.json').read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==manifest['sha256']
    dest=(ROOT/'dist/v101/restore'/a.stage).resolve()
    assert dest.is_relative_to((ROOT/'dist/v101/restore').resolve())
    assert not dest.exists(), 'use a new audit stage; never overwrite an existing restoration'
    dest.mkdir(parents=True)
    with ZipFile(archive) as z:
        for row in manifest['files']:
            target=(dest/row['path']).resolve()
            assert target.is_relative_to(dest)
            data=z.read(row['path'])
            assert hashlib.sha256(data).hexdigest()==row['sha256']
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
            assert hashlib.sha256(target.read_bytes()).hexdigest()==row['sha256']
    assert not (dest/'.git').exists()
    if a.verify_confirmation:
        subprocess.run(['python','-m','tools.v101_verify','results/v101_confirmation','--confirmation'],cwd=dest,check=True)
    result=dict(stage=a.stage,restored=str(dest),archive_sha256=manifest['sha256'],entries=len(manifest['files']),
                all_entry_hashes_verified=True,git_free=True,confirmation_reverified=a.verify_confirmation)
    write_json(ROOT/f'docs/v101_restore_{a.stage}.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    main()
