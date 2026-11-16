"""Verify uploaded bytes through the existing Drive mount and append a receipt."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone
from track_b_origin.persistence import write_json
ROOT=Path(__file__).resolve().parents[1]
DRIVE=Path('G:/내 드라이브/ProtoMind_v10_Compositional_Reasoning_20261116')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True)
    p.add_argument('--file-id',required=True)
    a=p.parse_args()
    man=ROOT/'dist/v101'/f'ProtoMind_v101_{a.stage}.manifest.json'
    m=json.loads(man.read_text())
    target=DRIVE/m['archive']
    assert target.exists(), 'uploaded Drive file not visible in mount yet'
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    assert digest==m['sha256'], 'Drive readback SHA256 mismatch'
    shutil.copy2(man,DRIVE/man.name)
    assert hashlib.sha256(man.read_bytes()).hexdigest()==hashlib.sha256((DRIVE/man.name).read_bytes()).hexdigest()
    path=ROOT/'docs/v101_backup_receipts.json'
    receipts=json.loads(path.read_text())
    receipts['stages']=[r for r in receipts['stages'] if r['stage']!=a.stage]
    row=dict(stage=a.stage,commit=m['commit'],file_id=a.file_id,url=f'https://drive.google.com/file/d/{a.file_id}/view',
             sha256=digest,bytes=target.stat().st_size,drive_readback_verified=True,utc=datetime.now(timezone.utc).isoformat())
    receipts['stages'].append(row)
    write_json(path,receipts)
    print(json.dumps(row))


if __name__=='__main__':
    main()
