"""Bounded connector uploads: split/reassemble bytes and verify Drive readback."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from track_b_origin.persistence import write_json
ROOT=Path(__file__).resolve().parents[1]
DRIVE=Path('G:/내 드라이브/ProtoMind_v10_Compositional_Reasoning_20261116')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['split','receipt'])
    p.add_argument('--stage',required=True)
    p.add_argument('--ids',nargs='+')
    a=p.parse_args()
    archive=ROOT/'dist/v101'/f'ProtoMind_v101_{a.stage}.zip'
    manifest=archive.with_suffix('.parts.json')
    if a.action=='split':
        assert not manifest.exists()
        rows=[]
        full=hashlib.sha256()
        with archive.open('rb') as f:
            while block:=f.read(90*1024*1024):
                target=archive.with_name(archive.name+f'.part{len(rows)+1:03d}')
                assert not target.exists()
                target.write_bytes(block)
                full.update(block)
                rows.append(dict(name=target.name,bytes=len(block),sha256=hashlib.sha256(block).hexdigest()))
        assert full.hexdigest()==json.loads(archive.with_suffix('.manifest.json').read_text())['sha256']
        result=dict(stage=a.stage,archive=archive.name,sha256=full.hexdigest(),bytes=archive.stat().st_size,parts=rows,
                    join='python tools/v101_join.py <download-directory> '+a.stage,
                    note='Binary concatenation in the listed order reconstructs the original ZIP exactly.')
        write_json(manifest,result)
        print(json.dumps(result))
    else:
        m=json.loads(manifest.read_text())
        assert len(a.ids)==len(m['parts'])
        full=hashlib.sha256()
        for row,identity in zip(m['parts'],a.ids):
            data=(DRIVE/row['name']).read_bytes()
            assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'], row['name']
            full.update(data)
            row.update(file_id=identity,drive_readback_verified=True,url=f'https://drive.google.com/file/d/{identity}/view')
        assert full.hexdigest()==m['sha256']
        receipts=ROOT/'docs/v101_backup_receipts.json'
        r=json.loads(receipts.read_text())
        r['stages']=[x for x in r['stages'] if x['stage']!=a.stage]
        r['stages'].append(dict(stage=a.stage,archive=m['archive'],sha256=m['sha256'],bytes=m['bytes'],parts=m['parts'],
                                drive_readback_verified=True,utc=datetime.now(timezone.utc).isoformat(),
                                transport='Connector multipart upload: each part<100MiB, full ordered SHA256 readback verified.'))
        write_json(receipts,r)
        print(json.dumps(r['stages'][-1]))


if __name__=='__main__':
    main()
