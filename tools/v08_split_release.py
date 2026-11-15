"""Drive's 100 MiB connector limit: three independent ZIPs with the same root paths."""
import hashlib
import argparse
import json
from zipfile import ZipFile,ZIP_DEFLATED
from track_b_origin.persistence import write_json
from track_b_v08.experiment import ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',default='confirmation');args=p.parse_args()
    root=ROOT/'dist/v08';source=root/f'ProtoMind_v08_{args.archive}.zip'
    original=json.loads(source.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    expected={r['path']:r for r in original['files']}
    labels=('Source_and_Data','Development_Checkpoints','Confirmation_Checkpoints')
    def group(name):
        for prefix,label in (('development','Development_Checkpoints'),('confirmation','Confirmation_Checkpoints')):
            if name.startswith(f'results/v08_{prefix}/checkpoints/') and name.endswith('.pt'):return label
        return 'Source_and_Data'
    parts=[];seen=set()
    with ZipFile(source) as full:
        for label in labels:
            suffix='_v2' if args.archive=='final' and label=='Source_and_Data' else ''
            target=root/f'ProtoMind_v08_Final_{label}{suffix}.zip'
            names=[n for n in full.namelist() if group(n)==label]
            if not target.exists():
                with ZipFile(target,'x',ZIP_DEFLATED,compresslevel=6) as out:
                    for name in names:
                        data=full.read(name)
                        assert hashlib.sha256(data).hexdigest()==expected[name]['sha256']
                        out.writestr(name,data)
            with ZipFile(target) as check:
                assert check.testzip() is None and set(check.namelist())==set(names)
                for name in check.namelist():
                    assert name not in seen;seen.add(name)
                    assert hashlib.sha256(check.read(name)).hexdigest()==expected[name]['sha256']
            assert target.stat().st_size<104857600
            parts.append(dict(name=target.name,bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),files=len(names)))
    assert seen==set(expected)
    write_json(root/'ProtoMind_v08_Final_parts_manifest.json',dict(source_commit=original['commit'],
        full_archive_sha256=original['sha256'],parts=parts,total_files=len(seen),
        instructions='Extract all three independent ZIP archives into the same empty directory; paths are disjoint. No binary concatenation is needed.',
        per_entry_sha256_manifest=source.with_suffix('.manifest.json').name,all_entries_verified=True))
    print(json.dumps(parts,indent=2))

if __name__=='__main__':main()
