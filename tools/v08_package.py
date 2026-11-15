"""Stage snapshots, complete local sources, raw results and resumable checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
from track_b_origin.persistence import write_json

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True);args=p.parse_args()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    paths=[]
    for folder in ('track_b_origin','track_b_v02','track_b_v03','track_b_v04','track_b_v05',
                   'track_b_v05_relation_diagnostic','track_b_v06','track_b_v07','track_b_v071','track_b_v08','tools','docs'):
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    paths.extend((ROOT/'evidence/formal').rglob('graph_checkpoint.pt'))
    paths.extend(p for p in (ROOT/'results').rglob('*') if p.is_file() and 'v08_workers' not in p.parts
                 and any(part.startswith('v08') for part in p.relative_to(ROOT).parts))
    paths.extend(ROOT/p for p in ('.gitignore','README.md','evidence/manifest.json'))
    paths.extend(ROOT.glob('v08_*.log'))
    paths.extend((ROOT/'dist/v08').glob('*.manifest.json'))
    out=ROOT/'dist/v08';out.mkdir(parents=True,exist_ok=True)
    file=out/f'ProtoMind_v08_{args.stage}.zip'
    if file.exists():raise FileExistsError(file)
    rows=[]
    with ZipFile(file,'x',ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(set(paths)):
            data=path.read_bytes();name=path.relative_to(ROOT).as_posix();z.writestr(name,data)
            rows.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    with ZipFile(file) as z:
        assert z.testzip() is None
        for row in rows:assert hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256']
    manifest=dict(stage=args.stage,commit=commit,baseline='539e97e5eb13becff67da4893786b784c1e286fc',
        file_count=len(rows),checkpoint_files=sum(r['path'].endswith('.pt') for r in rows),
        archive=file.name,bytes=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),files=rows)
    write_json(file.with_suffix('.manifest.json'),manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2))

if __name__=='__main__':main()
