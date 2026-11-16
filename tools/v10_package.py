"""Complete standalone v0.10 stage ZIP and per-entry SHA-256 verification."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from track_b_origin.persistence import write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True)
    a = p.parse_args()
    out = ROOT / 'dist/v10'
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f'ProtoMind_v10_{a.stage}.zip'
    if archive.exists():
        raise FileExistsError(archive)
    paths = []
    for directory in ROOT.glob('track_b*'):
        if directory.is_dir():
            paths += [f for f in directory.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix in ('.py', '.json', '.md', '.txt')]
    paths += list((ROOT / 'tools').glob('v09*.py'))
    paths += list((ROOT / 'tools').glob('v10*.py'))
    paths += [f for f in (ROOT / 'docs').glob('*') if f.is_file() and ('v10' in f.name.lower() or 'V0_10' in f.name or 'v09' in f.name.lower() or 'V0_9' in f.name)]
    paths += [f for f in (ROOT / 'evidence/v09').rglob('*') if f.is_file()]
    paths += list((ROOT / 'evidence/formal').rglob('graph_checkpoint.pt'))
    paths += [f for f in (ROOT / 'results').rglob('*') if f.is_file() and any(s.startswith('v10') for s in f.relative_to(ROOT).parts) and '__pycache__' not in f.parts]
    paths += [ROOT / '.gitignore']
    rows = []
    with ZipFile(archive, 'x', ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(set(paths)):
            data = f.read_bytes()
            name = f.relative_to(ROOT).as_posix()
            z.writestr(name, data)
            rows.append(dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for r in rows:
            assert hashlib.sha256(z.read(r['path'])).hexdigest() == r['sha256']
    result = dict(
        stage=a.stage,
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        baseline='51321d01dc84a882352561c51ab424a608645918',
        archive=archive.name,
        bytes=archive.stat().st_size,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        entries=len(rows),
        verified=True,
        files=rows,
    )
    write_json(archive.with_suffix('.manifest.json'), result)
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}))


if __name__ == '__main__':
    main()
