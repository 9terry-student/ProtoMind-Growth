"""Standalone stage archive with byte-level verification; never modifies references."""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True)
    a = p.parse_args()
    out = ROOT / 'dist/v101'
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f'ProtoMind_v101_{a.stage}.zip'
    paths = []
    for directory in ROOT.glob('track_b*'):
        paths += [f for f in directory.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix in ('.py', '.json', '.md', '.txt')]
    paths += list((ROOT / 'tools').glob('v101*.py'))
    paths += [f for f in (ROOT / 'docs').glob('*') if f.is_file() and ('v101' in f.name.lower() or 'V0_10_1' in f.name)]
    paths += [f for f in (ROOT / 'results').glob('v101*') for f in f.rglob('*') if f.is_file() and '__pycache__' not in f.parts]
    paths += [f for f in (ROOT / 'evidence').rglob('*.pt') if 'downloads' not in f.parts]
    paths += [ROOT / '.gitignore']
    # Preserve earlier stage manifests; the current archive has its own external manifest.
    paths += list(out.glob('*.manifest.json'))
    paths += list(out.glob('*.parts.json'))
    rows = []
    with ZipFile(archive, 'x', ZIP_DEFLATED, compresslevel=4) as z:
        for f in sorted(set(paths)):
            data = f.read_bytes()
            name = f.relative_to(ROOT).as_posix()
            z.writestr(name, data)
            rows.append(dict(path=name, bytes=len(data), sha256=sha(data)))
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for row in rows:
            assert sha(z.read(row['path'])) == row['sha256']
    result = dict(stage=a.stage, commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  base='21c8b774ed4ae51e89b89a503a3bdd986a840eca', utc=datetime.now(timezone.utc).isoformat(),
                  archive=archive.name, bytes=archive.stat().st_size, sha256=sha(archive.read_bytes()), files=rows, verified=True)
    archive.with_suffix('.manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k != 'files'}))


if __name__ == '__main__':
    main()
