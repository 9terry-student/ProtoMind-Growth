"""Verify ZIP entries, restore without Git, and execute packaged checks."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile
from track_b_origin.persistence import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--restore', required=True)
    p.add_argument('--report', required=True)
    p.add_argument('--tests', action='store_true')
    a = p.parse_args()
    archive = Path(a.archive)
    manifest = json.loads(Path(a.manifest).read_text())
    target = Path(a.restore).resolve()
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['sha256']
    target.mkdir(parents=True, exist_ok=False)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.infolist()) == manifest['entries']
        for row in manifest['files']:
            dest = (target / row['path']).resolve()
            assert dest.is_relative_to(target)
            data = z.read(row['path'])
            assert hashlib.sha256(data).hexdigest() == row['sha256']
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    assert not (target / '.git').exists()
    commands = [['-m', 'tools.v10_verify', '--out', 'results/v10_confirmation']]
    if a.tests:
        commands.append(['-m', 'pytest', 'track_b_v10/tests', 'track_b_v09/tests', 'track_b_v08/tests', 'track_b_v071/tests', '-q'])
    checks = []
    for command in commands:
        result = subprocess.run([sys.executable] + command, cwd=target, capture_output=True, text=True)
        checks.append(dict(arguments=command, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        if result.returncode:
            raise RuntimeError(json.dumps(checks[-1]))
    write_json(a.report, dict(
        archive=archive.name,
        archive_sha256=manifest['sha256'],
        entries_verified=manifest['entries'],
        no_git=True,
        all_entry_sha256=True,
        packaged_checks=checks,
    ))
    print(f"Restored {manifest['entries']} entries without Git; {len(checks)} packaged checks passed")


if __name__ == '__main__':
    main()
