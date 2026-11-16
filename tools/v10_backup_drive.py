"""Copy stage ZIP and manifest to Google Drive mount, verify readback SHA-256, and record receipt."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from track_b_origin.persistence import write_json

ROOT = Path(__file__).resolve().parents[1]
DRIVE_DIR = Path(r'G:\내 드라이브\ProtoMind_v10_Compositional_Reasoning_20261116')


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True)
    a = p.parse_args()
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    src_zip = ROOT / 'dist/v10' / f'ProtoMind_v10_{a.stage}.zip'
    src_man = ROOT / 'dist/v10' / f'ProtoMind_v10_{a.stage}.manifest.json'
    dst_zip = DRIVE_DIR / src_zip.name
    dst_man = DRIVE_DIR / src_man.name
    shutil.copy2(src_zip, dst_zip)
    shutil.copy2(src_man, dst_man)
    local_sha = sha256_file(src_zip)
    drive_sha = sha256_file(dst_zip)
    assert local_sha == drive_sha, f'Drive readback SHA-256 mismatch: {local_sha} != {drive_sha}'
    receipt_file = ROOT / 'docs/v10_backup_receipts.json'
    if receipt_file.exists():
        data = json.loads(receipt_file.read_text(encoding='utf-8'))
    else:
        data = dict(drive_folder=str(DRIVE_DIR), files=[])
    data['files'] = [f for f in data['files'] if f['stage'] != a.stage]
    data['files'].append(dict(
        stage=a.stage,
        name=src_zip.name,
        drive_path=str(dst_zip),
        bytes=dst_zip.stat().st_size,
        sha256=drive_sha,
        readback_match=True,
        backed_up_at=datetime.now(timezone.utc).isoformat(),
    ))
    write_json(receipt_file, data)
    print(json.dumps(data['files'][-1]))


if __name__ == '__main__':
    main()
