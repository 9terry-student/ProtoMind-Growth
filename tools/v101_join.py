"""Run after downloading a stage's .parts.json and all .zip.partNNN files."""
import hashlib
import json
from pathlib import Path
import sys

directory=Path(sys.argv[1])
stage=sys.argv[2]
m=json.loads((directory/f'ProtoMind_v101_{stage}.parts.json').read_text(encoding='utf-8'))
target=directory/m['archive']
assert not target.exists(), 'refusing to replace an existing archive'
whole=hashlib.sha256()
with target.open('xb') as out:
    for row in m['parts']:
        data=(directory/row['name']).read_bytes()
        assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'], row['name']
        whole.update(data)
        out.write(data)
assert whole.hexdigest()==m['sha256'], 'reassembled archive hash mismatch'
print(f'Verified {target}')
