"""Check the archived results against the frozen notebook's embedded bytes.
Only reads Python literals from cells. Never executes the notebook.
"""
import argparse
import ast
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile


def sha(x): return hashlib.sha256(x).hexdigest()


def main():
    p=argparse.ArgumentParser()
    for n in ('raw','notebook','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    nb=a.notebook.read_bytes()
    assert sha(nb)=='73818cf273575b6b0bc255b5e6c3e5193b70b06e3846f59d05798dacce0adc97'
    vals={}
    for cell in json.loads(nb)['cells']:
        if cell['cell_type']!='code': continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if not isinstance(node,ast.Assign) or not isinstance(node.targets[0],ast.Name):continue
            name=node.targets[0].id
            if name=='packed':
                vals[name]=base64.b64decode(ast.literal_eval(node.value.args[0]),validate=True)
            if name=='APPROVAL_BYTES':
                vals[name]=ast.literal_eval(node.value)
    assert sha(vals['packed'])=='248f1bff7833bf3d8aef86d7968c07c360f9ce1d94e108dd9f146ff5d237e0da'
    with ZipFile(BytesIO(vals['packed'])) as code, ZipFile(a.raw) as raw:
        assert vals['APPROVAL_BYTES']==raw.read('release/approval.json')
        members=[n for n in code.namelist() if not n.endswith('/')]
        archive_names={n.removeprefix('source/') for n in raw.namelist() if n.startswith('source/')}
        stored=[n for n in members if n in archive_names]
        only=set(members)-set(stored)
        assert set(stored)==archive_names and all(code.read(n)==raw.read('source/'+n) for n in stored)
        record=dict(notebook_sha256=sha(nb),embedded_source_sha256=sha(vals['packed']),
                    approval_sha256=sha(vals['APPROVAL_BYTES']),members=len(members),
                    byte_match_archived_source=len(stored),source_only=sorted(only))
    a.out.write_bytes((json.dumps(record,indent=2)+'\n').encode())


if __name__=='__main__':main()
