"""Check both ZIPs and compare every published archive entry to its Git blob."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile
from wdg_c9.verify_archive import inspect

p=argparse.ArgumentParser()
p.add_argument("commit")
p.add_argument("original",type=Path)
p.add_argument("readback",type=Path,nargs="?")
args=p.parse_args()
found=inspect(args.original)
if args.readback:
    assert args.original.read_bytes()==args.readback.read_bytes(),"Drive ZIP bytes differ"
    assert inspect(args.readback)==found
with ZipFile(args.readback or args.original) as z:
    members=[name for name in z.namelist() if not name.endswith("/")]
    repo=Path(__file__).resolve().parents[1]
    names=subprocess.check_output(["git","ls-tree","-rz","--name-only",args.commit,"wdg_c9"],cwd=repo)
    assert set(n.decode() for n in names.split(b"\0") if n)==set(members)
    for name in members:
        expected=subprocess.check_output(["git","show",f"{args.commit}:{name}"],cwd=repo)
        assert expected==z.read(name),name
print(json.dumps(found|{"commit":args.commit,"git_bytes_verified":True,"git_entry_count":len(members),
                       "api_download_bytes_verified":args.readback is not None},indent=2))
