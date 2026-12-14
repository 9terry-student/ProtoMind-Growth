"""Bound durable storage at every activity; neither archives nor old Git are expendable."""
from pathlib import Path
from .source import ROOT,BASE,git
import json,shutil,os
MAX_SOURCE=1600000000
MAX_STAGE=350000000
MAX_GIT=500000000
REQUIRED=4380000000
def bytes_used(p,seen):
    total=0
    for f in p.rglob('*'):
        if not f.is_file()or f.is_symlink():continue
        m=f.stat()
        if m.st_ino not in seen:total+=m.st_blocks*512;seen.add(m.st_ino)
    return total
def check(home,incoming=0):
    home=Path(home).resolve(strict=True)
    assert home==ROOT.parents[1]/"fkc134-machine"
    seen=set();work=bytes_used(home,seen);stage=bytes_used(ROOT,set())
    repo=bytes_used(ROOT.parent/'.git',set());free=shutil.disk_usage(home).free
    if incoming<0 or free<REQUIRED+incoming or work+incoming>MAX_SOURCE or stage+incoming>MAX_STAGE or repo>MAX_GIT:
        raise OSError("prospective storage limit: stop and preserve "+str((free,work,stage,repo,incoming)))
    return dict(free=free,working=work,stage=stage,local_index_and_git=repo,margin=free-incoming-REQUIRED)
if __name__=='__main__':
    import sys
    print(json.dumps(check(sys.argv[1]),sort_keys=True))
