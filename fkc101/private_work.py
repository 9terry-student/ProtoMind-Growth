"""Create an optional private working area, never an alternative delivery path.

Only just-created component directories use temporary space. The authoritative
sealed capsule, replay ZIP, reports, logs and private Git archive remain on
persistent storage. An interrupted interim receipt is not a scientific seal.
"""
import json,os,stat,tempfile,shutil,sys
from pathlib import Path
from datetime import datetime,timezone
from .meter import memory

def prepare(home,cohort):
    assert cohort in ("pilot","confirmatory")
    home=home.resolve(strict=True)
    dst=[home/cohort,home/(cohort+"-replay")]
    receipt=home/(cohort+"-work-area.json")
    assert home.name=="fkc101-machine" and not receipt.exists() and all(not x.exists()and not x.is_symlink()for x in dst)
    free=shutil.disk_usage(home).free;m=memory();temporary=Path(tempfile.gettempdir())
    assert temporary==Path("/tmp") and temporary.stat().st_dev!=home.stat().st_dev
    assert shutil.disk_usage(temporary).free>=512*2**20 and free>=(70 if cohort=="pilot"else 350)*2**20
    assert m["MemAvailable"]>=7800000
    root=Path(tempfile.mkdtemp(prefix="protomind101-"+cohort+"-",dir=temporary))
    assert root.stat().st_uid==os.getuid()and stat.S_IMODE(root.stat().st_mode)==0o700
    for x in dst:
        target=root/x.name;target.mkdir(mode=0o700)
        x.symlink_to(target,target_is_directory=True)
        assert x.resolve(strict=True)==target and x.stat().st_uid==os.getuid()
    for suffix in ("-pack","-reports"):
        x=home/(cohort+suffix);x.mkdir(mode=0o700)
        assert not x.is_symlink()and x.stat().st_dev==home.stat().st_dev
    record=dict(utc=datetime.now(timezone.utc).isoformat(),cohort=cohort,private_temp=str(root),
                free_persistent=free,observed=m,permissions="0700")
    with receipt.open("x")as f:json.dump(record,f,sort_keys=True)
    print("PRIVATE_TRANSIENTS",cohort,free,m["MemAvailable"])
if __name__=="__main__":prepare(Path(sys.argv[1]),sys.argv[2])
