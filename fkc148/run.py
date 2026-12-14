"""One original run of each prospective condition per history. Not a replay."""
import argparse,json,os,subprocess,sys,gc
from pathlib import Path
from .source import ROOT,ARMS,plan_for,inputs
from .capacity import check
from .archive import package,put_atomic
from .retention import HOME
from .pack import card
from .operational.formation import canonical

def run(p,home,s):
    assert home.resolve()==HOME and not (home/(p["cohort"]+"-pack")/f"{s}_D.json").exists()
    check(home,100000000)
    d=home/p["cohort"]/str(s)
    assert not d.exists(),"preserve partial originals; no repeat"
    assert s in p["seeds"]
    packet=canonical(dict(inputs(p["cohort"]),seed=s))
    assert len(packet)<8192
    d.mkdir(parents=True,exist_ok=False)
    for m in ARMS:
        dest=d/(m+".json.gz")
        check(home,100000000)
        subprocess.run([sys.executable,"-BS",str(ROOT/"standalone.py"),m,str(dest.resolve())],
                       cwd=d.resolve(),env={"PYTHONHASHSEED":"0","PYTHONPATH":"","LC_ALL":"C.UTF-8",
                       "TZ":"Asia/Seoul","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
                       "OMP_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"},input=packet,check=True)
        with dest.open("rb")as f:os.fsync(f.fileno())
        pin=card(dest.read_bytes())
        put_atomic(d/(m+".seal"),canonical(pin)+b"\n")
        print("SEALED ORIGINAL",s,m,pin,flush=True)
        package(p,home,s,m)
    del packet
    gc.collect()
    return None

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    a.add_argument("seed",type=int);q=a.parse_args()
    run(plan_for(q.cohort),q.home,q.seed)
