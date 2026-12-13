"""One common investigation, two actual continuations and unchanged Q.

No independent reproduction and no feed from investigator to acting model.
"""
import argparse,gzip,json,os,subprocess,sys,gc
from pathlib import Path
from .source import ROOT,ARMS,plan_for,source
from .capacity import check
from .archive import package,put_atomic
from .retention import HOME
from .pack import card
from .operational.formation import canonical as blob

def run(p,home,s):
    assert home.resolve()==HOME and not (home/(p["cohort"]+"-pack")/f"{s}.json").exists()
    check(home,100000000)
    cp,h,state=source(p,s);d=home/p["cohort"]/str(s);d.mkdir(exist_ok=True,parents=True)
    for mode in ARMS:
        dest=d/(mode+".json.gz")
        end=p["fork_period"]if mode=="S"else p["periods"]
        if mode in ("L","C"):
            origin=(d/"S.json.gz").read_bytes()
            assert card(origin)==json.loads((d/"S.seal").read_bytes())
            prior=json.loads(gzip.decompress(origin))
            assert prior["original"]==state and prior["arm"]=="S"and prior["end"]==p["fork_period"]
            data,expected=prior["state"],prior["latest"]
            del prior,origin
        else:data,expected=cp,state
        seal=d/(mode+".seal")
        if dest.exists():
            assert seal.is_file()and card(dest.read_bytes())==json.loads(seal.read_bytes())
            print("previously sealed",s,mode,flush=True)
        else:
            assert not seal.exists()and not dest.with_suffix(".writing").exists()
            check(home,70000000)
            packet=blob({"state":data,"expected":expected,"end":end})
            subprocess.run([sys.executable,"-BS",str(ROOT/"standalone.py"),mode,str(dest.resolve())],
                           env={**os.environ,"PYTHONHASHSEED":"0","PYTHONPATH":""},input=packet,check=True)
            del packet
            with dest.open("rb")as f:os.fsync(f.fileno())
            put_atomic(seal,blob(card(dest.read_bytes()))+b"\n")
        del data
        gc.collect()
    del cp
    gc.collect()
    return package(p,home,s)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    a.add_argument("seed",type=int);q=a.parse_args()
    run(plan_for(q.cohort),q.home,q.seed)
