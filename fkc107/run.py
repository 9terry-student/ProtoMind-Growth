"""Single operational study. One common measurement for all same-input forecasts.
There is no second actor to run, and no experiment is repeated for a log check.
"""
import argparse,json,os,subprocess,sys,gc
from pathlib import Path
from .source import ROOT,ARMS,plan_for,source
from .capacity import check
from .archive import package
from .retention import HOME
from .pack import card
from fkc046.run import blob

def run(p,home,s):
    assert home.resolve()==HOME and not (home/(p["cohort"]+"-pack")/f"{s}.json").exists()
    check(home,100000000)
    d=home/p["cohort"]/str(s)
    assert not d.exists(),"preserve partial packet; no implicit restart"
    cp,h,state=source(p,s)
    packet=blob({"state":cp,"expected":state,"end":p["periods"]})
    del cp
    gc.collect()
    d.mkdir(parents=True,exist_ok=False)
    check(home,100000000)
    subprocess.run([sys.executable,"-BS",str(ROOT/"standalone.py"),str(d.resolve())],
                   env={**os.environ,"PYTHONHASHSEED":"0","PYTHONPATH":""},input=packet,check=True)
    del packet
    gc.collect()
    for m in ARMS:
        seal=json.loads((d/(m+".seal")).read_bytes())
        assert card((d/(m+".json.gz")).read_bytes())==seal
    return package(p,home,s)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    a.add_argument("seed",type=int);q=a.parse_args()
    run(plan_for(q.cohort),q.home,q.seed)
