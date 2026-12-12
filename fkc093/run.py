"""Fresh-interval execution. I receives no information from B, N or an assessor."""
import argparse,gzip,json,os,subprocess,sys
from pathlib import Path
from .source import ROOT,ARMS,plan_for,source
from .archive import package
from fkc046.run import blob

def shapes(pages):
    return {str(q["period"]):[[int(a!=0) for a in row["actions"]] for row in q["plans"]]
            for q in pages}

def run(p,home,s):
    cp,h,state=source(p,s);d=home/p["cohort"]/str(s);d.mkdir(exist_ok=True,parents=True)
    for mode in ARMS:
        dest=d/(mode+".json.gz")
        if dest.exists():
            cached=json.loads(gzip.decompress(dest.read_bytes()))
            if not (cached["original"]==state and cached["seed"]==s and
                    cached["end"]==p["periods"] and cached["arm"]==mode):raise ValueError("partial or altered")
            print("loaded",s,mode,flush=True)
            continue
        packet={"state":cp,"expected":state,"end":p["periods"]}
        if mode=="B":
            real=json.loads(gzip.decompress((d/"I.json.gz").read_bytes()))
            packet["skeletons"]=shapes(real["state"]["inquiry"]["pages"])
        subprocess.run([sys.executable,"-BS",str(ROOT/"standalone.py"),mode,str(dest.resolve())],
                       env={**os.environ,"PYTHONHASHSEED":"0","PYTHONPATH":""},
                       input=blob(packet),check=True)
    return package(p,home,s)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    a.add_argument("seed",type=int);q=a.parse_args()
    run(plan_for(q.cohort),q.home,q.seed)
