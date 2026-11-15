"""Policy-independent goal feasibility audit. Run before inspecting any policy results."""
from pathlib import Path
import argparse
from track_b_origin.persistence import write_json
from track_b_v09.worlds import KINDS,tasks,oracle

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/v09_oracle_initial.json');args=p.parse_args()
    rows=[]
    for kind in KINDS:
        for seed in range(170001,170021):
            for j,(env,start,h,axis,goal,tol) in enumerate(tasks(kind,seed)):
                row=dict(kind=kind,seed=seed,task=j,horizon=h,axis=axis,goal=goal,tolerance=tol,**oracle(env,start,h,axis,goal));rows.append(row)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    summary={k:dict(tasks=len([r for r in rows if r['kind']==k]),reachable=sum(r['best']<=r['tolerance'] for r in rows if r['kind']==k),
        rare=sum(0<r['fraction']<=.05 for r in rows if r['kind']==k),easy=sum(r['fraction']>.5 for r in rows if r['kind']==k)) for k in KINDS}
    write_json(args.out,dict(selection='predeclared factorial grid; no policy results inspected',summary=summary,rows=rows));print(summary)

if __name__=='__main__':main()
