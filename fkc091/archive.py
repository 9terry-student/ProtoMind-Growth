"""Archive a new untouched native trajectory before independent replay."""
import argparse
from pathlib import Path
from fkc057.archive import package
from fkc058.run import write
from .run import plan_for


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort")
    a.add_argument("source",type=Path);a.add_argument("out",type=Path);a.add_argument("seed",type=int)
    n=a.parse_args(); n.out.mkdir(exist_ok=True,parents=True)
    name=n.out/f"{n.cohort}_{n.seed}.zip"
    r=package(n.source,name,plan_for(n.cohort),[n.seed]);write(n.out/f"{n.seed}.json",r)
    print(r["name"],r["sha256"],flush=True)
