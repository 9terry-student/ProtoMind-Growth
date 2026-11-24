"""Rerun only the predesignated failed checkpoint root with a frozen technical fix."""
import argparse
from pathlib import Path
from wdg01a.common import check, digest, encode
from wdg_c9.run import HERE, read, run_case, stamp

p=argparse.ArgumentParser()
p.add_argument("original",type=Path)
p.add_argument("output",type=Path)
a=p.parse_args()
design=read(HERE/"design.json")
identifier=design["restore_root"]
failure=read(a.original/str(identifier)/"result.json")
check(failure["status"]=="TECHNICAL_FAILURE" and failure["reason"]=="ValueError: continuation replay changed","unexpected original failure")
fixed=read(HERE/"frozen_recovery.json")
check(stamp()==fixed,"recovery code differs")
target=a.output/str(identifier)
target.mkdir(parents=True,exist_ok=False)
case=next(s for s in design["roots"] if s["root"]==identifier)
row=run_case(case,design,target,digest(fixed))
(target/"result.json").write_bytes(encode(row)+b"\n")
print(identifier,row["status"])
