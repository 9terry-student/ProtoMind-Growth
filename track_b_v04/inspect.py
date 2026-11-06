"""Read-only lookup for concept revision, use, and revalidation events."""
import argparse
import gzip
import json
from pathlib import Path

from track_b_origin.persistence import encode


def inspect(folder, mode, identity, revision):
    index = json.loads((folder/"trace_index.json").read_text())
    key = f"{mode}/{identity}/{revision}"
    lines = set(index.get(key, ()))
    with gzip.open(folder/"trace.jsonl.gz","rt",encoding="utf-8") as stream:
        for number,line in enumerate(stream,1):
            row=json.loads(line)
            evidence=row["evidence"]
            if number in lines:
                yield row
            elif row["event"]=="USE" and evidence["mode"]==mode and [identity,revision] in evidence["active"]:
                yield row
            elif row["event"]=="TRANSFER_REVALIDATION" and evidence["mode"]==mode and any(
                    cell["cell"]==[identity,revision] for group in
                    ("validations","revisions","independent") for cell in evidence[group]):
                yield row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("mode")
    p.add_argument("identity",type=int)
    p.add_argument("revision",type=int)
    a=p.parse_args()
    for row in inspect(a.folder,a.mode,a.identity,a.revision):
        print(encode(row))


if __name__=="__main__":
    main()
