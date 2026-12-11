"""Descriptive bounded reconstruction from final active pools after collective revision."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from fkc046.run import blob
from fkc046.verify import make_dag,ledger_for
from fkc048.assess import final_proofs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    counts = {}
    with ZipFile(a.archive) as z:
        for name in z.namelist():
            if not name.endswith(("/whole.json.gz","/proactive.json.gz","/demand.json.gz")):
                continue
            r = json.loads(gzip.decompress(z.read(name)))
            per_arm = counts.setdefault(r["arm"],[])
            for period, row in r["linked"].items():
                queries = [{"event":event,"origin_pass":i+1} for i,p in enumerate(row["passes"])
                           for event in p["audit"]["decision_log"] if event["action"]=="DELETE_ENTAILED_SHORT"]
                if queries:
                    cycle = r["audit"][period]["cycle"]
                    ids = cycle["tool_eids"]
                    db = ledger_for(make_dag(r["final_checkpoint"],ids),ids)
                    final_proofs(queries,cycle,db)
                    per_arm.append({"seed":r["seed"],"period":int(period),"queries":queries})
    with a.out.open("xb") as f:
        f.write(blob(counts)+b"\n")
    for arm,rows in counts.items():
        print(arm,len(rows),sum(q["retained_active_proof"]["status"]=="ENTAILED_VERIFIED" for r in rows for q in r["queries"]))


if __name__=="__main__":
    main()
