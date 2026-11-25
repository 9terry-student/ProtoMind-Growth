"""Separate diagnostic on frozen existing Inquiry-017 component states."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,extract
from wdg_c3.analyze import normalize_journal
from wdg_c7.run import launch
from wdg_c9.native import PINS,FILES,ROOTS,loss,read

HERE=Path(__file__).resolve().parents[1]/"wdg_c9"
WORKER="wdg_c10/diagnostic_worker.py"


def test(role,work,payload):
    original=json.loads(gzip.decompress((HERE/f"evidence/q017_{role}.json.gz").read_bytes()))
    rows=[]
    for row in original:
        root=row["root"]
        p=work/str(root)
        p.mkdir()
        state=p/"state.bin"
        state.write_bytes(gzip.decompress((HERE/f"evidence/q017_states/{role}_{root}.bin.gz").read_bytes()))
        ev=Evaluation("q017_diagnostic",PINS["q017"],root,p)
        with launch((WORKER,),WORKER,state,payload) as (call,cost):
            pred=call("diagnose",seed=root^57321,state_sha=row["state"]["sha256"])
        journal=normalize_journal(row["journal"])
        previous=[record[1]["outcome"] for record in journal[2::2]]
        check(len(previous)==len(pred)==3,"unexpected original journal")
        metrics=[]
        for phase,pair in enumerate(pred):
            mask=row["science"]["stages"][phase]["eval_masks"]["seen_combination"]
            seal=ev.lock({"revision":phase+2},{"predictions":pair,"observations":mask})
            labels=ev.release(seal,lambda:[previous[phase][i] for i in mask])
            metrics.append([sum(loss(arm[i],y) for i,y in zip(mask,labels,strict=True))/len(mask) for arm in pair])
        rows.append({"root":root,"original_permuted_losses":metrics,"cost":cost,"journal":ev.registry.history()})
    check([r["root"] for r in rows]==ROOTS["q017"],"root scope")
    return rows


def main():
    with TemporaryDirectory(prefix="wdg-c9-permutation-") as temp:
        path=Path(temp)
        payload=path/"source"
        extract(PINS["q017"],FILES["q017"],payload)
        both={}
        for role in ("primary","replay"):
            work=path/role
            work.mkdir()
            both[role]=test(role,work,payload)
    same=sum([a["original_permuted_losses"],normalize_journal(a["journal"])]==
             [b["original_permuted_losses"],normalize_journal(b["journal"])]
             for a,b in zip(both["primary"],both["replay"],strict=True))
    items=[x for v in both["primary"][:4] for x in v["original_permuted_losses"][:2]]
    mean=sum(y-x for x,y in items)/len(items)
    result={"independent_new_roots":0,"scoped_diagnostic_roots":8,"logic":sha256(Path(__file__).read_bytes()).hexdigest(),
            "parity":same,"shared_loss_increase_permuted":mean,"content_diagnostic":same==8 and mean>=.025,"runs":both}
    with (HERE.parent/"wdg_c10/evidence/q017_content_diagnostic.json.gz").open("xb") as out:
        out.write(gzip.compress(encode(result),mtime=0))
    print({k:v for k,v in result.items() if k!="runs"})

if __name__=="__main__":
    main()
