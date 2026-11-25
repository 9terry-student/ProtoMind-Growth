"""Audit failed versus restored checkpoints without new learner calls."""
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from hashlib import sha256

from wdg01a.common import encode
from wdg_c3.analyze import normalize_journal
E=Path(__file__).resolve().parent/"evidence"
V1="dfda9af66b1a17e348666a74b5178d4bf797b57c"


def load(path):
    return json.loads(path.read_bytes())


def h(data):
    return sha256(data).hexdigest()


def db(path):
    with TemporaryDirectory() as temp:
        loc=Path(temp)/"journal.sqlite"
        loc.write_bytes(gzip.decompress(path.read_bytes()))
        with closing(sqlite3.connect(loc.as_uri()+"?mode=ro",uri=True)) as con:
            assert con.execute("PRAGMA integrity_check").fetchone()==("ok",)
            return [{"seq":seq,"sha":stamp,**json.loads(raw)}
                    for seq,stamp,raw in con.execute("SELECT seq,sha,body FROM journal ORDER BY seq")]


def science(rows):
    return [(d["predictions"],y["outcome"]) for d,y in normalize_journal(rows)]


def run():
    base=E.parent
    a,b=load(base/"frozen_v1.json"),load(base/"frozen.json")
    assert a["roots"]==b["roots"] and a["runtime"]==b["runtime"]
    assert {n for n,v in a["files"].items() if v!=b["files"][n]}=={"wdg_c11/learner.py"}
    for n,v in a["files"].items():
        raw=subprocess.check_output(["git","show",V1+":"+n],cwd=base.parent)
        assert h(raw)==v,n
    for n,v in b["files"].items():
        assert h((base.parent/n).read_bytes())==v,n
    idx=a["roots"][0]
    state=E/"delay_states"
    other={}
    for side in ("primary","replay"):
        recovered=next(r for r in json.loads(gzip.decompress((E/f"delay_{side}.json.gz").read_bytes())) if r["root"]==idx)
        data=state/f"failed_{side}_{idx}_restorefix_C_checkpoint.json.gz"
        compare=state/f"{side}_{idx}_checkpoint.json.gz"
        assert gzip.decompress(data.read_bytes())==gzip.decompress(compare.read_bytes())
        start=db(state/f"failed_{side}_{idx}_restorefix_journal.sqlite.gz")
        assert science(start)==science(recovered["journal"])
        other[side]={"original_journal_events":len(start),"full_scientific_prefix_exact":True,
                     "checkpoint_before_after_sha256":h(gzip.decompress(compare.read_bytes())),
                     "fixed_state_sha":recovered["state"]["sha256"],"receipt":recovered["restore"]}
    return {"root":idx,"failed_attempts":2,"successful_targeted_reruns":2,"extra_independent_roots":0,
            "only_frozen_change":"wdg_c11/learner.py",
            "alias":"serialized trace was loaded into an unused trace attribute rather than side",
            "reports":other}


if __name__=="__main__":
    with (E/"restore_comparison.json").open("xb") as out:
        out.write(encode(run())+b"\n")
