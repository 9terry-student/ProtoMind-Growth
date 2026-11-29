"""Verify v4.2 frozen-source sets, failed run preservation and functional witnesses."""
import argparse
import json
from pathlib import Path
import subprocess

from runner import CONTRACT,HERE,digest,encode,put,read,semantics,sha,stamp
from state import Compact
from world import masked_inputs
import numpy as np

LEGACY="74882fa"
INITIAL={"rpiCal001":"cal","rpiExp001":"exp","rpiRep001":"invalid"}
ACTIVE={"rpiRep002":"rep","rpiWitness002":"witness","rpiOrder001":"order","rpiLife001":"lifetime"}


def check_source(name, expected):
    path=(HERE/name).resolve()
    if path.is_file() and digest(path)==expected:
        return
    assert name in ("transfer.py","runner.py")
    rel=path.relative_to(HERE.parents[1]).as_posix()
    raw=subprocess.check_output(["git","show",f"{LEGACY}:{rel}"],cwd=HERE)
    assert sha(raw)==expected


def state_check(root):
    informative, impossible=0,0
    for name, v in root["state"].items():
        left=v["interventions"]["actual"]
        right=v["interventions"]["restored"]
        assert left["direct_prediction"]==right["direct_prediction"] and left["adapted_head"]==right["adapted_head"]
        live=Compact.restore(v["resume_state"])
        test=v["test"][0]
        x,a,y=[np.asarray(test[k]) for k in ("sensor","action","y")]
        h=masked_inputs((x,a,y,None,None))
        result=live.recurrence(h[34:],live.live)
        initial=Compact.restore(v["source_start_state"])
        assert np.array_equal(result,initial.recurrence(h))
        if v["exact_alias"]:
            test=v["test"][24:]
            for j,(a,b) in enumerate(zip(test[::2],test[1::2])):
                assert a["sensor"][-32:]==b["sensor"][-32:] and a["action"][-32:]==b["action"][-32:]
                assert a["y"][-32:-1]==b["y"][-32:-1]
                u,w=v["evaluator_signal"][j]
                if name=="impossible":
                    assert u==w and a["y"]==b["y"]
                    impossible+=1
                else:
                    assert u!=w
                    informative+=1
    return informative,impossible


def verify(runs,output):
    old=json.loads(CONTRACT.read_bytes())
    groups={}
    overlap={}
    provenance={}
    hashrows={}
    exact_alias_count=0
    impossible_count=0
    for name,stage in (INITIAL|ACTIVE).items():
        d=runs/name
        if not d.exists() and stage=="lifetime":
            continue
        p=json.loads((d/"PROVENANCE.json").read_bytes())
        provenance[name]={k:p[k] for k in p if k!="runtime"}
        for f,h in p["freeze"].items():
            check_source(f,h)
        raw=sorted(d.glob("root-*"))
        roots=[int(f.name.split(".")[0].split("-")[-1]) for f in raw]
        hashes={}
        if stage=="invalid":
            assert len(roots)==4
            assert (d/"FAILURE-142205-000.json").exists()
            assert not (d/"COMPLETE.json").exists()
            expected={}
        else:
            c=json.loads((d/"COMPLETE.json").read_bytes())
            assert len(roots)==c["n"] and roots==p["roots"]
            expected=c.get("witness",c.get("hashes"))
        for root,path in zip(roots,raw):
            h=digest(path)
            hashrows[path.relative_to(runs.parent).as_posix()]=h
            if path.name.endswith(".gz"):
                row=read(path)
                assert row["root"]==root
                meaningful=sha(encode(semantics(row)))
                hashes[root]=meaningful
                if expected:
                    assert h==expected[str(root)]["raw"] and meaningful==expected[str(root)]["meaning"]
                if stage=="rep":
                    p,q=state_check(row)
                    exact_alias_count+=p
                    impossible_count+=q
                    for w in row["growth"].values():
                        for r in w["arms"]["grow"]:
                            assert r["restored"]==r["risk"]
                        for r,s,t in zip(w["arms"]["grow"],w["arms"]["wide"],w["arms"]["shuffle"]):
                            for k in ("train","validation_rows"):
                                assert r[k]==s[k]==t[k]
                    for arm in row["transfer"].values():
                        for v in arm["results"].values():
                            assert v["aligned"]["prediction_hash"]==v["restored"]["prediction_hash"]
                            assert np.allclose(v["aligned"]["estimate"],v["flat"]["estimate"],atol=1e-12,rtol=0)
            else:
                assert h==expected[str(root)]
        overlap[name]=hashes
        groups[name]=roots
    rep=overlap["rpiRep002"]
    for name in ("rpiRep001","rpiWitness002"):
        assert all(rep[r]==s for r,s in overlap[name].items())
    counted={k:v for k,v in groups.items() if k not in ("rpiWitness002","rpiRep001")}
    merged=set().union(*map(set,counted.values()))
    assert sum(map(len,counted.values()))==len(merged)
    assert not any(i<=r<=j for i,j in [*old["protected"],old["roots"]["sealed"]] for r in merged)
    put(output,{"id":"rpiReadback001","at":stamp(),"stage_counts":{k:len(v) for k,v in groups.items()},
                "exact_reexecution":len(overlap["rpiWitness002"]),"exact_legacy_overlap":len(overlap["rpiRep001"]),
                "unique_dev_roots":len(merged),"protected_roots_executed":0,"state_resume":len(rep)*6,
                "growth_roundtrip":len(rep)*6*6,"factorization_restore":len(rep)*5*2,
                "informative_matched_history_pairs":exact_alias_count,"unidentifiable_matched_pairs":impossible_count,
                "raw_sha256":hashrows,"source_sets":provenance,
                "archived_failures":[p.relative_to(runs.parent).as_posix() for p in runs.rglob("FAILURE-*")]})


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("runs",type=Path);a.add_argument("output",type=Path);c=a.parse_args()
    verify(c.runs,c.output)
