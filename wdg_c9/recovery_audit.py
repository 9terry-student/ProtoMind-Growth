"""Forensic analysis of sealed files only. This module never launches a learner."""
from collections import Counter
from contextlib import closing
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

from wdg01a.common import digest,encode
from wdg_c3.analyze import normalize_journal

HERE=Path(__file__).resolve().parent
E=HERE/"evidence"
HEAD="e3094a5eeb5a96755e7ebfc174c1a449a4ad091e"
V1="53f7c86538e609e4b0aaf95f2be21688f0c4808b"
FIX="8a63b3a0ec867580c5476a6850c58a7d79ec7f2b"


def git(*args):
    return subprocess.check_output(["git",*args],cwd=HERE.parent)

def h(data):
    return sha256(data).hexdigest()

def load(p):
    b=p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix==".gz" else b)

def mean(seq):
    seq=list(seq)
    return sum(seq)/len(seq) if seq else None


def read_failed_db(path):
    with TemporaryDirectory() as d:
        file=Path(d)/"journal.sqlite"
        file.write_bytes(gzip.decompress(path.read_bytes()))
        with closing(sqlite3.connect(file.as_uri()+"?mode=ro",uri=True)) as db:
            assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
            return [{"seq":seq,"sha":stamp,**json.loads(body)}
                    for seq,stamp,body in db.execute("SELECT seq,sha,body FROM journal ORDER BY seq")]


def raw_normal(rows):
    values=[]
    for lock,outcome in normalize_journal(rows):
        values.append({**{k:lock[k] for k in ("knowledge_revision","knowledge_state_sha256","predictions")},
                       "outcome":outcome["outcome"]})
    return values


def checkpoint(root):
    frozen,updated=[json.loads(git("show",f"{s}:wdg_c9/{n}"))
                    for s,n in ((V1,"frozen.json"),(FIX,"frozen_recovery.json"))]
    assert {k for k,v in frozen["files"].items() if v!=updated["files"][k]}=={"wdg_c9/model.py"}
    assert frozen["runtime"]==updated["runtime"]
    source=[]
    for s,f in ((V1,frozen),(FIX,updated)):
        for p,stamp in f["files"].items():
            assert h(git("show",f"{s}:{p}"))==stamp,p
        source.append({"commit":s,"model_sha256":f["files"]["wdg_c9/model.py"],"runtime":f["runtime"]})
    assert b"for k,v in p.items()" in git("show",V1+":wdg_c9/model.py")
    assert b'for k in ("reuse","fresh","repair")' in git("show",FIX+":wdg_c9/model.py")
    sides={}
    for side in ("primary","replay"):
        prefix=E/"f4_states"
        key=f"{side}_{root}"
        before=gzip.decompress((prefix/f"failed_{key}_phase4.json.gz").read_bytes())
        after=gzip.decompress((prefix/f"{key}_phase4.json.gz").read_bytes())
        data=json.loads(before)
        assert before==after and list(data["active"]["weights"])==["fresh","repair","reuse"]
        assert [v[0][-2:] for v in data["meta"][-3:]]==[[1.0,0.0],[0.0,0.0],[0.0,1.0]]
        failed=read_failed_db(prefix/f"failed_{key}_journal.sqlite.gz")
        r=next(x for x in load(E/f"f4_{side}.json.gz") if x["root"]==root)
        a,b=raw_normal(failed),raw_normal(r["journal"])
        assert len(a)==17 and a==b[:len(a)]
        report=r["restore"]
        assert report["checkpoint"]["sha256"]==h(after)
        assert all(report[k] for k in ("full_state_exact","bad_hash_rejected","same_action_and_forecast","next_update_exact"))
        state=load(prefix/f"{key}.json.gz")
        assert [v[0][-2:] for v in state["meta"][9:12]]==[[1.0,0.0],[0.0,0.0],[0.0,1.0]]
        assert len(state["meta"])==18
        sides[side]={"v1_events":len(failed),"exact_science_prefix_evaluations":len(a),
                    "v1_checkpoint_sha256":h(before),"fixed_checkpoint_sha256":h(after),
                    "fixed_final_state_sha256":r["state"]["sha256"],"restore_receipt":report,
                    "prefix_last_event_sha256":failed[-1]["sha"],"selected_mode":data["active"]["choice"],
                    "fixed_selector_mode":data["active"]["fixed_choice"],
                    "phase4_feedback_outcomes_sha256":digest(a[-1]["outcome"]),
                    "uninterrupted_v1_post_feedback_state_exported":False}
    return {"root":root,"affected_path":"F4 restoration at E, after the same inference",
            "science_root_restarts_in_original_session":2,"science_restarts_in_recovery":0,
            "checkpoint_wire_key_order":["fresh","repair","reuse"],
            "intended_and_recovered_feedback_order":["reuse","fresh","repair"],
            "runs":sides,"sealed_sources":source}


def rollup(entries):
    changed=[e for e in entries if e["choice"]!=e["fixed"]]
    harmful=[e for e in entries if e["choice"]=="reuse" and e["adaptive_regret"]>e["fresh_regret"]+1e-10]
    unused=[e for e in entries if e["choice"]=="fresh" and e["adaptive_regret"]>e["reuse_regret"]+1e-10]
    return {"comparisons":len(entries),"choices":dict(Counter(e["choice"] for e in entries)),
            "changed":len(changed),"better":sum(e["gain_over_fixed"]>1e-10 for e in changed),
            "worse":sum(e["gain_over_fixed"]< -1e-10 for e in changed),
            "unchanged_regret_on_changed_choice":sum(abs(e["gain_over_fixed"])<=1e-10 for e in changed),
            "harmful_reuse_vs_fresh":len(harmful),"fresh_when_reuse_better":len(unused),
            "mean_gain_over_fixed":mean(e["gain_over_fixed"] for e in entries),
            "mean_regret_caused_per_harmful_reuse":mean(e["adaptive_regret"]-e["fresh_regret"] for e in harmful)}


def decisions():
    rows=load(E/"f4_primary.json.gz")
    data=[]
    for r in rows:
        rounds=raw_normal(r["journal"])
        s=load(E/f"f4_states/primary_{r['root']}.json.gz")
        for a in r["stages"]:
            d,y=a["decision"],a["score"]
            phase=a["phase"]
            reactivated=phase in (4,6) and d["adaptive"]=="reuse" and d["old_version"]==0
            history=rounds[(phase-1)*4+3]["predictions"]
            p=history["predictions"]
            old=s["bank"][d["old_version"]]
            proof=None
            if reactivated:
                assert old["weights"]==r["origin"]["weights"]
                assert d["old_content_sha"]==old["content_sha"]==r["origin"]["content_sha"]
                assert p["adaptive"]==p["reuse"] and p["reuse_blocked"]==p["fresh"]
                assert history["actions"]["adaptive"]==history["actions"]["reuse"]
                proof={"archive_version":0,"content_sha256":old["content_sha"],"weights_sha256":digest(old["weights"]),
                       "direct_forecast_and_action_exact":True,"new_fit_generated_but_not_used":True,
                       "new_fit_penalty":y["fresh"]["regret"]-y["adaptive"]["regret"],
                       "permuted_content_penalty":y["content_ablation"]["regret"]-y["adaptive"]["regret"]}
            data.append({"root":r["root"],"condition":r["kind"],"family":r["family"],"stage":"ABCDEFG"[phase],
                         "choice":d["adaptive"],"fixed":d["fixed"],"gain_over_fixed":y["fixed_selector"]["regret"]-y["adaptive"]["regret"],
                         "meta_examples_used":d["meta_training_examples"],"estimates":d["risk"],
                         "paid_feedback_losses":a["after_feedback"]["validation_losses"],
                         "adaptive_regret":y["adaptive"]["regret"],"reuse_regret":y["reuse"]["regret"],
                         "fresh_regret":y["fresh"]["regret"],"repair_regret":y["repair"]["regret"],
                         "reactivation":proof})
    groups={key:{v:rollup([e for e in data if e[key]==v]) for v in sorted(set(e[key] for e in data))}
            for key in ("condition","stage")}
    restored=[e for e in data if e["reactivation"]]
    return {"rows":data,"total":rollup(data),**groups,"direct_restore":{"root_count":len({e["root"] for e in restored}),
         "events":len(restored),"mean_gain_vs_fresh":mean(e["reactivation"]["new_fit_penalty"] for e in restored),
         "harmful_events":sum(e["reactivation"]["new_fit_penalty"]< -1e-10 for e in restored),
         "mean_permutation_penalty":mean(e["reactivation"]["permuted_content_penalty"] for e in restored)}}


def native():
    table=[]
    for r in load(E/"h012_primary.json.gz"):
        s=r["science"]
        steps=raw_normal(r["journal"])
        assert len(steps)==5
        selectors=s["selection"]
        assert all(len(x)==len(set(x))==12 for x in selectors.values())
        obs=steps[2]["outcome"]
        assert set(obs)==set(selectors)
        assert all(len(x)==12 for x in obs.values())
        table.append({"root":r["root"],"overlap_with_full":s["overlap_with_full"],
                      "distinct_training_data":len(set(s["update_datasets"].values())),
                      "updates":s["updates"],"scores":s["scores"],
                      "selector_restoration_nonmutating_check":True})
    t=[]
    for r in load(E/"q017_primary.json.gz"):
        events=raw_normal(r["journal"])
        fits=[x["predictions"]["forecast"] for x in events[2::2]]
        assert len(fits)==3
        t.append({"root":r["root"],"exact_xor_substitution_forecast_equivalence":all(
                        x["composition"]==x["content_substitution"] for x in fits),
                  "source_acceptance":r["science"]["source_learning"],"stages":r["science"]["stages"]})
    return {"h012":table,"q017":t,"new_partition_diagnostic":"NOT_EXECUTED",
            "data_exchange":"NOT_EXECUTED","failure_scope_memory_ablation":"NOT_EXECUTED"}


def governance():
    file=load(E/"governance_readback.json")
    docs=file["frozen_documents"]
    valid={}
    for p,v in docs["read_files"].items():
        content=git("show",f"{docs['head']}:{p}")
        assert h(content)==v["sha256"],p
        valid[p]={"sha256":h(content),"text_lines":len(content.decode("utf-8").splitlines())}
    m=file["memory_contract"]
    assert h(git("show",f"{m['commit']}:{m['path']}"))==m["sha256"]
    return {"docs":valid,"source_ref":docs["head"],"P01_P18":True,"memory_contract":m}


if __name__=="__main__":
    r=load(HERE/"design.json")["restore_root"]
    values={"governance":governance(),"checkpoint":checkpoint(r),"f4":decisions(),"native":native(),
            "interruption_head":HEAD,"new_science_runs":0}
    with (E/"recovery_analysis.json").open("xb") as f:
        f.write(encode(values)+b"\n")
