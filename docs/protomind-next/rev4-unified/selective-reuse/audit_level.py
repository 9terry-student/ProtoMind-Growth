"""Read-only Kaggle level result audit. SciPy/NumPy with optional CPU .pt deserialization."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from r006lvl import analysis, gates
from r006lvl.common import ROOTS, FAMILIES, CANDS, STEPS, CHECK_CELLS, TOL
from stage0a.common import probe_node_grid

A3_SHA = "90bc49369898ac265dda5b1a3b11a2ff5b9fef796c4dc85b57245ae1e8ea1ed0"
R41_SHA = "0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e"
SOURCE_SHA = "daadbf95f41461db572c0342a0a3fcaa9e4f2827c46430e8b9935d350542a873"
OBS = (3, 16, 32)
AUC = (3, 5, 16, 32)
ARMS = ("Rev4_LCEBOF", "Rev4_LCEBOF_K2Only")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jdump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def jread(z, name):
    return json.loads(z.read(name))


def arrays(z, name, shapes=None):
    with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as d:
        if shapes is not None:
            assert len(d.files)==len(shapes) and set(d.files)==set(shapes), name
        out = {k:d[k] for k in d.files}
    if shapes is not None:
        assert all(v.shape == shapes[k] and v.dtype==np.float64 and np.isfinite(v).all()
                   for k,v in out.items()), name
    return out


def check_bundle(z, p, wanted, total=None):
    m = jread(z, "RESULTS_MANIFEST.json")
    names = z.namelist()
    assert len(names)==len(set(names)) and set(names)==set(m)|{"RESULTS_MANIFEST.json"}
    assert wanted==set(m) if wanted is not None else len(m)==total
    for n,v in m.items():
        assert z.getinfo(n).file_size==v["bytes"]
        with z.open(n) as f:
            assert hashlib.file_digest(f, "sha256").hexdigest()==v["sha256"], n
    return dict(bytes=p.stat().st_size,sha256=sha(p),file=p.name,verified_entries=len(m))


def keys(rows, fields, expected):
    actual = [tuple(row[k] for k in fields) for row in rows]
    assert len(actual)==len(expected) and set(actual)==expected, fields
    for row in rows:
        for k,x in row.items():
            if k not in fields:
                assert type(x) in (int,float) and np.isfinite(x) and x>=0, (k,x)


def compare(a,b):
    if isinstance(b,dict):
        assert set(a)==set(b)
        return max((compare(a[k],v) for k,v in b.items()),default=0.)
    if isinstance(b,list):
        assert len(a)==len(b)
        return max((compare(x,y) for x,y in zip(a,b)),default=0.)
    if type(b) in (float,int):
        assert np.isfinite(a)
        return abs(float(a)-b)
    assert a==b
    return 0.


def json_compatible(o):
    if isinstance(o,dict): return {str(k):json_compatible(v) for k,v in o.items()}
    if isinstance(o,np.ndarray): return o.tolist()
    if isinstance(o,np.generic): return o.item()
    if isinstance(o,(tuple,list)): return [json_compatible(x) for x in o]
    return o


def audit(paths):
    jobs=list(itertools.product(FAMILIES,ROOTS))
    expected={"STATUS.json","verify.json","runner.log","analysis/ANALYSIS_SUMMARY.json","analysis/PER_ROOT_METRICS.json"}
    for f,r in jobs:
        expected.update((f"levels/lev_{f}_{r}.npz",f"levels/lev_{f}_{r}.json",f"analysis/eval_{f}_{r}.npz"))
    lev_shapes={k:OBS for k in ("y_fact","o_last","a_fact","A_real")}|{"alt_nodes":(32,32),"pi_prefix":AUC}
    for c in CANDS:
        lev_shapes |= {f"lev_{c}_fact":AUC,f"lev_{c}_alt":AUC,f"lev_{c}_nodes":(*AUC,32),f"eff_{c}_alt":AUC}
    eval_shapes={"mu_fact":OBS,"mu_alt":OBS,"mu_nodes":(*OBS,32),"b_BL1":OBS,"bl1_beta":(66,)}
    cells=set(itertools.product(range(3),STEPS))
    node_grid,w=probe_node_grid(32)
    result, per_job, records = {f:{} for f in FAMILIES},[],{}
    torch=None
    if paths.r41:
        import torch
        assert sha(paths.r41)==R41_SHA
    def pt(z,name):
        return torch.load(io.BytesIO(z.read(name)),weights_only=True,map_location="cpu")
    with ZipFile(paths.level) as lvl, ZipFile(paths.a3) as a3, ZipFile(paths.fmc2) as fm:
        source_info = check_bundle(lvl,paths.level,expected)
        a3_info = check_bundle(a3,paths.a3,None,total=96)
        assert a3_info["sha256"]==A3_SHA
        old=jread(lvl,"STATUS.json")
        verification=jread(lvl,"verify.json")
        assert verification["raw_sha256"]==R41_SHA and verification["source_manifest_sha256"]==SOURCE_SHA
        assert verification["source_files_verified"]==28 and verification["passed"]
        assert old["status"]=="R006_LEVEL_DIAG_COMPLETE" and old["levels_usable"] and old["roots"]==list(ROOTS)
        assert old["optimizer_steps"]==old["new_environment_seeds"]==0
        assert set(old["job_gates"])==set(old["evaluator_target_replay"])=={f"{f}:{r}" for f,r in jobs}
        assert old["canary_gates"]==old["job_gates"]  # runner retains an alias to the live gate dictionary
        raw=ZipFile(paths.r41) if paths.r41 else None
        for f,r in jobs:
            name=f"levels/lev_{f}_{r}"
            tag=f"{f}:{r}"
            l=arrays(lvl,name+".npz",lev_shapes)
            e=arrays(lvl,f"analysis/eval_{f}_{r}.npz",eval_shapes)
            p=arrays(a3,f"pred/pred_{f}_{r}_K32.npz")
            target=arrays(a3,f"tgt/tgt_{f}_{r}_K32.npz")
            h=jread(lvl,name+".json")
            canary=r==ROOTS[0]
            assert (h["family"],h["root"],h["K"],h["canary"],h["optimizer_steps"])==(f,r,32,canary,0)
            assert h["npz_sha256"]==hashlib.sha256(lvl.read(name+".npz")).hexdigest()
            ch=h["checks"]
            keys(ch["replay_archived"],("g","T"),cells)
            keys(ch["identity_alt"],("g","T","cand"),{(g,t,c) for g,t in cells for c in CANDS})
            keys(ch["identity_nodes"],("g","T","cand","k"),
                 {(g,t,c,k) for g,t in cells for c in CANDS for k in range(32)} if canary else set())
            for key in ("future_levels","gauge_levels","factual_action_invariance","gauge_levels_k2only"):
                keys(ch[key],("g","T"),set(CHECK_CELLS) if canary else set())
            g=gates.evaluate_job(h,canary)
            assert g==old["job_gates"][tag] and all(x["passed"] for x in g.values())
            if canary: assert g==old["canary_gates"][tag]
            assert np.array_equal(l["alt_nodes"],node_grid)
            assert np.all(abs(l["a_fact"][...,::2])<=.85) and np.all(abs(l["A_real"][...,::2])<=.85)
            for k in ("a_fact","A_real"):
                assert np.all((abs(l[k][...,1::2])>=.85)&(abs(l[k][...,1::2])<=1))
            a_alt={}
            for c in CANDS:
                d=l[f"lev_{c}_fact"]-l[f"lev_{c}_alt"]
                check=float(np.max(abs(d-l[f"eff_{c}_alt"])))
                assert check<=TOL["identity"]
                a_alt[c]={"same_run_absolute":check,"cross_A3_absolute":float(np.max(abs(d-p[f"{c}_r"])))}
            cr=gates.cross_run(l,p)
            assert all(cr["detail"][k]["passed"] for k in ("a_fact","A_real","o_last","y_fact"))
            delta_node=e["mu_fact"][...,None]-e["mu_nodes"]
            delta_alt=e["mu_fact"]-e["mu_alt"]
            delta={"node":float(np.max(abs(delta_node-target["delta_nodes"]))),
                   "alternate":float(np.max(abs(delta_alt-target["archived_target"])))}
            assert delta["alternate"]<=TOL["target_replay"]
            assert old["evaluator_target_replay"][tag]["observables_match"]
            expected_gate=old["evaluator_target_replay"][tag]["target_replay"]
            assert np.isfinite(expected_gate) and expected_gate<=TOL["target_replay"]
            fmb=arrays(fm,f"work2/bl1_{f}_{r}.npz")
            bl1={"baseline_max":float(np.max(abs(fmb["b_L"]-e["b_BL1"]))),
                 "beta_max":float(np.max(abs(fmb["beta"]-e["bl1_beta"])))}
            raw_check={}
            if raw:
                for cand,arm in zip(("mix","k2only"),ARMS):
                    data=pt(raw,f"jobs/{f}_{r}_{arm}/w80_raw.pt")["raw"].numpy()
                    raw_check[cand]=float(np.max(abs(data[...,4]-(l[f"lev_{cand}_fact"]-l[f"lev_{cand}_alt"]))))
                    assert raw_check[cand]<=TOL["replay_archived"]
                data=pt(raw,f"eval_data/{f}_{r}.pt")
                for k,column in (("o_last",0),("a_fact",1),("y_fact",2)):
                    assert np.array_equal(l[k],data["Q"][...,-1,column].numpy())
                assert np.array_equal(l["A_real"],data["A"].numpy())
            result[f][r]=analysis.per_root(l,e["mu_fact"],e["mu_nodes"],e["b_BL1"],w,True)
            per_job.append(dict(family=f,root=r,canary=canary,gates=g,alt=a_alt,cross_nodes=cr,
                                evaluator_diff=delta,original_alt=raw_check,FMC2_BL1=bl1))
            records[tag]=dict(replay=len(ch["replay_archived"]),alt=len(ch["identity_alt"]),nodes=len(ch["identity_nodes"]))
        if raw: raw.close()
        summary=analysis.summarize(result,True)
        root_max=compare(json_compatible(result),jread(lvl,"analysis/PER_ROOT_METRICS.json"))
        summary_max=compare(json_compatible(summary),jread(lvl,"analysis/ANALYSIS_SUMMARY.json"))
        assert root_max<1e-12 and summary_max<1e-12, (root_max,summary_max)
    return dict(level=source_info,a3=a3_info,FMC2_sha256=sha(paths.fmc2),R41_pt_deserialization=bool(torch),
                official_A3_unchanged=True,job_gate_count=sum(len(j["gates"]) for j in per_job),
                cross_jobs_pass=sum(j["cross_nodes"]["passed"] for j in per_job),jobs=per_job,records=records,
                max_root_result_diff=root_max,max_summary_diff=summary_max,strictly_read_only=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("level","a3","fmc2","out"): p.add_argument(name,type=Path)
    p.add_argument("--r41",type=Path)
    args=p.parse_args()
    jdump(args.out,audit(args))
