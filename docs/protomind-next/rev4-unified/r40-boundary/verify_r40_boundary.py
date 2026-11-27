"""Audit authentic R4-0 archives and replay the boundary. Evaluation only."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import torch


AUDIT_HASH = "f31c82284046cc49608310fac60267659a724c08a12ea4aafd7024b06779c806"
RAW_HASH = "c7d143311d33c69ed0b136afb3d597202f9989f0b4e3238ae52a596493854c38"
BASE_HASH = "2715106696d77f25246e8e01e6225c45a8612ffc7382962fa1da8835dd2782a4"
MODEL_HASH = "417ee1b47ffe167ef9c39be76b5835b76055fa896beca606f7bc038418ce0cc3"
FAMILIES = ("W1", "W2", "W_NULL")
ROOTS = (270001, 270002)
STEPS = (4, 8, 12, 16, 24)
SCALES = (-2.5, .125, 4., -7.)
LIMIT = 1e-12
UNIFIED_ARM = "Rev4_LCEBOF"
ARMS = tuple(UNIFIED_ARM + suffix for suffix in ("", "_Blocked", "_K1Only", "_K2Only", "_OpenLoop", "_NoSmooth"))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(z):
    p = "R40_ARCHIVE_MANIFEST.json"
    entries = json.loads(z.read(p))["files"]
    assert {r["path"] for r in entries} == set(z.namelist()) - {p}
    assert len(entries) == len(z.namelist()) - 1
    for r in entries:
        b = z.read(r["path"])
        assert len(b) == r["bytes"] and digest(b) == r["sha256"], r["path"]
    return len(entries)


def tensor(z, path):
    return torch.load(io.BytesIO(z.read(path)), weights_only=True, map_location="cpu")


def eq(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(eq(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    return a == b


def metrics(x):
    y, fork, po, al, pred, logp, _ = x.unbind(-1)
    observed = (pred-y).square().mean(-1)
    realized = (pred-fork).square().mean(-1)
    floor = (po+al).mean(-1)
    return torch.stack((observed, y.square().mean(-1), -logp.mean(-1),
                        ((y*pred)>0).double().mean(-1), realized, floor, realized-floor), -1)


def verify_group(group):
    raw = group["raw"]
    assert raw.isfinite().all()
    scores = [(raw, group["metrics"])]
    scores += [(raw[..., j::2, :], group["metrics_split"][split])
               for j, split in enumerate(("In-Support", "OOD"))]
    for inputs, stored in scores:
        assert torch.equal(metrics(inputs), stored)
    return sum(s.numel() for _, s in scores)


def inspect_archive(z, audit_zip):
    jobs, totals, gauge_rows, aux_auc = [], {}, [], []
    parity, batch_hashes = {}, {}
    counts = dict(metric_elements=0, factual=0, privileged=0, job_file_hashes=0)
    zeros = ("restore", "isolated", "erased", "future_effect", "future_weights", "null_effect", "null_history")
    for f, r in itertools.product(FAMILIES, ROOTS):
        d_path = f"smoke/eval_data/{f}_{r}.pt"
        d = tensor(z, d_path)
        assert d["Q"].shape == (3,16,32,5,3)
        totals[f"{f}_{r}"] = float(d["PF"].square().mean().sqrt())
        assert totals[f"{f}_{r}"] < 1e-6
        for arm in ARMS:
            start = f"smoke/jobs/{f}_{r}_{arm}/"
            record = json.loads(z.read(start+"complete.json"))
            ck = tensor(z, start+"checkpoint.pt")
            assert record["resume_exact"] and record["transitions"] == 1152 and record["privileged_extra"] == 0
            ident = record["identity"]
            assert ident["eval_sha"] == digest(z.read(d_path))
            assert ident["source_sha"] == MODEL_HASH
            assert ident["runner_sha"] == digest(audit_zip.read("smoke_runner.py"))
            assert eq(ck["theta"], tensor(z, start+"w4_theta.pt"))
            logged = tuple(x["data_sha"] for x in record["records"])
            assert batch_hashes.setdefault((f,r),logged) == logged
            for name, sha in record["hashes"].items():
                assert digest(z.read(start+name)) == sha
            counts["job_file_hashes"] += len(record["hashes"])
            counts["factual"] += record["transitions"]
            counts["privileged"] += record["privileged_extra"]
            jobs.append(dict(family=f, root=r, arm=arm, resume_exact=record["resume_exact"]))
            if arm == UNIFIED_ARM:
                ref = ck
            if arm.endswith("_OpenLoop"):
                parity[f"{f}_{r}"] = all(eq(ck[k],ref[k]) for k in ("theta","opt","logs","rng","step"))
            for i in (0,4):
                raw = tensor(z, start+f"w{i}_raw.pt")
                assert torch.equal(raw["raw"][...,:4],d["Y"][:,None].expand(-1,5,-1,-1,-1))
                counts["metric_elements"] += verify_group(raw)
                for item in raw["paths"].values():
                    counts["metric_elements"] += verify_group(item)
                for g in raw["gates"]:
                    assert max(g["zero_effect"],g["zero_logp"]) < LIMIT
                    assert all(g.get(k,0) == 0 for k in zeros)
                    for transform,q in g["gauge"].items():
                        assert max(q["effect"],q["logp"]) < LIMIT
                        assert q["start_same"] and q["promoted_same"]
                    gauge_rows.append(dict(family=f,root=r,**g))
            if arm != UNIFIED_ARM:
                continue
            if f != "W_NULL":
                control = tensor(z, start+"branch_controls_aux.pt")
                for item in control["paths"].values():
                    counts["metric_elements"] += verify_group(item)
            aux = tensor(z, start+"gauge_auc_aux.pt")
            for item in aux.values():
                for group in item.values():
                    counts["metric_elements"] += verify_group(group)
                base = item["Related"]["metrics"][...,0]
                w = base.new_tensor([2,4,4,6,4])[:,None]/20
                for name, a in item.items():
                    if name == "Related":
                        continue
                    auc = float(((base-a["metrics"][...,0])*w).sum(0).abs().max())
                    assert auc < LIMIT
                    aux_auc.append(dict(family=f,root=r,transform=name,abs_max=auc))
    assert len(jobs)==36 and all(parity.values())
    assert sum(len(x["gauge"]) for x in gauge_rows)==360
    assert len(aux_auc)==72
    assert counts == dict(metric_elements=725760, factual=41472, privileged=0, job_file_hashes=180)
    return dict(**counts, jobs=jobs, open_loop_parity=parity, gauge_rows=gauge_rows,
                gauge_auc=aux_auc, evaluation_pf_rms=totals,
                distinct_logged_batches=len({b for bs in batch_hashes.values() for b in bs}))


def prediction(u, m, b, q, a):
    n,p,t,_ = q.shape
    def repeat(v):
        return v.repeat_interleave(p,dim=0)
    parent=b.parent
    prepared=u.Parents({k:repeat(v) for k,v in parent.k1.items()},
                       repeat(parent.k2_w),repeat(parent.k2_rms))
    b=u.Bundle(prepared,repeat(b.k2_state),repeat(b.k2_operator),repeat(b.k2_var),
               repeat(b.log_weights),repeat(b.log_weights2),b.kinds,b.has_k1)
    x=q.reshape(n*p,t,3)
    alt=x[:,:,1].clone()
    alt[:,-1]=a.flatten()
    lp,e,_,_=m.query(b,x,alt)
    return e[:,-1],lp[:,-1]


@torch.no_grad()
def boundary(u,z,audit_zip):
    ex=json.loads(audit_zip.read("extra_audit.json"))["quantization_boundary"]
    w=torch.tensor(ex["w"],dtype=torch.float64)
    rms=torch.tensor(ex["rms"],dtype=torch.float64)
    step=2.**-32
    c1=u.canonical(w,rms)
    c2=u.canonical(-2.5*w,2.5*rms)
    gap=float((c1-c2).abs().max())
    assert gap==step
    expected={(d["family"],d["T"]):d for d in json.loads(audit_zip.read("boundary_effect.json"))}
    out=[]
    for f in FAMILIES:
        m=u.make(u.R4).eval()
        m.load_state_dict(tensor(z,f"canary_{f}_270001/w4.pt")["theta"])
        d=tensor(z,f"smoke/eval_data/{f}_270001.pt")
        S,Q,A=(d[k] for k in ("S","Q","A"))
        k1=m.adapt(S[0])[0].parent.k1
        p=u.Parents(k1,w.expand(len(S[0]),-1).clone(),rms.expand(len(S[0])).clone())
        pp=u.Parents(k1,p.k2_w*-2.5,p.k2_rms*2.5)
        for t in STEPS:
            b,x=m.adapt(S[1,:,:t],p)
            b2,y=m.adapt(S[1,:,:t],pp)
            e,lp=prediction(u,m,b,Q[1],A[1])
            ee,ll=prediction(u,m,b2,Q[1],A[1])
            a=float((e-ee).abs().max())
            bval=float((lp-ll).abs().max())
            old=expected[f,t]
            out.append(dict(family=f,T=t,effect=a,logp=bval,archived_effect=old["effect"],
                            archived_logp=old["logp"],start_same=eq(x["start"],y["start"]),
                            promoted_same=eq(x["promoted"],y["promoted"])))
    assert all(v["start_same"] and v["promoted_same"] for v in out)
    assert max(x["effect"] for x in out) > LIMIT
    assert max(x["logp"] for x in out) > LIMIT
    return dict(w=ex["w"],rms=ex["rms"],canonical_gap=gap,per_fixture=out)


@torch.no_grad()
def natural(u,z):
    scans=[]
    for f,r in itertools.product(FAMILIES, ROOTS):
        s=tensor(z,f"smoke/eval_data/{f}_{r}.pt")["S"]
        for milestone in (0,4):
            m=u.make(u.R4).eval()
            m.load_state_dict(tensor(z,f"smoke/jobs/{f}_{r}_{u.R4}/w{milestone}_theta.pt"))
            p=None
            for source_gen in (1,2):
                p=m.adapt(s[source_gen-1],p)[0].parent
                w,rms=p.k2_w,p.k2_rms
                original=u.canonical(w,rms)
                checks=[]
                v=w/rms[:,None]
                half_margin=(torch.frac((v.abs()*2**32))-.5).abs()*2.**-32
                for mult in SCALES:
                    ww,rr=w*mult,rms*abs(mult)
                    # Orient the signed ratio before measuring division error.
                    v2=(ww/rr[:,None])*(1 if mult>0 else -1)
                    canon=u.canonical(ww,rr)
                    checks.append(dict(scale=mult,changed_coordinates=int((canon!=original).sum()),
                                       max_unrounded_ratio_error=float((v-v2).abs().max()),
                                       max_canonical_gap=float((canon-original).abs().max())))
                scans.append(dict(family=f,root=r,milestone=milestone,source_gen=source_gen,
                                  parent_rows=len(w),zero_rows=int((w==0).all(-1).sum()),
                                  coordinates=w.numel(),min_half_grid_margin=float(half_margin.min()),
                                  transforms=checks))
    return scans


@torch.no_grad()
def replay_archived_maxima(u,z,rows):
    out=[]
    pairs=[(g,tag,x) for g in rows for tag,x in g["gauge"].items()]
    for key in ("effect","logp","zero_logp"):
        if key == "zero_logp":
            g=max(rows,key=lambda g:g[key])
            tag,recorded="zero_parent",g[key]
        else:
            g,tag,values=max(pairs,key=lambda p:p[2][key])
            recorded=values[key]
        f,r,child,T=(g[n] for n in ("family","root","g","T"))
        m=u.make(u.R4).eval()
        m.load_state_dict(tensor(z,f"smoke/jobs/{f}_{r}_{u.R4}/w4_theta.pt"))
        d=tensor(z,f"smoke/eval_data/{f}_{r}.pt")
        s,q,a=(d[n] for n in ("S","Q","A"))
        p=None
        for source in range(child-1):
            p=m.adapt(s[source],p)[0].parent
        if tag=="zero_parent":
            k1=dict(p.k1,w_inline=torch.zeros_like(p.k1["w_inline"]))
            alt=u.Parents(k1,torch.zeros_like(p.k2_w),p.k2_rms)
            p=None
        else:
            scale,rail=tag.split("_")
            k=float(scale)
            k1={**p.k1}
            if rail in ("both","k1"):
                k1.update(w_inline=k*k1["w_inline"],s_rms=abs(k)*k1["s_rms"])
            k2=k if rail in ("both","k2") else 1.
            alt=u.Parents(k1,p.k2_w*k2,p.k2_rms*abs(k2))
        inp=s[child-1,:,:T]
        memo,di=m.adapt(inp,p)
        test,dx=m.adapt(inp,alt)
        b=prediction(u,m,memo,q[child-1],a[child-1])
        c=prediction(u,m,test,q[child-1],a[child-1])
        effect,logp=[float((v-w).abs().max()) for v,w in zip(b,c)]
        decisions=None if tag=="zero_parent" else (
            eq(di["start"],dx["start"]) and eq(di["promoted"],dx["promoted"]))
        out.append(dict(metric=key,family=f,root=r,g=child,T=T,transform=tag,archived=recorded,
                        effect=effect,logp=logp,same_discrete_decisions=decisions,
                        pass_strict=max(effect,logp)<LIMIT))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("raw","audit","out"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    assert file_hash(a.raw)==RAW_HASH and file_hash(a.audit)==AUDIT_HASH
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with ZipFile(a.raw) as raw, ZipFile(a.audit) as audit, tempfile.TemporaryDirectory() as tmp:
        raw_count=manifest(raw)
        audit_count=manifest(audit)
        base=audit.read("inputs/ProtoMind_PM_ASTRA_NEXT_REV31_STAGE_B_IMPL.zip")
        model=audit.read("unified.py")
        assert digest(base)==BASE_HASH and digest(model)==MODEL_HASH
        dest=Path(tmp)
        with ZipFile(io.BytesIO(base)) as b:
            b.extractall(dest)
        (dest/"unified.py").write_bytes(model)
        sys.path.insert(0,tmp)
        import unified
        archived=inspect_archive(raw,audit)
        data=dict(raw_sha256=RAW_HASH,audit_sha256=AUDIT_HASH,model_sha256=MODEL_HASH,
                  torch=str(torch.__version__),raw_entries=raw_count,audit_entries=audit_count,
                  archived=archived,boundary=boundary(unified,raw,audit),
                  archived_maxima_replay=replay_archived_maxima(unified,raw,archived["gauge_rows"]),
                  natural=natural(unified,raw),optimization_steps=0)
    a.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    print("Archive integrity, recorded sample gates and boundary reproduction checked; no training.")


if __name__ == "__main__":
    main()
