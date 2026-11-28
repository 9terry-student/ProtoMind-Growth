"""CPU-only, read-only R4-1 replay. G3/T12 uses G1/T24 and G2/T24 parents."""

import argparse
from dataclasses import fields
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

from archive_delta import R41

ROOT = 276008
FAMILY = "W1"
LAW = 0
PROBE = 18
NODE = 5


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def tensors(item):
    return {f.name: getattr(item, f.name) for f in fields(item)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("r41", "r41_source", "level_source", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--solver", choices=("qr", "svd"), default="qr")
    ap.add_argument("--archived-parents", action="store_true")
    args = ap.parse_args()
    with args.r41.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != R41:
            ap.error("wrong observed R4-1 archive")
    with ZipFile(args.r41) as archive:
        members = [name for name in archive.namelist() if name.startswith("source/") and name.endswith(".py")]
        for member in members:
            local = args.r41_source / member.removeprefix("source/")
            if archive.read(member) != local.read_bytes():
                ap.error(f"source mismatch {member}")
    expect = {
        "a3/stage0a/predict.py": "5a36a838db0f334f248d8303133b8256f835cc0d5b2bf2ffc3244d6e234d838e",
        "a3/stage0a/common.py": "c119ac980246b1541ab6a7f13ffe3b67b33405576c3e1bec04ebcbbc987b41e5",
        "r006lvl/levels.py": "0d8a6754ee83eaa5e57f168dc49f019e8496991bc33d5de9079867b444291411",
    }
    for name, sha in expect.items():
        if digest((args.level_source / name).read_bytes()) != sha:
            ap.error(f"source mismatch {name}")
    sys.path[:0] = [str(args.r41_source), str(args.level_source / "a3"), str(args.level_source)]
    import torch
    import unified as u
    import eval_r41 as ev
    from stage0a.common import U, probe_node_grid
    from stage0a.predict import query_parts
    from r006lvl.levels import levels_parts

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    start = time.perf_counter()
    with ZipFile(args.r41) as archive:
        job = f"{FAMILY}_{ROOT}"
        inputs = {}
        for key, member in {
            "bank": f"eval_data/{job}.pt", "checkpoint": f"jobs/{job}_{U}/w80_theta.pt",
        }.items():
            raw = archive.read(member)
            inputs[key] = (digest(raw), torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu"))
        if args.archived_parents:
            raw = archive.read(f"jobs/{job}_{U}/w80_raw.pt")
            inputs["archived_evaluation"] = (
                digest(raw), torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
            )
    d = inputs["bank"][1]
    model = u.make(U).eval()
    model.load_state_dict(inputs["checkpoint"][1])
    nodes, _ = probe_node_grid(d["A"].shape[-1], 32)
    query = d["Q"][2]
    action = torch.from_numpy(nodes[:, NODE]).expand(d["A"].shape[1], -1).contiguous()
    fact = query[:, :, -1, 1]
    checkpoints, parents, outputs = {}, {}, {}
    cur_tag = ""
    solvers = {}
    original = u.qr_solve
    original_qr = torch.linalg.qr

    def selected(x):
        return x.select(-3, LAW).contiguous() if x.ndim >= 3 else x

    def solve(matrix, target):
        step, r = original(matrix, target)
        if args.solver == "svd":
            step = torch.linalg.lstsq(matrix, target[..., None], driver="gelsd").solution[..., 0]
        solvers[cur_tag].append({"type": "solve", "matrix": selected(matrix), "target": target.select(-2, LAW),
                                 "step": step.select(-2, LAW), "r": selected(r)})
        return step, r

    def trace_qr(matrix, *more, **kwargs):
        q, r = original_qr(matrix, *more, **kwargs)
        solvers[cur_tag].append({"type": "qr", "matrix": selected(matrix), "r": selected(r)})
        return q, r

    def adapt(tag, generation, size, parent):
        nonlocal cur_tag
        cur_tag = tag
        solvers[tag] = []
        b, diagnostics = model.adapt(d["S"][generation, :, :size], parent)
        checkpoints[tag] = dict(
            starts=diagnostics["start"], promoted=diagnostics["promoted"],
            scores=diagnostics["model_scores"], seal=diagnostics["k2_virtual_mse"],
            teachers=diagnostics["k2_teacher"], canonical_parent=(
                None if parent is None else u.canonical(parent.k2_w, parent.k2_rms)
            ), posterior=b.log_weights2.exp(), state=b.k2_state, op=b.k2_operator, variance=b.k2_var,
        )
        parents[tag] = tensors(b.parent)
        return b

    def run_query(tag, b):
        effect = query_parts(model, u, ev, b, query, action)
        factual_level = levels_parts(model, u, ev, b, query, fact)
        node_level = levels_parts(model, u, ev, b, query, action)
        outputs[tag] = dict(effect=torch.stack(effect[:3]), factual=torch.stack(factual_level),
                            node=torch.stack(node_level), pi=effect[3])
        oo, aa, yy = query.reshape(-1, query.shape[-2], 3).unbind(-1)
        alt = aa.clone()
        alt[:, -1] = action.flatten()
        bb = ev.repeat(b, query.shape[1])
        component, prefix = [], []
        for i, kind in enumerate(bb.kinds):
            ws, wc = bb.k2_state[:, i], bb.k2_operator[:, i]
            factual_t = model.k2.transition(oo, aa, kind == "null")
            factual_mu = model.k2.emissions(oo, aa, ws, wc)
            ll, prior, _ = u.log_filter(factual_t, u.gaussian(factual_mu, bb.k2_var[:, i, None, None, None],
                                                             yy[..., None, None]))
            alt_t = model.k2.transition(oo, alt, kind == "null")
            alt_mu = model.k2.emissions(oo, alt, ws, wc)
            prev = prior[:, -1, :, None]
            component.append(((prev + factual_t[:, -1]).exp() * factual_mu[:, -1] -
                              (prev + alt_t[:, -1]).exp() * alt_mu[:, -1]).sum((-2, -1)))
            prefix.append(ll[:, :-1].sum(-1))
        j = LAW * query.shape[1] + PROBE
        outputs[tag]["k2_component"] = torch.stack(component, -1)[j]
        outputs[tag]["k2_query_posterior"] = (bb.log_weights[:, 1:] + torch.stack(prefix, -1)).softmax(-1)[j]

    u.qr_solve = solve
    torch.linalg.qr = trace_qr
    b1 = adapt("G1T24", 0, 24, None)
    b2 = adapt("G2T24", 1, 24, b1.parent)
    b3 = adapt("G3T12", 2, 12, b2.parent)
    run_query("native", b3)
    archive_diffs = {}
    if args.archived_parents:
        evidence = inputs["archived_evaluation"][1]
        key = lambda g, t: next(x for x in evidence["gates"] if (x["g"], x["T"]) == (g, t))
        archive_g2 = u.Parents(**key(2, 24)["parent"])
        archive_g3 = u.Parents(**key(3, 12)["parent"])
        b2_ap = adapt("G2T24_archived_parent", 1, 24, archive_g2)
        native = b2.parent
        for tag, parent in (
            ("recomputed_g2_from_archived_g1", b2_ap.parent),
            ("archived_parent", archive_g3),
            ("archived_K1_parent", u.Parents(archive_g3.k1, native.k2_w, native.k2_rms)),
            ("archived_K2_parent", u.Parents(native.k1, archive_g3.k2_w, archive_g3.k2_rms)),
        ):
            run_query(tag, adapt("G3T12_" + tag, 2, 12, parent))
        for tag, source, child in (("G1T24", archive_g2, b1.parent),
                                   ("G2T24", archive_g3, native),
                                   ("G2T24_archived_parent", archive_g3, b2_ap.parent)):
            canon_diff = u.canonical(source.k2_w, source.k2_rms) - u.canonical(child.k2_w, child.k2_rms)
            archive_diffs[tag] = dict(k2_parent_diff_law0=(source.k2_w-child.k2_w)[LAW].abs().max().item(),
                                      canonical_diff_law0=canon_diff[LAW].abs().max().item(),
                                      canonical_diff_all=canon_diff.abs().max().item())
        original_canonical = u.canonical
        c_old = original_canonical(archive_g3.k2_w, archive_g3.k2_rms)
        c_new = original_canonical(native.k2_w, native.k2_rms)
        changed = (c_old[LAW] != c_new[LAW]).nonzero().flatten()
        indices = changed.tolist()
        archive_diffs["canonical_law0_values"] = [
            dict(index=i, archive=c_old[LAW, i].item(), native=c_new[LAW, i].item()) for i in indices
        ]
        for i in indices:
            injected = c_new.clone()
            injected[LAW, i] = c_old[LAW, i]
            u.canonical = lambda w, rms: injected
            tag = f"archived_canonical_coef_{i}"
            run_query(tag, adapt("G3T12_" + tag, 2, 12, native))
        u.canonical = original_canonical
    if args.reference is not None:
        ref = torch.load(args.reference, weights_only=True, map_location="cpu")
        same_parent = u.Parents(**ref["parents"]["G2T24"])
        b3_common_parent = adapt("G3T12_common_parent", 2, 12, same_parent)
        run_query("common_parent", b3_common_parent)
        b = dict(ref["final_bundle"])
        b["parent"] = u.Parents(**b["parent"])
        run_query("common_bundle", u.Bundle(**b))
        cur_tag = "G3T12_fixed_design"
        solvers[cur_tag] = []
        fixed = []
        for record in ref["solvers"]["G3T12"]:
            design = record["matrix"]
            r = original_qr(design, mode="reduced")[1]
            reference_diag = record["r"].diagonal(dim1=-2, dim2=-1).abs()
            diag = r.diagonal(dim1=-2, dim2=-1).abs()
            item = dict(laplace_logdet_diff=(diag.log().sum(-1) - reference_diag.log().sum(-1)).abs().max().item())
            if record["type"] == "solve":
                result, _ = original(design, record["target"])
                independent = torch.linalg.lstsq(design, record["target"][..., None], driver="gelsd").solution[..., 0]
                item.update(step_diff=(result-record["step"]).abs().max().item(),
                            qr_svd_diff=(result-independent).abs().max().item())
            item["condition_max"] = torch.linalg.cond(design).max().item()
            fixed.append(item)
    else:
        fixed = []
    torch.linalg.qr = original_qr
    u.qr_solve = original
    bundle = tensors(b3)
    bundle["parent"] = tensors(b3.parent)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(dict(parents=parents, checkpoints=checkpoints, solvers=solvers, final_bundle=bundle, outputs=outputs),
               args.out / "trace.pt")
    report = dict(torch=torch.__version__, python=sys.version.split()[0], numpy=np.__version__,
                  torch_config=torch.__config__.show(), solver=args.solver, seconds=time.perf_counter()-start,
                  member_hashes={key: v[0] for key, v in inputs.items()}, fixed_design=fixed,
                  archive_parent_diffs=archive_diffs, cell={})
    for tag, out in outputs.items():
        d = out["effect"][:, LAW, PROBE]
        lev = out["factual"][:, LAW, PROBE] - out["node"][:, LAW, PROBE]
        report["cell"][tag] = dict(effect=d.tolist(), difference_from_levels=(lev-d).tolist(),
                                    max_within_same_node=float((out["factual"]-out["node"]-out["effect"]).abs().max()),
                                    k2_component=out["k2_component"].tolist(),
                                    k2_query_posterior=out["k2_query_posterior"].tolist())
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["cell"]))


if __name__ == "__main__":
    main()
