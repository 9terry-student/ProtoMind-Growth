"""Export score/CI evidence from the completed A3 archive without running the model or judge."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from stage0a import score as SC
from stage0a.analyze import TIE, per_root
from stage0a.common import BOOT_N, BOOT_SEED, FAMILIES, K_NODES, ROOTS, SPLITS, STEPS, W_AUC, jdump, probe_node_grid, sha_file
from stage0a.integrity import CANDS, identities, identity, read_json, read_worker


def verify_zip(run):
    raw = run / "R006_STAGE0A_A3_RESULTS.zip"
    manifest = run / "RESULTS_MANIFEST.json"
    expected = read_json(manifest)
    with ZipFile(raw) as archive:
        names = archive.namelist()
        assert len(names) == len(expected) + 1 and set(names) == {*expected, manifest.name}
        assert archive.read(manifest.name) == manifest.read_bytes()
        for member, metadata in expected.items():
            assert archive.getinfo(member).file_size == metadata["bytes"]
            with archive.open(member) as file:
                assert hashlib.file_digest(file, "sha256").hexdigest() == metadata["sha256"], member
            assert (run / member).stat().st_size == metadata["bytes"]
            assert sha_file(run / member) == metadata["sha256"], member
    return dict(sha256=sha_file(raw), bytes=raw.stat().st_size, manifest_sha256=sha_file(manifest),
                members=len(expected), archive_name=raw.name)


def row_metrics(pred, tgt, name, wn):
    y, b = pred["y_fact"][:, None], pred["o_last"][:, None]
    if name == "zero":
        dn, dr = np.zeros_like(pred["mix_n"]), np.zeros_like(pred["mix_r"])
    else:
        dn, dr = pred[name + "_n"], pred[name + "_r"]
    tr, tn = tgt["delta_real"][:, None], tgt["delta_nodes"][:, None]
    return (SC.score_rb(dn, wn, y, b), SC.score_rb(dn, wn, y, 0.0 * b), SC.score_ghost(dr, y, b),
            (dr - tr) ** 2, np.einsum("gtlpk,pk->gtlp", (dn - tn) ** 2, wn),
            np.broadcast_to(tr ** 2, dr.shape), np.broadcast_to(np.einsum("gtlpk,pk->gtlp", tn ** 2, wn), dr.shape))


def export(run, output, launcher_exit):
    output.mkdir()
    raw = verify_zip(run)
    status = read_json(run / "STAGE0A_STATUS.json")
    jdump(output / "run_archive.json", dict(status=status, launcher_exit=launcher_exit, **raw))
    if not status["full_scientific_verdict"]:
        return
    verdict_path = run / "STAGE0A_VERDICT.json"
    verdict = read_json(verdict_path)
    assert launcher_exit == 0 and status["status"] == verdict["status"]
    assert status["verdict_sha256"] == sha_file(verdict_path)
    criteria = verdict["criteria"]
    meta = verdict["meta"]
    canary_hashes = read_json(run / "canary_meta.json")["artifact_hashes"]
    assert len(canary_hashes) == 8 and all(meta["artifact_hashes"][k] == v for k, v in canary_hashes.items())
    scores, auc_by_law = {}, {}
    metrics = ("S_rb", "S_rb_b0zero", "S_gh", "E1", "E2", "Z1", "Z2")
    job_rows = []
    for f, r, k in identities("full"):
        data, sidecar = [], []
        for kind in ("pred", "tgt"):
            name = f"{kind}_{f}_{r}_K{k}"
            ident = identity(kind, f, r, k, meta["run_context_sha256"])
            arrays, info, _ = read_worker(run / kind, ident, meta["artifact_hashes"][name])
            data.append(arrays)
            sidecar.append(info)
        root_key = f"{f}_{r}_K{k}"
        pred, tgt = data
        _, wn = probe_node_grid(pred["y_fact"].shape[-1], k)
        scores[root_key] = np.stack([np.stack(row_metrics(pred, tgt, candidate, wn)) for candidate in CANDS])
        group = per_root(pred, tgt)
        auc_by_law[root_key] = np.stack([[[group[c][m][split] for split in SPLITS] for m in metrics] for c in CANDS])
        assert np.isfinite(scores[root_key]).all() and np.isfinite(auc_by_law[root_key]).all()
        for c, values in enumerate(scores[root_key]):
            for m, rows in enumerate(values):
                for s, probes in enumerate(SPLITS.values()):
                    reduced = np.einsum("t,gtl->gl", W_AUC, rows[..., probes].mean(-1))
                    assert np.array_equal(reduced, auc_by_law[root_key][c, m, s]), (root_key, c, m, s)
        job_rows.append(dict(family=f, root=r, K=k, replay_rows=len(sidecar[0]["replay"]),
                             mix_replay=max(x["mix_vs_archived"] for x in sidecar[0]["replay"]),
                             k2only_replay=max(x["k2only_vs_archived"] for x in sidecar[0]["replay"]),
                             target_replay=sidecar[1]["replay_max_abs"]))
    np.savez_compressed(output / "SCORE_PER_PROBE_AND_LAW_AUC.npz",
                        **{f"probe_{k}": v for k, v in scores.items()}, **{f"auc_{k}": v for k, v in auc_by_law.items()})

    def law(f, c, m):
        return np.stack([auc_by_law[f"{f}_{r}_K{K_NODES}"][CANDS.index(c), metrics.index(m), 0] for r in ROOTS])

    def val(f, c, m):
        return law(f, c, m).mean(-1)

    ix = np.random.Generator(np.random.PCG64(BOOT_SEED)).integers(0, len(ROOTS), size=(BOOT_N, len(ROOTS)))
    boot_means, boot_root_values, boot_labels, boot_ci90 = [], [], [], []

    def record(labels, values, official):
        boot = np.asarray(values)[ix].mean(1)
        a = (1 - 0.90) / 2
        ci = np.quantile(boot, [a, 1 - a])
        assert ci.tolist() == official["ci90"], labels
        boot_labels.append(labels)
        boot_means.append(boot)
        boot_root_values.append(values)
        boot_ci90.append(ci)

    a_cells = criteria["P3a_primary_calibration_W2_mix_minus_k2"]["cells"]
    b_cells = criteria["P3b_global_calibration"]["cells"]
    x = {m: val("W2", "mix", m) - val("W2", "k2", m) for m in ("S_rb", "E1", "E2")}
    for g, official in enumerate(a_cells):
        record(f"P3a/W2/mix-k2/G{g+1}", x["S_rb"][:, g] - x["E2"][:, g], official)
    for cell in b_cells:
        f, c, g = cell["family"], cell["cand"], cell["G"]
        values = val(f, c, "S_rb") - (val(f, c, "E2") - val(f, c, "Z2"))
        record(f"P3b/{f}/{c}/G{g}", values[:, g - 1], cell)
    np.savez_compressed(output / "P3_BOOTSTRAP_DRAWS.npz", roots=np.asarray(ROOTS), indices=ix,
                        labels=np.asarray(boot_labels), draws=np.stack(boot_means),
                        root_values=np.stack(boot_root_values), ci90=np.stack(boot_ci90))

    p4 = (np.sign(x["S_rb"]) == np.sign(x["E1"])) & (x["S_rb"] != 0) & (np.abs(x["E1"]) > TIE)
    ratios = np.stack([c["per_root"] for c in criteria["P5_power"]["cells"]], axis=1)
    ses = np.stack([c["se"] for c in criteria["P5_power"]["cells"]], axis=1)
    root_rows = [dict(root=r, W2_dS=x["S_rb"][i].tolist(), W2_dE1=x["E1"][i].tolist(),
                      W2_dE2=x["E2"][i].tolist(), P3a_residual=(x["S_rb"][i]-x["E2"][i]).tolist(),
                      P4_match=p4[i].tolist(), P5_ratio_G2_G3=ratios[i].tolist(),
                      P5_SE_law_G2_G3=ses[i].tolist())
                 for i, r in enumerate(ROOTS)]
    margins = np.asarray([c["margin"] for c in a_cells+b_cells])
    boot_summary = [dict(label=lab, root_residuals=rs.tolist(), ci90=ci.tolist(), margin=float(margin),
                        passed=official["passed"])
                    for lab, rs, ci, margin, official in zip(boot_labels, boot_root_values, boot_ci90, margins, a_cells+b_cells)]
    jdump(output / "ROOT_RESULTS.json", dict(roots=list(ROOTS), p1_jobs=job_rows, W2_primary=root_rows,
                                           P3=boot_summary, bootstrap_exact_ci_match=True))
    jdump(output / "SCORE_SCHEMA.json", dict(candidate_order=list(CANDS), metric_order=list(metrics),
       split_order=list(SPLITS), G=[1, 2, 3], T=list(STEPS), law_positions=list(range(16)),
       probe_positions=list(range(32)), probe_axes=["candidate", "metric", "G", "T", "law", "probe"],
       auc_axes=["candidate", "metric", "split", "G", "law"], bootstrap_seed=BOOT_SEED,
       bootstrap_n=BOOT_N, bootstrap_draws_axes=["cell", "sample"], bootstrap_indices_axes=["sample", "root_draw"],
       derivation="Read-only archival projection of frozen A3 arrays; no model, rerun or alternate verdict."))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("launcher_exit", type=int)
    args = parser.parse_args()
    export(args.run, args.output, args.launcher_exit)


if __name__ == "__main__":
    main()
