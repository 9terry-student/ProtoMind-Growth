"""Observed DEV archive audit. Never generates a world or fits a model."""

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

LEVEL = "93bb4fa87d2ad99c3039e76d35b82d41303a88f5f7cb7df8bd4eaae3d7814c26"
A3 = "90bc49369898ac265dda5b1a3b11a2ff5b9fef796c4dc85b57245ae1e8ea1ed0"
R41 = "0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e"
STEPS = (4, 8, 12, 16, 24)
CANDIDATES = ("mix", "k1", "k2", "k2only")


def read_npz(archive, path):
    with np.load(io.BytesIO(archive.read(path)), allow_pickle=False) as arrays:
        result = dict(arrays)
    if any(a.dtype != np.float64 or not np.isfinite(a).all()
           for key, a in result.items() if key != "identity_sha256"):
        raise ValueError(path)
    return result


def verify(path, expected, count):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(path)
    archive = ZipFile(path)
    manifest = json.loads(archive.read("RESULTS_MANIFEST.json"))
    names = archive.namelist()
    if len(manifest) != count or len(names) != count + 1 or set(names) != set(manifest) | {"RESULTS_MANIFEST.json"}:
        raise ValueError("archive member set")
    for name, expected in manifest.items():
        raw = archive.read(name)
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError(name)
    return archive


def peak(a, b):
    pos = tuple(int(i) for i in np.unravel_index(np.abs(a - b).argmax(), a.shape))
    row = dict(index0=list(pos), G=pos[0] + 1, T=STEPS[pos[1]], law0=pos[2], probe0=pos[3],
               level=float(a[pos]), a3=float(b[pos]), signed=float((a - b)[pos]))
    if len(pos) == 5:
        row["node0"] = pos[4]
    return row


def sensitivity(original, alternate, sr):
    from selector import apply

    base, bins0, accepted0, s0, _ = sr.fit_all(original["x"], original["y"], original["W"].mean(2))
    report0, arrays0 = sr.eval_all(original, base)

    def orders(score):
        fold = np.arange(score.shape[-1]) // 2 % 2
        return np.stack([np.argsort(sr.auc(score)[..., fold == i].mean(-1), axis=2, kind="stable")
                         for i in (0, 1)], axis=2)

    results = {}
    for name, fit_data, eval_data in (
        ("frozen_DEV_state", original, alternate),
        ("refitted_DEV_state", alternate, alternate),
    ):
        x, y, weights = fit_data["x"], fit_data["y"], fit_data["W"].mean(2)
        _, _, _, s1, _ = sr.fit_all(x, y, weights)
        applied = [apply(eval_data["x"][i], state) for i, state in enumerate(s1)]
        changed = {key: np.stack([row[0][key] for row in applied]) for key in base}
        bins1, accepted1 = (np.stack([row[i] for row in applied]) for i in (1, 2))
        report1, arrays1 = sr.eval_all(eval_data, changed)
        differences = {}
        for key in changed:
            a, b = arrays0[key], arrays1[key]
            differences[key] = dict(
                baseline_maxabs=float(np.max(np.abs(changed[key] - base[key]))),
                rank_choice_flips=int(np.count_nonzero(a["choices"] != b["choices"])),
                full_score_order_flips=int(np.count_nonzero(np.any(orders(a["score"]) != orders(b["score"]), axis=3))),
                rank_decisions=int(a["choices"].size),
                evaluator_winner_flips=int(np.count_nonzero(a["truth"] != b["truth"])),
                score_maxabs=float(np.max(np.abs(a["score"] - b["score"]))),
                regret_delta=report1[key]["rank"]["regret"] - report0[key]["rank"]["regret"],
            )
        betas = lambda states: np.array([[s["global_beta"], *[c["beta"] for c in s["cells"]]] for s in states])
        decisions = lambda states: [[(c["forced"], c["accepted"]) for c in s["cells"]] for s in states]
        results[name] = dict(beta_maxabs=float(np.max(np.abs(betas(s0) - betas(s1)))),
                             threshold_maxabs=max(abs(a["threshold"]-b["threshold"]) for a, b in zip(s0, s1)),
                             bin_flips=int(np.count_nonzero(bins0 != bins1)),
                             accepted_view_flips=int(np.count_nonzero(accepted0 != accepted1)),
                             decisions_before=decisions(s0), decisions_after=decisions(s1),
                             decision_views=int(accepted0.size), per_method=differences)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("level", "a3", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--source", type=Path, required=True, help="audited LEVEL package extraction")
    parser.add_argument("--sr", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--replay-dir", type=Path, help="read-only WSL 2.10 levels for exactly five failed jobs")
    args = parser.parse_args()
    sys.path[:0] = [str(args.source), str(args.source / "a3"), str(args.sr)]
    import run_selective_dev as sr

    with verify(args.level, LEVEL, 53) as level, verify(args.a3, A3, 96) as a3:
        orig = sr.collect(level)
        alt = copy.deepcopy(orig)
        hybrid = copy.deepcopy(orig) if args.replay_dir is not None else None
        matched = []
        _, w = sr.probe_node_grid(32)
        rows, identities = [], []
        for r_idx, root in enumerate(sr.ROOTS):
            for f_idx, family in enumerate(sr.FAMILIES):
                l = read_npz(level, f"levels/lev_{family}_{root}.npz")
                a = read_npz(a3, f"pred/pred_{family}_{root}_K32.npz")
                e = read_npz(level, f"analysis/eval_{family}_{root}.npz")
                identity = {k: bool(np.array_equal(l[k], a[k])) for k in
                            ("a_fact", "A_real", "o_last", "y_fact", "alt_nodes")}
                if not all(identity.values()):
                    raise ValueError(identity)
                identities.append(identity)
                delta = e["mu_fact"][..., None] - e["mu_nodes"]
                row = dict(root=int(root), family=family, candidates={})
                for c in CANDIDATES:
                    nodes = l[f"lev_{c}_nodes"]
                    effects = l[f"lev_{c}_fact"][..., None] - nodes
                    an = a[f"{c}_n"]
                    if nodes.shape != (3, 5, 16, 32, 32) or an.shape != nodes.shape:
                        raise ValueError("node shape")
                    item = peak(effects, an)
                    item["action"] = float(l["alt_nodes"][item["probe0"], item["node0"]])
                    item["factual_action"] = float(l["a_fact"][item["G"]-1, item["law0"], item["probe0"]])
                    row["candidates"][c] = dict(nodes=item, realized=peak(l[f"eff_{c}_alt"], a[f"{c}_r"]))
                    if c in sr.CANDS:
                        index = (r_idx, f_idx, sr.CANDS.index(c))
                        g = sr.E(an, w)
                        alt["g"][index] = g
                        alt["W"][index] = sr.E((an - g[..., None])**2, w)
                        alt["e2"][index] = sr.E((an - delta[:, None])**2, w)
                row["pass"] = all(abs(x["nodes"]["signed"]) <= 1e-8 for x in row["candidates"].values())
                row["pi_prefix_maxabs"] = float(np.max(np.abs(l["pi_prefix"] - a["pi_prefix"])))
                if hybrid is not None and not row["pass"]:
                    stem = f"lev_{family}_{root}"
                    path = args.replay_dir / f"{stem}.npz"
                    meta = json.loads(path.with_suffix(".json").read_bytes())
                    if (meta["family"], meta["root"], meta["K"], meta["torch"], meta["optimizer_steps"]) != (
                        family, root, 32, "2.10.0+cpu", 0
                    ) or hashlib.sha256(path.read_bytes()).hexdigest() != meta["npz_sha256"]:
                        raise ValueError(path)
                    with np.load(path, allow_pickle=False) as a_npz:
                        replay = dict(a_npz)
                    if not all(np.array_equal(l[k], replay[k]) for k in identity):
                        raise ValueError("replay factual inputs")
                    match = dict(job=stem, npz_sha256=meta["npz_sha256"], seconds=meta["seconds"], node_match={},
                                 within_run_alt_maxabs=max(row["maxabs"] for row in meta["checks"]["identity_alt"]))
                    for c in CANDIDATES:
                        ns = replay[f"lev_{c}_nodes"]
                        fx = replay[f"lev_{c}_fact"]
                        effect = fx[..., None] - ns
                        err = float(np.max(np.abs(effect - a[f"{c}_n"])))
                        if not np.isfinite(ns).all() or not np.isfinite(fx).all() or err > 1e-8:
                            raise ValueError((stem, c, err))
                        match["node_match"][c] = err
                        if c in sr.CANDS:
                            c_idx = sr.CANDS.index(c)
                            index = (r_idx, f_idx, c_idx)
                            own = sr.E(ns, w)
                            hybrid["x"][r_idx, f_idx, ..., {"k1": 3, "k2": 4, "mix": 5}[c]] = own
                            hybrid["own"][index] = own
                            hybrid["g"][index] = fx - own
                            hybrid["W"][index] = sr.E((ns - own[..., None])**2, w)
                            hybrid["e2"][index] = sr.E((effect - delta[:, None])**2, w)
                    matched.append(match)
                rows.append(row)
    out = dict(level_sha256=LEVEL, a3_sha256=A3, level_members=53, a3_members=96, rows=rows,
               exact_fact_and_grid_jobs=len(identities), pass_count=sum(r["pass"] for r in rows),
               sensitivity=sensitivity(orig, alt, sr))
    if hybrid is not None:
        out["matched_level_replay"] = matched
        out["matched_level_sensitivity"] = sensitivity(orig, hybrid, sr)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
