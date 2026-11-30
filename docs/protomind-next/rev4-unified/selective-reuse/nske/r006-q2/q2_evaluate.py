"""Offline evaluator and NSKE diagnostic, run on committed Q2 forecasts."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from q2_dev import (ARMS, CHECKS, HEADS, MODEL_ROOT, STEPS, TEST, UPDATE, W_T, TOL,
                    archive_names, digest, jwrite, meter)


def levels_and_variance(nodes, weights):
    mean = np.einsum("gtlphk,pk->gtlph", nodes, weights)
    var = np.einsum("gtlphk,pk->gtlph", (nodes - mean[..., None]) ** 2, weights)
    return mean, var.mean(axis=-1)


def score(b, truth, omega):
    error = (b - truth[:, None, :, :, None]) ** 2
    num = np.einsum("gtlph,gtlp->gh", error, omega)
    den = omega.sum(axis=(1, 2, 3))
    if not np.all(den > 0):
        raise ValueError("nonpositive environment risk weights")
    return [dict(G=g + 1, den=float(den[g]), num=dict(zip(HEADS, num[g].tolist())),
                 risk=dict(zip(HEADS, (num[g] / den[g]).tolist()))) for g in range(len(den))]


def evaluate_truth(f, root, Q):
    import srpd_common
    from srpd_evaluator import m_gl256

    rebuild = srpd_common.frozen_reconstruct_mu()
    result = np.empty((3, 16, len(TEST)))
    prefix_diff = 0.
    for g in range(3):
        for i in range(16):
            j = 900000 + i
            _, prefixes = rebuild.regen_prefixes(f, root, g, j, P=1 + max(TEST))
            for ti, p in enumerate(TEST):
                obs, act, *_ = prefixes[p]
                q = Q[g, i, len(UPDATE) + ti]
                prefix_diff = max(prefix_diff, float(np.max(np.abs(q[:, 0] - obs))),
                                  float(np.max(np.abs(q[:4, 1] - act))),
                                  float(np.max(np.abs(q[:4, 2] - obs[1:]))))
                result[g, i, ti] = m_gl256(f, root, g, j, p)
    if prefix_diff > TOL:
        raise ValueError("archived public query does not bind to the frozen oracle prefix")
    return result, prefix_diff


def selector_diagnostic(z, means, omega, factual):
    from nske3_1 import episode_rows, evaluate_rows
    from stage0a.common import probe_node_grid

    alt, _ = probe_node_grid(32, 32)
    control = z["R_levels"]
    result = {}
    for arm in ("P", "C"):
        result[arm] = []
        for g in range(1, 3):
            rows = []
            for lane in range(16):
                for pi, probe in enumerate(UPDATE):
                    views = []
                    for ti in range(len(STEPS)):
                        r = means["R"][g, ti, lane, pi, 0]
                        a = means[arm][g, ti, lane, pi, 0]
                        views.append(dict(levels={"Mix_parent": a, "Mix_R": r},
                                          nodes=alt[probe], F=control[g, ti, lane, pi, 0] - r))
                    A, Y = factual[g, lane, pi]
                    rows.append(episode_rows(float(Y), float(A), "OOD" if probe % 2 else "IN", views,
                                            omega[g, :, lane, pi], "Mix_R", ["Mix_parent"], pooled=True))
            out = evaluate_rows(rows, "Mix_R", ["Mix_parent"])
            result[arm].append(dict(G=g + 1, n=out["n"], decision=out["decision"],
                                    relative=out["candidates"]["Mix_parent"]["relative"]))
    return result


def diagnostics(z):
    result = {}
    P = z["P_levels"]
    for g in range(3):
        per_arm = {}
        for arm in ARMS[1:]:
            delta = np.max(np.abs(z[f"{arm}_levels"][g] - P[g]), axis=(0, 1, 2, 4))
            d = dict(node_maxabs=dict(zip(HEADS, delta.tolist())))
            if g:
                if arm in ("Xsame", "Xcross", "C"):
                    for branch in ("K1", "K2"):
                        key = f"g{g}__{{}}__{branch}_content"
                        diff = np.abs(z[key.format(arm)] - z[key.format("P")]).reshape(16, -1).max(1)
                        d[branch + "_content"] = dict(maxabs=float(diff.max()), changed_lanes=int((diff > TOL).sum()))
                q = f"g{g}__t24__{{}}__"
                ref, alt = q.format("P"), q.format(arm)
                d.update(K1_child_w_inline_maxabs=float(np.max(np.abs(z[ref + "out__w_inline"] - z[alt + "out__w_inline"]))),
                         K2_child_w_maxabs=float(np.max(np.abs(z[ref + "out__k2_w"] - z[alt + "out__k2_w"]))),
                         K2_active_lanes=int(np.isfinite(z[alt + "model_scores"][:, 3:]).any(1).sum()),
                         K2_promoted_parent_kind=int((z[alt + "promoted"] >= 3).sum()))
            per_arm[arm] = d
        if g:
            for check in CHECKS:
                diff = np.abs(z[f"{check}_levels"][g - 1] - P[g, -1]).max(axis=(0, 1, 3))
                per_arm[check] = dict(node_maxabs=dict(zip(HEADS, diff.tolist())))
            per_arm["P"] = dict(K2_active_lanes=int(np.isfinite(z[f"g{g}__t24__P__model_scores"][:, 3:]).any(1).sum()),
                                K2_promoted_parent_kind=int((z[f"g{g}__t24__P__promoted"] >= 3).sum()))
            for branch in ("k1", "k2"):
                audit = f"g{g}__C__{branch}_"
                good = z[audit + "valid"] & ~z[audit + "degenerate"]
                cos = z[audit + "cos2"]
                per_arm["C"][branch + "_corruption"] = dict(valid_nondegenerate=int(good.sum()),
                    degenerate=int(z[audit + "degenerate"].sum()), fallback=int((~z[audit + "valid"]).sum()),
                    cosine_sq_max=float(np.max(cos[good])) if np.any(good) else None,
                    function_rms_error_max=float(z[audit + "orth_rms_diff"].max()))
        result[f"G{g + 1}"] = per_arm
    return result


def contrasts(risks):
    out = {}
    for p in risks["P"]:
        g = p["G"] - 1
        out[f"G{g + 1}"] = {arm + "-P": risks[arm][g]["risk"]["Mix"] - p["risk"]["Mix"]
                              for arm in risks if arm != "P"}
        if "C" in risks:
            out[f"G{g + 1}"]["C-R"] = risks["C"][g]["risk"]["Mix"] - risks["R"][g]["risk"]["Mix"]
    return out


def compare(reference, P, mask, truth, W, omega, family, root):
    stem = f"{family}_m{MODEL_ROOT}_e{root}"
    path = reference / stem / f"lev_{stem}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as old:
        archived = np.stack([old[f"lev_{h.lower()}_nodes"][:, :, :, list(UPDATE + TEST)] for h in HEADS], axis=-2)
    old_mean, _ = levels_and_variance(archived, W)
    now_mean, _ = levels_and_variance(P, W)
    risks = [score(b[:, :, :, mask], truth, omega[:, :, :, mask]) for b in (old_mean, now_mean)]
    maxabs = np.abs(archived - P).max(axis=(1, 2, 3, 5))
    return dict(file_sha256=digest(path), reference="archived TAU CROSS DEV", node_maxabs=maxabs.tolist(),
                risk_delta=[cur["risk"]["Mix"] - old["risk"]["Mix"] for old, cur in zip(*risks)])


def evaluate(args):
    calls = {}
    all_results = []
    required = [args.out / f"{env}.forecast.npz" for env in args.envs]
    if not all(p.is_file() for p in required):
        raise ValueError("complete the requested forecasts before opening evaluator inputs")
    for env, path in zip(args.envs, required):
        f, r = env.split("_")
        root = int(r)
        result_path = args.out / f"{env}.evaluation.json"
        source_sha = digest(path)
        if result_path.exists():
            cached = json.loads(result_path.read_text())
            if cached["forecast_sha256"] != source_sha or cached["evaluator_sha256"] != digest(__file__):
                raise ValueError("cached evaluator result identity differs")
            all_results.append(cached)
            continue
        calls = {}
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["meta"].item())
            arms = ARMS if meta["identity"]["profile"] == "full" else ("P",)
            ws = z["weights"]
            with meter(calls, "load_and_aggregate"):
                masked = z["Q"]
                nodes = {arm: z[f"{arm}_levels"] for arm in arms}
                averaged = {arm: levels_and_variance(nodes[arm], ws) for arm in arms}
                common_w = averaged["P"][1] * W_T[None, :, None, None]
                means = {arm: averaged[arm][0] for arm in arms}
            with meter(calls, "GL256"):
                truth, regenerated_diff = evaluate_truth(f, root, masked)
            ix = slice(len(UPDATE), None)
            risks = {arm: score(means[arm][:, :, :, ix], truth, common_w[:, :, :, ix]) for arm in arms}
            signed = {}
            for g in range(3):
                sign = z["signs"][:, max(0, g - 1)]
                signed[f"G{g + 1}"] = {str(k): {arm: score(
                     means[arm][g:g + 1, :, sign == k, ix], truth[g:g + 1, sign == k],
                     common_w[g:g + 1, :, sign == k, ix])[0]["risk"]["Mix"] for arm in arms} for k in (-1, 1)}
            steps = {str(T): {arm: [row["risk"]["Mix"] for row in score(means[arm][:, i:i + 1, :, ix],
                     truth, common_w[:, i:i + 1, :, ix])] for arm in arms} for i, T in enumerate(STEPS)}
            result = dict(env=env, forecast_sha256=source_sha, evaluator_sha256=digest(__file__),
                          GL256=truth.tolist(), max_regenerated_prefix_abs=regenerated_diff,
                          risks=risks, contrast=contrasts(risks), risk_by_source_sign=signed,
                          risk_by_T=steps, fact_access="UPDATE only for selector")
            if len(arms) > 1:
                with meter(calls, "NSKE_UPDATE_and_internal_audit"):
                    import torch

                    with ZipFile(args.archive) as archive:
                        data = torch.load(io.BytesIO(archive.read(archive_names(f, root)[0])),
                                          weights_only=True, map_location="cpu")
                    update_facts = data["Q"][:, :, list(UPDATE), -1, 1:].numpy()
                    result["selector"] = selector_diagnostic(z, means, common_w, update_facts)
                    result["internals"] = diagnostics(z)
            if args.reference:
                with meter(calls, "paired_archive_audit"):
                    result["archived_P"] = compare(args.reference, nodes["P"], ix, truth, ws, common_w, f, root)
        result["cost"] = calls
        jwrite(result_path, result)
        all_results.append(result)
        print(f"{env} evaluated", flush=True)
    jwrite(args.out / "summary.json", summarize(all_results))


def summarize(records):
    tables = {}
    for family in ("W1", "W2", "equal_family"):
        tables[family] = grouped = {}
        for g in ("G1", "G2", "G3"):
            grouped[g] = {}
            names = sorted({d for r in records for d in r["contrast"][g]})
            for name in names:
                pairs = [(r["env"], r["contrast"][g][name]) for r in records
                         if name in r["contrast"][g] and (family == "equal_family" or r["env"].startswith(family))]
                if not pairs:
                    continue
                values = np.array([v for _, v in pairs])
                families = {e.split("_")[0] for e, _ in pairs}
                group_means = [np.mean([v for e, v in pairs if e.startswith(f)]) for f in sorted(families)]
                grouped[g][name] = dict(n_env=len(values), mean=float(np.mean(group_means)),
                    min=float(values.min()), max=float(values.max()),
                    sd=float(values.std(ddof=1)) if len(values) > 1 else None, environments=dict(pairs))
    return dict(environment_count=len(records), descriptive_only=True, tables=tables)
