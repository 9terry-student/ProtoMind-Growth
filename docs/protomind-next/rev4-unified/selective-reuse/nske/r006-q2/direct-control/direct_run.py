"""Run the minimal boundary-aware DEV contrast on already committed Q2 arrays."""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from q2_dev import (ENVIRONMENTS, HEADS, STEPS, TEST, W_T, configure, digest, direct_support,
                    experience, jwrite, meter, node_levels, npwrite, put_bundle, tensor_digest)
from q2_evaluate import levels_and_variance, score


def runtime(torch):
    return dict(torch=str(torch.__version__), python=platform.python_version(), os=platform.platform(),
                numpy=np.__version__, threads=torch.get_num_threads())


def model_inputs(package, threads=1):
    common = configure(package)
    import torch
    import unified as u
    import eval_r41 as ev

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return common, torch, u, ev


def load_model(torch, u, theta):
    model = u.make(u.R4).eval().requires_grad_(False)
    model.load_state_dict(torch.load(theta, weights_only=True, map_location="cpu"))
    return model


def model_digest(model):
    return {name: tensor_digest(value.numpy()) for name, value in model.state_dict().items()}


def code_identity():
    return {f: digest(HERE / f) for f in ("d_reset.py", "direct_run.py",
                                         "PM_ASTRA_R006_Q2_FULL_CONTRACT_KO.md")}


def prepare_dev(source, theta, torch):
    from stage0a.common import probe_node_grid

    with np.load(source, allow_pickle=False) as raw:
        meta = json.loads(raw["meta"].item())
        if str(torch.__version__) != meta["runtime"]["torch"] or np.__version__ != meta["runtime"]["numpy"]:
            raise ValueError("DEV continuation needs archived primary torch / NumPy; otherwise pair P first")
        if meta["identity"]["theta_sha256"] != digest(theta):
            raise ValueError("DEV theta differs from frozen P")
        alts, W = probe_node_grid(32, 32)
        probes = list(raw["probe_ids"])
        pos = [probes.index(p) for p in TEST]
        np.testing.assert_array_equal(W[list(TEST)], raw["weights"][pos])
        Q = raw["Q"][:, :, pos]
        if np.any(Q[..., -1, 1:] != 0.):
            raise ValueError("DEV query contains unmasked action or outcome")
        return meta, torch.from_numpy(raw["S"]), torch.from_numpy(Q), torch.from_numpy(alts[list(TEST)]), W[list(TEST)]


def dev_job(args, env, torch, u, ev):
    from d_reset import adaptation, current_grid

    family, root = env.split("_")
    source = args.dev / f"{env}.forecast.npz"
    theta = args.theta / f"{family}_theta.pt"
    identity = dict(code=code_identity(), source_sha256=digest(source), theta_sha256=digest(theta),
                    runtime=runtime(torch), env=env)
    path = args.out / f"{env}.D_reset.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if json.loads(z["meta"].item())["identity"] != identity:
                raise ValueError(f"incompatible DEV checkpoint {path}")
            need_shape = (2, len(STEPS), 16, len(TEST), len(HEADS), 32)
            if z["D_reset_levels"].shape != need_shape or not np.isfinite(z["D_reset_levels"]).all():
                raise ValueError(f"invalid DEV checkpoint {path}")
        print(f"{env}: retained", flush=True)
        return

    costs, arrays, lineage = {}, {}, {}
    started = time.process_time(), time.perf_counter()
    with meter(costs, "input_and_model"):
        old, S, Q, nodes, W = prepare_dev(source, theta, torch)
        model = load_model(torch, u, theta)
        state_before = model_digest(model)
    lv = np.empty((2, len(STEPS), 16, len(TEST), len(HEADS), 32))
    grid_lv = np.empty((2, 16, len(TEST), len(HEADS), 32))
    with torch.no_grad():
        for g in (1, 2):
            for ti, T in enumerate(STEPS):
                key = f"G{g + 1}.T{T}"
                x = direct_support(S, g, T)
                lengths = (24,) * g + (T,)
                match = experience(S.numpy(), x.numpy(), family, int(root), g, T)
                assert match == old["lineage"][key]["P_lineage"] == old["lineage"][key]["D_lineage"]
                lineage[key] = match
                with meter(costs, key + ".adapt"):
                    bundle, diag = adaptation(model, x, lengths)
                put_bundle(arrays, key, bundle, diag)
                with meter(costs, key + ".nodes"):
                    lv[g - 1, ti] = node_levels(model, u, ev, bundle, Q[g], nodes)
                if T == 24:
                    with meter(costs, key + ".alternate_K1"):
                        varied, diagnostic = current_grid(model, x, lengths, bundle)
                        for field in ("w_state_sealed", "sigma2_sealed", "dw_c", "db_c"):
                            np.testing.assert_array_equal(bundle.parent.k1[field].numpy(), varied.parent.k1[field].numpy())
                        grid_diag = {**diag, "k1": {k: diagnostic[k] for k in diag["k1"]}}
                        put_bundle(arrays, key + ".current_grid", varied, grid_diag)
                        grid_lv[g - 1] = node_levels(model, u, ev, varied, Q[g], nodes)
    if model_digest(model) != state_before or not np.isfinite(lv).all() or not np.isfinite(grid_lv).all():
        raise ValueError("invalid forecast or changed parameters")
    arrays.update(D_reset_levels=lv, current_grid_levels=grid_lv, weights=W, probes=np.array(TEST))
    meta = dict(identity=identity, optimizer_steps=0, lineage=lineage, costs=costs,
                support_sha256=tensor_digest(S.numpy()), public_query_sha256=tensor_digest(Q.numpy()),
                forecast=dict(cpu_s=time.process_time()-started[0], wall_s=time.perf_counter()-started[1]))
    with meter(costs, "write"):
        npwrite(path, arrays, meta)
    jwrite(args.out / f"{env}.write.json", costs["write"])
    print(f"{env}: D_reset committed", flush=True)


def dev_score(out, dev):
    results = {}
    for env in ENVIRONMENTS:
        source = dev / f"{env}.forecast.npz"
        report = json.loads((dev / f"{env}.evaluation.json").read_text(encoding="utf-8"))
        with np.load(source, allow_pickle=False) as old, np.load(out / f"{env}.D_reset.npz", allow_pickle=False) as z:
            meta = json.loads(z["meta"].item())
            if meta["identity"]["source_sha256"] != report["forecast_sha256"]:
                raise ValueError("DEV target file and reset forecast have different source")
            truth = np.array(report["GL256"])[1:]
            W = z["weights"]
            select = [list(old["probe_ids"]).index(p) for p in z["probes"]]
            before = {arm: old[f"{arm}_levels"][1:][:, :, :, select] for arm in ("P", "R", "D")}
            dreset = z["D_reset_levels"]
            levels = {**before, "D_reset": dreset}
            means = {arm: levels_and_variance(x, W) for arm, x in levels.items()}
            weight = means["P"][1] * W_T[None, :, None, None]
            risk = {arm: score(b, truth, weight) for arm, (b, _) in means.items()}
            mix = lambda arm, gi: risk[arm][gi]["risk"]["Mix"]
            per_g = {}
            for i, g in enumerate((2, 3)):
                gkey = f"G{g}"
                for arm, name in (("P", "P"), ("R", "R"), ("D", "D")):
                    np.testing.assert_allclose(mix(arm, i), report["risks"][name][g-1]["risk"]["Mix"], atol=1e-14, rtol=0)
                alt_lv = z["current_grid_levels"][i:i+1, None]
                alt_mu, _ = levels_and_variance(alt_lv, W)
                primary_T24 = score(means["D_reset"][0][i:i+1, -1:], truth[i:i+1], weight[i:i+1, -1:])[0]
                grid_T24 = score(alt_mu, truth[i:i+1], weight[i:i+1, -1:])[0]
                key = gkey + ".T24"
                orig = f"g{g-1}__t24__D"
                diffs = {stem: float(np.max(np.abs(z[key + "__" + stem] - old[orig + "__" + stem])))
                         for stem in ("out__w_inline", "out__k2_w", "k2_state", "k2_operator")}
                risk_by_T = {arm: [score(b[i:i+1, k:k+1], truth[i:i+1], weight[i:i+1, k:k+1])[0]["risk"]["Mix"]
                                   for k in range(len(STEPS))] for arm, (b, _) in means.items()}
                per_g[gkey] = dict(risk={arm: risk[arm][i]["risk"] for arm in risk}, risk_by_T=risk_by_T,
                    delta_R=mix("R", i)-mix("P", i), delta_concat=mix("D", i)-mix("P", i),
                    delta_reset=mix("D_reset", i)-mix("P", i), reset_minus_concat=mix("D_reset", i)-mix("D", i),
                    reset_vs_concat_node_maxabs=dict(zip(HEADS, np.max(np.abs(dreset[i]-before["D"][i]), axis=(0,1,2,4)).tolist())),
                    reset_vs_P_node_maxabs=dict(zip(HEADS, np.max(np.abs(dreset[i]-before["P"][i]), axis=(0,1,2,4)).tolist())),
                    reset_vs_concat_internal_T24=diffs,
                    grid_node_maxabs_T24=dict(zip(HEADS, np.max(np.abs(alt_lv[0,0]-dreset[i,-1]), axis=(0,1,3)).tolist())),
                    grid_risk_shift_T24={h: grid_T24["risk"][h] - primary_T24["risk"][h] for h in HEADS})
            results[env] = dict(generations=per_g, forecast=meta["forecast"], calls=meta["costs"],
                write=json.loads((out / f"{env}.write.json").read_text()), identity=meta["identity"])
    groups = {family: {} for family in ("W1", "W2", "equal_family")}
    for group, table in groups.items():
        for g in ("G2", "G3"):
            cells = [v["generations"][g] for e, v in results.items() if group == "equal_family" or e.startswith(group)]
            table[g] = {key: dict(mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)), min=min(xs), max=max(xs))
                        for key in ("delta_R", "delta_concat", "delta_reset", "reset_minus_concat")
                        for xs in ([x[key] for x in cells],)}
    jwrite(out / "DEV_COMPARISON.json", dict(environments=results, summary=groups))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--package", required=True, type=Path)
    cli.add_argument("--dev", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--theta", type=Path)
    cli.add_argument("--envs", nargs="+", default=ENVIRONMENTS, choices=ENVIRONMENTS)
    cli.add_argument("--merge", action="store_true")
    args = cli.parse_args()
    if args.merge:
        dev_score(args.out, args.dev)
        return
    if args.theta is None:
        cli.error("--theta is required for forecasting")
    args.out.mkdir(parents=True, exist_ok=True)
    _, torch, u, ev = model_inputs(args.package)
    for env in args.envs:
        dev_job(args, env, torch, u, ev)


if __name__ == "__main__":
    main()
