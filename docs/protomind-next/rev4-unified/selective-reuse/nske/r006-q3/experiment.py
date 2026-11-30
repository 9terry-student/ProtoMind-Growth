"""Q3 archive preparation, sequential observed-data updates, and held-out evaluation."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
Q2 = HERE.parent / "r006-q2"
sys.path.insert(0, str(Q2 / "direct-control"))
from direct_run import load_model, model_digest, model_inputs, runtime
from q2_dev import ENVIRONMENTS, digest, jwrite, meter, npwrite, put_bundle, tensor_digest

from controller import Controller, Observation, PATTERNS, Readout, observe

LANES = np.arange(0, 16, 2)
CASES = ("N", "W", "M", "U_W", "U_M")
MODEL_ROOT = 276001
G = 1  # G2
CAL = 24
WARM = 6
EXTRA = 24
TEST = 24
POOL = WARM + EXTRA
PKEY = ("w_state_sealed", "w_inline", "s_rms", "Sigma_sealed", "sigma2_sealed", "dw_c", "db_c")
BKEY = ("k2_state", "k2_operator", "k2_var", "log_weights", "log_weights2")
NAMESPACE = "PM-ASTRA-R006-Q3-DEV-V1"


def sha_label(*fields):
    return hashlib.sha256("|".join(map(str, (NAMESPACE, *fields))).encode()).digest()


def identifier():
    return {p: digest(HERE / p) for p in ("controller.py", "experiment.py", "PM_ASTRA_R006_Q3_CONTRACT_KO.md")}


def masked(traces):
    q = traces.copy()
    q[..., -1, 1:] = 0.
    return q


def old_state(z, torch, u, lanes):
    key = "g1__t24__P"
    parent = key + "__out__"
    v = lambda field: torch.from_numpy(z[field][lanes])
    prior = u.Parents({field: v(parent + field) for field in PKEY}, v(parent + "k2_w"), v(parent + "k2_rms"))
    fields = [v(key + "__" + name) for name in BKEY]
    return u.Bundle(prior, *fields, u.KINDS[:fields[0].shape[1]], True)


def predict(model, u, ev, bundle, queries, actions):
    import torch
    from r006lvl.levels import levels_parts

    if np.any(queries[..., -1, 1:] != 0.):
        raise ValueError("prediction query must have last row masked")
    shape = actions.shape
    count = shape[0]
    q = torch.from_numpy(np.ascontiguousarray(queries.reshape(count, -1, 5, 3)))
    a = torch.from_numpy(np.ascontiguousarray(actions.reshape(count, -1)))
    with torch.no_grad():
        return levels_parts(model, u, ev, bundle, q, a)[0].numpy().reshape(shape)


def fresh_traces(f, root, env, split, amount):
    from pm_astra_next import worlds

    data = np.empty((len(LANES), 2, amount, 5, 3))
    for lane, slot in enumerate(LANES):
        law = worlds.law(f, root, 900000 + int(slot), 1 if slot < 8 else -1)
        for mode in range(2):
            for episode in range(amount):
                seed = np.frombuffer(sha_label(env, split, lane, mode, episode), dtype="<u4").tolist()
                data[lane, mode, episode] = worlds.episode(f, law, G, seed, T=5, query=False)
    return data


def interventions(env):
    bits = sha_label(env, "intervention")
    target = bits[0] % len(LANES)
    delta = .35 if bits[1] & 1 else -.35
    truth = np.zeros((len(CASES), len(LANES), 2))
    active = np.zeros_like(truth)
    historical = np.zeros_like(truth)
    ideal_model = np.zeros_like(truth)
    truth[1, target, 0] = delta
    active[2, target] = (-delta, delta)
    truth[3:, target] = delta
    historical[4, target] = delta
    ideal_model[4, target] = delta
    return dict(target=target, delta=delta, world=truth, active=active, historical=historical, ideal_model=ideal_model)


def prepare_one(args, env, torch, u, ev, raw):
    family, root = env.split("_")
    source = args.dev / f"{env}.forecast.npz"
    audited = json.loads((args.dev.parent / "Q2_READBACK.json").read_text())["environments"][env]
    theta = args.theta / f"{family}_theta.pt"
    if digest(source) != audited["SHA256"]:
        raise ValueError("prior Q2 state differs from audited source")
    folder = args.out / env
    if any((folder / file).exists() for file in ("history.npz", "world.npz", "queries.npz", "evaluator.npz")):
        raise ValueError(f"prepare expects an unused input directory for {env}")
    costs = {}
    metadata = dict(env=env, family=family, archive=str(args.archive.name), source_sha256=audited["SHA256"],
                    theta_sha256=digest(theta), frozen_model=MODEL_ROOT, support_law_slots=LANES.tolist(),
                    namespace=NAMESPACE, runtime=runtime(torch), code=identifier(), optimizer_steps=0)
    with meter(costs, "archive_and_baseline"):
        member = f"eval_data/{env}.pt"
        source_bytes = raw.read(member)
        metadata.update(calibration_archive_member=member, calibration_archive_member_sha256=hashlib.sha256(source_bytes).hexdigest())
        r41 = torch.load(io.BytesIO(source_bytes), weights_only=True, map_location="cpu")
        cal = r41["Q"][G, LANES, :CAL].numpy()
        model = load_model(torch, u, theta)
        with np.load(source, allow_pickle=False) as z:
            qmeta = json.loads(z["meta"].item())
            if digest(theta) != qmeta["identity"]["theta_sha256"]:
                raise ValueError("theta differs from Q2 P")
            prior = {k: z[k][LANES] for k in z.files if k.startswith(("g1__t24__P__", "g1__P__in__"))}
            S = z["S"][:2, LANES]
            np.testing.assert_array_equal(S, r41["S"][:2, LANES].numpy())
            bundle = old_state(z, torch, u, LANES)
        baseline_cal = predict(model, u, ev, bundle, masked(cal), cal[..., -1, 1])
        residual = cal[..., -1, 2] - baseline_cal
        health, sigma = residual.mean(1), np.maximum(residual.std(1, ddof=1), .025)
    with meter(costs, "Q3_DEV_world"):
        tape = fresh_traces(family, int(root), env, "acquire", POOL)
        test = fresh_traces(family, int(root), env, "test", TEST)
        change = interventions(env)
    with meter(costs, "frozen_forecast"):
        tape_pred = predict(model, u, ev, bundle, masked(tape), tape[..., -1, 1])
        test_mask, test_act = masked(test), test[..., -1, 1]
        test_pred = predict(model, u, ev, bundle, test_mask, test_act)
    with meter(costs, "write_inputs"):
        npwrite(folder / "history.npz", dict(**prior, S=S, calibration=cal, calibration_base=baseline_cal,
                healthy_calibration=health, sigma=sigma), metadata)
        npwrite(folder / "world.npz", dict(tape=tape, tape_base=tape_pred, world_shift=change["world"],
                active_shift=change["active"]), metadata)
        npwrite(folder / "queries.npz", dict(Q=test_mask, action=test_act, base=test_pred), metadata)
        npwrite(folder / "evaluator.npz", dict(Y=test[..., -1, 2] + change["world"][..., None],
                present_world=change["world"], pre_world=change["historical"], old_mode_compensation=change["ideal_model"],
                active_shift=change["active"], target=np.array(change["target"]), delta=np.array(change["delta"])),
                dict(**metadata, cases=CASES, role="EVALUATOR_ONLY"))
    jwrite(folder / "prepare_cost.json", costs)
    print(f"{env}: archived state and Q3-only data prepared", flush=True)


def reset_on_seen(model, u, ev, observations, Q, action, trace_arrays):
    import torch
    from d_reset import adaptation

    by_lane = [[e for e in observations if e.lane == lane] for lane in range(len(LANES))]
    groups = defaultdict(list)
    for lane, items in enumerate(by_lane):
        groups[len(items)].append(lane)
    result = np.empty(action.shape)
    adjusted = np.zeros((len(LANES), 2))
    with torch.no_grad():
        for count, lanes in groups.items():
            samples = np.stack([np.stack([e.trace for e in by_lane[lane]]) for lane in lanes])
            support = torch.from_numpy(samples.reshape(len(lanes), 5 * count, 3))
            state, diag = adaptation(model, support, (5,) * count)
            state_key = "restore_from_new_" + "_".join(map(str, lanes))
            put_bundle(trace_arrays, state_key, state, diag)
            train_base = predict(model, u, ev, state, masked(samples), samples[..., -1, 1])
            out_base = predict(model, u, ev, state, Q[lanes], action[lanes])
            sd = np.maximum((samples[..., -1, 2] - train_base).std(axis=1, ddof=1), .025)
            ctrl = Controller(sd)
            for pos, lane in enumerate(lanes):
                for i, src in enumerate(by_lane[lane]):
                    ctrl.absorb(Observation(pos, src.mode, src.index, src.trace, float(train_base[pos, i])))
            posterior = ctrl.posterior()
            adjusted[lanes] = posterior.correction * posterior.revised
            result[lanes] = out_base + adjusted[lanes, :, None]
    return result, adjusted


def store_posterior(arrays, prefix, posterior):
    for key in ("pattern", "correction", "revised", "change_probability", "between", "within", "entropy"):
        arrays[f"{prefix}__{key}"] = getattr(posterior, key)


def evaluate_prediction(base, p):
    return base + (p.correction * p.revised)[..., None]


def run_one(args, env, torch, u, ev):
    folder = args.out / env
    ids = {p: digest(folder / p) for p in ("history.npz", "world.npz", "queries.npz")}
    identity = dict(inputs=ids, code=identifier(), runtime=runtime(torch))
    output = folder / "forecast.npz"
    if output.exists():
        with np.load(output, allow_pickle=False) as z:
            if json.loads(z["meta"].item())["identity"] != identity:
                raise ValueError(f"input, code or runtime changed for {env}")
            if z["KEEP"].shape != (len(CASES), len(LANES), 2, TEST):
                raise ValueError(f"invalid prior output for {env}")
        print(f"{env}: retained forecast", flush=True)
        return
    costs, arrays, events = {}, {}, {}
    with meter(costs, "load"):
        with np.load(folder / "history.npz", allow_pickle=False) as history:
            meta = json.loads(history["meta"].item())
            mu, sigma = history["healthy_calibration"], history["sigma"]
        with np.load(folder / "world.npz", allow_pickle=False) as world:
            tape, tape_pred, wd, md = (world[p] for p in ("tape", "tape_base", "world_shift", "active_shift"))
        with np.load(folder / "queries.npz", allow_pickle=False) as q:
            Q, action, test_base = q["Q"], q["action"], q["base"]
        theta = args.theta / f"{meta['family']}_theta.pt"
        if meta["theta_sha256"] != digest(theta):
            raise ValueError("changed theta")
        model = load_model(torch, u, theta)
        before = model_digest(model)
    forecasts = defaultdict(list)
    reset_U = None
    for case, name in enumerate(CASES):
        provider = tape.copy()
        provider[..., -1, 2] += wd[case, ..., None]
        deployed = mu[:, None] + md[case]
        readout = Readout(mu, deployed, sigma)
        b0, eval_base = readout.predict(tape_pred), readout.predict(test_base)
        with meter(costs, f"{name}.acquire"):
            seen, events[name], active = observe(provider, b0, sigma, "active", WARM, EXTRA)
            _, events[name + ".round_robin"], passive = observe(provider, b0, sigma, "round_robin", WARM, EXTRA)
        for policy, timeline in (("active", active), ("round_robin", passive)):
            for step, post in timeline.items():
                store_posterior(arrays, f"{name}__{policy}__{step}", post)
            forecasts[policy].append(np.stack([evaluate_prediction(eval_base, timeline[step])
                                               for step in (0, 6, 12, 24)]))
        if name == "U_M":
            if (not np.array_equal(provider, tape_U) or not np.array_equal(b0, b0_U) or
                    events[name] != events["U_W"] or events[name + ".round_robin"] != events["U_W.round_robin"]):
                raise ValueError("U worlds do not have identical observable tapes and trajectories")
            reset, reset_delta = reset_U
        else:
            trace = {}
            with meter(costs, f"{name}.reset_fit_and_forecast"):
                reset, reset_delta = reset_on_seen(model, u, ev, seen, Q, action, trace)
            for key, value in trace.items():
                arrays[f"{name}__{key}"] = value
            if name == "U_W":
                reset_U, tape_U, b0_U = (reset, reset_delta), provider, b0
        forecasts["KEEP"].append(eval_base)
        forecasts["RESET"].append(reset)
        arrays[f"{name}__deployed_calibration"] = deployed
        arrays[f"{name}__updated_calibration"] = deployed + active[EXTRA].correction * active[EXTRA].revised
        arrays[f"{name}__reset_correction"] = reset_delta
        arrays[f"{name}__seen_obs"] = np.stack([ep.trace for ep in seen])
        arrays[f"{name}__seen_id"] = np.array([(ep.lane, ep.mode, ep.index) for ep in seen])
        arrays[f"{name}__seen_pred"] = np.array([ep.prediction for ep in seen])
    if model_digest(model) != before:
        raise ValueError("model weights changed")
    arrays.update({key: np.stack(v) for key, v in forecasts.items()})
    if any(not np.isfinite(arrays[name]).all() for name in forecasts):
        raise ValueError("nonfinite forecasts")
    with meter(costs, "write_forecast"):
        npwrite(output, arrays, dict(env=env, identity=identity, optimizer_steps=0, revision_origin="Q2 G2/T24",
                                    patterns=PATTERNS, acquisitions=events, reset_U_M_source="U_W identical interface"))
    jwrite(folder / "forecast_cost.json", costs)
    print(f"{env}: acquisition, resets and frozen TEST predictions committed", flush=True)


def mse(p, y, where=None):
    loss = (p - y)**2
    return float(np.mean(loss if where is None else loss[where]))


def attribution(pattern):
    # Evaluation mapping for the registered intervention family. The controller has no cause labels.
    if pattern[1] >= .80:
        return "W"
    if pattern[2] >= .80:
        return "M"
    return "DEFER"


def score_one(folder):
    calls = {}
    with meter(calls, "held_out_score"):
        forecast = folder / "forecast.npz"
        evaluator = folder / "evaluator.npz"
        with np.load(forecast, allow_pickle=False) as z, np.load(evaluator, allow_pickle=False) as y:
            target = int(y["target"])
            W, M = (z[f"{c}__seen_obs"][:WARM*len(LANES), -1, 2] - z[f"{c}__seen_pred"][:WARM*len(LANES)]
                    for c in ("W", "M"))
            match = float(np.max(np.abs(W - M)))
            if match > 1e-12:
                raise ValueError("W and M initial innovation envelopes differ")
            for k in ("KEEP", "RESET", "active", "round_robin"):
                np.testing.assert_array_equal(z[k][3], z[k][4])
            outcome = {}
            for ci, name in enumerate(CASES):
                changed = (y["present_world"][ci] - y["active_shift"][ci]) != 0
                untouched = np.ones(len(LANES), dtype=bool)
                if changed.any():
                    untouched[target] = False
                t = y["Y"][ci]
                k = z["KEEP"][ci]
                rows = {}
                for arm, pred in (("KEEP", k), ("RESET", z["RESET"][ci]), ("LOCAL", z["active"][ci, -1]),
                                  ("LOCAL_ROUND_ROBIN", z["round_robin"][ci, -1])):
                    if arm == "RESET":
                        revision = np.ones_like(changed)
                    elif arm == "KEEP":
                        revision = np.zeros_like(changed)
                    else:
                        policy = "active" if arm == "LOCAL" else "round_robin"
                        revision = z[f"{name}__{policy}__24__revised"]
                    stable = ~changed
                    rows[arm] = dict(risk=mse(pred, t), target_risk=mse(pred[target], t[target]),
                                     unchanged_risk=mse(pred, t, untouched), unchanged_pred_maxabs=float(np.max(np.abs(pred[untouched] - k[untouched]))),
                                     stable_mode_revisions=int((revision & stable).sum()), stable_modes=int(stable.sum()),
                                     missed_changed_modes=int((~revision & changed).sum()), changed_modes=int(changed.sum()),
                                     revision=revision.tolist(), delta_keep=mse(k, t)-mse(pred, t))
                policy_scores = {}
                for policy in ("active", "round_robin"):
                    prefix = f"{name}__{policy}"
                    start = z[f"{prefix}__0__pattern"][target]
                    end = z[f"{prefix}__24__pattern"][target]
                    acquired = (json.loads(z["meta"].item())["acquisitions"]
                                [name if policy == "active" else name + ".round_robin"])[WARM*len(LANES):]
                    samp = sum(r["lane"] == target and r["mode"] == 1 for r in acquired)
                    policy_scores[policy] = dict(start_pattern=start.tolist(), end_pattern=end.tolist(),
                        start_entropy=float(z[f"{prefix}__0__entropy"][target]),
                        end_entropy=float(z[f"{prefix}__24__entropy"][target]),
                        evaluator_attribution=attribution(end), target_mode1_exposures=samp,
                        target_risk_curve=[mse(p[target], t[target]) for p in z[policy][ci]],
                        all_risk_curve=[mse(p,t) for p in z[policy][ci]])
                outcome[name] = dict(arms=rows, acquisition=policy_scores)
    return dict(env=folder.name, target_lane=int(LANES[target]), W_M_warm_innovation_maxabs=match,
                forecast_sha256=digest(forecast), evaluator_sha256=digest(evaluator), holdout=outcome,
                prepare=json.loads((folder / "prepare_cost.json").read_text()),
                forecast=json.loads((folder / "forecast_cost.json").read_text()), scoring=calls)


def summarize(records):
    summary = {}
    for label in ("W1", "W2", "all"):
        group = [r for r in records if label == "all" or r["env"].startswith(label)]
        summary[label] = {}
        for case in ("N", "W", "M", "U_W"):
            cells = [r["holdout"][case] for r in group]
            per_arm = {}
            for arm in cells[0]["arms"]:
                rows = [c["arms"][arm] for c in cells]
                per_arm[arm] = dict({k: float(np.mean([r[k] for r in rows]))
                                     for k in ("risk", "target_risk", "unchanged_risk", "delta_keep")},
                                    **{k: sum(r[k] for r in rows) for k in ("stable_mode_revisions", "stable_modes",
                                                                          "missed_changed_modes", "changed_modes")})
            for policy in ("active", "round_robin"):
                attainable = [r["acquisition"][policy] for r in cells]
                per_arm[policy] = dict(labels=[r["evaluator_attribution"] for r in attainable],
                                      entropy_reduction=float(np.mean([r["start_entropy"]-r["end_entropy"] for r in attainable])),
                                      target_mode1_exposures=sum(r["target_mode1_exposures"] for r in attainable))
            summary[label][case] = per_arm
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "forecast", "score"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--package", type=Path)
    cli.add_argument("--dev", type=Path)
    cli.add_argument("--theta", type=Path)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--envs", nargs="+", default=ENVIRONMENTS, choices=ENVIRONMENTS)
    args = cli.parse_args()
    if args.phase == "score":
        records = [score_one(args.out / env) for env in args.envs]
        jwrite(args.out / "RESULTS.json", dict(records=records, summary=summarize(records),
            evidence="EXPLORATORY_DEV", official_roots=0, Q1_or_Q2_reexecution=0, optimizer_steps=0))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    _, torch, u, ev = model_inputs(args.package)
    if args.phase == "prepare":
        with ZipFile(args.archive) as raw:
            for env in args.envs:
                prepare_one(args, env, torch, u, ev, raw)
    else:
        for env in args.envs:
            run_one(args, env, torch, u, ev)


if __name__ == "__main__":
    main()
