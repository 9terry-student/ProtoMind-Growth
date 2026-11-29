"""Same-experience causal interventions and held-out action composition."""
from hashlib import sha256
from time import process_time_ns

import numpy as np

from core import A, LAG, Direct, Rollout, rollout_prior
from world import WORLDS, main_world

ARMS = ("raw_rollout", "kernel_direct", "flat_replay", "multitask", "predictive_state", "shared_cov",
        "functional", "blocked", "unrelated_call", "random_call", "restored", "flat_witness")
CHECKPOINTS = (0, 12, 36, 84)


def measure(model, tests, scale, full):
    result = {}
    for case, (x, a, y) in tests.items():
        values = model.forecast(x, a)
        error = (values - y) ** 2 / scale
        result[case] = {"risk": float(error.mean()), "final": float(error[:, -1].mean()),
                        "prediction_sha256": sha256(values.tobytes()).hexdigest(),
                        "first_prediction": values[0].tolist(),
                        "prediction": values.tolist() if full else None}
    return result


def prepare(name, source, source_actions, rng):
    if name in ("flat_replay", "kernel_direct", "multitask"):
        return Direct(source, source_actions, name)
    mode = {"raw_rollout": "raw", "shared_cov": "cov"}.get(name, "predict")
    enc, parent, gram = rollout_prior(source, source_actions, mode)
    if name == "predictive_state":
        # Shared dynamics and action-dependent offsets preserve the action main effect.
        center = np.repeat(parent.mean(axis=0, keepdims=True), A, axis=0)
        center[:, -1] = parent[:, -1]
    elif name == "blocked":
        center = np.zeros_like(parent)
    elif name == "unrelated_call":
        center = np.roll(parent, 1, axis=0)
    elif name == "random_call":
        random = rng.normal(size=parent.shape)
        axes = (1, 2)
        center = random * (np.linalg.norm(parent, axis=axes) / np.linalg.norm(random, axis=axes))[:, None, None]
    else:
        center = parent
    return Rollout(enc, center, gram, flat=name == "flat_witness")


def outcome(root, case):
    source, sa, target, ta, tests, design, env_checkpoint, env_cpu = main_world(root, case)
    scale = float(source.var(axis=0).mean().clip(.0025, None))
    arms, witness = {}, None
    for name in ARMS:
        rng = np.random.default_rng(np.random.SeedSequence([root, WORLDS.index(case), 4103]))
        start = process_time_ns()
        model = prepare(name, source, sa, rng)
        source_cpu = process_time_ns() - start
        is_rollout = isinstance(model, Rollout)
        learn_cpu, eval_cpu, verification_cpu = 0, 0, 0
        risk, forecast_readback, states = {}, [], {}
        for i, n in enumerate(CHECKPOINTS):
            previous = CHECKPOINTS[i - 1] if i else 0
            start = process_time_ns()
            if n:
                if is_rollout:
                    for t in range(max(previous, LAG - 1), n):
                        model.feed(target[t-LAG+1:t+1], ta[t], target[t-LAG+2:t+2])
                    model.adapt()
                else:
                    model.adapt(target[:n+1], ta[:n])
            # This is an actual prediction issued on the current observed state and
            # next issued action. Its outcome is subsequently observed in this run.
            pos = max(2, n)
            pending = model.forecast(target[None, pos-LAG+1:pos+1], ta[None, pos:pos+1])
            learn_cpu += process_time_ns() - start
            forecast_readback.append({"at": pos, "action": int(ta[pos]), "prediction": pending[0, 0].tolist(),
                                      "actual": target[pos+1].tolist()})
            if is_rollout and n == 36 and name == "functional":
                state_json = model.state()
                start = process_time_ns()
                mirror = Rollout.restore(state_json)
                assert mirror.state() == state_json
                nxt = ta[36:43]
                for j, a in enumerate(nxt, 36):
                    mirror.feed(target[j-LAG+1:j+1], a, target[j-LAG+2:j+2])
                mirror.adapt()
                other = Rollout.restore(state_json)
                for j, a in enumerate(nxt, 36):
                    other.feed(target[j-LAG+1:j+1], a, target[j-LAG+2:j+2])
                other.adapt()
                assert other.state() == mirror.state()
                verification_cpu += process_time_ns() - start
                states["restore_36"] = state_json
                witness = True
            if is_rollout and name == "restored" and n == 36:
                model = Rollout.restore(model.state())
            start = process_time_ns()
            detached = Rollout.restore(model.state()) if is_rollout else model
            risk[str(n)] = measure(detached, tests, scale, name in ("functional", "restored", "flat_witness"))
            eval_cpu += process_time_ns() - start
            risk[str(n)]["learning_cpu_cumulative"] = learn_cpu
        state = model.state() if is_rollout else {
            k: getattr(model, k).tolist() for k in ("base", "current", "mean", "scale")}
        if not is_rollout:
            state["precision_sha256"] = sha256(model.precision.tobytes()).hexdigest()
        if not is_rollout and model.centres is not None:
            state |= {"centres": model.centres.tolist(), "white": model.white.tolist()}
        arms[name] = {"risk": risk, "issued_predictions": forecast_readback, "snapshot": states, "final": state,
                      "source_cpu": source_cpu, "target_cpu": learn_cpu, "evaluator_cpu": eval_cpu,
                      "verification_cpu": verification_cpu, "active_bytes": model.active_bytes(),
                      "call_count": sum(op.calls for op in model.ops) if is_rollout else 0}
    for n in map(str, CHECKPOINTS):
        for mode in tests:
            a = arms["functional"]["risk"][n][mode]["prediction"]
            b = arms["restored"]["risk"][n][mode]["prediction"]
            c = arms["flat_witness"]["risk"][n][mode]["prediction"]
            assert np.array_equal(a, b)
            assert np.allclose(a, c, atol=2e-11, rtol=0)
    assert witness
    return {"rows": {"source_obs": source.tolist(), "source_actions": sa.tolist(), "target_obs": target.tolist(),
                     "target_actions": ta.tolist()}, "test": {k: [v.tolist() for v in obj] for k, obj in tests.items()},
            "scale": scale, "env_cpu": env_cpu, "environment_snapshot": env_checkpoint, "design": design,
            "arms": arms, "restoration_exact": witness}


def battery(root):
    return {case: outcome(root, case) for case in WORLDS}
