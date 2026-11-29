"""Counterexample-triggered structure formation and same-experience controls."""
from time import process_time_ns

import numpy as np

from dynamic import ACTIONS, PAIRS, DynamicWorld, fit, representation, spectral_rows

WORLDS = ("shared_error", "clean", "independent_error")
ARMS = ("counterexample", "scrub", "ordinary_direct", "unconditional", "retain", "random_feature", "source_direct")


def effect(world, random, kind):
    left, right = world.latent_row, world.latent_col
    structure = np.outer(np.tanh(left[:, 0]), np.tanh(right[:, 1])).ravel()
    structure /= max(.01, np.sqrt(np.mean(structure ** 2)))
    if kind == "clean":
        return np.zeros(PAIRS)
    if kind == "independent_error":
        structure = random.normal(size=PAIRS)
    return random.choice([-1, 1]) * random.uniform(.34, .50) * structure


def interaction_space(world):
    left, right = spectral_rows(world)
    return np.einsum("ai,bj->abij", left, right).reshape(PAIRS, -1)


def fit_feature(cross, actions, residual):
    coefficient = fit(cross, actions, residual, ridge=.16).reshape(3, 3)
    u, s, v = np.linalg.svd(coefficient, full_matrices=False)
    rank_one = np.outer(u[:, 0], v[0])
    raw = cross @ rank_one.ravel()
    return raw / max(.1, np.linalg.norm(raw)), s


def expanded_fit(base, column, actions, y):
    features = np.c_[base, column]
    return features @ fit(features, actions, y)


def trial(root, name):
    world = DynamicWorld.make(root, "delayed")
    design, shock, feature_rng = map(np.random.default_rng, np.random.SeedSequence(
        [root, WORLDS.index(name), 404]).spawn(3))
    world.base[ACTIONS:] += effect(world, design, name)
    seen = design.permutation(PAIRS)
    anchor, sentinel, discovery, validate, heldout = np.split(seen, [3, 6, 15, 20])
    stream = np.r_[anchor, np.repeat(sentinel, 2), np.repeat(discovery, 2), np.repeat(validate, 2)]
    observations = []
    env_cpu = 0
    for episode, pair in enumerate(stream):
        a, b = divmod(int(pair), ACTIONS)
        start = process_time_ns()
        # Use a separately generated potential outcome table for this longer sequence.
        early_y = float(world.base[a] + shock.normal(0, .17))
        y = float(world.base[ACTIONS + pair] + shock.normal(0, .17))
        env_cpu += process_time_ns() - start
        observations.append({"first": a, "second": b, "y_first": early_y, "pair": int(pair), "y": y, "index": episode})
    y = np.array([row["y"] for row in observations])
    fixed_end, discovery_end = len(anchor) + 2 * len(sentinel), len(stream) - 2 * len(validate)
    start = process_time_ns()
    base = representation(world, "learned")[ACTIONS:]
    direct = representation(world, "source_direct")[ACTIONS:]
    cross = interaction_space(world)
    source_cpu = process_time_ns() - start
    start = process_time_ns()
    prior = base @ fit(base, anchor, y[:len(anchor)])
    err = y - prior[stream]
    # Independent sentinel evidence opens an expansion search. Correlated repeats
    # make this a magnitude gate, with no test-level Type-I claim.
    sentinel_score = float(np.mean(err[len(anchor):fixed_end] ** 2))
    trigger = sentinel_score > .090
    actions = stream[:discovery_end]
    obs = y[:discovery_end]
    residual = err[:discovery_end]
    residual_feature, spectrum = fit_feature(cross, actions, residual)
    scrub_mask = np.arange(discovery_end) >= fixed_end
    scrub_feature, _ = fit_feature(cross, actions[scrub_mask], residual[scrub_mask])
    unconditional, _ = fit_feature(cross, actions, obs)
    random_feature = feature_rng.normal(size=PAIRS)
    random_feature /= np.linalg.norm(random_feature)
    features = {"counterexample": residual_feature, "scrub": scrub_feature,
                "unconditional": unconditional, "random_feature": random_feature}
    retain_validation = prior
    expanded_validation = expanded_fit(base, residual_feature, actions, obs)
    validation_target = y[discovery_end:]
    ix = stream[discovery_end:]
    validation_gain = float(np.mean((retain_validation[ix] - validation_target) ** 2
                                    - (expanded_validation[ix] - validation_target) ** 2))
    accepted = trigger and validation_gain > .012
    generation_cpu = process_time_ns() - start
    results = {}
    for arm in ARMS:
        start = process_time_ns()
        if arm == "ordinary_direct":
            design_matrix = np.c_[np.eye(PAIRS), cross]
            prediction = design_matrix @ fit(design_matrix, stream, y, ridge=.22)
        elif arm == "source_direct":
            prediction = direct @ fit(direct, stream, y, ridge=.22)
        elif arm == "retain" or (arm == "counterexample" and not accepted):
            prediction = base @ fit(base, stream, y)
        else:
            prediction = expanded_fit(base, features[arm], stream, y)
        cpu = process_time_ns() - start
        start = process_time_ns()
        true = world.base[ACTIONS:]
        error = float(np.mean((prediction[heldout] - true[heldout]) ** 2))
        now = {"heldout": error, "predictions": prediction.tolist(), "cpu": cpu}
        now["eval_cpu"] = process_time_ns() - start
        results[arm] = now
    return {"arms": results, "trigger": trigger, "accepted": accepted, "sentinel": sentinel_score,
            "validation_gain": validation_gain, "spectrum": spectrum.tolist(),
            "features": {k: v.tolist() for k, v in features.items()},
            "rows": observations, "heldout": heldout.tolist(),
            "partitions": {"anchor": anchor.tolist(), "sentinel": sentinel.tolist(),
                           "discovery": discovery.tolist(), "validation": validate.tolist()},
            "source_cpu": source_cpu, "generation_cpu": generation_cpu, "env_cpu": env_cpu}


def battery(root):
    return {name: trial(root, name) for name in WORLDS}
