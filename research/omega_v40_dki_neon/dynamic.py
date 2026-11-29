"""Two-action worlds with learned representations and evaluator-only latent factors."""
from dataclasses import dataclass
from time import process_time_ns

import numpy as np

from core import Interface, Learner

ACTIONS = 5
PAIRS = ACTIONS ** 2
WORLDS = ("delayed", "observable", "invariant")
REPRESENTATIONS = ("fixed", "nonlinear", "random", "learned", "transition", "source_direct")


@dataclass
class DynamicWorld:
    first_features: np.ndarray
    second_features: np.ndarray
    source: np.ndarray
    order: np.ndarray
    requests: np.ndarray
    demand: np.ndarray
    defaults: np.ndarray
    noise: np.ndarray
    signal: np.ndarray
    base: np.ndarray
    source_labels: np.ndarray
    latent_row: np.ndarray
    latent_col: np.ndarray
    rng_seed: int

    @classmethod
    def make(cls, root, name):
        generators = np.random.SeedSequence([root, WORLDS.index(name), 403]).spawn(8)
        shape, task, sensor, target, use, observations, noise, repeat = map(np.random.default_rng, generators)
        a = ACTIONS
        left = shape.normal(size=(a, 3))
        right = shape.normal(size=(a, 3))
        fixed_a = sensor.normal(size=(a, 3))
        fixed_b = sensor.normal(size=(a, 3))
        interaction = np.tanh(1.4 * left[:, None, :] * right[None, :, :]).reshape(PAIRS, 3)
        component = np.prod(interaction[:, :2], axis=-1)
        phi = np.c_[interaction, component]
        # Two families contrast most at a pair selected by observed demand only.
        target_index = int(np.argmax(abs(phi[:, 0])))
        early = np.c_[np.zeros(a), .25 * np.tanh(left[:, 1:]), left[:, 1] * .10]
        if name == "observable":
            early[:, 0] = np.tanh(left[:, 0])
        if name == "invariant":
            phi[:, 0] = 0
        phi = np.r_[early, phi]
        shared = task.normal(0, .25, 4)
        types = np.array([-1.] * 8 + [1.] * 8)
        source_weights = shared + task.normal(0, .13, (16, 4))
        source_weights[:, 0] += .62 * types
        source_mean = source_weights @ phi.T
        historical = source_mean[:, :, None] + observations.normal(0, .17, (16, a + PAIRS, 3))
        true = shared + target.normal(0, .075, 4)
        true[0] += .60 * target.choice([-1, 1])
        base = phi @ true
        demand = np.full(PAIRS, .45 / PAIRS)
        focus = np.unravel_index(target_index, (a, a))
        demand[focus[0] * a: (focus[0] + 1) * a] += .30 / a
        demand[target_index] += .25
        requests = use.choice(PAIRS, 24, p=demand)
        order = repeat.permutation(PAIRS)
        return cls(fixed_a, fixed_b, historical, order, requests, demand,
                   use.choice(PAIRS, size=24, p=demand), noise.normal(0, .17, (30, a + PAIRS)),
                   phi[:, 0], base, types, left, right, int(repeat.integers(2 ** 24)))

    def interact(self, episode, first, second_rule):
        first_value = float(self.base[first] + self.noise[episode, first])
        second = second_rule(first_value)
        pair = first * ACTIONS + second
        y = float(self.base[ACTIONS + pair] + self.noise[episode, ACTIONS + pair])
        return second, y

    def evaluation(self, features, means):
        err = means @ features[ACTIONS:].T - self.base[ACTIONS:]
        return np.sum(self.demand * err ** 2, axis=-1)


def spectral_rows(world):
    source = world.source.mean(axis=2)
    m = source[:, ACTIONS:].reshape(-1, ACTIONS, ACTIONS)
    left, _, _ = np.linalg.svd(m.transpose(1, 0, 2).reshape(ACTIONS, -1), full_matrices=False)
    right, _, _ = np.linalg.svd(m.transpose(2, 0, 1).reshape(ACTIONS, -1), full_matrices=False)
    return left[:, :3], right[:, :3]


def representation(world, mode):
    source = world.source.mean(axis=2)
    if mode == "fixed":
        return np.eye(ACTIONS + PAIRS)
    if mode == "random":
        return np.random.default_rng(world.rng_seed).normal(0, .5, (ACTIONS + PAIRS, 4))
    if mode == "nonlinear":
        a, b = world.first_features, world.second_features
        products = np.tanh(a[:, None, :] * b[None, :, :]).reshape(PAIRS, 3)
        return np.r_[np.c_[a, a[:, 0] * a[:, 1]], np.c_[products, products[:, 0] * products[:, 1]]]
    if mode == "transition":
        left, right = spectral_rows(world)
        pair = np.tanh(3 * np.einsum("ai,bj->abij", left, right)).reshape(PAIRS, -1)
        raw = np.r_[np.tile(left, (1, 3)), pair]
        task_maps = np.linalg.lstsq(raw, source.T, rcond=None)[0]
        u, _, _ = np.linalg.svd(task_maps, full_matrices=False)
        return raw @ u[:, :4]
    _, s, v = np.linalg.svd(source, full_matrices=False)
    rank = len(s) if mode == "source_direct" else 4
    if mode == "source_direct":
        return np.c_[v[:rank].T * (s[:rank] / np.sqrt(16)), .20 * np.eye(ACTIONS + PAIRS)]
    return np.tanh(v[:rank].T * (s[:rank] / np.sqrt(16)) * 2)


def fit(features, a, y, ridge=.2):
    x = features[np.asarray(a)]
    return np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)


def ancestors(world, features):
    source = world.source.mean(axis=2)
    # Deterministic split along the leading empirical task axis, with no task IDs.
    u, _, _ = np.linalg.svd(source - source.mean(axis=0), full_matrices=False)
    groups = np.array_split(np.argsort(u[:, 0]), 2)
    return np.array([fit(features, np.arange(len(features)), source[g].mean(axis=0)) for g in groups])


def interface(world, features):
    use = np.bincount(world.requests + ACTIONS, minlength=ACTIONS + PAIRS) / len(world.requests)
    variance = float(np.mean(np.var(world.source, axis=-1, ddof=1)))
    return Interface(features, np.full(len(features), variance), np.full(len(features), .002), use)


def plan(learner, policy, default, fixed_random):
    if policy == "random":
        return divmod(fixed_random, ACTIONS)
    if policy == "passive":
        return divmod(default, ACTIONS)
    if policy == "two_dki":
        score = np.array([learner.one_step(a, "decision") for a in range(ACTIONS, ACTIONS + PAIRS)])
        return divmod(int(np.argmax(score)), ACTIONS)
    name = "info" if policy.endswith("info") else "disagree"
    scores = learner.scores(name)
    initial, terminal = scores[:ACTIONS], scores[ACTIONS:].reshape(ACTIONS, ACTIONS)
    if policy.startswith("one"):
        first = int(np.argmax(initial))
        return first, None
    if name == "info":
        # Joint Gaussian information for first-sensor and terminal observations.
        features = learner.interface.features
        cov = learner.cov[-1]
        covariance = features[:ACTIONS] @ cov @ features[ACTIONS:].T
        cross = covariance[np.repeat(np.arange(ACTIONS), ACTIONS), np.arange(PAIRS)].reshape(ACTIONS, ACTIONS)
        variances = np.einsum("ai,ij,aj->a", features, cov, features) + learner.interface.noise
        corr = cross ** 2 / (variances[:ACTIONS, None] * variances[ACTIONS:].reshape(ACTIONS, ACTIONS))
        joint = initial[:, None] + terminal + .5 * np.log1p(-corr.clip(0, .999999))
    else:
        joint = initial[:, None] + terminal
    return divmod(int(np.argmax(joint)), ACTIONS)


def experiment(world, representation_name, policy):
    start = process_time_ns()
    features = representation(world, representation_name)
    ip = interface(world, features)
    direct = representation_name == "source_direct"
    parents = [] if direct else ancestors(world, features)
    learner = Learner(ip, parents, horizon=4)
    source_cpu = process_time_ns() - start
    cpu, env_cpu, evaluator_cpu = 0, 0, 0
    rows, curve = [], []
    deployed = None
    for e in range(14):
        start = process_time_ns()
        if e == 10:
            deployed = learner.pick("decision")
        current = policy if 6 <= e < 10 else "passive"
        first, second = plan(learner, current, int(world.defaults[e]), int(world.order[e]))
        cpu += process_time_ns() - start
        model_cpu, observed = [], []

        def on_first(value):
            start_inside = process_time_ns()
            learner.observe(first, value)
            observed.append(value)
            if second is None:
                name = "info" if current.endswith("info") else "disagree"
                start_pair = ACTIONS + first * ACTIONS
                chosen = int(np.argmax(learner.scores(name)[start_pair:start_pair + ACTIONS]))
            else:
                chosen = second
            model_cpu.append(process_time_ns() - start_inside)
            return chosen

        start = process_time_ns()
        final, y = world.interact(e, first, on_first)
        env_cpu += max(0, process_time_ns() - start - model_cpu[0])
        start = process_time_ns()
        learner.observe(ACTIONS + first * ACTIONS + final, y)
        chosen = learner.pick("decision") if deployed is None else deployed
        cpu += model_cpu[0] + process_time_ns() - start
        start = process_time_ns()
        risk = float(world.evaluation(features, learner.mean[chosen]))
        evaluator_cpu += process_time_ns() - start
        rows.append({"first": int(first), "second": int(final), "y_first": observed[0], "y_last": y,
                     "planned_second": second, "queried": 6 <= e < 10, "deployed": chosen})
        curve.append([2 * (e + 1), risk, cpu])
    return {"risk": risk, "rows": rows, "curve": curve, "cpu": cpu, "env_cpu": env_cpu, "eval_cpu": evaluator_cpu,
            "source_cpu": source_cpu, "features": features.tolist(), "centres": np.asarray(parents).tolist(),
            "decision": int(deployed), "model": learner.state(),
            "source_observations_full": int(world.source.size)}


def battery(root):
    result = {}
    for name in WORLDS:
        world = DynamicWorld.make(root, name)
        modes = {"fixed_info": ("fixed", "two_info"), "nonlinear_info": ("nonlinear", "two_info"),
                 "fixed_dki": ("fixed", "two_dki"), "random_info": ("random", "two_info"),
                 "learned_info": ("learned", "two_info"), "learned_dki": ("learned", "two_dki"),
                 "transition_info": ("transition", "two_info"), "transition_dki": ("transition", "two_dki"),
                 "direct_source": ("source_direct", "two_info"), "one_info": ("learned", "one_info"),
                 "one_disagree": ("learned", "one_disagree"), "two_disagree": ("learned", "two_disagree"),
                 "random": ("learned", "random")}
        result[name] = {"arms": {arm: experiment(world, *params) for arm, params in modes.items()},
                        "source": world.source.tolist(), "observed_requests": world.requests.tolist(),
                        "sensor_ids": [world.first_features.tolist(), world.second_features.tolist()],
                        "identifiability": {"first_contrast": float(np.linalg.norm(world.signal[:ACTIONS])),
                                            "terminal_contrast": float(np.linalg.norm(world.signal[ACTIONS:]))}}
    return result
