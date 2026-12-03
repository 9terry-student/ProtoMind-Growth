"""Deterministic structured lifetimes for the blind tool evaluation."""

import numpy as np


def make_lifetime(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    family_index = int(rng.integers(4))
    names = ("sigmoid", "radial", "power_product", "hinge")

    if family_index == 0:
        weight = rng.uniform(0.2, 0.5)
        slope = rng.uniform(3.0, 4.5)

        def make_operator():
            shift = rng.uniform(0.35, 0.65)

            def operator(x):
                z = (1.0 - weight) * x[:, 0] + weight * x[:, 1]
                return 1.0 / (1.0 + np.exp(-slope * (z - shift)))

            return operator

    elif family_index == 1:
        weight = rng.uniform(0.3, 0.8)
        epsilon = rng.uniform(0.02, 0.08)
        scale = np.sqrt(1.4**2 * (1.0 + weight) + epsilon)

        def make_operator():
            center = rng.uniform(-0.4, -0.1, size=2)

            def operator(x):
                return np.sqrt(
                    (x[:, 0] - center[0]) ** 2
                    + weight * (x[:, 1] - center[1]) ** 2
                    + epsilon
                ) / scale

            return operator

    elif family_index == 2:
        weight = rng.uniform(0.3, 0.6)
        exponent_y = rng.uniform(0.8, 1.3)

        def make_operator():
            exponent_x = rng.uniform(0.7, 1.4)

            def operator(x):
                return x[:, 0] ** exponent_x * (
                    1.0 - weight + weight * x[:, 1] ** exponent_y
                )

            return operator

    else:
        weight = rng.uniform(0.25, 0.5)
        exponent = rng.uniform(1.2, 1.8)

        def make_operator():
            threshold = rng.uniform(0.25, 0.65)

            def operator(x):
                return (1.0 - weight) * x[:, 0] ** exponent + weight * np.maximum(
                    x[:, 1] - threshold, 0.0
                )

            return operator

    operators = [make_operator() for _ in range(10)]
    return {"old": operators[:6], "new": operators[6:], "family": names[family_index]}
