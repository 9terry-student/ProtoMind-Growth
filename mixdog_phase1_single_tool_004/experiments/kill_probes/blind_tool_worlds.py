"""Exact scalar tool worlds.

Power tools mix two complementary shared power responses. Wave tools use a
shared oscillatory response with operation-specific strengths. Piecewise
tools mix two shared monotone piecewise-linear responses. Each lifetime has
its own mechanism and independently sampled operation settings.
"""

import numpy as np


def make_lifetime(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    family = int(rng.integers(3))
    settings = rng.uniform(0.15, 0.85, size=8)

    if family == 0:
        exponent = rng.uniform(1.4, 3.5)

        def operation(weight):
            def apply(x):
                return weight * np.power(x, exponent) + (1.0 - weight) * (
                    1.0 - np.power(1.0 - x, exponent)
                )

            return apply

        label = "power"
    elif family == 1:
        frequency = int(rng.integers(1, 4))
        phase = rng.uniform(0.0, 2.0 * np.pi)

        def operation(weight):
            strength = 2.0 * weight - 1.0

            def apply(x):
                return x + strength * x * (1.0 - x) * np.sin(
                    2.0 * np.pi * frequency * x + phase
                )

            return apply

        label = "wave"
    else:
        knots = np.concatenate(([0.0], np.sort(rng.uniform(0.1, 0.9, 4)), [1.0]))
        response_a = np.concatenate(([0.0], np.sort(rng.uniform(0.05, 0.95, 4)), [1.0]))
        response_b = np.concatenate(([0.0], np.sort(rng.uniform(0.05, 0.95, 4)), [1.0]))

        def operation(weight):
            def apply(x):
                return weight * np.interp(x, knots, response_a) + (
                    1.0 - weight
                ) * np.interp(x, knots, response_b)

            return apply

        label = "piecewise"

    operations = [operation(weight) for weight in settings]
    return {"old": operations[:4], "new": operations[4:], "family": label}
