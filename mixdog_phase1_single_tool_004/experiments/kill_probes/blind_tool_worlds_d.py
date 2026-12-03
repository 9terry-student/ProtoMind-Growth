import numpy as np


def make_lifetime(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    family_index = int(rng.integers(4))
    family = ("quadratic", "exponential", "hinge", "maximum")[family_index]
    center = rng.uniform(0.35, 0.65)
    parameters = rng.uniform(center - 0.1, center + 0.1, size=22)

    def make_op(parameter):
        if family_index == 0:
            def op(X):
                x, y = X[:, 0], X[:, 1]
                return 0.1 + 0.45 * x + 0.35 * (
                    parameter * x * x + (1.0 - parameter) * y * y
                )
        elif family_index == 1:
            rate = 1.0 + 3.0 * parameter
            denominator = np.expm1(rate)

            def op(X):
                x, y = X[:, 0], X[:, 1]
                return 0.1 + 0.45 * x + 0.35 * (
                    0.7 * np.expm1(rate * x) / denominator + 0.3 * y
                )
        elif family_index == 2:
            def op(X):
                x, y = X[:, 0], X[:, 1]
                return 0.1 + 0.45 * x + 0.35 * (
                    0.7 * np.maximum(x - parameter, 0.0) / (1.0 - parameter)
                    + 0.3 * y
                )
        else:
            def op(X):
                x, y = X[:, 0], X[:, 1]
                return 0.1 + 0.45 * x + 0.35 * np.maximum(x, parameter * y)
        return op

    return {"ops": [make_op(parameter) for parameter in parameters], "family": family}
