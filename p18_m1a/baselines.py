"""Flat learners with the same rows, all raw channels, and no learned virtual slots."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import OrthogonalMatchingPursuit, Ridge
from sklearn.preprocessing import PolynomialFeatures

from .concepts import matrices, mse


def capacity_dictionary(x, degree):
    # Degree-three zero-threshold interactions are given to every flat arm equally.
    return PolynomialFeatures(degree=degree, interaction_only=True, include_bias=False).fit_transform(np.where(x >= 0, 1.0, -1.0))


def fit_flat(train, validation, action, target, *, strong, seed):
    x, y = matrices(train, action, target)
    p, v = matrices(validation, action, target)
    if y.std() < 0.10:
        return lambda z: np.full(len(z), y.mean()), {"family": "CONSTANT", "coefficients": 1, "fits": 1}

    x_sign, p_sign = capacity_dictionary(x, 3), capacity_dictionary(p, 3)
    candidates = []
    for budget in (1, 4, 7):
        linear = OrthogonalMatchingPursuit(n_nonzero_coefs=budget).fit(x_sign, y)
        candidates.append((mse(linear.predict(p_sign), v), f"OMP_sign_degree3_{budget}",
                           1 + int(np.count_nonzero(linear.coef_)),
                           lambda z, fit=linear: fit.predict(capacity_dictionary(z, 3))))
    if strong:
        for alpha in (0.01, 0.5, 4.0):
            linear = Ridge(alpha=alpha).fit(x_sign, y)
            candidates.append((mse(linear.predict(p_sign), v), f"Ridge_sign_degree3_{alpha}",
                               1 + x_sign.shape[1],
                               lambda z, fit=linear: fit.predict(capacity_dictionary(z, 3))))
        transform = PolynomialFeatures(degree=3, include_bias=False)
        x_poly = transform.fit_transform(x)
        for alpha in (0.02, 1.0, 10.0):
            ridge = Ridge(alpha=alpha).fit(x_poly, y)
            candidates.append((mse(ridge.predict(transform.transform(p)), v), f"Ridge_numeric_degree3_{alpha}",
                               1 + x_poly.shape[1],
                               lambda z, fit=ridge: fit.predict(transform.transform(z))))
        for leaf in (1, 3, 6):
            trees = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=leaf, n_jobs=1, random_state=seed)
            trees.fit(x, y)
            nodes = sum(est.tree_.node_count for est in trees.estimators_)
            candidates.append((mse(trees.predict(p), v), f"ExtraTrees_leaf_{leaf}", nodes, trees.predict))
    error, family, parameters, predictor = min(candidates, key=lambda row: row[0])
    return predictor, {"family": family, "coefficients_or_tree_nodes": parameters,
                       "fits": len(candidates), "validation_mse": error}
