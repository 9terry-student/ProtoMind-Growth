"""Post-development planning calculations. This module cannot run an environment."""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import beta, binom


def cp_lower(k, n, alpha):
    count = np.asarray(k)
    return np.where(count > 0, beta.ppf(alpha, np.maximum(1, count), n - count + 1), 0.0)


def cp_upper(k, n, alpha):
    return 1.0 - cp_lower(n - np.asarray(k), n, alpha)


def exact_power(n, boundary, anticipated, alpha, *, direction):
    counts = np.arange(n + 1)
    if direction == "below":
        pass_mask = cp_upper(counts, n, alpha) <= boundary
    else:
        pass_mask = cp_lower(counts, n, alpha) >= boundary
    return float(binom.pmf(counts[pass_mask], n, anticipated).sum())


def paired_lower(discordant_favor, discordant_against, n, alpha):
    # Paired difference equals P(favor) - P(against). Marginal exact bounds
    # and a union bound provide coverage despite dependence between counts.
    return cp_lower(discordant_favor, n, alpha / 2) - cp_upper(discordant_against, n, alpha / 2)


def paired_power(n, plus, minus, boundary, alpha, seed):
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, [plus, minus, 1 - plus - minus], size=20_000)
    return float(np.mean(paired_lower(counts[:, 0], counts[:, 1], n, alpha) > boundary))


def design():
    alpha = 0.05 / 7
    return {
        "state": "DRAFT_HOLD_NO_CONFIRMATION_SEEDS_ALLOCATED",
        "family_alpha": 0.05,
        "per_hypothesis_alpha": alpha,
        "h1_regime_false_approval": {
            "alpha": alpha / 3, "boundary": 0.01, "anticipated": 0.002,
            "power": {n: exact_power(n, 0.01, 0.002, alpha / 3, direction="below")
                      for n in (299, 600, 1000, 1600, 2200)},
            "single_regime_min_n_if_zero_at_alpha_05": 299,
        },
        "h1_positive_action_verification": {
            "alpha": alpha / 3, "boundary": 0.80, "anticipated": 0.92,
            "power": {n: exact_power(n, 0.80, 0.92, alpha / 3, direction="above")
                      for n in (100, 200, 300)},
        },
        "h2_useful_promotion": {
            "boundary": 0.75, "anticipated": 0.90,
            "power": {n: exact_power(n, 0.75, 0.90, alpha, direction="above") for n in (100, 150, 200)},
        },
        "h3_b_discovery_with_reuse": {
            "boundary": 0.10, "discordance_plus": 0.50, "discordance_minus": 0.05,
            "power": {n: paired_power(n, 0.50, 0.05, 0.10, alpha, 774) for n in (100, 150, 200)},
        },
        "h4_ablation_worst_contrast": {
            "boundary": 0.10, "discordance_plus": 0.30, "discordance_minus": 0.08, "alpha": alpha / 3,
            "power": {n: paired_power(n, 0.30, 0.08, 0.10, alpha / 3, 775) for n in (300, 600, 1000, 1500)},
        },
        "h5_dependency_policy": {
            "boundary": 0.95, "anticipated": 0.99,
            "power": {n: exact_power(n, 0.95, 0.99, alpha, direction="above") for n in (200, 300, 500)},
        },
        "h6_noninferiority": {
            "boundary": -0.05, "discordance_plus": 0.08, "discordance_minus": 0.08, "alpha": alpha / 3,
            "power": {n: paired_power(n, 0.08, 0.08, -0.05, alpha / 3, 776)
                      for n in (1500, 3000, 4500, 6000)},
        },
        "h7_held_layout_transfer": {
            "boundary": 0.65, "anticipated": 0.82,
            "power": {n: exact_power(n, 0.65, 0.82, alpha, direction="above") for n in (100, 150, 200)},
        },
    }


if __name__ == "__main__":
    print(json.dumps(design(), indent=2))
