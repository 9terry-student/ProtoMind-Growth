"""Verify C5 skew-valid UCB coverage, C4 analytical power, and C1 periodic-gauge counterexample (seeds 2303143-2303155)."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import numpy as np
from scipy.stats import t as t_dist, norm, nct

REPO = r"C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo"
sys.path.insert(0, REPO)

from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, render_observation, _echo_from_action
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import sample_with_state_step
from verify_c1_c5_v2 import make_step_affine
from verify_c4_c5_fix import el_mean_bounds


def hall_skew_ucb(x, alpha=0.05):
    """Hall (1992) monotone cubic transformation skewness-adjusted upper confidence bound for mean."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    mu = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    if s < 1e-15:
        return mu
    se = s / np.sqrt(n)
    g3 = float(np.mean(((x - mu) / s) ** 3))
    # Hall (1992) Eq. (2.5): T_H = t + (g3 / (6*sqrt(n)))*(2*t^2 + 1) + (g3^2 / (27*n))*t^3
    # For UCB, solve T_H(t_lo) = -z_{1-alpha} -> t_lo < 0, UCB = mu - t_lo * se
    z = float(norm.ppf(1.0 - alpha))
    # Monotone cubic inversion for upper bound (positive skew -> larger upper multiplier!)
    # Under H0, P((xbar - mu)/se <= -t_u) = alpha; Edgeworth gives
    # -t_u = -z - (g3/(6*sqrt(n)))*(2*z^2 + 1) ... wait: verify sign via standard Johnson (1978):
    # For right-skewed X (g3 > 0), T = (xbar - mu)/se is LEFT-skewed, so its alpha-quantile is MORE NEGATIVE than -z:
    # q_alpha(T) approx -z - (g3 / (6*sqrt(n))) * (2*z^2 + 1)
    # Therefore UCB = mu - q_alpha(T) * se = mu + [z + (g3/(6*sqrt(n)))*(2*z^2 + 1)] * se (for g3 > 0)!
    # Use Hall's monotone cubic inverse for g3 != 0 (guaranteed monotone in z):
    if abs(g3) < 1e-10:
        mult = float(t_dist.ppf(1.0 - alpha, df=n - 1))
    else:
        # Solve t + a*(2*t^2 + 1) + (4/3)*a^2*t^3 = -z? Wait: Hall's exact monotone transform:
        # g(t) = t + (1/3)*k*(t^2) + (1/27)*k^2*t^3 + (1/6)*k/n ... simpler: Johnson-Hall:
        a = g3 / (6.0 * np.sqrt(n))
        # Hall (1992) Theorem 2.1 inverse of monotonic transform for lower tail (-z):
        # Solve u + (g3/(3*sqrt(n)))*u^2 + (g3^2/(27*n))*u^3 + g3/(6*sqrt(n)) = -z
        # Note (1 + g3/(3*sqrt(n))*u)^3 = 1 + g3/sqrt(n)*(-z - g3/(6*sqrt(n)))
        arg = 1.0 + (g3 / np.sqrt(n)) * (-z - g3 / (6.0 * np.sqrt(n)))
        if arg > 0:
            t_lo = (3.0 * np.sqrt(n) / g3) * (np.cbrt(arg) - 1.0)
        else:
            t_lo = -(3.0 * np.sqrt(n) / g3) * (np.cbrt(-arg) + 1.0)
        # Wait: when g3 > 0, arg < 1 so cbrt(arg) - 1 < 0 -> t_lo < 0, and -t_lo > z!
        mult = max(-t_lo, float(t_dist.ppf(1.0 - alpha, df=n - 1)) if g3 > 0 else -t_lo)
    return mu + mult * se


def chen_johnson_ucb(x, alpha=0.05):
    """Johnson (1978) / Chen (1995) skewness-adjusted t UCB."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    mu = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    if s < 1e-15:
        return mu
    se = s / np.sqrt(n)
    g3 = float(np.mean(((x - mu) / s) ** 3))
    tc = float(t_dist.ppf(1.0 - alpha, df=n - 1))
    # Chen (1995) JASA: UCB = mu + se * (tc + (g3 / (6*sqrt(n))) * (1 + 2*tc^2))
    # Only expand upward for positive skew (never shrink below t-UCB)
    adj = (g3 / (6.0 * np.sqrt(n))) * (1.0 + 2.0 * tc * tc)
    return mu + se * (tc + max(adj, 0.0))


def anderson_ucb(x, b_max, alpha=0.05):
    """Exact finite-sample distribution-free Anderson (1969) / DKW UCB for X <= b_max."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    eps = np.sqrt(np.log(1.0 / alpha) / (2.0 * n))  # One-sided Massart-DKW: P(sup(F_n - F) > eps) <= alpha!
    # Wait: Massart (1990) tight one-sided DKW constant is literally exp(-2 n eps^2) = alpha!
    # Shift CDF down by eps, placing mass eps at b_max:
    # ucb = b_max * min(1, eps) + sum_{i: i/n > eps} x_i * (1/n) ... exact integral of (1 - max(0, F_n(t) - eps)):
    u = np.arange(1, n + 1) / n
    # Weights on sorted x_0..x_{n-1} and b_max:
    # F_lower(t) = max(0, F_n(t) - eps) jumps from 0 to (i/n - eps) at x_{i-1}, and jumps to 1 at b_max!
    f_lo = np.maximum(0.0, u - eps)
    weights = np.diff(np.r_[0.0, f_lo])
    w_max = 1.0 - f_lo[-1]
    return float(np.dot(weights, x) + w_max * b_max)


def check_ucbs():
    print("=== CHECK 1: Skew-Valid UCB Coverage at n=36 (target >= 0.95) ===")
    rng = np.random.default_rng(2303143)
    n = 36
    n_mc = 1500
    cases = [
        ("Normal(0,1)", lambda r: r.normal(0, 1, n), 0.0, 4.0),
        ("Exp(1) [skew=2]", lambda r: r.exponential(1.0, n), 1.0, 10.0),
        ("Sparse 30% Exp(0.05)", lambda r: np.where(r.random(n) < 0.3, r.exponential(0.05, n), r.normal(0, 0.003, n)), 0.015, 0.5),
        ("Sparse 15% Exp(0.05)", lambda r: np.where(r.random(n) < 0.15, r.exponential(0.05, n), r.normal(0, 0.003, n)), 0.0075, 0.5),
        ("Capped [0,0.2] 20% spike", lambda r: np.minimum(0.2, np.where(r.random(n) < 0.2, r.exponential(0.05, n), r.normal(0, 0.003, n))), None, 0.2),
    ]
    for name, gen, true_mu, b_max in cases:
        if true_mu is None:
            # Estimate true_mu with 200k draws
            big = np.minimum(0.2, np.where(rng.random(200000) < 0.2, rng.exponential(0.05, 200000), rng.normal(0, 0.003, 200000)))
            true_mu = float(big.mean())
        c_t = c_el = c_hall = c_chen = c_and = 0
        tc = float(t_dist.ppf(0.95, df=n - 1))
        for _ in range(n_mc):
            x = gen(rng)
            c_t += int(true_mu <= x.mean() + tc * x.std(ddof=1) / np.sqrt(n))
            _, ue = el_mean_bounds(x, 0.05)
            c_el += int(true_mu <= ue)
            c_hall += int(true_mu <= hall_skew_ucb(x, 0.05))
            c_chen += int(true_mu <= chen_johnson_ucb(x, 0.05))
            c_and += int(true_mu <= anderson_ucb(x, b_max, 0.05))
        print(f"  {name:26s}: t={c_t/n_mc:.3f} | EL={c_el/n_mc:.3f} | Hall={c_hall/n_mc:.3f} | Chen={c_chen/n_mc:.3f} | Anderson(b={b_max})={c_and/n_mc:.3f}")


def check_c4_power_table():
    print("\n=== CHECK 2: C4 Exact One-Sided Power Cost (minimum detectable d = mu/sd at 80% & 90% power) ===")
    for ng in (12, 18, 24, 36):
        row = []
        for K in (1, 2, 3):
            alpha_k = 0.05 / K
            t_crit = float(t_dist.ppf(1.0 - alpha_k, df=ng - 1))
            # Find smallest d such that P(T_{ng-1}(ncp=d*sqrt(ng)) > t_crit) >= 0.80
            lo, hi = 0.0, 5.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                pwr = 1.0 - float(nct.cdf(t_crit, df=ng - 1, nc=mid * np.sqrt(ng)))
                if pwr < 0.80:
                    lo = mid
                else:
                    hi = mid
            d80 = hi
            lo, hi = 0.0, 5.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                pwr = 1.0 - float(nct.cdf(t_crit, df=ng - 1, nc=mid * np.sqrt(ng)))
                if pwr < 0.90:
                    lo = mid
                else:
                    hi = mid
            d90 = hi
            row.append(f"K={K}: d80={d80:.2f}sd, d90={d90:.2f}sd")
        print(f"  n_gate={ng:2d} | " + " | ".join(row))


def check_commensurate_periodic_counterex():
    print("\n=== CHECK 3: C1(a) Commensurate Translations + Periodic Sensor Wiggle Counterexample ===")
    # delta_a in 0.25 * Z: period P = 0.25 -> p(u) = 0.20 * sin(2*pi*u / 0.25) is INVARIANT under all actions!
    gens = [(1.0, d) for d in (0.0, 0.25, -0.25, 0.50, -0.50, 0.75)]
    sp = create_world_spec("SOW-1", 2303150, 0.01)
    sp.generators = gens
    ds = sample_with_state_step(sp, 60, 5, np.random.default_rng(2303151), state_step=make_step_affine(gens))
    u = ds.canonical_u
    wiggle = 0.20 * np.sin(2.0 * np.pi * u / 0.25)
    # Within every episode, wiggle[:, t] - wiggle[:, 0] is IDENTICALLY ZERO!
    max_within_ep_diff = float(np.max(np.abs(wiggle - wiggle[:, :1])))
    # Yet across episodes, wiggle has substantial variance!
    wiggle_std = float(np.std(wiggle))
    print(f"  Period-0.25 wiggle: std across episodes = {wiggle_std:.4f}, max within-episode change = {max_within_ep_diff:.2e}")
    print("  -> Any flexible spline/RBF readout can add p(u) with ZERO change to trajectory/DPR loss!")


if __name__ == "__main__":
    t0 = time.process_time()
    check_ucbs()
    check_c4_power_table()
    check_commensurate_periodic_counterex()
    print(f"\nTotal CPU: {time.process_time()-t0:.2f}s")
