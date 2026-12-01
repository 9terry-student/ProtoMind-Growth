"""FOUNDATION-014 Track N — EVALUATOR_ONLY Nonlinear Partially-Observable Benchmark Worlds.

STRICT ISOLATION: Pure Core package `nhfc/` NEVER imports this module!
Implements Section 3, 5, 6, 7 benchmark environments:
  - Nonlinearly warped 16D sensory streams: o_t = W2 tanh(W1 [s_obs; d_slow; eta]) + 0.35 Q [s_obs; d_slow; eta]
  - True partial observability: hidden velocity v_t drives position x_t but is NOT directly in s_obs!
  - Slow persistent uncontrollable distractors d_slow in R^6 (AR(1), rho = 0.985, PR001 V6a trap!)
  - Passive autonomous cause s_pass modulating controllable dynamics without direct action actuation!
  - Compositional targets: homogeneous_nonlinear (Negative Control), compositional_full (nonlinear +
    multiplicative + event-gated persistent state latch), two_view_unlabeled (Exp B — ZERO noisy latent
    parent labels!), and open_ended_8life (expanding new recurring structures + context shifts + returns!).
"""
from __future__ import annotations
import math
import numpy as np


def make_nonlinear_world_spec(rng: np.random.Generator, obs_dim: int = 16, n_actions: int = 4) -> dict:
    """Generate random unknown nonlinear warp & hidden dynamical parameters for one independent root."""
    # Raw concatenated source dim = 4 (observed hidden coords) + 6 (slow distractors) + 6 (white noise) = 16
    W1 = rng.normal(0.0, 0.75 / math.sqrt(obs_dim), (obs_dim, obs_dim))
    W2, _ = np.linalg.qr(rng.normal(0.0, 1.0, (obs_dim, obs_dim)))
    Q_lin, _ = np.linalg.qr(rng.normal(0.0, 1.0, (obs_dim, obs_dim)))
    act_impulses = rng.normal(0.0, 0.9, (n_actions, 2))
    act_angles = np.linspace(0.3, 2.2, n_actions) + rng.uniform(-0.1, 0.1, n_actions)
    return dict(
        obs_dim=obs_dim,
        n_actions=n_actions,
        W1=W1,
        W2=W2,
        Q_lin=Q_lin,
        act_impulses=act_impulses,
        act_angles=act_angles,
        tau_latch=float(rng.uniform(0.45, 0.75)),
        decay_latch=float(rng.uniform(0.88, 0.95)),
    )


def simulate_nonlinear_episode(
    rng: np.random.Generator,
    spec: dict,
    T: int = 160,
    regime: str = "compositional_full",
    context_shift: float = 0.0,
    noise_sd: float = 0.20,
) -> dict:
    """Simulate one nonlinearly warped, partially observable episode of length T.

    Hidden state:
      - x0, x1 : action-controllable positions (driven by unobserved hidden velocities v0, v1 -> partial obs!)
      - x2     : action-modulated oscillator coordinate
      - s_pass : PASSIVE autonomous latent (no direct action drive, causally modulates v1 & target!)
      - d_slow : 6D slow persistent AR(1) distractors (rho = 0.985)
      - eta    : 6D white sensory noise
    """
    D = spec["obs_dim"]
    n_act = spec["n_actions"]
    a_seq = rng.integers(0, n_act, size=T)

    x = np.zeros((T + 1, 3))       # observed hidden coords
    v = np.zeros((T + 1, 2))       # UNOBSERVED hidden velocities (partial observability!)
    sp = np.zeros(T + 1)           # passive autonomous cause
    d = np.zeros((T + 1, 6))       # slow persistent distractors (rho=0.985)

    x[0] = rng.normal(0.0, 0.4, 3)
    v[0] = rng.normal(0.0, 0.3, 2)
    sp[0] = float(rng.normal(0.0, 0.6))
    d[0] = rng.normal(0.0, 1.2, 6)

    for t in range(T):
        act = a_seq[t]
        imp = spec["act_impulses"][act]
        ang = spec["act_angles"][act]
        # 2nd-order partially observable dynamics + passive modulation!
        v_next0 = 0.65 * v[t, 0] - 0.25 * x[t, 0] + imp[0] + rng.normal(0.0, 0.12)
        v_next1 = 0.65 * v[t, 1] - 0.25 * x[t, 1] + imp[1] + 0.40 * sp[t] * x[t, 0] + rng.normal(0.0, 0.12)
        v[t + 1] = np.clip([v_next0, v_next1], -3.5, 3.5)
        x[t + 1, 0] = np.clip(0.80 * x[t, 0] + 0.45 * v[t + 1, 0], -3.5, 3.5)
        x[t + 1, 1] = np.clip(0.80 * x[t, 1] + 0.45 * v[t + 1, 1], -3.5, 3.5)
        x[t + 1, 2] = np.clip(0.60 * math.cos(ang) * x[t, 2] + 0.35 * math.sin(ang) * x[t, 0] + rng.normal(0.0, 0.15), -3.5, 3.5)
        sp[t + 1] = float(np.clip(0.74 * sp[t] + rng.normal(0.0, 0.55), -3.5, 3.5))
        d[t + 1] = 0.985 * d[t] + rng.normal(0.0, 0.22, 6)

    eta = rng.normal(0.0, 0.30, (T + 1, 6))
    # Notice v (velocities) is EXCLUDED from s_obs -> true partial observability!
    s_obs = np.hstack([x, sp[:, None], d, eta])  # (T+1, 16)
    # Nonlinear warp breaking linear-only spectral JEPA!
    obs = np.tanh(s_obs @ spec["W1"].T) @ spec["W2"].T + 0.35 * (s_obs @ spec["Q_lin"].T)

    x0, x1, x2, s_p = x[:T, 0], x[:T, 1], x[:T, 2], sp[:T]
    v0 = v[:T, 0]

    # Event-gated persistent state latch (driven by x0 > tau, latching x1)
    latch = np.zeros(T)
    st = 0.0
    tau = spec["tau_latch"] + context_shift
    dec = spec["decay_latch"]
    for t in range(T):
        st = float(x1[t]) if x0[t] > tau else dec * st
        latch[t] = st

    if regime == "homogeneous_nonlinear":
        # Negative control: smooth single-regime nonlinear function (no latch, no regime switches)
        y_clean = 1.1 * np.tanh(x0 - 0.6 * x1) + 0.5 * x2
    elif regime == "compositional_full":
        # Rich compositional target: nonlinear + hidden-velocity state + multiplicative + event-latch!
        y_clean = 0.6 * np.tanh(x0) + 0.5 * v0 + 0.95 * (x0 * s_p) + 1.15 * latch
    elif regime == "regime_bilinear":
        y_clean = 0.5 * x0 + 1.25 * (x0 * x1) + 0.4 * s_p
    elif regime == "regime_latch":
        y_clean = 0.4 * x2 + 1.45 * latch
    elif regime == "regime_velocity_state":
        y_clean = 1.2 * v0 + 0.8 * v[:T, 1] - 0.4 * np.tanh(x2)
    elif regime == "regime_open_novel":
        # New higher-order recurring interaction appearing in open-ended later lives!
        y_clean = 1.1 * (x1 * x2) + 0.9 * latch + 0.5 * np.tanh(s_p * v0)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    y_obs = y_clean + rng.normal(0.0, noise_sd, T)
    return dict(
        obs=obs[:T].astype(np.float32),
        obs_next=obs[1 : T + 1].astype(np.float32),
        actions=a_seq.astype(np.int64),
        y_obs=y_obs.astype(np.float32),
        y_clean=y_clean.astype(np.float32),
        # Strictly EVALUATOR_ONLY audit ground truth (NEVER passed to Core!)
        eval_truth=dict(
            s_ctrl=x[:T].astype(np.float32),
            s_vel=v[:T].astype(np.float32),
            s_pass=s_p.astype(np.float32),
            d_slow=d[:T].astype(np.float32),
            latch=latch.astype(np.float32),
            product=(x0 * s_p).astype(np.float32),
        ),
    )


def simulate_unlabeled_two_view_world(rng: np.random.Generator, spec: dict, T: int = 160) -> dict:
    """Exp B world: View A (8D nonlinear warp of x0, v0, distractors) & View B (8D nonlinear warp of x1, sp, distractors).
    ZERO noisy latent parent labels! Parents learn strictly from unlabeled (obs_view, action) streams!
    """
    ep = simulate_nonlinear_episode(rng, spec, T=T, regime="compositional_full")
    # Split scrambled 16D observation into two disjoint 8D sensory organs (neither alone sees full system!)
    obs_A = ep["obs"][:, :8]
    obs_B = ep["obs"][:, 8:]
    return dict(
        obs_A=obs_A,
        obs_B=obs_B,
        obs_full=ep["obs"],
        actions=ep["actions"],
        y_obs=ep["y_obs"],
        y_clean=ep["y_clean"],
        eval_truth=ep["eval_truth"],
    )
