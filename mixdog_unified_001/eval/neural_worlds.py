"""EVALUATOR_ONLY nonlinear multi-source multi-era world and strong matched GRU baseline for G-MIXDOG-01.

Provenance: EXTERNAL_RESEARCH_AGENT / EVALUATOR_ONLY (strictly forbidden for core/ to import).

Latent structure (NEVER exposed to Core):
  s_t = (s0, s1, s2, s3) in R^8 (2D per latent source):
    * s0: passive nonlinear damped oscillator (shared background physics across eras)
    * s1: action-controlled nonlinear source driven by a_t in R^2 (shared background physics)
    * s2: passive context-modulated variance source across observable regimes c in {0, 1, 2, 3}
    * s3: subtle new-law / compositional source (changes across eras; governs unseen target y2)

Observation map (strictly nonlinear + additive noise sigma=0.03):
  o_t = M0 s_t + 0.35 tanh(M1 s_t) + eps_t in R^12

Core receives ONLY observable trajectories (O_t, A_t, C_t) and post-training few-shot y2 labels (n_few=24).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class EraTrajectories:
    obs: np.ndarray          # (n, obs_dim)
    action: np.ndarray       # (n, action_dim)
    future: np.ndarray       # (n, horizon, obs_dim)
    seq_obs: np.ndarray      # (n, seq_len, obs_dim)
    seq_action: np.ndarray   # (n, seq_len, action_dim)
    context_ids: np.ndarray  # (n,) int64
    latents: np.ndarray      # (n, 8) EVALUATOR_ONLY
    y2: np.ndarray           # (n, 1) unseen downstream target (only n_few revealed post-training)


class NonlinearMultiSourceWorld:
    """Nonlinear 4-source multi-era dynamical world for G-MIXDOG-01 DEV evaluation."""

    OBS_DIM = 12
    ACTION_DIM = 2
    LATENT_DIM = 8
    HORIZON = 2
    SEQ_LEN = 4

    def __init__(self, root_seed: int) -> None:
        self.root_seed = int(root_seed)
        rng = np.random.default_rng(self.root_seed)

        # Well-conditioned nonlinear observation map (shared across eras in the same world root)
        Q_obs, _ = np.linalg.qr(rng.normal(size=(self.OBS_DIM, self.LATENT_DIM)))
        self.M0 = Q_obs * rng.uniform(0.85, 1.15, size=(1, self.LATENT_DIM))
        self.M1 = rng.normal(0.0, 0.7, size=(self.OBS_DIM, self.LATENT_DIM))

        # Shared background nonlinear dynamics on (s0, s1, s2)
        theta0 = float(rng.uniform(0.35, 0.75))
        c0, sn0 = np.cos(theta0), np.sin(theta0)
        self.A0 = 0.82 * np.array([[c0, -sn0], [sn0, c0]], dtype=float)
        self.W0_nl = rng.normal(0.0, 0.35, size=(2, 2))

        self.A1 = 0.68 * np.eye(2) + rng.normal(0.0, 0.08, size=(2, 2))
        self.B1 = np.eye(2) * 0.9 + rng.normal(0.0, 0.15, size=(2, 2))
        self.W1_nl = rng.normal(0.0, 0.35, size=(2, 4))

        theta2 = float(rng.uniform(0.25, 0.65))
        c2, sn2 = np.cos(theta2), np.sin(theta2)
        self.A2 = 0.78 * np.array([[c2, -sn2], [sn2, c2]], dtype=float)
        self.ctx_scales = np.array([0.45, 0.85, 1.35, 1.95], dtype=float)

        # Target-era (era 5) subtle new nonlinear law for s3 coupled with (s1, a)
        theta3 = float(rng.uniform(0.3, 0.8))
        c3, sn3 = np.cos(theta3), np.sin(theta3)
        self.A3_target = 0.72 * np.array([[c3, -sn3], [sn3, c3]], dtype=float)
        self.W3_target_s1 = rng.normal(0.0, 0.30, size=(2, 2))
        self.B3_target = rng.normal(0.0, 0.25, size=(2, 2))

        # Prior eras (eras 1..4) have distinct s3 laws so s3 target law is genuinely unseen!
        self.prior_s3_laws = []
        for _ in range(4):
            A_e = 0.45 * rng.normal(0.0, 0.5, size=(2, 2))
            self.prior_s3_laws.append(A_e)

        # Unseen target y2 functional of subtle new-law s3_{t+1} + nonlinear (s3, s1) interaction
        w3 = rng.normal(size=(2,))
        self.w_y2 = w3 / max(float(np.linalg.norm(w3)), 1e-8)
        self.Q_y2 = rng.normal(0.0, 0.45, size=(2, 2))

    def _observe(self, s: np.ndarray, rng: np.random.Generator, obs_noise: float = 0.03) -> np.ndarray:
        return s @ self.M0.T + 0.35 * np.tanh(s @ self.M1.T) + rng.normal(0.0, obs_noise, size=(s.shape[0], self.OBS_DIM))

    def _step_latent(
        self,
        s: np.ndarray,
        a: np.ndarray,
        ctx: int,
        era_id: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        s0, s1, s2, s3 = s[0:2], s[2:4], s[4:6], s[6:8]
        # Background high-energy nonlinear dynamics (shared across eras)
        s0_next = self.A0 @ s0 + 0.35 * np.tanh(self.W0_nl @ s0) + rng.normal(0.0, 0.35, size=2)
        s1_next = (
            self.A1 @ s1
            + self.B1 @ a
            + 0.30 * np.tanh(self.W1_nl @ np.concatenate([s1, a]))
            + rng.normal(0.0, 0.20, size=2)
        )
        s2_next = self.A2 @ s2 + rng.normal(0.0, 0.35 * self.ctx_scales[ctx], size=2)

        # Source s3: subtle energy in target era, distinct weak dynamics in prior eras
        if era_id < 5:
            A_e = self.prior_s3_laws[era_id % len(self.prior_s3_laws)]
            s3_next = 0.35 * np.tanh(A_e @ s3) + rng.normal(0.0, 0.25, size=2)
        else:
            s3_next = (
                self.A3_target @ s3
                + 0.35 * np.tanh(self.W3_target_s1 @ s1 + self.B3_target @ a)
                + rng.normal(0.0, 0.28, size=2)
            )
        return np.concatenate([s0_next, s1_next, s2_next, s3_next])

    def sample_era(
        self,
        era_id: int,
        n_samples: int,
        split_seed_offset: int = 0,
        bg_scale: float = 1.0,
    ) -> EraTrajectories:
        """Roll out observable trajectories for one era with sequential windows and horizon-K futures."""
        rng = np.random.default_rng(self.root_seed * 101 + era_id * 37 + split_seed_offset * 13)
        n_episodes = max(n_samples // 20, 1)
        ep_len = int(np.ceil(n_samples / n_episodes))
        total_steps = ep_len + self.SEQ_LEN + self.HORIZON

        obs_list, act_list, fut_list = [], [], []
        seq_obs_list, seq_act_list, ctx_list = [], [], []
        lat_list, y2_list = [], []

        for ep in range(n_episodes):
            ctx = int(ep % 4)
            s = np.zeros(self.LATENT_DIM, dtype=float)
            s[0:2] = rng.normal(0.0, 0.8 * bg_scale, size=2)
            s[2:4] = rng.normal(0.0, 0.6 * bg_scale, size=2)
            s[4:6] = rng.normal(0.0, 0.5 * self.ctx_scales[ctx] * bg_scale, size=2)
            s[6:8] = rng.normal(0.0, 0.4, size=2)

            ep_s = [s.copy()]
            ep_a = []
            for _ in range(total_steps):
                a = rng.normal(0.0, 0.9, size=self.ACTION_DIM)
                ep_a.append(a)
                s = self._step_latent(s, a, ctx=ctx, era_id=era_id, rng=rng)
                ep_s.append(s.copy())
            ep_s_arr = np.asarray(ep_s, dtype=float)
            ep_a_arr = np.asarray(ep_a, dtype=float)
            ep_o_arr = self._observe(ep_s_arr, rng=rng)

            for t in range(self.SEQ_LEN - 1, self.SEQ_LEN - 1 + ep_len):
                obs_list.append(ep_o_arr[t])
                act_list.append(ep_a_arr[t])
                fut_list.append(ep_o_arr[t + 1 : t + 1 + self.HORIZON])
                seq_obs_list.append(ep_o_arr[t - self.SEQ_LEN + 1 : t + 1])
                seq_act_list.append(ep_a_arr[t - self.SEQ_LEN + 1 : t + 1])
                ctx_list.append(ctx)
                lat_list.append(ep_s_arr[t])
                # Unseen target y2 depends on the subtle new-law s3_{t+1} + nonlinear (s3, s1) coupling
                s3_next = ep_s_arr[t + 1, 6:8]
                s3_cur = ep_s_arr[t, 6:8]
                s1_cur = ep_s_arr[t, 2:4]
                y_val = float(
                    self.w_y2 @ s3_next
                    + 0.35 * np.tanh(float(s3_cur @ self.Q_y2 @ s1_cur))
                    + rng.normal(0.0, 0.05)
                )
                y2_list.append([y_val])

        n = int(n_samples)
        return EraTrajectories(
            obs=np.asarray(obs_list[:n], dtype=np.float32),
            action=np.asarray(act_list[:n], dtype=np.float32),
            future=np.asarray(fut_list[:n], dtype=np.float32),
            seq_obs=np.asarray(seq_obs_list[:n], dtype=np.float32),
            seq_action=np.asarray(seq_act_list[:n], dtype=np.float32),
            context_ids=np.asarray(ctx_list[:n], dtype=np.int64),
            latents=np.asarray(lat_list[:n], dtype=np.float32),
            y2=np.asarray(y2_list[:n], dtype=np.float32),
        )


def evaluate_linear_source_probes(
    z_train: np.ndarray,
    latents_train: np.ndarray,
    z_test: np.ndarray,
    latents_test: np.ndarray,
    ridge: float = 1e-2,
) -> Dict[str, float]:
    """EVALUATOR_ONLY held-out linear probe R^2 on each latent source s0, s1, s2, s3."""
    Ztr = np.asarray(z_train, dtype=float)
    Zte = np.asarray(z_test, dtype=float)
    # Standardize features using train stats only
    mu = Ztr.mean(axis=0, keepdims=True)
    sd = np.maximum(Ztr.std(axis=0, keepdims=True), 1e-6)
    Xtr = np.concatenate([np.ones((Ztr.shape[0], 1)), (Ztr - mu) / sd], axis=1)
    Xte = np.concatenate([np.ones((Zte.shape[0], 1)), (Zte - mu) / sd], axis=1)
    eye = np.eye(Xtr.shape[1])
    eye[0, 0] = 0.0

    r2s: Dict[str, float] = {}
    for idx, name in enumerate(("s0_passive_osc", "s1_action", "s2_passive_ctx", "s3_new_law")):
        Ytr = np.asarray(latents_train[:, 2 * idx : 2 * idx + 2], dtype=float)
        Yte = np.asarray(latents_test[:, 2 * idx : 2 * idx + 2], dtype=float)
        W = np.linalg.solve(Xtr.T @ Xtr + float(ridge) * eye, Xtr.T @ Ytr)
        pred = Xte @ W
        ss_res = float(np.sum((Yte - pred) ** 2))
        ss_tot = float(np.sum((Yte - Yte.mean(axis=0, keepdims=True)) ** 2))
        r2s[name] = float(1.0 - ss_res / max(ss_tot, 1e-12))
    r2s["other_sources_mean"] = float(
        np.mean([r2s["s0_passive_osc"], r2s["s2_passive_ctx"], r2s["s3_new_law"]])
    )
    return r2s


class MatchedFreshGRU(nn.Module):
    """EVALUATOR_ONLY strong matched-parameter sequential GRU baseline for G-MIXDOG-01."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        horizon: int,
        y_dim: int,
        phi_projection: torch.Tensor,
        hidden_dim: int = 44,
        code_dim: int = 12,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.y_dim = int(y_dim)
        self.phi_dim = int(phi_projection.shape[1])
        self.target_dim = self.horizon * self.phi_dim
        self.register_buffer("phi_projection", phi_projection.detach().clone())

        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.gru = nn.GRU(obs_dim + action_dim, hidden_dim, num_layers=1, batch_first=True)
            self.code_proj = nn.Sequential(nn.Linear(hidden_dim, code_dim), nn.LayerNorm(code_dim), nn.GELU())
            self.pred_head = nn.Linear(hidden_dim, self.target_dim)
            self.y_readout = nn.Linear(code_dim, y_dim)

    def phi(self, future: torch.Tensor) -> torch.Tensor:
        return (future.detach() @ self.phi_projection).reshape(future.shape[0], self.target_dim)

    def encode_sequence(self, seq_obs: torch.Tensor, seq_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([seq_obs, seq_action], dim=-1)
        out, _ = self.gru(x)
        h_last = out[:, -1, :]
        code = self.code_proj(h_last)
        return h_last, code

    def forward(self, seq_obs: torch.Tensor, seq_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_last, code = self.encode_sequence(seq_obs, seq_action)
        pred = self.pred_head(h_last)
        y_hat = self.y_readout(code.detach())
        return pred, code, y_hat
