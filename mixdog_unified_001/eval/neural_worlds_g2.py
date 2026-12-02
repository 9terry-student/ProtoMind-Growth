"""EVALUATOR_ONLY nonlinear multi-source multi-era world and unhandicapped MatchedStrongGRU for G-MIXDOG-02.

Provenance: EXTERNAL_RESEARCH_AGENT / EVALUATOR_ONLY (strictly forbidden for core/ to import).

Key fixes over G-MIXDOG-01 (`eval/neural_worlds.py`):
1. Strict (O_t, A_t) boundary symmetry: EraTrajectoriesG2 does NOT expose evaluator `context_ids`
   to any learning arm (neither JEPA nor GRU receives hidden regime labels).
2. Two-sided downstream evaluation:
   - `y2_novel`: unseen target governed by the target-era novel law s3.
   - `y_bg_control`: unseen background target governed strictly by known background sources (s0, s1),
     orthogonal to s3, to test non-catastrophic slab preservation of Slab+Innov readouts.
3. Era 6 (second unseen target era with a distinct novel s3 law) for cross-era transfer & empirical drift.
4. Unhandicapped `MatchedStrongGRU`: `code_proj` is wired DIRECTLY into the future-prediction
   bottleneck (`h -> code_proj -> pred_head`), receiving 100% of future-prediction gradients, and
   both `code (14D)` and `hidden (48D)` representations are exposed for fair evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class EraTrajectoriesG2:
    # Observable streams (Core-visible)
    obs: np.ndarray            # (n, obs_dim)
    action: np.ndarray         # (n, action_dim)
    future: np.ndarray         # (n, horizon, obs_dim)
    seq_obs: np.ndarray        # (n, seq_len, obs_dim)
    seq_action: np.ndarray     # (n, seq_len, action_dim)
    # Evaluator-only ground truth & post-training few-shot targets
    latents: np.ndarray        # (n, 8) EVALUATOR_ONLY
    y2_novel: np.ndarray       # (n, 1) novel-law target (only n_few revealed post-training)
    y_bg_control: np.ndarray   # (n, 1) known-background safety control target (s0, s1 only)


class NonlinearWorldG2:
    """Nonlinear 4-source multi-era dynamical world for G-MIXDOG-02 (DEV seeds 996013-996036)."""

    OBS_DIM = 12
    ACTION_DIM = 2
    LATENT_DIM = 8
    HORIZON = 2
    SEQ_LEN = 4

    def __init__(self, root_seed: int) -> None:
        self.root_seed = int(root_seed)
        rng = np.random.default_rng(self.root_seed)

        Q_obs, _ = np.linalg.qr(rng.normal(size=(self.OBS_DIM, self.LATENT_DIM)))
        self.M0 = Q_obs * rng.uniform(0.85, 1.15, size=(1, self.LATENT_DIM))
        self.M1 = rng.normal(0.0, 0.7, size=(self.OBS_DIM, self.LATENT_DIM))

        # Shared background nonlinear dynamics (s0, s1, s2) across all eras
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

        # Prior eras (1..4): distinct weak s3 laws
        self.prior_s3_laws = [0.45 * rng.normal(0.0, 0.5, size=(2, 2)) for _ in range(4)]

        # Target Era 5: novel nonlinear s3 law #1
        theta3 = float(rng.uniform(0.3, 0.8))
        c3, sn3 = np.cos(theta3), np.sin(theta3)
        self.A3_era5 = 0.72 * np.array([[c3, -sn3], [sn3, c3]], dtype=float)
        self.W3_era5_s1 = rng.normal(0.0, 0.30, size=(2, 2))
        self.B3_era5 = rng.normal(0.0, 0.25, size=(2, 2))

        # Target Era 6: distinct novel nonlinear s3 law #2 (cross-era transfer probe)
        theta4 = float(rng.uniform(0.85, 1.35))
        c4, sn4 = np.cos(theta4), np.sin(theta4)
        self.A3_era6 = 0.74 * np.array([[c4, -sn4], [sn4, c4]], dtype=float)
        self.W3_era6_s1 = rng.normal(0.0, 0.32, size=(2, 2))
        self.B3_era6 = rng.normal(0.0, 0.25, size=(2, 2))

        # Unseen novel target y2_novel (governed by s3 + subtle s3*s1 interaction)
        w3 = rng.normal(size=(2,))
        self.w_y2 = w3 / max(float(np.linalg.norm(w3)), 1e-8)
        self.Q_y2 = rng.normal(0.0, 0.45, size=(2, 2))

        # Unseen background safety target y_bg_control (governed strictly by known background s0, s1)
        wbg = rng.normal(size=(4,))
        self.w_ybg = wbg / max(float(np.linalg.norm(wbg)), 1e-8)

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
        s0_next = self.A0 @ s0 + 0.35 * np.tanh(self.W0_nl @ s0) + rng.normal(0.0, 0.35, size=2)
        s1_next = (
            self.A1 @ s1
            + self.B1 @ a
            + 0.30 * np.tanh(self.W1_nl @ np.concatenate([s1, a]))
            + rng.normal(0.0, 0.20, size=2)
        )
        s2_next = self.A2 @ s2 + rng.normal(0.0, 0.35 * self.ctx_scales[ctx], size=2)

        if era_id < 5:
            A_e = self.prior_s3_laws[era_id % len(self.prior_s3_laws)]
            s3_next = 0.35 * np.tanh(A_e @ s3) + rng.normal(0.0, 0.25, size=2)
        elif era_id == 5:
            s3_next = (
                self.A3_era5 @ s3
                + 0.35 * np.tanh(self.W3_era5_s1 @ s1 + self.B3_era5 @ a)
                + rng.normal(0.0, 0.28, size=2)
            )
        else:
            s3_next = (
                self.A3_era6 @ s3
                + 0.35 * np.tanh(self.W3_era6_s1 @ s1 + self.B3_era6 @ a)
                + rng.normal(0.0, 0.28, size=2)
            )
        return np.concatenate([s0_next, s1_next, s2_next, s3_next])

    def sample_era(
        self,
        era_id: int,
        n_samples: int,
        split_seed_offset: int = 0,
        bg_scale: float = 1.0,
    ) -> EraTrajectoriesG2:
        rng = np.random.default_rng(self.root_seed * 131 + era_id * 41 + split_seed_offset * 17)
        n_episodes = max(n_samples // 20, 1)
        ep_len = int(np.ceil(n_samples / n_episodes))
        total_steps = ep_len + self.SEQ_LEN + self.HORIZON

        obs_list, act_list, fut_list = [], [], []
        seq_obs_list, seq_act_list = [], []
        lat_list, y2_list, ybg_list = [], [], []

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
                lat_list.append(ep_s_arr[t])

                s3_next = ep_s_arr[t + 1, 6:8]
                s3_cur = ep_s_arr[t, 6:8]
                s1_cur = ep_s_arr[t, 2:4]
                y2_val = (
                    float(self.w_y2 @ s3_next)
                    + 0.45 * float(np.tanh(s3_cur @ self.Q_y2 @ s1_cur))
                    + float(rng.normal(0.0, 0.08))
                )
                y2_list.append([y2_val])

                s01_next = ep_s_arr[t + 1, 0:4]
                ybg_val = float(self.w_ybg @ s01_next) + float(rng.normal(0.0, 0.08))
                ybg_list.append([ybg_val])

        return EraTrajectoriesG2(
            obs=np.asarray(obs_list[:n_samples], dtype=np.float32),
            action=np.asarray(act_list[:n_samples], dtype=np.float32),
            future=np.asarray(fut_list[:n_samples], dtype=np.float32),
            seq_obs=np.asarray(seq_obs_list[:n_samples], dtype=np.float32),
            seq_action=np.asarray(seq_act_list[:n_samples], dtype=np.float32),
            latents=np.asarray(lat_list[:n_samples], dtype=np.float32),
            y2_novel=np.asarray(y2_list[:n_samples], dtype=np.float32),
            y_bg_control=np.asarray(ybg_list[:n_samples], dtype=np.float32),
        )


def evaluate_linear_source_probes_g2(
    z_train: np.ndarray,
    latents_train: np.ndarray,
    z_test: np.ndarray,
    latents_test: np.ndarray,
    ridge: float = 1e-2,
) -> Dict[str, float]:
    """EVALUATOR_ONLY linear ridge R^2 probes for each latent source individually + aggregate."""
    Ztr = np.asarray(z_train, dtype=np.float64)
    Zte = np.asarray(z_test, dtype=np.float64)
    mean_z = Ztr.mean(axis=0, keepdims=True)
    std_z = np.maximum(Ztr.std(axis=0, keepdims=True), 1e-6)
    Ztr_n = np.concatenate([(Ztr - mean_z) / std_z, np.ones((Ztr.shape[0], 1))], axis=1)
    Zte_n = np.concatenate([(Zte - mean_z) / std_z, np.ones((Zte.shape[0], 1))], axis=1)
    eye = np.eye(Ztr_n.shape[1]) * ridge
    eye[-1, -1] = 1e-8
    A = Ztr_n.T @ Ztr_n + eye

    slices = {
        "s0_passive_osc": slice(0, 2),
        "s1_action": slice(2, 4),
        "s2_passive_ctx": slice(4, 6),
        "s3_new_law": slice(6, 8),
    }
    out: Dict[str, float] = {}
    for name, sl in slices.items():
        Ytr = np.asarray(latents_train[:, sl], dtype=np.float64)
        Yte = np.asarray(latents_test[:, sl], dtype=np.float64)
        W = np.linalg.solve(A, Ztr_n.T @ Ytr)
        pred = Zte_n @ W
        ss_res = float(np.sum((Yte - pred) ** 2))
        ss_tot = float(np.sum((Yte - Yte.mean(axis=0, keepdims=True)) ** 2))
        out[name] = float(1.0 - ss_res / max(ss_tot, 1e-12))
    out["other_sources_mean"] = float(np.mean([out["s0_passive_osc"], out["s2_passive_ctx"], out["s3_new_law"]]))
    out["all_sources_mean"] = float(np.mean([out[k] for k in slices]))
    out["min_source_r2"] = float(min(out[k] for k in slices))
    return out


class MatchedStrongGRU(nn.Module):
    """Unhandicapped sequential GRU baseline with bottleneck `code_proj` directly in prediction path.

    Fixes G-MIXDOG-01 P2-6 completely:
      `h = gru(seq)[:, -1, :] -> code = tanh(code_proj(h)) -> pred = pred_head(code)`
    so `code_proj` receives 100% of the future-prediction gradient. Both `code (14D)` and
    full `hidden (hidden_dim)` are exposed with isolated detached y-readouts for fair comparison.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        horizon: int,
        y_dim: int,
        phi_projection: torch.Tensor,
        hidden_dim: int = 44,
        code_dim: int = 14,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.phi_dim = int(phi_projection.shape[1])
        self.target_dim = self.horizon * self.phi_dim
        self.hidden_dim = int(hidden_dim)
        self.code_dim = int(code_dim)
        self.register_buffer("phi_projection", phi_projection.clone())
        with torch.random.fork_rng():
            torch.manual_seed(int(seed))
            self.gru = nn.GRU(obs_dim + action_dim, hidden_dim, batch_first=True)
            self.code_proj = nn.Linear(hidden_dim, code_dim)
            # Bottleneck-wired predictor: future prediction flows THROUGH code_proj!
            self.pred_head = nn.Linear(code_dim, self.target_dim)
            self.y_readout_code = nn.Linear(code_dim, y_dim)
            self.y_readout_hidden = nn.Linear(hidden_dim, y_dim)

    def phi(self, future: torch.Tensor) -> torch.Tensor:
        return (future @ self.phi_projection).reshape(future.shape[0], self.target_dim)

    def encode_sequence(self, seq_obs: torch.Tensor, seq_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([seq_obs, seq_action], dim=-1)
        out, _ = self.gru(x)
        h = out[:, -1, :]
        code = torch.tanh(self.code_proj(h))
        return h, code

    def forward(
        self, seq_obs: torch.Tensor, seq_action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, code = self.encode_sequence(seq_obs, seq_action)
        pred = self.pred_head(code)
        y_code = self.y_readout_code(code.detach())
        y_hidden = self.y_readout_hidden(h.detach())
        return pred, code, h, y_code, y_hidden
