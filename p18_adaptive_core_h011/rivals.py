"""Strong Fair Baselines & Historical Benchmarks for P18 H011 (Testing H11-F).

STRICT INFORMATION BOUNDARY:
- NEVER imports world.py or evaluator.py.
- NEVER accepts or inspects `family`, true dependency masks, shift times, or hidden labels.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p18_adaptive_core_h011.core import encode_xa, rows_to_tensors
from p18_wdg02_h010.core import Core as H010FrozenCoreImpl

torch.set_num_threads(1)
try:
    torch.use_deterministic_algorithms(True)
except Exception:
    pass


# =============================================================================
# 1. HISTORICAL H010 FROZEN CORE WRAPPER (BENCHMARK ONLY)
# =============================================================================


class H010FrozenCoreAdapter:
    """Wraps H010's untouched Core as a fixed historical baseline in Phase 1."""

    def __init__(self, seed: int):
        self.core = H010FrozenCoreImpl(int(seed))

    def learn_stage(self, stage: str, rows: List[Dict[str, Any]]) -> None:
        self.core.learn(stage, rows, mode="recursive", flat=False)

    def predict(self, stage: str, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        return self.core.predict(stage, np.asarray(x, dtype=float), np.asarray(a, dtype=int))

    def predict_next(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        return np.clip(self.core.step_predict(np.asarray(x, dtype=float), np.asarray(a, dtype=int)), -1.6, 1.6)

    def param_count(self) -> int:
        return int(
            sum(len(n.coef) for n in self.core.nodes.values())
            + self.core.w.size
            + self.core.b.size
            + (self.core.transition.size if self.core.transition is not None else 0)
        )


# =============================================================================
# 2. EXPANDED FIXED FEATURE BASELINE (64 RFF + DEGREE-2 POLY RIDGE)
# =============================================================================


class ExpandedFixedRFFBaseline:
    """Expanded fixed-feature ridge baseline (64 RFF + quadratic interactions) testing whether larger fixed basis suffices."""

    def __init__(self, seed: int, n_rff: int = 64, reg: float = 0.20):
        self.seed = int(seed)
        self.n_rff = int(n_rff)
        self.reg = float(reg)
        rng = np.random.default_rng(self.seed * 79 + 19)
        self.W = rng.normal(0.0, 1.25, (7, self.n_rff))
        self.b = rng.uniform(-math.pi, math.pi, self.n_rff)
        self.stage_w: Dict[str, np.ndarray] = {}
        self.trans_w: Optional[np.ndarray] = None
        self.rows: Dict[str, List[Dict[str, Any]]] = {}

    def _phi(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        a_oh = np.eye(3)[np.asarray(a, dtype=int).reshape(-1)]
        joined = np.column_stack([a_oh, x])
        # Degree-2 cross terms of x
        cross = [x[:, i] * x[:, j] for i in range(x.shape[1]) for j in range(i, x.shape[1])]
        rff = np.cos(joined @ self.W + self.b) * math.sqrt(2.0 / self.n_rff)
        return np.column_stack([np.ones(len(x)), joined, np.column_stack(cross), rff])

    def _fit_ridge(self, Phi: np.ndarray, Y: np.ndarray, reg: float) -> np.ndarray:
        return np.linalg.solve(Phi.T @ Phi + reg * np.eye(Phi.shape[1]), Phi.T @ Y)

    def learn_stage(self, stage: str, rows: List[Dict[str, Any]]) -> None:
        self.rows[stage] = copy.deepcopy(rows)
        xs = np.asarray([r["x"] for r in rows], dtype=float)
        as_ = np.asarray([int(r["a"]) for r in rows], dtype=int)
        ys = np.asarray([r["y"] for r in rows], dtype=float)
        self.stage_w[stage] = self._fit_ridge(self._phi(xs, as_), ys, self.reg)

        all_r = [r for rs in self.rows.values() for r in rs if "x_next" in r]
        if all_r:
            tx = np.asarray([r["x"] for r in all_r], dtype=float)
            ta = np.asarray([int(r["a"]) for r in all_r], dtype=int)
            tn = np.asarray([r["x_next"] for r in all_r], dtype=float)
            self.trans_w = self._fit_ridge(self._phi(tx, ta), tn, 0.15)

    def predict(self, stage: str, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        return self._phi(x, a) @ self.stage_w[stage]

    def predict_next(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        assert self.trans_w is not None
        return np.clip(self._phi(x, a) @ self.trans_w, -1.6, 1.6)

    def param_count(self) -> int:
        tot = sum(w.size for w in self.stage_w.values()) + self.W.size + self.b.size
        if self.trans_w is not None:
            tot += self.trans_w.size
        return int(tot)


# =============================================================================
# 3. NEURAL RIVALS: ADAPTIVE_DENSE, CAPACITY_MATCH, REPLAY_NEURAL, MODULAR_NEURAL, MODULAR_SMALL
# =============================================================================


class MultiStageNeuralRival:
    """Unified fair PyTorch neural rival covering Phase 1 & Phase 2 dense/replay/modular/capacity-matched arms."""

    def __init__(self, seed: int, arm: str, out_dim: int = 2):
        self.seed = int(seed)
        self.arm = str(arm)
        self.out_dim = int(out_dim)
        torch.manual_seed(self.seed * 47 + 11)

        if self.arm == "MODULAR_SMALL":
            self.width, self.steps, self.modular = 12, 80, True
        elif self.arm == "MODULAR_NEURAL":
            self.width, self.steps, self.modular = 32, 110, True
        elif self.arm == "REPLAY_NEURAL":
            self.width, self.steps, self.modular = 32, 110, False
        elif self.arm in ("ADAPTIVE_DENSE", "DENSE_BASELINE"):
            self.width, self.steps, self.modular = 28, 110, False
        elif self.arm == "CAPACITY_MATCH":
            self.width, self.steps, self.modular = 40, 120, False
        else:
            raise ValueError(f"Unknown neural rival arm: {self.arm}")

        self.shared = nn.Sequential(
            nn.Linear(7, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
            nn.Tanh(),
        )
        self.heads = nn.ModuleDict()
        self.trans_net = nn.Sequential(
            nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 4)
        )
        self.rows: Dict[str, List[Dict[str, Any]]] = {}
        self.total_opt_steps = 0

    def _forward(self, stage: str, X: torch.Tensor) -> torch.Tensor:
        z = self.shared(X)
        if self.modular:
            old = [
                self.heads[k](torch.cat([z, z.new_zeros((len(z), 6))], dim=1))
                for k in sorted(self.heads.keys())
                if k < stage
            ][-3:]
            aux = torch.cat(old, dim=1) if old else z.new_zeros((len(z), 0))
            pad = z.new_zeros((len(z), max(0, 6 - aux.shape[1])))
            z = torch.cat([z, aux[:, :6], pad], dim=1)
        return self.heads[stage](z)

    def learn_stage(self, stage: str, rows: List[Dict[str, Any]]) -> None:
        self.rows[stage] = copy.deepcopy(rows)
        if stage not in self.heads:
            in_h = self.width + (6 if self.modular else 0)
            self.heads[stage] = nn.Sequential(
                nn.Linear(in_h, max(8, self.width // 2)),
                nn.Tanh(),
                nn.Linear(max(8, self.width // 2), self.out_dim),
            )
        ds = {k: rows_to_tensors(rs)[:2] for k, rs in self.rows.items()}
        torch.manual_seed(self.seed * 47 + ord(stage))
        params = list(self.shared.parameters()) + list(self.heads.parameters())
        opt = torch.optim.AdamW(params, lr=0.011, weight_decay=3e-3)
        for _ in range(self.steps):
            opt.zero_grad()
            losses = {k: F.mse_loss(self._forward(k, xk), yk) for k, (xk, yk) in ds.items()}
            # REPLAY_NEURAL & MODULAR_* replay prior stages; DENSE_BASELINE / CAPACITY_MATCH also get equal replay!
            loss = losses[stage] + 0.25 * sum(v for k, v in losses.items() if k != stage)
            loss.backward()
            opt.step()
        self.total_opt_steps += self.steps

        all_r = [r for rs in self.rows.values() for r in rs if "x_next" in r]
        if all_r:
            X, _, XN = rows_to_tensors(all_r)
            assert XN is not None
            opt_t = torch.optim.AdamW(self.trans_net.parameters(), lr=0.012, weight_decay=2e-3)
            for _ in range(90):
                opt_t.zero_grad()
                F.mse_loss(self.trans_net(X), XN).backward()
                opt_t.step()
            self.total_opt_steps += 90

    def predict(self, stage: str, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        self.shared.eval()
        self.heads.eval()
        with torch.no_grad():
            return self._forward(stage, X).numpy().astype(float)

    def predict_next(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        self.trans_net.eval()
        with torch.no_grad():
            return np.clip(self.trans_net(X).numpy().astype(float), -1.6, 1.6)

    def param_count(self) -> int:
        return int(
            sum(p.numel() for p in self.shared.parameters())
            + sum(p.numel() for p in self.heads.parameters())
            + sum(p.numel() for p in self.trans_net.parameters())
        )


# =============================================================================
# 4. PHASE 3 NEURAL REVISION RIVALS (FULL_NN_RETRAIN, EXPERIENCE_REPLAY_NN)
# =============================================================================


class Phase3NeuralRevisionRival:
    """Dense multi-output MLP trained on init, then adapted via FULL_NN_RETRAIN or EXPERIENCE_REPLAY_NN."""

    def __init__(self, seed: int, arm: str, n_outputs: int = 3):
        self.seed = int(seed)
        self.arm = str(arm)
        self.n_outputs = int(n_outputs)
        torch.manual_seed(self.seed * 67 + 9)
        self.net = nn.Sequential(
            nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, self.n_outputs)
        )
        self.trans_net = nn.Sequential(nn.Linear(7, 20), nn.SiLU(), nn.Linear(20, 4))
        self.init_rows: List[Dict[str, Any]] = []

    def fit_init(self, rows: List[Dict[str, Any]]) -> None:
        self.init_rows = copy.deepcopy(rows)
        X, Y, XN = rows_to_tensors(rows)
        torch.manual_seed(self.seed * 67 + 11)
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.015, weight_decay=2e-3)
        for _ in range(170):
            opt.zero_grad()
            F.mse_loss(self.net(X), Y).backward()
            opt.step()
        if XN is not None:
            opt_t = torch.optim.AdamW(self.trans_net.parameters(), lr=0.015, weight_decay=2e-3)
            for _ in range(80):
                opt_t.zero_grad()
                F.mse_loss(self.trans_net(X), XN).backward()
                opt_t.step()

    def adapt(self, adapt_rows: List[Dict[str, Any]]) -> None:
        Xa, Ya, _ = rows_to_tensors(adapt_rows)
        torch.manual_seed(self.seed * 67 + 31)
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.014, weight_decay=2e-3)
        if self.arm == "FULL_NN_RETRAIN":
            for _ in range(130):
                opt.zero_grad()
                F.mse_loss(self.net(Xa), Ya).backward()
                opt.step()
        else:  # EXPERIENCE_REPLAY_NN
            Xi, Yi, _ = rows_to_tensors(self.init_rows)
            for _ in range(130):
                opt.zero_grad()
                loss = F.mse_loss(self.net(Xa), Ya) + 0.35 * F.mse_loss(self.net(Xi), Yi)
                loss.backward()
                opt.step()

    def adapt_return(self, return_rows: List[Dict[str, Any]]) -> None:
        self.adapt(return_rows)

    def predict(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        self.net.eval()
        with torch.no_grad():
            return self.net(X).numpy().astype(float)

    def predict_next(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        self.trans_net.eval()
        with torch.no_grad():
            return np.clip(self.trans_net(X).numpy().astype(float), -1.6, 1.6)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()) + sum(p.numel() for p in self.trans_net.parameters()))
