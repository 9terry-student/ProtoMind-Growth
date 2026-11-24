"""Strong Fair Rivals for P18 H009 (Testing H9-D General Learner Sufficiency & H9-A Baselines).

STRICT INFORMATION BOUNDARY:
- NEVER imports world.py or evaluator.py.
- NEVER accepts or inspects any `family` parameter in any class, function, or method.
- Deterministic single-threaded PyTorch (`torch.set_num_threads(1)`, deterministic algorithms).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
try:
    torch.use_deterministic_algorithms(True)
except Exception:
    pass


def _encode_xa(x: np.ndarray, a: int, n_actions: int = 3) -> np.ndarray:
    a_oh = np.zeros(n_actions, dtype=np.float32)
    a_oh[int(a)] = 1.0
    return np.concatenate([np.asarray(x, dtype=np.float32), a_oh])


# =============================================================================
# PHASE 1 & PHASE 4 NEURAL RIVALS (H9-D)
# =============================================================================


class _MultiDomainMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_stages: int = 4):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim + n_stages, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x))


class ReplayNeuralWithRevision:
    """REPLAY_NEURAL_WITH_REVISION: PyTorch multi-domain MLP trained with experience replay
    across A -> B -> C [-> D] plus equal shift-triggered revision on D.
    """

    STAGE_MAP = {"A": 0, "B": 1, "C": 2, "D": 3}

    def __init__(self, seed: int = 0, dim: int = 4, n_actions: int = 3, out_dim: int = 3, hidden: int = 36):
        self.seed = int(seed)
        self.dim = int(dim)
        self.n_actions = int(n_actions)
        self.out_dim = int(out_dim)
        self.hidden = int(hidden)

        torch.manual_seed(self.seed * 43 + 7)
        self.net = _MultiDomainMLP(dim + n_actions, hidden, out_dim, n_stages=4)
        self.trans_net = _MultiDomainMLP(dim + n_actions, 24, dim, n_stages=4)
        self.replay_buffer: Dict[str, List[Dict[str, Any]]] = {}
        self.revision_history: List[Dict[str, Any]] = []
        self.n_queries_total = 0

    def _make_tensors(self, stage: str, rows: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        s_oh = np.zeros(4, dtype=np.float32)
        s_oh[self.STAGE_MAP.get(stage, 2)] = 1.0
        xs = np.array([np.concatenate([_encode_xa(r["x"], int(r["a"]), self.n_actions), s_oh]) for r in rows], dtype=np.float32)
        ys = np.array([r["y"] for r in rows], dtype=np.float32)
        xn = None
        if rows and "x_next" in rows[0]:
            xn = np.array([r["x_next"] for r in rows], dtype=np.float32)
        return torch.from_numpy(xs), torch.from_numpy(ys), (torch.from_numpy(xn) if xn is not None else None)

    def learn_stage(self, stage: str, rows: List[Dict[str, Any]], epochs: int = 130) -> Dict[str, Any]:
        self.replay_buffer[stage] = copy.deepcopy(rows)
        self.n_queries_total += len(rows)

        torch.manual_seed(self.seed * 43 + ord(stage))
        # Build joint replay batch (emphasize current stage 2x)
        X_list, Y_list, XN_list = [], [], []
        for st, rlist in self.replay_buffer.items():
            x_t, y_t, xn_t = self._make_tensors(st, rlist)
            reps = 2 if st == stage else 1
            for _ in range(reps):
                X_list.append(x_t)
                Y_list.append(y_t)
                if xn_t is not None:
                    XN_list.append((x_t, xn_t))

        X_all = torch.cat(X_list, dim=0)
        Y_all = torch.cat(Y_list, dim=0)

        opt = torch.optim.Adam(self.net.parameters(), lr=0.015, weight_decay=1e-3)
        loss_fn = nn.MSELoss()
        self.net.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = loss_fn(self.net(X_all), Y_all)
            loss.backward()
            opt.step()

        if XN_list:
            Xt_all = torch.cat([p[0] for p in XN_list], dim=0)
            Yn_all = torch.cat([p[1] for p in XN_list], dim=0)
            opt_t = torch.optim.Adam(self.trans_net.parameters(), lr=0.015, weight_decay=1e-3)
            self.trans_net.train()
            for _ in range(80):
                opt_t.zero_grad()
                loss_t = loss_fn(self.trans_net(Xt_all), Yn_all)
                loss_t.backward()
                opt_t.step()

        return {"stage": stage, "replay_stages": sorted(list(self.replay_buffer.keys()))}

    def learn_continuous_stage_d(self, rows_d: List[Dict[str, Any]], prev_stage: str = "C") -> Dict[str, Any]:
        self.n_queries_total += len(rows_d)
        # Check shift using prev_stage head
        pre_preds = np.array([self.predict(prev_stage, np.asarray(r["x"]), int(r["a"])) for r in rows_d])
        y_d = np.array([r["y"] for r in rows_d], dtype=float)
        pre_mse = float(np.mean((pre_preds - y_d) ** 2))
        shift_detected = pre_mse > 0.35

        self.replay_buffer["D"] = copy.deepcopy(rows_d)
        if shift_detected:
            # Equal shift-triggered revision: fine-tune strongly on Stage D with Stage D tag
            self.revision_history.append({"stage": "D", "event": "NEURAL_SHIFT_FINETUNE", "pre_mse": pre_mse})
            x_d, y_dt, xn_d = self._make_tensors("D", rows_d)
            opt = torch.optim.Adam(self.net.parameters(), lr=0.018, weight_decay=1e-3)
            loss_fn = nn.MSELoss()
            self.net.train()
            for _ in range(150):
                opt.zero_grad()
                loss = loss_fn(self.net(x_d), y_dt)
                loss.backward()
                opt.step()
            if xn_d is not None:
                opt_t = torch.optim.Adam(self.trans_net.parameters(), lr=0.015, weight_decay=1e-3)
                for _ in range(70):
                    opt_t.zero_grad()
                    loss_fn(self.trans_net(x_d), xn_d).backward()
                    opt_t.step()
        else:
            # No shift -> train jointly on C+D mapped onto stage D tag
            x_c, y_c, _ = self._make_tensors("D", self.replay_buffer.get(prev_stage, []))
            x_d, y_dt, _ = self._make_tensors("D", rows_d)
            X_all = torch.cat([x_c, x_d], dim=0)
            Y_all = torch.cat([y_c, y_dt], dim=0)
            opt = torch.optim.Adam(self.net.parameters(), lr=0.012, weight_decay=1e-3)
            loss_fn = nn.MSELoss()
            for _ in range(110):
                opt.zero_grad()
                loss_fn(self.net(X_all), Y_all).backward()
                opt.step()

        return {"stage": "D", "shift_detected": shift_detected, "pre_mse": pre_mse}

    def predict(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        s_oh = np.zeros(4, dtype=np.float32)
        s_oh[self.STAGE_MAP.get(stage, 2)] = 1.0
        inp = torch.from_numpy(np.concatenate([_encode_xa(x, int(a), self.n_actions), s_oh])[None, :])
        self.net.eval()
        with torch.no_grad():
            return self.net(inp).numpy()[0].astype(float)

    def predict_next(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        s_oh = np.zeros(4, dtype=np.float32)
        s_oh[self.STAGE_MAP.get(stage, 2)] = 1.0
        inp = torch.from_numpy(np.concatenate([_encode_xa(x, int(a), self.n_actions), s_oh])[None, :])
        self.trans_net.eval()
        with torch.no_grad():
            return np.clip(self.trans_net(inp).numpy()[0].astype(float), -1.45, 1.45)

    def predict_holdout(self, stage: str, inputs: List[Dict[str, Any]]) -> Tuple[List[List[float]], List[bool]]:
        preds = [self.predict(stage, np.asarray(r["x"]), int(r["a"])).tolist() for r in inputs]
        return preds, [False] * len(preds)

    def plan_goal(self, stage: str, x0: List[float], reward_weights: List[float], target: float, horizon: int = 3) -> List[int]:
        rw = np.asarray(reward_weights, dtype=float)
        best_ret = -1e18
        best_seq = [0] * horizon

        def rec(depth: int, cur_x: np.ndarray, acc: float, seq: List[int]) -> None:
            nonlocal best_ret, best_seq
            if depth == horizon:
                if acc > best_ret:
                    best_ret = acc
                    best_seq = list(seq)
                return
            for a in range(self.n_actions):
                y_h = self.predict(stage, cur_x, a)
                sc = float(np.dot(rw, y_h))
                nxt = self.predict_next(stage, cur_x, a)
                seq.append(a)
                rec(depth + 1, nxt, acc - ((sc - target) ** 2), seq)
                seq.pop()

        rec(0, np.asarray(x0, dtype=float), 0.0, [])
        return best_seq

    def param_count(self, stage: str = "C") -> int:
        return int(sum(p.numel() for p in self.net.parameters()) + sum(p.numel() for p in self.trans_net.parameters()))


class _BottleneckEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 24, bottleneck: int = 2, out_dim: int = 3):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, bottleneck),
            nn.Tanh(),
        )
        self.head = nn.Linear(bottleneck + in_dim, out_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(x)
        return self.head(torch.cat([z, x], dim=-1))


class _ModularComposerHead(nn.Module):
    """Composes learned embeddings z_A, z_B + bilinear outer products + raw (x, a)."""

    def __init__(self, in_dim: int, z_dim: int, out_dim: int, hidden: int = 24):
        super().__init__()
        # Includes z, z^2, pairwise outer product z_i*z_j, and raw (x, a)
        pair_dim = z_dim * (z_dim - 1) // 2
        comp_in = in_dim + z_dim * 2 + pair_dim
        self.net = nn.Sequential(
            nn.Linear(comp_in, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, xa: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        prods = []
        zd = z.shape[1]
        for i in range(zd):
            for j in range(i + 1, zd):
                prods.append((z[:, i] * z[:, j]).unsqueeze(1))
        parts = [xa, z, z ** 2] + prods
        return self.net(torch.cat(parts, dim=-1))


class ModularNeuralRival:
    """MODULAR_NEURAL: Strong modular PyTorch representation-reuse competitor for H9-D.
    Trains dedicated bottleneck encoder modules E_A on World A and E_B on World B,
    then reuses frozen embeddings [E_A(x,a), E_B(x,a)] inside a bilinear+MLP composer head on C/D,
    with equal shift-triggered revision on D (unfreezing E_A/composer when D shifts).
    """

    def __init__(self, seed: int = 0, dim: int = 4, n_actions: int = 3, out_dim: int = 3):
        self.seed = int(seed)
        self.dim = int(dim)
        self.n_actions = int(n_actions)
        self.out_dim = int(out_dim)
        self.in_dim = dim + n_actions
        self.bottleneck = 2

        torch.manual_seed(self.seed * 73 + 19)
        self.enc_A = _BottleneckEncoder(self.in_dim, hidden=24, bottleneck=self.bottleneck, out_dim=out_dim)
        self.enc_B = _BottleneckEncoder(self.in_dim, hidden=24, bottleneck=self.bottleneck, out_dim=out_dim)
        self.comp_C = _ModularComposerHead(self.in_dim, z_dim=2 * self.bottleneck, out_dim=out_dim, hidden=28)
        self.comp_D: Optional[_ModularComposerHead] = None
        self.trans_nets: Dict[str, nn.Module] = {}
        self.rows: Dict[str, List[Dict[str, Any]]] = {}
        self.revision_history: List[Dict[str, Any]] = []
        self.n_queries_total = 0

    def _to_xy(self, rows: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
        X = np.array([_encode_xa(r["x"], int(r["a"]), self.n_actions) for r in rows], dtype=np.float32)
        Y = np.array([r["y"] for r in rows], dtype=np.float32)
        return torch.from_numpy(X), torch.from_numpy(Y)

    def _fit_trans(self, stage: str, rows: List[Dict[str, Any]]) -> None:
        if not rows or "x_next" not in rows[0]:
            return
        torch.manual_seed(self.seed * 73 + ord(stage) + 300)
        tn = nn.Sequential(nn.Linear(self.in_dim, 24), nn.Tanh(), nn.Linear(24, self.dim))
        X = torch.from_numpy(np.array([_encode_xa(r["x"], int(r["a"]), self.n_actions) for r in rows], dtype=np.float32))
        Yn = torch.from_numpy(np.array([r["x_next"] for r in rows], dtype=np.float32))
        opt = torch.optim.Adam(tn.parameters(), lr=0.015, weight_decay=1e-3)
        loss_fn = nn.MSELoss()
        for _ in range(90):
            opt.zero_grad()
            loss_fn(tn(X), Yn).backward()
            opt.step()
        self.trans_nets[stage] = tn

    def learn_stage(self, stage: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.rows[stage] = copy.deepcopy(rows)
        self.n_queries_total += len(rows)
        X, Y = self._to_xy(rows)
        loss_fn = nn.MSELoss()
        torch.manual_seed(self.seed * 73 + ord(stage))

        if stage == "A":
            opt = torch.optim.Adam(self.enc_A.parameters(), lr=0.018, weight_decay=1e-3)
            self.enc_A.train()
            for _ in range(160):
                opt.zero_grad()
                loss_fn(self.enc_A(X), Y).backward()
                opt.step()
        elif stage == "B":
            opt = torch.optim.Adam(self.enc_B.parameters(), lr=0.018, weight_decay=1e-3)
            self.enc_B.train()
            for _ in range(160):
                opt.zero_grad()
                loss_fn(self.enc_B(X), Y).backward()
                opt.step()
        elif stage == "C":
            self.enc_A.eval()
            self.enc_B.eval()
            with torch.no_grad():
                Z = torch.cat([self.enc_A.encode(X), self.enc_B.encode(X)], dim=-1)
            opt = torch.optim.Adam(self.comp_C.parameters(), lr=0.018, weight_decay=2e-3)
            self.comp_C.train()
            for _ in range(180):
                opt.zero_grad()
                loss_fn(self.comp_C(X, Z), Y).backward()
                opt.step()

        self._fit_trans(stage, rows)
        return {"stage": stage, "module": "MODULAR_NEURAL"}

    def learn_continuous_stage_d(self, rows_d: List[Dict[str, Any]], prev_stage: str = "C") -> Dict[str, Any]:
        self.rows["D"] = copy.deepcopy(rows_d)
        self.n_queries_total += len(rows_d)
        self.comp_D = copy.deepcopy(self.comp_C)

        pre_preds = np.array([self.predict(prev_stage, np.asarray(r["x"]), int(r["a"])) for r in rows_d])
        y_d = np.array([r["y"] for r in rows_d], dtype=float)
        pre_mse = float(np.mean((pre_preds - y_d) ** 2))
        shift_detected = pre_mse > 0.35

        X_d, Y_d = self._to_xy(rows_d)
        loss_fn = nn.MSELoss()
        torch.manual_seed(self.seed * 73 + ord("D"))

        if shift_detected:
            self.revision_history.append({"stage": "D", "event": "MODULAR_UNFREEZE_FINETUNE", "pre_mse": pre_mse})
            # Fine-tune enc_A + comp_D jointly on Stage D while keeping enc_B frozen
            opt = torch.optim.Adam(
                list(self.enc_A.parameters()) + list(self.comp_D.parameters()), lr=0.015, weight_decay=2e-3
            )
            self.enc_A.train()
            self.enc_B.eval()
            self.comp_D.train()
            for _ in range(160):
                opt.zero_grad()
                with torch.no_grad():
                    zb = self.enc_B.encode(X_d)
                z = torch.cat([self.enc_A.encode(X_d), zb], dim=-1)
                loss_fn(self.comp_D(X_d, z), Y_d).backward()
                opt.step()
        else:
            comb = self.rows.get(prev_stage, []) + rows_d
            Xc, Yc = self._to_xy(comb)
            self.enc_A.eval()
            self.enc_B.eval()
            with torch.no_grad():
                Zc = torch.cat([self.enc_A.encode(Xc), self.enc_B.encode(Xc)], dim=-1)
            opt = torch.optim.Adam(self.comp_D.parameters(), lr=0.012, weight_decay=2e-3)
            for _ in range(120):
                opt.zero_grad()
                loss_fn(self.comp_D(Xc, Zc), Yc).backward()
                opt.step()

        self._fit_trans("D", rows_d)
        return {"stage": "D", "shift_detected": shift_detected, "pre_mse": pre_mse}

    def predict(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        X = torch.from_numpy(_encode_xa(x, int(a), self.n_actions)[None, :])
        self.enc_A.eval()
        self.enc_B.eval()
        with torch.no_grad():
            if stage == "A":
                return self.enc_A(X).numpy()[0].astype(float)
            if stage == "B":
                return self.enc_B(X).numpy()[0].astype(float)
            z = torch.cat([self.enc_A.encode(X), self.enc_B.encode(X)], dim=-1)
            head = self.comp_D if (stage == "D" and self.comp_D is not None) else self.comp_C
            head.eval()
            return head(X, z).numpy()[0].astype(float)

    def predict_holdout(self, stage: str, inputs: List[Dict[str, Any]]) -> Tuple[List[List[float]], List[bool]]:
        preds = [self.predict(stage, np.asarray(r["x"]), int(r["a"])).tolist() for r in inputs]
        return preds, [False] * len(preds)

    def plan_goal(self, stage: str, x0: List[float], reward_weights: List[float], target: float, horizon: int = 3) -> List[int]:
        rw = np.asarray(reward_weights, dtype=float)
        tn = self.trans_nets.get(stage)
        best_ret = -1e18
        best_seq = [0] * horizon

        def rec(depth: int, cur_x: np.ndarray, acc: float, seq: List[int]) -> None:
            nonlocal best_ret, best_seq
            if depth == horizon:
                if acc > best_ret:
                    best_ret = acc
                    best_seq = list(seq)
                return
            for a in range(self.n_actions):
                y_h = self.predict(stage, cur_x, a)
                sc = float(np.dot(rw, y_h))
                if tn is not None:
                    tn.eval()
                    with torch.no_grad():
                        nxt = np.clip(
                            tn(torch.from_numpy(_encode_xa(cur_x, a, self.n_actions)[None, :])).numpy()[0].astype(float),
                            -1.45,
                            1.45,
                        )
                else:
                    nxt = cur_x
                seq.append(a)
                rec(depth + 1, nxt, acc - ((sc - target) ** 2), seq)
                seq.pop()

        rec(0, np.asarray(x0, dtype=float), 0.0, [])
        return best_seq

    def param_count(self, stage: str = "C") -> int:
        tot = sum(p.numel() for p in self.enc_A.parameters())
        tot += sum(p.numel() for p in self.enc_B.parameters())
        tot += sum(p.numel() for p in self.comp_C.parameters())
        if stage in self.trans_nets:
            tot += sum(p.numel() for p in self.trans_nets[stage].parameters())
        return int(tot)


# =============================================================================
# PHASE 2 BASELINES (H9-A HIGH-FANOUT BOUNDARY RIVALS)
# =============================================================================


class FanoutBaselineAdapter:
    """Implements all 5 Section 6 baselines for Phase 2 (H9-A):
      - INDEP_RIDGE_REV         : Independent per-channel ridge reset/residual update
      - MULTI_OUTPUT_RIDGE      : Joint multi-output ridge with cross-output covariance shrinkage
      - FIXED_LOWRANK_REV       : Fixed rank-2 reduced-rank regression refit on post-shift
      - HIERARCHICAL_SHRINKAGE  : Empirical-Bayes shrinkage of per-channel updates toward shared update
      - MULTITASK_NEURAL_REV    : PyTorch shared-trunk multi-task MLP fine-tuned on post-shift
    """

    def __init__(self, seed: int, arm: str, K: int, dim: int = 4, n_rff: int = 12):
        self.seed = int(seed)
        self.arm = str(arm)
        self.K = int(K)
        self.dim = int(dim)
        self.n_rff = int(n_rff)
        rng = np.random.default_rng(self.seed * 61 + 11)
        self.W_rff = rng.normal(0.0, 0.85, size=(self.dim + 1, self.n_rff))
        self.b_rff = rng.uniform(0.0, 2.0 * math.pi, size=self.n_rff)
        self.feat_dim = 1 + self.dim + self.n_rff
        self.W_pre = np.zeros((self.feat_dim, self.K), dtype=float)
        self.W_eff = np.zeros((self.feat_dim, self.K), dtype=float)
        self.pre_ch_var = np.ones(self.K, dtype=float) * 0.25
        self.l_pre = np.ones(self.K, dtype=float) / math.sqrt(self.K)

        self.nn_model: Optional[nn.Module] = None
        if self.arm == "MULTITASK_NEURAL_REV":
            torch.manual_seed(self.seed * 83 + self.K)
            self.nn_model = nn.Sequential(
                nn.Linear(self.dim + 1, 24),
                nn.Tanh(),
                nn.Linear(24, 24),
                nn.Tanh(),
                nn.Linear(24, self.K),
            )
            self.nn_pre_state: Optional[Dict[str, Any]] = None

    def _phi(self, x: np.ndarray, a: int) -> np.ndarray:
        xa = np.concatenate([np.asarray(x, dtype=float), [float(a - 1) * 0.6]])
        rff = np.cos(xa @ self.W_rff + self.b_rff) * math.sqrt(2.0 / self.n_rff)
        return np.concatenate([[1.0], np.asarray(x, dtype=float), rff])

    def _xa_nn(self, rows: List[Dict[str, Any]]) -> torch.Tensor:
        arr = np.array(
            [np.concatenate([np.asarray(r["x"], dtype=np.float32), [float(int(r["a"]) - 1) * 0.6]]) for r in rows],
            dtype=np.float32,
        )
        return torch.from_numpy(arr)

    def fit_pre(self, pre_rows: List[Dict[str, Any]]) -> None:
        if self.arm == "MULTITASK_NEURAL_REV":
            assert self.nn_model is not None
            X = self._xa_nn(pre_rows)
            Y = torch.from_numpy(np.array([r["y"] for r in pre_rows], dtype=np.float32))
            opt = torch.optim.Adam(self.nn_model.parameters(), lr=0.015, weight_decay=2e-3)
            loss_fn = nn.MSELoss()
            self.nn_model.train()
            for _ in range(130):
                opt.zero_grad()
                loss_fn(self.nn_model(X), Y).backward()
                opt.step()
            self.nn_pre_state = copy.deepcopy(self.nn_model.state_dict())
            return

        X = np.array([self._phi(r["x"], int(r["a"])) for r in pre_rows])
        Y = np.array([r["y"] for r in pre_rows], dtype=float)
        self.W_pre = np.linalg.solve(X.T @ X + 0.12 * np.eye(X.shape[1]), X.T @ Y)
        self.W_eff = np.copy(self.W_pre)

        split = max(8, int(0.75 * len(pre_rows)))
        W_tr = np.linalg.solve(X[:split].T @ X[:split] + 0.12 * np.eye(X.shape[1]), X[:split].T @ Y[:split])
        R_val = Y[split:] - X[split:] @ W_tr
        self.pre_ch_var = np.maximum(0.04, np.mean(R_val ** 2, axis=0))

        Y_hat = X @ self.W_pre
        _, _, vt = np.linalg.svd(Y_hat - np.mean(Y_hat, axis=0, keepdims=True), full_matrices=False)
        self.l_pre = vt[0]

    def adapt_post(self, post_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n_post = len(post_rows)
        if self.arm == "MULTITASK_NEURAL_REV":
            assert self.nn_model is not None and self.nn_pre_state is not None
            self.nn_model.load_state_dict(copy.deepcopy(self.nn_pre_state))
            if n_post == 0:
                return {"route": "NN_NONE"}
            X = self._xa_nn(post_rows)
            Y = torch.from_numpy(np.array([r["y"] for r in post_rows], dtype=np.float32))
            opt = torch.optim.Adam(self.nn_model.parameters(), lr=0.015, weight_decay=5e-3)
            loss_fn = nn.MSELoss()
            self.nn_model.train()
            steps = 45 if n_post <= 3 else (75 if n_post <= 6 else 110)
            for _ in range(steps):
                opt.zero_grad()
                loss_fn(self.nn_model(X), Y).backward()
                opt.step()
            return {"route": "NN_FINETUNE"}

        self.W_eff = np.copy(self.W_pre)
        if n_post == 0:
            return {"route": "NONE"}

        X = np.array([self._phi(r["x"], int(r["a"])) for r in post_rows])
        Y = np.array([r["y"] for r in post_rows], dtype=float)
        R = Y - X @ self.W_pre

        if self.arm == "INDEP_RIDGE_REV":
            # Independent per-channel ridge update on shifted channels (H008 STATIC_WITH_REVISION)
            lam = 0.35 if n_post <= 6 else 0.15
            per_ch_err = np.mean(R ** 2, axis=0)
            shifted = (per_ch_err / (self.pre_ch_var + 1e-6)) > 1.8
            if np.any(shifted):
                dW = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ R[:, shifted])
                self.W_eff[:, shifted] += dW
            return {"route": "INDEP_RIDGE", "n_revised": int(np.sum(shifted))}

        if self.arm == "MULTI_OUTPUT_RIDGE":
            # Joint multi-output ridge using pre-shift output covariance smoothing
            lam = 0.30 if n_post <= 6 else 0.14
            dW_raw = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ R)
            # Shrink across outputs via pre-shift correlation kernel (0.5 * I + 0.5 * l l^T)
            P_l = np.outer(self.l_pre, self.l_pre)
            smoother = 0.55 * np.eye(self.K) + 0.45 * P_l
            self.W_eff = self.W_pre + dW_raw @ smoother
            return {"route": "MULTI_OUTPUT_RIDGE"}

        if self.arm == "FIXED_LOWRANK_REV":
            # Fixed rank-2 reduced-rank regression on post-shift residuals (always low-rank!)
            lam = 0.25 if n_post <= 6 else 0.12
            dW_ols = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ R)
            Y_hat_r = X @ dW_ols
            u, s, vt = np.linalg.svd(Y_hat_r, full_matrices=False)
            rank = min(2, len(s))
            V_r = vt[:rank].T  # (K, rank)
            self.W_eff = self.W_pre + dW_ols @ (V_r @ V_r.T)
            return {"route": "FIXED_LOWRANK_R2"}

        if self.arm == "HIERARCHICAL_SHRINKAGE":
            # Empirical-Bayes hierarchical shrinkage of per-channel updates toward loading-weighted mean
            lam = 0.28 if n_post <= 6 else 0.14
            dW_indep = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ R)
            # Compute shared-component projection and orthogonal component
            proj = dW_indep @ self.l_pre  # (feat_dim,)
            dW_shared = np.outer(proj, self.l_pre)
            dW_orth = dW_indep - dW_shared
            # Empirical Bayes shrinkage weight tau_sq / (tau_sq + sigma_sq / n_post)
            var_orth = float(np.mean(dW_orth ** 2))
            noise_est = float(np.mean(self.pre_ch_var)) / max(1.0, float(n_post)) * 0.45
            shrink = max(0.0, var_orth - noise_est) / (var_orth + 1e-9)
            self.W_eff = self.W_pre + dW_shared + shrink * dW_orth
            return {"route": "HIERARCHICAL_EB", "eb_shrink": shrink}

        raise ValueError(f"Unknown Phase 2 baseline arm: {self.arm}")

    def predict_batch(self, inputs: List[Dict[str, Any]]) -> np.ndarray:
        if self.arm == "MULTITASK_NEURAL_REV":
            assert self.nn_model is not None
            X = self._xa_nn(inputs)
            self.nn_model.eval()
            with torch.no_grad():
                return self.nn_model(X).numpy().astype(float)
        X = np.array([self._phi(r["x"], int(r["a"])) for r in inputs])
        return X @ self.W_eff

    def param_count(self) -> int:
        if self.arm == "MULTITASK_NEURAL_REV":
            assert self.nn_model is not None
            return int(sum(p.numel() for p in self.nn_model.parameters()))
        return int(self.W_eff.size)
