You are independent Adversarial ProtoMind Reviewer (P6). You NEVER receive Executor numerical outputs or Director implementation hints. Audit executor_source for oracle leakage, seed contamination, and gradient_ownership_contract compliance, and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics and parameter invariance.
Proposal={"ablations":"Compare v101_growth_baseline vs v011_tail_regime_only vs v011_active_probe_only vs v011_full vs v011_no_preserve across fresh disjoint secrets.randbits(63) seeds.","authority_id":"PM-USER-20261116-CONTINUOUS-AUTONOMOUS","competing_hypotheses":"H1: Regime-gated discovery + active boundary probing raises full relation recall and compositional task success while keeping all_pairs false discovery near 0 vs H2: Continual forgetting or false-positive gates degrade compositional generalization.","controls":"v101_growth baseline, no_gate, all_pairs, no_preserve, no_plan_use.","data_split":"Strictly disjoint blind development seeds vs untouched confirmation seeds; zero oracle to learner/planner.","falsifier":"If unseen compositional task success on blind seeds stays < 20% or all_pairs false discovery exceeds 10% across confirmation seeds, reject mechanism.","gradient_ownership_contract":{"forbidden_gradient_paths":["oracle_truth","v09_sparse_backbone"],"frozen_modules":["v09_sparse_backbone"],"trainable_modules":["sgd_head","regime_gate_params","discovered_hinge_blocks"],"update_rule":"adam_on_sgd_head_plus_regime_weighted_conditional_ols_and_frozen_anchor_preservation","verification_method":"Independent Reviewer verifies SHA-256 invariance on v09_sparse_backbone before/after training and recomputes seed-level & ablation metrics."},"hypothesis_id":"H-V011-REGIME-CHANGEPOINT-ARCH-V1","mechanism":"Dual-regime causal architecture without bottom trimming: (1) upper-tail surprise & bidirectional sliding window / action-conditional slice divergence for regime segmentation, (2) active boundary-seeking exploration targeting high-uncertainty candidate slots near estimated threshold, (3) per-regime conditional hinge slot memory with frozen-anchor non-forgetting preservation.","new_gradient":true,"operation":"candidate_v011_regime_architecture","oracle_to_model":false,"output_contract":"Write a standalone reproducible Python script (NumPy/PyTorch allowed, zero oracle leakage to learner/detector/planner). sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. Read raw bytes of sys.argv[1], verify sha256 == sys.argv[2]. Use ONLY dev_seeds from INPUT.json (never frozen confirmation seeds). Save raw per-seed/per-ablation results and model checkpoints inside artifacts_dir. Verify every frozen_modules and trainable_modules entry from proposal['gradient_ownership_contract'] by recording pre_sha256, post_sha256, max_abs_delta, and updated bool. Print final single-line JSON to stdout: {input_sha256:<actual>, metrics:{...}, ablations:{...}, gradient_ownership_audit:{contract_satisfied:bool, modules:{name:{role,pre_sha256,post_sha256,max_abs_delta,updated}}}, checkpoint_manifest:{name:sha256}, raw_artifacts:{name:path}}.","question":"Does regime-consistent context segmentation (CUSUM/change-point weighted sliding fit) + boundary-seeking curiosity exploration recover A/B/C/B_mid/B_branch/D_conv composition without oracle hints?","training":true}
Contracts={"cpu_contract":"Write a standalone reproducible Python script (NumPy/PyTorch allowed, zero oracle leakage to learner/detector/planner). sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. Read raw bytes of sys.argv[1], verify sha256 == sys.argv[2]. Use ONLY dev_seeds from INPUT.json (never frozen confirmation seeds). Save raw per-seed/per-ablation results and model checkpoints inside artifacts_dir. Verify every frozen_modules and trainable_modules entry from proposal['gradient_ownership_contract'] by recording pre_sha256, post_sha256, max_abs_delta, and updated bool. Print final single-line JSON to stdout: {input_sha256:<actual>, metrics:{...}, ablations:{...}, gradient_ownership_audit:{contract_satisfied:bool, modules:{name:{role,pre_sha256,post_sha256,max_abs_delta,updated}}}, checkpoint_manifest:{name:sha256}, raw_artifacts:{name:path}}.","input_schema":"{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, dev_seeds:list[int], excluded_confirmation_seeds:list[int], gradient_ownership_contract:dict, artifacts_dir:str, memory_summary:dict}","operation":"candidate_v011_regime_architecture","port_id":"v011_tail_regime_active_probe_v1","research_mode":true}
ExecutorSourceForStaticAuditOnly=import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn


def _ensure_baseline_path(baseline_root: Path) -> None:
    bstr = str(baseline_root.resolve())
    if bstr not in sys.path:
        sys.path.insert(0, bstr)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _snapshot_state(module: nn.Module) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k, v in sorted(module.state_dict().items()):
        out[k] = v.detach().cpu().numpy().astype(np.float32, copy=True)
    return out


def _hash_state_dict(state: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(state[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def _audit_module(
    role: str,
    pre_state: Dict[str, np.ndarray],
    post_state: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    pre_sha = _hash_state_dict(pre_state)
    post_sha = _hash_state_dict(post_state)
    max_delta = 0.0
    for k, post_arr in post_state.items():
        if k in pre_state and pre_state[k].shape == post_arr.shape:
            d = float(np.max(np.abs(post_arr - pre_state[k]))) if post_arr.size else 0.0
        else:
            d = float(np.max(np.abs(post_arr))) if post_arr.size else 0.0
        if d > max_delta:
            max_delta = d
    for k, pre_arr in pre_state.items():
        if k not in post_state:
            d = float(np.max(np.abs(pre_arr))) if pre_arr.size else 0.0
            if d > max_delta:
                max_delta = d
    updated = bool(pre_sha != post_sha or max_delta > 0.0)
    return {
        "role": role,
        "pre_sha256": pre_sha,
        "post_sha256": post_sha,
        "max_abs_delta": round(max_delta, 10),
        "updated": updated,
    }


class RegimeGateParams(nn.Module):
    def __init__(self, num_slots: int = 30) -> None:
        super().__init__()
        self.slot_logits = nn.Parameter(torch.full((num_slots,), -4.0, dtype=torch.float32))
        self.regime_prior = nn.Parameter(torch.zeros(num_slots, dtype=torch.float32))

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.slot_logits)


def _fit_hinge_1d(
    u: np.ndarray,
    y: np.ndarray,
    noise: float,
    min_rows: int = 10,
    min_active: int = 4,
    min_inactive: int = 2,
) -> Optional[Dict[str, Any]]:
    u = np.asarray(u, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(u) < min_rows or np.ptp(u) < 0.35:
        return None
    candidates = np.unique(np.quantile(u, np.linspace(0.15, 0.75, 31)))
    th = np.asarray(candidates, dtype=np.float64)
    active = u[:, None] > th + 0.04
    inactive = u[:, None] < th - 0.02
    na = active.sum(axis=0)
    ni = inactive.sum(axis=0)
    max_act = np.max(np.where(active, u[:, None], -np.inf), axis=0)
    min_act = np.min(np.where(active, u[:, None], np.inf), axis=0)
    spread = np.where(na >= 2, max_act - min_act, -1.0)
    phi = np.maximum(u[:, None] - th, 0.0)
    denom = np.sum(phi * phi, axis=0) + 1e-8
    c = (phi.T @ y) / denom
    mse = np.mean((y[:, None] - phi * c) ** 2, axis=0)
    before = float(np.mean(y * y))
    inact_mse = np.sum(inactive * (y[:, None] ** 2), axis=0) / np.maximum(ni, 1)
    valid = (
        (na >= min_active)
        & (ni >= min_inactive)
        & (spread >= 0.18)
        & (c > 0.15)
        & (c < 5.0)
        & (before - mse >= max(0.003, 0.80 * before))
        & (inact_mse <= max(0.0036, 4.0 * (noise ** 2)))
    )
    if not valid.any():
        return None
    idx = int(np.argmin(np.where(valid, mse, np.inf)))
    return {
        "th": float(th[idx]),
        "c": float(c[idx]),
        "mse": float(mse[idx]),
        "init_mse": before,
        "active": int(na[idx]),
        "inactive": int(ni[idx]),
    }


def _fit_relation(
    x: np.ndarray,
    y: np.ndarray,
    noise: np.ndarray,
    min_rows: int = 10,
    min_active: int = 4,
    min_inactive: int = 2,
) -> Optional[Dict[str, Any]]:
    best = None
    for d in range(y.shape[1]):
        if float(np.mean(y[:, d] ** 2)) < 0.002:
            continue
        for k in range(x.shape[1]):
            if float(np.ptp(x[:, k])) < 0.35:
                continue
            for direction in (1.0, -1.0):
                u_dir = direction * x[:, k]
                for sign in (1.0, -1.0):
                    fit = _fit_hinge_1d(
                        u_dir,
                        sign * y[:, d],
                        float(noise[d]),
                        min_rows=min_rows,
                        min_active=min_active,
                        min_inactive=min_inactive,
                    )
                    if fit is None:
                        continue
                    gain = fit["init_mse"] - fit["mse"]
                    if best is None or gain > best["gain"]:
                        best = {
                            "k": int(k),
                            "d": int(d),
                            "s_dir": float(direction),
                            "th": float(fit["th"]),
                            "c": float(sign * fit["c"]),
                            "gain": float(gain),
                            "fit_active": int(fit["active"]),
                            "fit_inactive": int(fit["inactive"]),
                        }
    return best


def _make_hinge_block(spec: Dict[str, Any]) -> np.ndarray:
    w = np.zeros((19, 6), dtype=np.float32)
    k = int(spec["k"])
    d = int(spec["d"])
    if spec["s_dir"] >= 0:
        w[1 + k, d] = float(spec["c"])
    else:
        w[7 + k, d] = float(spec["c"])
    w[13 + k, d] = float(-spec["th"])
    return w


def _eval_hinge_block(x_obs: np.ndarray, w: np.ndarray) -> np.ndarray:
    x6 = x_obs[:, :6, None]
    shift = w[13:19, :][None, :, :]
    pos_act = np.maximum(x6 + shift, 0.0)
    neg_act = np.maximum(-x6 + shift, 0.0)
    return (w[0:1, :] + (w[1:7, :][None] * pos_act + w[7:13, :][None] * neg_act).sum(axis=1)).astype(np.float32)


class BlindRegimeLearner:
    """Cycle 5 Dual-Regime Causal Learner (zero oracle leakage)."""

    NON_SELF_SLOTS = tuple(
        s for s in range(5, 30) if (s - 5) // 5 != (s - 5) % 5
    )

    def __init__(
        self,
        condition: str,
        v09_backbone: Any,
        seed: int,
        features_fn: Callable[[np.ndarray], np.ndarray],
        prediction_cls: Any,
        sparse_cls: Any,
        advance_fn: Callable[[np.ndarray, Any, np.ndarray], np.ndarray],
        initial_fn: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        self.condition = condition
        self.use_regime_seg = condition in (
            "v011_tail_regime_only",
            "v011_full",
            "v011_no_preserve",
            "v011_no_gate",
        )
        self.use_active_probe = condition in (
            "v011_active_probe_only",
            "v011_full",
            "v011_no_preserve",
            "v011_no_gate",
        )
        self.use_preserve = condition in (
            "v011_tail_regime_only",
            "v011_active_probe_only",
            "v011_full",
            "v011_no_gate",
        )
        self.use_gate = condition != "v011_no_gate"

        self.v09_sparse_backbone = v09_backbone
        self.base = prediction_cls(v09_backbone, (), ())
        self.features_fn = features_fn
        self.advance_fn = advance_fn
        self.initial_fn = initial_fn

        torch.manual_seed(int(seed) + 7)
        self.rng = np.random.default_rng(int(seed) + 13)

        self.sgd_head = sparse_cls(set(range(30)), hinge_mode=False)
        self.discovered_hinge_blocks = sparse_cls(set(range(30)), hinge_mode=True)
        self.regime_gate_params = RegimeGateParams(30)

        self.sgd_optimizer = torch.optim.Adam(self.sgd_head.parameters(), lr=0.006)
        self.gate_optimizer = torch.optim.Adam(self.regime_gate_params.parameters(), lr=0.22)

        self.gamma = np.zeros(6, dtype=np.float32)
        self.driver_axis = np.arange(6, dtype=np.int32)
        self.use_outcome_node = False
        self.node_bank_x: Dict[int, np.ndarray] = {a: np.zeros((0, 6), dtype=np.float32) for a in range(5)}
        self.node_bank_r: Dict[int, np.ndarray] = {a: np.zeros((0, 6), dtype=np.float32) for a in range(5)}
        self.node_lut = np.zeros((5, 1025, 6), dtype=np.float32)

        self.episodes: List[Dict[str, Any]] = []
        self.discovered_specs: Dict[int, Dict[str, Any]] = {}
        self.anchor_memory: Dict[int, Dict[str, Any]] = {}
        self.active_slots: set[int] = set()
        self.events: List[Dict[str, Any]] = []
        self.detected_changepoints: List[int] = []
        self.current_seg_start = 0

        # Active probing trackers (strictly numeric observation statistics)
        self.regime_visits: Dict[int, int] = {s: 0 for s in self.NON_SELF_SLOTS}
        self.regime_tail_err: Dict[int, float] = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.tentative_specs: Dict[int, Dict[str, Any]] = {}
        self.tentative_counts: Dict[int, Tuple[int, int]] = {}
        self._planned_t1_action: Optional[int] = None

        self.updates = 0
        self.gate_updates = 0

    def _prepare(self, x: np.ndarray, a: np.ndarray, source: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        base, _, _ = self.base.predict(x, a, source)
        target_action = np.asarray(a, dtype=np.int64)
        prior = np.where(np.sum(x[:, 18:23], axis=1) > 0, np.argmax(x[:, 18:23], axis=1), -1)
        route = np.zeros((len(target_action), 30), dtype=np.float32)
        route[np.arange(len(target_action)), target_action] = 1.0
        valid = prior >= 0
        if valid.any():
            route[np.flatnonzero(valid), 5 + 5 * prior[valid] + target_action[valid]] = 1.0
        return base, target_action, route

    def _lut_lookup(self, x_obs: np.ndarray, act_arr: np.ndarray, lut: Optional[np.ndarray] = None) -> np.ndarray:
        table = self.node_lut if lut is None else lut
        if np.all(self.driver_axis == self.driver_axis[0]):
            drv = int(self.driver_axis[0])
            pos = np.clip((x_obs[:, drv] + 2.5) * (1024.0 / 5.0), 0.0, 1023.999).astype(np.float32)
            idx = pos.astype(np.int32)
            frac = (pos - idx)[:, None]
            return ((1.0 - frac) * table[act_arr, idx] + frac * table[act_arr, idx + 1]).astype(np.float32)
        out = np.zeros((len(act_arr), 6), dtype=np.float32)
        for d in range(6):
            drv = int(self.driver_axis[d])
            pos = np.clip((x_obs[:, drv] + 2.5) * (1024.0 / 5.0), 0.0, 1023.999).astype(np.float32)
            idx = pos.astype(np.int32)
            frac = pos - idx
            out[:, d] = (1.0 - frac) * table[act_arr, idx, d] + frac * table[act_arr, idx + 1, d]
        return out

    def _node_predict(self, x_obs: np.ndarray, act_arr: np.ndarray, base_pred: np.ndarray, lut: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.use_outcome_node:
            return base_pred
        g_val = self._lut_lookup(x_obs, act_arr, lut=lut)
        return (self.gamma[None, :] * x_obs[:, :6] + g_val).astype(np.float32)

    def _compile_lut_for_action(self, bank_x: np.ndarray, bank_r: np.ndarray) -> np.ndarray:
        lut = np.zeros((1025, 6), dtype=np.float32)
        if len(bank_x) == 0:
            return lut
        grid = np.linspace(-2.5, 2.5, 1025, dtype=np.float32)[:, None]
        if np.all(self.driver_axis == self.driver_axis[0]):
            drv = int(self.driver_axis[0])
            xr = bank_x[:, drv][None, :]
            w = np.exp(-0.5 * ((grid - xr) / 0.05) ** 2)
            w /= np.sum(w, axis=1, keepdims=True) + 1e-8
            return (w @ bank_r).astype(np.float32)
        for d in range(6):
            drv = int(self.driver_axis[d])
            xr = bank_x[:, drv][None, :]
            w = np.exp(-0.5 * ((grid - xr) / 0.05) ** 2)
            w /= np.sum(w, axis=1, keepdims=True) + 1e-8
            lut[:, d] = (w @ bank_r[:, d]).astype(np.float32)
        return lut

    def _build_node_bank(self, excl_slots: set[int]) -> None:
        if len(self.episodes) < 4:
            self.use_outcome_node = False
            return
        xs, as_, ys = [], [], []
        for bound in (1.25, 2.5):
            xs.clear()
            as_.clear()
            ys.clear()
            for ep in self.episodes:
                rt = ep["route"]
                x_e = ep["x"]
                mask = np.max(np.abs(x_e[:, :6]), axis=1) <= bound
                for s_ex in excl_slots:
                    mask &= rt[:, s_ex] == 0
                if mask.any():
                    xs.append(x_e[mask, :6])
                    as_.append(ep["a"][mask])
                    ys.append(ep["y"][mask])
            if sum(len(arr) for arr in xs) >= 40:
                break
        if not xs or sum(len(arr) for arr in xs) < 24:
            self.use_outcome_node = False
            return

        X_full = np.concatenate(xs).astype(np.float64)
        A_full = np.concatenate(as_)
        Y_full = np.concatenate(ys).astype(np.float64)

        if len(X_full) > 600:
            sub = np.linspace(0, len(X_full) - 1, 600, dtype=np.int64)
            X, A, Y = X_full[sub], A_full[sub], Y_full[sub]
        else:
            X, A, Y = X_full, A_full, Y_full

        centers = np.linspace(-0.8, 0.8, 9)[None, :]
        rbfs = [
            np.hstack([(A == act)[:, None] * np.exp(-0.5 * ((X[:, k : k + 1] - centers) / 0.18) ** 2) for act in range(5)])
            for k in range(6)
        ]
        act_oh = np.eye(5, dtype=np.float64)[A]
        reg_rbf = 1e-2 * np.eye(46)
        reg_rbf[0, 0] = 0.0
        reg_act = 1e-4 * np.eye(6)
        reg_act[0, 0] = 0.0

        loss_dk = np.full((6, 6), np.inf)
        loss_act = np.zeros(6)
        pred_act = {}
        pred_dk = {}
        for d in range(6):
            if np.mean((Y[:, d] - X[:, d]) ** 2) < 1e-5:
                loss_act[d] = 0.0
                loss_dk[d, d] = 0.0
                pred_act[d] = X[:, d].copy()
                pred_dk[(d, d)] = X[:, d].copy()
                continue
            des_a = np.column_stack((X[:, d], act_oh))
            ba = np.linalg.solve(des_a.T @ des_a + reg_act, des_a.T @ Y[:, d])
            pa = des_a @ ba
            keep_a = np.abs(Y[:, d] - pa) <= np.percentile(np.abs(Y[:, d] - pa), 80)
            if keep_a.sum() >= 10:
                ba = np.linalg.solve(des_a[keep_a].T @ des_a[keep_a] + reg_act, des_a[keep_a].T @ Y[keep_a, d])
                pa = des_a @ ba
            pred_act[d] = pa
            sq_a = np.sort((Y[:, d] - pa) ** 2)
            loss_act[d] = float(np.mean(sq_a[: max(1, int(0.80 * len(sq_a)))]))
            for k in range(6):
                if k == d:
                    continue
                des = np.column_stack((X[:, d], rbfs[k]))
                b = np.linalg.solve(des.T @ des + reg_rbf, des.T @ Y[:, d])
                p = des @ b
                sq = np.sort((Y[:, d] - p) ** 2)
                loss_dk[d, k] = float(np.mean(sq[: max(1, int(0.80 * len(sq)))]))
                pred_dk[(d, k)] = p

        rel_gains = np.zeros(6)
        for k in range(6):
            for d in range(6):
                if d != k and loss_act[d] > 1e-4:
                    rel_gains[k] += max(0.0, (loss_act[d] - loss_dk[d, k]) / loss_act[d])
        global_drv = int(np.argmax(rel_gains))
        drv_est = np.full(6, global_drv, dtype=np.int32)
        Y_hat1 = np.zeros_like(Y)
        for d in range(6):
            if np.mean((Y[:, d] - X[:, d]) ** 2) < 1e-5:
                drv_est[d] = d
                Y_hat1[:, d] = X[:, d]
            elif loss_act[d] <= 1e-4:
                drv_est[d] = global_drv
                Y_hat1[:, d] = pred_act[d]
            else:
                best_k = int(np.argmin(loss_dk[d]))
                drv_est[d] = best_k if loss_dk[d, best_k] < 0.50 * loss_act[d] else global_drv
                Y_hat1[:, d] = pred_dk[(d, drv_est[d])]

        inlier = np.max(np.abs(Y - Y_hat1), axis=1) < 0.20
        Xc, Ac, Yc = (X[inlier], A[inlier], Y[inlier]) if inlier.sum() >= 16 else (X, A, Y)
        reg_clean = 1e-3 * np.eye(46)
        reg_clean[0, 0] = 0.0
        for d in range(6):
            if np.mean((Yc[:, d] - Xc[:, d]) ** 2) < 1e-5:
                self.gamma[d] = 1.0
                continue
            k = int(drv_est[d])
            rk = np.exp(-0.5 * ((Xc[:, k : k + 1] - centers) / 0.18) ** 2)
            act_rk = np.hstack([(Ac == act)[:, None] * rk for act in range(5)])
            des = np.column_stack((Xc[:, d], act_rk))
            b = np.linalg.solve(des.T @ des + reg_clean, des.T @ Yc[:, d])
            self.gamma[d] = float(np.clip(b[0], 0.0, 0.98))
        self.driver_axis = drv_est
        self.use_outcome_node = True

        # Populate per-action reference banks using capped clean rows from full buffer
        X32 = X_full.astype(np.float32)
        Y32 = Y_full.astype(np.float32)
        G_full = (Y32 - self.gamma[None, :] * X32).astype(np.float32)
        for act in range(5):
            ma = A_full == act
            if not ma.any():
                self.node_bank_x[act] = np.zeros((0, 6), dtype=np.float32)
                self.node_bank_r[act] = np.zeros((0, 6), dtype=np.float32)
                self.node_lut[act] = 0.0
                continue
            xa = X32[ma]
            ga = G_full[ma]
            if len(xa) > 250:
                idx_a = np.linspace(0, len(xa) - 1, 250, dtype=np.int64)
                xa = xa[idx_a]
                ga = ga[idx_a]
            # Trim upper-tail outliers in action bank using median-filtered pass
            lut_tmp = self._compile_lut_for_action(xa, ga)
            res_a = np.max(np.abs(ga - self._lut_lookup(xa, np.full(len(xa), act, dtype=np.int64), lut=np.repeat(lut_tmp[None], 5, axis=0))), axis=1)
            keep = res_a < 0.18
            if keep.sum() >= 12:
                xa = xa[keep]
                ga = ga[keep]
                lut_tmp = self._compile_lut_for_action(xa, ga)
            self.node_bank_x[act] = xa
            self.node_bank_r[act] = ga
            self.node_lut[act] = lut_tmp

    def _candidate_action_lut(self, tgt_a: int, cand_slot: int) -> np.ndarray:
        """Build clean single-action LUT excluding cand_slot and discovered slots."""
        excl = self.active_slots | {cand_slot}
        xs, ys = [], []
        for ep in self.episodes:
            rt = ep["route"]
            ma = ep["a"] == tgt_a
            if not ma.any():
                continue
            mask = ma & (np.max(np.abs(ep["x"][:, :6]), axis=1) <= 1.25)
            for s_ex in excl:
                mask &= rt[:, s_ex] == 0
            if mask.any():
                xs.append(ep["x"][mask, :6])
                ys.append(ep["y"][mask])
        if not xs:
            return self.node_lut[tgt_a]
        xa = np.concatenate(xs).astype(np.float32)
        ya = np.concatenate(ys).astype(np.float32)
        if len(xa) > 250:
            idx_a = np.linspace(0, len(xa) - 1, 250, dtype=np.int64)
            xa = xa[idx_a]
            ya = ya[idx_a]
        ga = (ya - self.gamma[None, :] * xa).astype(np.float32)
        lut_tmp = self._compile_lut_for_action(xa, ga)
        res_a = np.max(np.abs(ga - self._lut_lookup(xa, np.full(len(xa), tgt_a, dtype=np.int64), lut=np.repeat(lut_tmp[None], 5, axis=0))), axis=1)
        keep = res_a < 0.18
        if keep.sum() >= 12:
            lut_tmp = self._compile_lut_for_action(xa[keep], ga[keep])
        return lut_tmp

    def _ep_node_residual(self, ep: Dict[str, Any], cand_slot: Optional[int] = None, cand_lut: Optional[np.ndarray] = None) -> np.ndarray:
        x6 = ep["x"][:, :6]
        a = ep["a"]
        y = ep["y"]
        if not self.use_outcome_node:
            return ep["y_minus_base"]
        y_node = self.gamma[None, :] * x6 + self._lut_lookup(x6, a)
        if cand_slot is not None and cand_lut is not None:
            tgt_a = (cand_slot - 5) % 5
            m_t = a == tgt_a
            if m_t.any():
                drv = self.driver_axis
                if np.all(drv == drv[0]):
                    pos = np.clip((x6[m_t, int(drv[0])] + 2.5) * (1024.0 / 5.0), 0.0, 1023.999).astype(np.float32)
                    idx = pos.astype(np.int32)
                    frac = (pos - idx)[:, None]
                    g_t = (1.0 - frac) * cand_lut[idx] + frac * cand_lut[idx + 1]
                else:
                    g_t = np.zeros((int(m_t.sum()), 6), dtype=np.float32)
                    for d in range(6):
                        pos = np.clip((x6[m_t, int(drv[d])] + 2.5) * (1024.0 / 5.0), 0.0, 1023.999).astype(np.float32)
                        idx = pos.astype(np.int32)
                        frac = pos - idx
                        g_t[:, d] = (1.0 - frac) * cand_lut[idx, d] + frac * cand_lut[idx + 1, d]
                y_node[m_t] = (self.gamma[None, :] * x6[m_t] + g_t).astype(np.float32)
        return (y - y_node).astype(np.float32)

    def _segment_episodes(self) -> List[Tuple[int, int]]:
        E = len(self.episodes)
        if not self.use_regime_seg or E < 16 or not self.use_outcome_node:
            return [(0, E)]
        M_visit = np.zeros((E, 20), dtype=np.float64)
        M_spike = np.zeros((E, 20), dtype=np.float64)
        for i, ep in enumerate(self.episodes):
            r_node = self._ep_node_residual(ep)
            rt = ep["route"]
            for j, s in enumerate(self.NON_SELF_SLOTS):
                m = rt[:, s] > 0
                if m.any():
                    M_visit[i, j] = 1.0
                    if float(np.max(np.abs(r_node[m]))) > 0.10:
                        M_spike[i, j] = 1.0

        def _ll(k: np.ndarray, n: np.ndarray) -> np.ndarray:
            p = (k + 0.25) / (n + 0.5)
            return k * np.log(p) + (n - k) * np.log(1.0 - p)

        min_seg = 8
        cps: List[int] = []

        def _recurse(lo: int, hi: int) -> None:
            if hi - lo < 2 * min_seg:
                return
            best_t = -1
            best_score = -1.0
            for t in range(lo + min_seg, hi - min_seg + 1):
                nL = M_visit[lo:t].sum(axis=0)
                kL = M_spike[lo:t].sum(axis=0)
                nR = M_visit[t:hi].sum(axis=0)
                kR = M_spike[t:hi].sum(axis=0)
                valid = (nL >= 3) & (nR >= 3)
                if not valid.any():
                    continue
                glr = np.zeros(20, dtype=np.float64)
                glr[valid] = (
                    _ll(kL[valid], nL[valid])
                    + _ll(kR[valid], nR[valid])
                    - _ll(kL[valid] + kR[valid], nL[valid] + nR[valid])
                )
                score = float(np.sum(np.maximum(0.0, glr - 1.5)) + 0.5 * np.max(glr))
                if score > best_score:
                    best_score = score
                    best_t = t
            if best_score >= 3.8 and best_t > 0:
                cps.append(best_t)
                _recurse(lo, best_t)
                _recurse(best_t, hi)

        _recurse(0, E)
        cps = sorted(set(cps))
        self.detected_changepoints = cps
        bounds = [0] + cps + [E]
        return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    def _update_regime_trackers(self, seg_start: int) -> None:
        if seg_start != self.current_seg_start:
            self.current_seg_start = seg_start
            with torch.no_grad():
                self.regime_gate_params.slot_logits[5:].zero_()
        self.regime_visits = {s: 0 for s in self.NON_SELF_SLOTS}
        self.regime_tail_err = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.tentative_specs.clear()
        self.tentative_counts.clear()

        seg_eps = self.episodes[seg_start:] if self.use_regime_seg else self.episodes
        slot_x: Dict[int, List[np.ndarray]] = {s: [] for s in self.NON_SELF_SLOTS}
        slot_r: Dict[int, List[np.ndarray]] = {s: [] for s in self.NON_SELF_SLOTS}
        for ep in seg_eps:
            r_node = self._ep_node_residual(ep)
            rt = ep["route"]
            for s in self.NON_SELF_SLOTS:
                m = rt[:, s] > 0
                if m.any():
                    self.regime_visits[s] += int(m.sum())
                    slot_x[s].append(ep["x"][m, :6])
                    slot_r[s].append(r_node[m])
        for s in self.NON_SELF_SLOTS:
            if slot_r[s]:
                rr = np.concatenate(slot_r[s], axis=0)
                xx = np.concatenate(slot_x[s], axis=0)
                errs = np.max(np.abs(rr), axis=1)
                self.regime_tail_err[s] = float(np.percentile(errs, 90))
                if s not in self.active_slots and (errs > 0.10).sum() >= 3 and len(xx) >= 5:
                    tspec = _fit_relation(xx, rr, np.full(6, 0.05), min_rows=5, min_active=2, min_inactive=1)
                    if tspec is not None:
                        self.tentative_specs[s] = tspec
                        u = tspec["s_dir"] * xx[:, tspec["k"]]
                        n_act = int((u > tspec["th"] + 0.04).sum())
                        n_inact = int((u < tspec["th"] - 0.02).sum())
                        self.tentative_counts[s] = (n_act, n_inact)
            if s in self.discovered_specs and slot_x[s]:
                xx = np.concatenate(slot_x[s], axis=0)
                sp = self.discovered_specs[s]
                u = sp["s_dir"] * xx[:, sp["k"]]
                self.tentative_counts[s] = (int((u > sp["th"] + 0.04).sum()), int((u < sp["th"] - 0.02).sum()))

    def select_action(self, history: np.ndarray, ep_idx: int, t: int) -> int:
        if not self.use_active_probe or ep_idx < 6:
            return int(self.rng.integers(5))

        if t == 0:
            self._planned_t1_action = None
            if self.rng.random() < 0.15:
                return int(self.rng.integers(5))
            best_pair = (int(self.rng.integers(5)), int(self.rng.integers(5)))
            best_score = -1e9
            for a0 in range(5):
                for a1 in range(5):
                    if a0 == a1:
                        continue
                    s = 5 + 5 * a0 + a1
                    need = 1.0 / (1.0 + 0.15 * self.regime_visits[s])
                    novel = 2.0 * min(self.regime_tail_err[s] / 0.14, 1.5) if s not in self.active_slots else 0.15
                    if self.regime_visits[s] < 10:
                        need += 0.8
                    spec = self.tentative_specs.get(s) or self.discovered_specs.get(s)
                    bnd = 0.0
                    if spec is not None and s not in self.active_slots:
                        u0 = float(spec["s_dir"] * history[spec["k"]])
                        na, ni = self.tentative_counts.get(s, (0, 0))
                        if na < 6 and u0 > spec["th"] + 0.04:
                            bnd += 1.6
                        elif ni < 4 and u0 < spec["th"] - 0.02:
                            bnd += 1.6
                        elif abs(u0 - spec["th"]) < 0.25:
                            bnd += 0.8
                    sc = need + novel + bnd + 0.04 * float(self.rng.random())
                    if sc > best_score:
                        best_score = sc
                        best_pair = (a0, a1)
            self._planned_t1_action = best_pair[1]
            return int(best_pair[0])

        if t == 1 and self._planned_t1_action is not None and self.rng.random() > 0.10:
            act = int(self._planned_t1_action)
            self._planned_t1_action = None
            return act

        self._planned_t1_action = None
        if self.rng.random() < 0.15:
            return int(self.rng.integers(5))

        prev_a = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
        if prev_a < 0:
            return int(self.rng.integers(5))

        def _slot_score(s: int, obs6: np.ndarray) -> float:
            need = 1.0 / (1.0 + 0.15 * self.regime_visits[s])
            if self.regime_visits[s] < 10:
                need += 0.7
            novel = 1.8 * min(self.regime_tail_err[s] / 0.14, 1.5) if s not in self.active_slots else 0.15
            bnd = 0.0
            spec = self.tentative_specs.get(s) or (None if s in self.active_slots else None)
            if spec is not None:
                u = float(spec["s_dir"] * obs6[spec["k"]])
                na, ni = self.tentative_counts.get(s, (0, 0))
                if na < 6 and u > spec["th"] + 0.04:
                    bnd += 1.8
                elif ni < 4 and u < spec["th"] - 0.02:
                    bnd += 1.8
                elif abs(u - spec["th"]) < 0.22:
                    bnd += 0.9
            return need + novel + bnd

        best_a = int(self.rng.integers(5))
        best_val = -1e9
        x_cur = history[:6]
        for a in range(5):
            if a == prev_a:
                continue
            s = 5 + 5 * prev_a + a
            sc = _slot_score(s, x_cur)
            if self.use_outcome_node:
                x_next = self.gamma * x_cur + self._lut_lookup(x_cur[None], np.array([a], dtype=np.int64))[0]
            else:
                x_next = x_cur
            look = max(_slot_score(5 + 5 * a + a2, x_next) for a2 in range(5) if a2 != a)
            total = sc + 0.50 * look + 0.04 * float(self.rng.random())
            if total > best_val:
                best_val = total
                best_a = a
        return int(best_a)

    def _grow(self) -> None:
        if len(self.episodes) < 8:
            return
        self._build_node_bank(set(self.active_slots))
        if not self.use_outcome_node:
            return

        segments = self._segment_episodes()
        last_seg = segments[-1]
        self._update_regime_trackers(last_seg[0])

        if not self.use_preserve:
            lo = max(last_seg[0], len(self.episodes) - 16)
            eval_segments = [(lo, len(self.episodes))]
        else:
            eval_segments = []
            for a_idx, b_idx in segments:
                if b_idx - a_idx < 10:
                    continue
                trim_a = a_idx + 1 if (a_idx > 0 and b_idx - a_idx >= 14) else a_idx
                eval_segments.append((trim_a, b_idx))
            if not eval_segments and segments:
                a_idx, b_idx = segments[-1]
                if b_idx - a_idx >= 6:
                    eval_segments.append((a_idx, b_idx))

        recent_approved_slots: set[int] = set()
        for seg_a, seg_b in eval_segments:
            seg_eps = self.episodes[seg_a:seg_b]
            fit_eps = [ep for i, ep in enumerate(seg_eps) if i % 3 != 2]
            hold_eps = [ep for i, ep in enumerate(seg_eps) if i % 3 == 2]
            if len(fit_eps) < 3 or len(hold_eps) < 2:
                continue

            for s in self.NON_SELF_SLOTS:
                fe = [ep for ep in fit_eps if np.any(ep["route"][:, s] > 0)]
                he = [ep for ep in hold_eps if np.any(ep["route"][:, s] > 0)]
                nf = sum(int((ep["route"][:, s] > 0).sum()) for ep in fe)
                nh = sum(int((ep["route"][:, s] > 0).sum()) for ep in he)
                if nf < 10 or nh < 5 or len(fe) < 3 or len(he) < 2:
                    continue

                # Fast pre-filter on standard node residual before per-slot LUT exclusion
                r_pre = np.concatenate([self._ep_node_residual(ep)[ep["route"][:, s] > 0] for ep in fe], axis=0)
                if self.use_gate and float(np.max(np.abs(r_pre))) < 0.08:
                    continue

                tgt_a = (s - 5) % 5
                cand_lut = self._candidate_action_lut(tgt_a, s)
                fx = np.concatenate([ep["x"][ep["route"][:, s] > 0] for ep in fe], axis=0)
                fy = np.concatenate([self._ep_node_residual(ep, s, cand_lut)[ep["route"][:, s] > 0] for ep in fe], axis=0)

                spec = _fit_relation(fx[:, :6], fy, np.full(6, 0.04), min_rows=10, min_active=4, min_inactive=2)
                before_f = float(np.mean(fy ** 2))
                event: Dict[str, Any] = {
                    "at": len(self.episodes),
                    "slot": int(s),
                    "seg": [int(seg_a), int(seg_b)],
                    "fit_rows": int(nf),
                    "hold_rows": int(nh),
                    "before": before_f,
                    "approved": False,
                    "spec": spec,
                }
                if spec is not None:
                    w = _make_hinge_block(spec)
                    fp = _eval_hinge_block(fx[:, :6], w)
                    after_f = float(np.mean((fy - fp) ** 2))
                    hx = np.concatenate([ep["x"][ep["route"][:, s] > 0] for ep in he], axis=0)
                    hy = np.concatenate([self._ep_node_residual(ep, s, cand_lut)[ep["route"][:, s] > 0] for ep in he], axis=0)
                    hp = _eval_hinge_block(hx[:, :6], w)
                    hb = float(np.mean(hy ** 2))
                    ha = float(np.mean((hy - hp) ** 2))

                    u_h = spec["s_dir"] * hx[:, spec["k"]]
                    act_h = u_h > spec["th"] + 0.04
                    inact_h = u_h < spec["th"] - 0.02
                    ptp_h = float(np.ptp(u_h[act_h])) if act_h.sum() >= 2 else 0.0
                    support = bool(act_h.sum() >= 2 and inact_h.sum() >= 1 and ptp_h >= 0.14)
                    per_ep_gain = []
                    for ep in he:
                        m = ep["route"][:, s] > 0
                        ey = self._ep_node_residual(ep, s, cand_lut)[m]
                        ep_p = _eval_hinge_block(ep["x"][m, :6], w)
                        per_ep_gain.append(float(np.sum(ey ** 2) - np.sum((ey - ep_p) ** 2)))

                    hold_r2 = (hb - ha) / max(hb, 1e-8)
                    approved = bool(
                        support
                        and (hb - ha > max(0.001, 0.70 * hb))
                        and (sum(g > 0.0 for g in per_ep_gain) >= 2)
                        and (min(per_ep_gain) > -0.003)
                    )
                    if not self.use_gate:
                        approved = True
                    event.update(
                        after=after_f,
                        hold_before=hb,
                        hold_after=ha,
                        hold_r2=float(hold_r2),
                        hold_support=support,
                        approved=approved,
                    )
                    if approved:
                        recent_approved_slots.add(s)
                        self.active_slots.add(s)
                        prev_mem = self.anchor_memory.get(s)
                        score_new = (float(hold_r2), int(nh))
                        if (not self.use_preserve) or (prev_mem is None) or (score_new > (prev_mem["hold_r2"], prev_mem["hold_rows"])):
                            self.anchor_memory[s] = {
                                "w": w.copy(),
                                "spec": dict(spec),
                                "hold_r2": float(hold_r2),
                                "hold_rows": int(nh),
                            }
                        chosen = self.anchor_memory[s]
                        self.discovered_specs[s] = dict(chosen["spec"])
                        with torch.no_grad():
                            self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(chosen["w"]))
                            if self.regime_gate_params.slot_logits[s].item() < 1.0:
                                self.regime_gate_params.slot_logits[s].fill_(2.5)
                self.events.append(event)

        if not self.use_preserve:
            # Ablate preservation: forget slots not active/approved in recent window
            for s in list(self.active_slots):
                if s not in recent_approved_slots:
                    self.active_slots.discard(s)
                    self.discovered_specs.pop(s, None)
                    with torch.no_grad():
                        self.discovered_hinge_blocks.blocks[str(s)].zero_()

    def observe(self, obs_ep: Any) -> None:
        h = self.initial_fn(obs_ep.x0.copy())
        hs = []
        for act, nxt in zip(obs_ep.actions, obs_ep.outcomes):
            hs.append(h)
            h = self.advance_fn(h, int(act), nxt)
        x = np.stack(hs, axis=0).astype(np.float32)
        a = np.asarray(obs_ep.actions, dtype=np.int64)
        y = np.asarray(obs_ep.outcomes, dtype=np.float32)
        source = np.roll(a, 1)
        source[0] = -1
        base, _, route = self._prepare(x, a, source)
        self.episodes.append(
            {
                "id": int(obs_ep.index),
                "x": x,
                "a": a,
                "y": y,
                "y_minus_base": (y - base).astype(np.float32),
                "route": route,
            }
        )

        if len(self.episodes) >= 8 and (len(self.episodes) % 4 == 0 or len(self.episodes) == 144):
            self._grow()

        # Train sgd_head with Adam on regime-consistent replay pool
        if self.use_preserve:
            pool = self.episodes[self.current_seg_start :] if self.use_regime_seg else self.episodes
            if len(pool) < 4:
                pool = self.episodes[-8:]
        else:
            pool = self.episodes[-12:]
        recent = pool[-6:]
        for _ in range(8):
            rows = []
            for j in range(32):
                choices = recent if j < 16 else pool
                ep = choices[int(self.rng.integers(len(choices)))]
                idx = int(self.rng.integers(len(ep["a"])))
                rows.append((ep["x"][idx], ep["y_minus_base"][idx], ep["route"][idx]))
            bx, by, br = map(np.asarray, zip(*rows))
            f_t = torch.as_tensor(self.features_fn(bx), dtype=torch.float32)
            br_t = torch.as_tensor(br, dtype=torch.float32)
            by_t = torch.as_tensor(by, dtype=torch.float32)
            pred_sgd = self.sgd_head(f_t, br_t)
            loss = (pred_sgd - by_t).square().mean()
            self.sgd_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.sgd_head.parameters(), 3.0)
            self.sgd_optimizer.step()
            self.updates += 1

        # Train regime_gate_params via gradient descent on current regime window
        if self.active_slots and self.use_outcome_node:
            gate_eps = self.episodes[max(self.current_seg_start, len(self.episodes) - 8) :]
            if gate_eps:
                gx_list, gr_list, g_slot_preds = [], [], []
                active_sorted = sorted(self.active_slots)
                for ep in gate_eps:
                    r_node = self._ep_node_residual(ep)
                    rt = ep["route"]
                    sp_mat = np.zeros((len(r_node), 30, 6), dtype=np.float32)
                    for s in active_sorted:
                        m = rt[:, s] > 0
                        if m.any():
                            w_s = self.discovered_hinge_blocks.blocks[str(s)].detach().numpy()
                            sp_mat[m, s, :] = _eval_hinge_block(ep["x"][m, :6], w_s)
                    gx_list.append(ep["x"][:, :6])
                    gr_list.append(r_node)
                    g_slot_preds.append(sp_mat)
                res_t = torch.as_tensor(np.concatenate(gr_list, axis=0), dtype=torch.float32)
                sp_t = torch.as_tensor(np.concatenate(g_slot_preds, axis=0), dtype=torch.float32)
                for _ in range(8):
                    g = self.regime_gate_params.gates()
                    pred_g = torch.einsum("s,nsd->nd", g, sp_t)
                    g_loss = (pred_g - res_t).square().mean() + 1e-3 * (self.regime_gate_params.regime_prior - g).square().mean()
                    self.gate_optimizer.zero_grad(set_to_none=True)
                    g_loss.backward()
                    self.gate_optimizer.step()
                    self.gate_updates += 1

    def finalize_for_eval(self) -> None:
        if self.use_preserve:
            for s, chosen in self.anchor_memory.items():
                self.active_slots.add(s)
                self.discovered_specs[s] = dict(chosen["spec"])
                with torch.no_grad():
                    self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(chosen["w"]))

    @torch.no_grad()
    def predict_batch(self, x: np.ndarray, a: np.ndarray, source: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        base, target, route = self._prepare(x, a, source)
        n_corr = self._node_predict(x[:, :6], np.asarray(a, dtype=np.int64), base)
        rel_route = np.zeros_like(route)
        for s in self.active_slots:
            rel_route[:, s] = route[:, s]
        f_t = torch.as_tensor(self.features_fn(x), dtype=torch.float32)
        rr_t = torch.as_tensor(rel_route, dtype=torch.float32)
        rel_corr = (self.discovered_hinge_blocks(f_t, rr_t) - self.discovered_hinge_blocks.bias).numpy()
        return n_corr + rel_corr, target

    @torch.no_grad()
    def rollout_sequences(self, history: np.ndarray, seq: np.ndarray, source: int = -1) -> np.ndarray:
        h_base = np.repeat(history[None], len(seq), axis=0)
        s_cur = np.full(len(seq), int(source), dtype=np.int64)
        delta_state = np.zeros((len(seq), 6), dtype=np.float32)
        pred_comp = h_base[:, :6].copy()
        active_list = sorted(self.active_slots)
        for act in seq.T:
            base_pred, s_cur, route_cur = self._prepare(h_base, act, s_cur)
            base_step = self._node_predict(h_base[:, :6], act, base_pred)
            x_comp = h_base.copy()
            x_comp[:, :6] += delta_state
            f_comp = torch.as_tensor(self.features_fn(x_comp), dtype=torch.float32)
            rel_route = np.zeros_like(route_cur)
            for s in active_list:
                rel_route[:, s] = route_cur[:, s]
            rr_t = torch.as_tensor(rel_route, dtype=torch.float32)
            rel_delta = (self.discovered_hinge_blocks(f_comp, rr_t) - self.discovered_hinge_blocks.bias).numpy()
            delta_state = delta_state * self.gamma[None, :] + rel_delta
            pred_comp = (base_step + delta_state).astype(np.float32)
            h_base = self.advance_fn(h_base, act, base_step)
        return pred_comp

    def discovered_slot_list(self) -> List[int]:
        return sorted(
            s
            for s in self.active_slots
            if float(self.discovered_hinge_blocks.blocks[str(s)].detach().norm()) > 1e-6
        )


def _run_v101_baseline(
    seed: int,
    baseline_root: Path,
    frozen_modules: Sequence[str],
    trainable_modules: Sequence[str],
) -> Dict[str, Any]:
    from pm_autonomous.blind_env import BlindEnvSession, evaluate_blind_learner
    from track_b_origin.representation import initial
    from track_b_origin.world_model import WorldModel
    from track_b_v05.environment import Episode
    from track_b_v101.learner import Learner as V101Learner

    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    v09_backbone = WorldModel("cpu")
    v09_backbone.net.eval()
    for p in v09_backbone.net.parameters():
        p.requires_grad_(False)

    learner = V101Learner("growth", v09_backbone, (), (), int(seed) + 7)
    regime_gate_dummy = RegimeGateParams(30)
    for p in regime_gate_dummy.parameters():
        p.requires_grad_(False)

    pre_states = {
        "v09_sparse_backbone": _snapshot_state(v09_backbone.net),
        "sgd_head": _snapshot_state(learner.sgd_head),
        "regime_gate_params": _snapshot_state(regime_gate_dummy),
        "discovered_hinge_blocks": _snapshot_state(learner.net),
    }

    session = BlindEnvSession(int(seed), baseline_root)
    for _ in range(session.total_episodes):
        obs_ep = session.collect_episode(action_selector=None)
        ep = Episode(f"e/{obs_ep.index}", initial(obs_ep.x0.copy()), obs_ep.actions, obs_ep.outcomes)
        learner.observe(ep)

    post_states = {
        "v09_sparse_backbone": _snapshot_state(v09_backbone.net),
        "sgd_head": _snapshot_state(learner.sgd_head),
        "regime_gate_params": _snapshot_state(regime_gate_dummy),
        "discovered_hinge_blocks": _snapshot_state(learner.net),
    }
    mod_audit: Dict[str, Any] = {}
    for m in frozen_modules:
        mod_audit[m] = _audit_module("frozen", pre_states[m], post_states[m])
    for m in trainable_modules:
        mod_audit[m] = _audit_module("trainable", pre_states[m], post_states[m])

    found = [
        int(s)
        for s in learner.discovered
        if str(s) in learner.net.blocks and float(learner.net.blocks[str(s)].detach().norm()) > 1e-6
    ]

    def _predict_batch(x: np.ndarray, a: np.ndarray, source: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return learner.predict(x, a, source, planning=False)

    def _rollout_seq(history: np.ndarray, seq: np.ndarray, source: int) -> np.ndarray:
        return learner.rollout_sequences(history, seq, source)

    eval_res = evaluate_blind_learner(
        seed=int(seed),
        baseline_root=baseline_root,
        predict_batch_fn=_predict_batch,
        rollout_seq_fn=_rollout_seq,
        discovered_specs=learner.discovered_specs,
        discovered_slots=found,
        gate_events=learner.events,
    )
    return {
        "ablation": "v101_growth_baseline",
        "seed": int(seed),
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "detected_changepoints": [],
        "eval": eval_res,
        "gradient_ownership_audit": {
            "contract_satisfied": all(
                not mod_audit[m]["updated"] and mod_audit[m]["max_abs_delta"] == 0.0
                for m in frozen_modules
            ),
            "modules": mod_audit,
        },
        "checkpoint_state": {
            "ablation": "v101_growth_baseline",
            "seed": int(seed),
            "v09_sparse_backbone": v09_backbone.net.state_dict(),
            "sgd_head": learner.sgd_head.state_dict(),
            "discovered_hinge_blocks": learner.net.state_dict(),
            "gamma": learner.gamma,
            "driver_axis": learner.driver_axis,
            "discovered_specs": learner.discovered_specs,
        },
    }


def _run_v011_condition(
    condition: str,
    seed: int,
    baseline_root: Path,
    frozen_modules: Sequence[str],
    trainable_modules: Sequence[str],
) -> Dict[str, Any]:
    from pm_autonomous.blind_env import BlindEnvSession, evaluate_blind_learner
    from track_b_origin.representation import advance, initial
    from track_b_origin.world_model import WorldModel
    from track_b_v05.core import features
    from track_b_v05.planning import Prediction
    from track_b_v101.learner import Sparse

    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    v09_backbone = WorldModel("cpu")
    v09_backbone.net.eval()
    for p in v09_backbone.net.parameters():
        p.requires_grad_(False)

    learner = BlindRegimeLearner(
        condition=condition,
        v09_backbone=v09_backbone,
        seed=int(seed),
        features_fn=features,
        prediction_cls=Prediction,
        sparse_cls=Sparse,
        advance_fn=advance,
        initial_fn=initial,
    )

    pre_states = {
        "v09_sparse_backbone": _snapshot_state(v09_backbone.net),
        "sgd_head": _snapshot_state(learner.sgd_head),
        "regime_gate_params": _snapshot_state(learner.regime_gate_params),
        "discovered_hinge_blocks": _snapshot_state(learner.discovered_hinge_blocks),
    }

    session = BlindEnvSession(int(seed), baseline_root)
    selector = learner.select_action if learner.use_active_probe else None
    for _ in range(session.total_episodes):
        obs_ep = session.collect_episode(action_selector=selector)
        learner.observe(obs_ep)

    learner.finalize_for_eval()

    post_states = {
        "v09_sparse_backbone": _snapshot_state(v09_backbone.net),
        "sgd_head": _snapshot_state(learner.sgd_head),
        "regime_gate_params": _snapshot_state(learner.regime_gate_params),
        "discovered_hinge_blocks": _snapshot_state(learner.discovered_hinge_blocks),
    }

    mod_audit: Dict[str, Any] = {}
    for m in frozen_modules:
        mod_audit[m] = _audit_module("frozen", pre_states[m], post_states[m])
    for m in trainable_modules:
        mod_audit[m] = _audit_module("trainable", pre_states[m], post_states[m])

    contract_ok = all(
        (not mod_audit[m]["updated"]) and mod_audit[m]["max_abs_delta"] == 0.0
        for m in frozen_modules
    ) and all(
        mod_audit[m]["updated"] and mod_audit[m]["max_abs_delta"] > 0.0
        for m in trainable_modules
    )

    ckpt_state = {
        "ablation": condition,
        "seed": int(seed),
        "v09_sparse_backbone": copy.deepcopy(v09_backbone.net.state_dict()),
        "sgd_head": copy.deepcopy(learner.sgd_head.state_dict()),
        "regime_gate_params": copy.deepcopy(learner.regime_gate_params.state_dict()),
        "discovered_hinge_blocks": copy.deepcopy(learner.discovered_hinge_blocks.state_dict()),
        "gamma": learner.gamma.copy(),
        "driver_axis": learner.driver_axis.copy(),
        "discovered_specs": copy.deepcopy(learner.discovered_specs),
        "detected_changepoints": list(learner.detected_changepoints),
    }

    causal_hooks = None
    if condition == "v011_full":
        orig_active = sorted(learner.active_slots)
        orig_weights = {
            s: learner.discovered_hinge_blocks.blocks[str(s)].detach().clone()
            for s in orig_active
        }

        def _hook_remove() -> None:
            with torch.no_grad():
                for s in orig_active:
                    learner.discovered_hinge_blocks.blocks[str(s)].zero_()

        def _hook_shuffle() -> None:
            with torch.no_grad():
                for s in range(5, 30):
                    learner.discovered_hinge_blocks.blocks[str(s)].zero_()
                if orig_active:
                    perm_rng = np.random.default_rng(int(seed) + 391)
                    dests = perm_rng.permutation(list(learner.NON_SELF_SLOTS))[: len(orig_active)]
                    learner.active_slots = set(int(d) for d in dests)
                    for s, d in zip(orig_active, dests):
                        learner.discovered_hinge_blocks.blocks[str(int(d))].copy_(orig_weights[s])

        causal_hooks = {
            "remove_discovered_hinges": _hook_remove,
            "shuffle_discovered_hinges": _hook_shuffle,
        }

    eval_res = evaluate_blind_learner(
        seed=int(seed),
        baseline_root=baseline_root,
        predict_batch_fn=learner.predict_batch,
        rollout_seq_fn=learner.rollout_sequences,
        discovered_specs=learner.discovered_specs,
        discovered_slots=learner.discovered_slot_list(),
        gate_events=learner.events,
        causal_ablation_hooks=causal_hooks,
    )
    return {
        "ablation": condition,
        "seed": int(seed),
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "detected_changepoints": list(learner.detected_changepoints),
        "eval": eval_res,
        "gradient_ownership_audit": {
            "contract_satisfied": bool(contract_ok),
            "modules": mod_audit,
        },
        "checkpoint_state": ckpt_state,
    }


def _aggregate_ablation(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _mean(vals: List[float]) -> float:
        return round(float(sum(vals) / max(1, len(vals))), 6)

    disc = [r["eval"]["discovery"] for r in rows]
    plan = [r["eval"]["planning"] for r in rows]
    mses = [float(r["eval"]["mean_eval_mse"]) for r in rows]
    per_seed = []
    for r in rows:
        d = r["eval"]["discovery"]
        p = r["eval"]["planning"]
        per_seed.append(
            {
                "seed": r["seed"],
                "recall": d["recall"],
                "precision": d["precision"],
                "non_old_recall": d["non_old_recall"],
                "slot_recall": d["slot_recall"],
                "slot_precision": d["slot_precision"],
                "matched_names": d["matched_names"],
                "false_slot_approvals": d["false_slot_approvals"],
                "false_slot_approval_rate": d["false_slot_approval_rate"],
                "null_candidate_fp_rate": d["null_candidate_fp_rate"],
                "eligible_success_rate": p["eligible_success_rate"],
                "eligible_successes": p["eligible_successes"],
                "eligible_plans": p["eligible_plans"],
                "mean_eligible_error": p["mean_eligible_error"],
                "mean_eligible_oracle_gap": p["mean_eligible_oracle_gap"],
                "unreachable_false_positives": p["unreachable_false_positives"],
                "mean_eval_mse": r["eval"]["mean_eval_mse"],
                "detected_changepoints": r["detected_changepoints"],
                "causal_interventions": r["eval"].get("causal_interventions", {}),
                "wall_seconds": r["wall_seconds"],
                "contract_satisfied": r["gradient_ownership_audit"]["contract_satisfied"],
            }
        )

    out: Dict[str, Any] = {
        "seeds": len(rows),
        "mean_recall": _mean([float(d["recall"]) for d in disc]),
        "mean_precision": _mean([float(d["precision"]) for d in disc]),
        "mean_non_old_recall": _mean([float(d["non_old_recall"]) for d in disc]),
        "mean_slot_recall": _mean([float(d["slot_recall"]) for d in disc]),
        "mean_slot_precision": _mean([float(d["slot_precision"]) for d in disc]),
        "mean_false_slot_approval_rate": _mean([float(d["false_slot_approval_rate"]) for d in disc]),
        "mean_null_candidate_fp_rate": _mean([float(d["null_candidate_fp_rate"]) for d in disc]),
        "total_false_slot_approvals": int(sum(int(d["false_slot_approvals"]) for d in disc)),
        "total_wrong_approvals": int(sum(int(d["wrong_approvals"]) for d in disc)),
        "mean_eligible_success_rate": _mean([float(p["eligible_success_rate"]) for p in plan]),
        "mean_eligible_error": _mean([float(p["mean_eligible_error"]) for p in plan]),
        "mean_eligible_oracle_gap": _mean([float(p["mean_eligible_oracle_gap"]) for p in plan]),
        "total_unreachable_false_positives": int(sum(int(p["unreachable_false_positives"]) for p in plan)),
        "mean_eval_mse": _mean(mses),
        "mean_changepoints_detected": _mean([float(len(r["detected_changepoints"])) for r in rows]),
        "mean_wall_seconds": _mean([float(r["wall_seconds"]) for r in rows]),
        "per_seed": per_seed,
    }
    if all(r["eval"].get("causal_interventions") for r in rows):
        rem_rates = []
        shuf_rates = []
        for r in rows:
            ci = r["eval"]["causal_interventions"]
            rem = ci["remove_discovered_hinges"]
            shuf = ci["shuffle_discovered_hinges"]
            rem_rates.append(float(rem["eligible_successes"]) / max(1, int(rem["eligible_total"])))
            shuf_rates.append(float(shuf["eligible_successes"]) / max(1, int(shuf["eligible_total"])))
        out["causal_remove_eligible_success_rate"] = _mean(rem_rates)
        out["causal_shuffle_eligible_success_rate"] = _mean(shuf_rates)
    return out


def main() -> None:
    if len(sys.argv) < 4:
        raise RuntimeError("Usage: script.py <INPUT.json> <expected_input_sha256> <artifacts_dir>")
    input_path = Path(sys.argv[1])
    expected_sha256 = sys.argv[2].strip()
    artifacts_dir = Path(sys.argv[3])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = input_path.read_bytes()
    actual_sha256 = _sha256_bytes(raw_bytes)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(f"INPUT_SHA256_MISMATCH: expected={expected_sha256} actual={actual_sha256}")

    input_data = json.loads(raw_bytes.decode("utf-8"))
    baseline_root = Path(input_data["baseline_root"])
    _ensure_baseline_path(baseline_root)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    from pm_autonomous.blind_env import assert_seeds_disjoint_from_frozen

    dev_seeds = [int(s) for s in input_data["dev_seeds"]]
    excluded = {int(s) for s in input_data.get("excluded_confirmation_seeds", [])}
    assert_seeds_disjoint_from_frozen(dev_seeds)
    if any(s in excluded for s in dev_seeds):
        raise RuntimeError("FORBIDDEN_OPERATION:dev_seed_overlaps_excluded_confirmation_seed")

    contract = input_data["gradient_ownership_contract"]
    frozen_modules = list(contract["frozen_modules"])
    trainable_modules = list(contract["trainable_modules"])

    ablations_order = (
        "v101_growth_baseline",
        "v011_tail_regime_only",
        "v011_active_probe_only",
        "v011_full",
        "v011_no_preserve",
        "v011_no_gate",
    )

    all_results: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ablations_order}
    checkpoint_manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}

    t_total = time.perf_counter()
    for condition in ablations_order:
        for seed in dev_seeds:
            if condition == "v101_growth_baseline":
                res = _run_v101_baseline(seed, baseline_root, frozen_modules, trainable_modules)
            else:
                res = _run_v011_condition(condition, seed, baseline_root, frozen_modules, trainable_modules)

            ckpt_state = res.pop("checkpoint_state")
            ckpt_name = f"ckpt_seed_{seed}_{condition}.pt"
            ckpt_path = artifacts_dir / ckpt_name
            torch.save(ckpt_state, ckpt_path)
            ckpt_sha = _sha256_file(ckpt_path)
            checkpoint_manifest[ckpt_name] = ckpt_sha
            raw_artifacts[ckpt_name] = str(ckpt_path)

            json_name = f"seed_{seed}_{condition}.json"
            json_path = artifacts_dir / json_name
            json_path.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
            checkpoint_manifest[json_name] = _sha256_file(json_path)
            raw_artifacts[json_name] = str(json_path)

            all_results[condition].append(res)

    ablation_summaries = {cond: _aggregate_ablation(all_results[cond]) for cond in ablations_order}

    full_rows = all_results["v011_full"]
    full_contract_satisfied = all(r["gradient_ownership_audit"]["contract_satisfied"] for r in full_rows)
    canonical_modules: Dict[str, Any] = {}
    for mod_name, mod_info in full_rows[0]["gradient_ownership_audit"]["modules"].items():
        canonical_modules[mod_name] = {
            "role": mod_info["role"],
            "pre_sha256": mod_info["pre_sha256"],
            "post_sha256": mod_info["post_sha256"],
            "max_abs_delta": max(float(r["gradient_ownership_audit"]["modules"][mod_name]["max_abs_delta"]) for r in full_rows),
            "updated": (
                all(r["gradient_ownership_audit"]["modules"][mod_name]["updated"] for r in full_rows)
                if mod_info["role"] == "trainable"
                else any(r["gradient_ownership_audit"]["modules"][mod_name]["updated"] for r in full_rows)
            ),
        }

    primary_metrics = dict(ablation_summaries["v011_full"])
    primary_metrics.pop("per_seed", None)
    primary_metrics["wall_seconds_total"] = round(time.perf_counter() - t_total, 4)
    primary_metrics["delta_recall_vs_v101"] = round(
        ablation_summaries["v011_full"]["mean_recall"] - ablation_summaries["v101_growth_baseline"]["mean_recall"], 6
    )
    primary_metrics["delta_planning_vs_v101"] = round(
        ablation_summaries["v011_full"]["mean_eligible_success_rate"]
        - ablation_summaries["v101_growth_baseline"]["mean_eligible_success_rate"],
        6,
    )

    output = {
        "input_sha256": actual_sha256,
        "metrics": primary_metrics,
        "ablations": ablation_summaries,
        "gradient_ownership_audit": {
            "contract_satisfied": bool(full_contract_satisfied),
            "modules": canonical_modules,
        },
        "checkpoint_manifest": checkpoint_manifest,
        "raw_artifacts": raw_artifacts,
    }
    print(json.dumps(output, separators=(",", ":")))


if __name__ == "__main__":
    main()

CRITICAL: You are NEVER given Executor numerical results. Independently verify invariants (zero oracle leakage, disjoint seeds, gradient_ownership_contract) from raw input JSON and output verdict VERIFIED_RESEARCH or REJECTED.
