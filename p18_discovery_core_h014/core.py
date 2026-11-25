"""P18 H014 Core: Experience-driven dynamic hypothesis synthesis, learned scope, and EVOI inquiry.

Strict provenance separation:
- HUMAN_SPECIFIED_PRIOR: generic encoder, primitive operator set, Huber-Ridge update,
  Sherman-Morrison EVOI objective, kNN+residual scope estimator.
- PROTOMIND_CORE_GENERATED: dynamically synthesized AST expressions, empirical residual split
  thresholds, fitted weights, empirical model support, learned scope states, and selected queries/STOP.
No world metadata, family names, ground truth, or evaluator internals appear anywhere in this module.
"""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

WIDTH = 12
BETA = 0.28
UNARY_OPS = ("id", "sq", "abs", "tanh", "relu_pos", "relu_neg")
SCOPE_STATES = ("SUPPORTED", "REFUTED", "OUT_OF_SCOPE", "AMBIGUOUS_INTERVENTION", "UNIDENTIFIABLE")


def canonical(x) -> bytes:
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(x) -> str:
    return hashlib.sha256(canonical(x)).hexdigest()


def xrows(rows) -> np.ndarray:
    return np.asarray([[*r["x"], *(np.eye(3)[int(r["a"])])] for r in rows], dtype=float)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


class BaseEncoder(nn.Module):
    """Compact general cold-start representation (no fixed slots, no COW, no forced neural transition)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 20), nn.Tanh(), nn.Linear(20, WIDTH), nn.Tanh())
        self.y = nn.Linear(WIDTH, 2)

    def forward(self, x):
        h = self.net(x)
        return self.y(h), h


def new_encoder(seed: int) -> BaseEncoder:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return BaseEncoder()


def export_net(net: nn.Module) -> dict:
    return {k: v.detach().tolist() for k, v in net.state_dict().items()}


def load_net(weights: dict) -> BaseEncoder:
    net = new_encoder(0)
    net.load_state_dict({k: tensor(v) for k, v in weights.items()})
    return net


def _train_base(net: BaseEncoder, rows, steps: int, lr: float = 0.012, cutoff=None) -> int:
    x = tensor(xrows(rows))
    y = tensor([r["y"] for r in rows])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.004)
    done = 0
    for _ in range(steps):
        if cutoff is not None and time.process_time() >= cutoff:
            break
        opt.zero_grad()
        pred, _ = net(x)
        loss = nn.functional.smooth_l1_loss(pred, y, beta=BETA)
        loss.backward()
        opt.step()
        done += 1
    return done


class ScopeModel:
    """Empirical applicability scope model learned purely from observed inputs and local residuals.

    Distinguishes SUPPORTED, REFUTED, OUT_OF_SCOPE, AMBIGUOUS_INTERVENTION, UNIDENTIFIABLE.
    """

    def __init__(self, support_x: np.ndarray, radius_q90: float, resid_x=None, resid_bad=None):
        self.support_x = np.asarray(support_x, dtype=float)
        self.radius_q90 = float(max(0.15, radius_q90))
        self.resid_x = [] if resid_x is None else [list(v) for v in resid_x]
        self.resid_bad = [] if resid_bad is None else [float(v) for v in resid_bad]

    @classmethod
    def fit_empirical(cls, rows):
        x = xrows(rows)
        # Compute k=5 nearest-neighbor distance within empirical training support (weighted action distance)
        scale = np.array([1.0, 1.0, 0.85, 0.85, 0.85])
        xs = x * scale
        d2 = ((xs[:, None, :] - xs[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(d2, np.inf)
        k = min(5, max(1, len(x) - 1))
        kth = np.sqrt(np.partition(d2, k - 1, axis=1)[:, k - 1])
        r90 = float(np.quantile(kth, 0.90))
        return cls(x, r90)

    def _knn_dist(self, x: np.ndarray) -> np.ndarray:
        scale = np.array([1.0, 1.0, 0.85, 0.85, 0.85])
        xs = x * scale
        ss = self.support_x * scale
        d2 = ((xs[:, None, :] - ss[None, :, :]) ** 2).sum(axis=2)
        k = min(5, len(ss))
        return np.sqrt(np.partition(d2, k - 1, axis=1)[:, :k].mean(axis=1))

    def record_validation(self, x_row: np.ndarray, pred_y: np.ndarray, obs_y: np.ndarray, noise_var: np.ndarray):
        std_err2 = float(np.mean((obs_y - pred_y) ** 2 / np.maximum(0.015, noise_var)))
        # Smooth local refutation indicator in [0, 1]
        bad = float(1.0 / (1.0 + np.exp(-(std_err2 - 3.0))))
        self.resid_x.append(np.asarray(x_row, dtype=float).tolist())
        self.resid_bad.append(bad)

    def reliability(self, x: np.ndarray, perturb_scope: bool = False) -> np.ndarray:
        """Return empirical applicability weight in [0.02, 1.0] for each row in x."""
        if perturb_scope:
            # Perturb scope ONLY (invert coordinates for distance check while keeping model content intact)
            xp = x.copy()
            xp[:, :2] = -xp[:, :2]
            xp[:, 2:] = xp[:, [4, 3, 2]]
            x_eval = xp
        else:
            x_eval = x
        dist = self._knn_dist(x_eval)
        # Smooth empirical support decay: 1.0 well inside observed support, decays outside 1.25 * r90
        support_w = 1.0 / (1.0 + np.exp(3.8 * (dist / self.radius_q90 - 1.25)))
        if not self.resid_x:
            return np.clip(support_w, 0.02, 1.0)
        rx = np.asarray(self.resid_x, dtype=float)
        rb = np.asarray(self.resid_bad, dtype=float)
        scale = np.array([1.0, 1.0, 0.85, 0.85, 0.85])
        d2 = (((x_eval * scale)[:, None, :] - (rx * scale)[None, :, :]) ** 2).sum(axis=2)
        kern = np.exp(-d2 / (2.0 * (0.45 ** 2)))
        ksum = kern.sum(axis=1)
        local_bad = np.where(ksum > 0.08, (kern @ rb) / np.maximum(1e-8, ksum), 0.0)
        # If local D evidence strongly supports a point slightly outside Stage-A box, allow bounded scope expansion!
        local_good = np.where(ksum > 0.15, (kern @ (1.0 - rb)) / np.maximum(1e-8, ksum), 0.0)
        expanded = np.maximum(support_w, 0.85 * local_good * (1.0 - np.exp(-ksum)))
        return np.clip(expanded * (1.0 - 0.90 * local_bad), 0.02, 1.0)

    def classify(self, x: np.ndarray, epi_sd: np.ndarray, noise_sd: np.ndarray) -> list:
        dist = self._knn_dist(x)
        rel = self.reliability(x)
        labels = []
        for i in range(len(x)):
            ns = float(np.mean(noise_sd[i]))
            es = float(np.mean(epi_sd[i]))
            if ns > 0.30 and ns > 1.5 * es:
                labels.append("UNIDENTIFIABLE")
            elif rel[i] < 0.25 and dist[i] <= self.radius_q90 * 1.35:
                labels.append("REFUTED")
            elif dist[i] > self.radius_q90 * 1.35 and rel[i] < 0.35:
                labels.append("OUT_OF_SCOPE")
            elif es > 0.22 and es > 0.8 * ns:
                labels.append("AMBIGUOUS_INTERVENTION")
            else:
                labels.append("SUPPORTED")
        return labels

    def state(self) -> dict:
        return {
            "support_x": self.support_x.tolist(),
            "radius_q90": self.radius_q90,
            "resid_x": self.resid_x,
            "resid_bad": self.resid_bad,
        }

    @classmethod
    def from_state(cls, d: dict):
        return cls(np.asarray(d["support_x"]), d["radius_q90"], d["resid_x"], d["resid_bad"])


class Warm:
    """Shared A/B/C cold-start experience encoder, linear transition, noise estimator, and Stage-A scope."""

    def __init__(self, seal: dict):
        self.seal = seal
        s = seal["model"]
        assert digest(s) == seal["sha256"]
        self.net = load_net(s["current"])
        self.archived = load_net(s["archived"])
        self.archived_scope = ScopeModel.from_state(s["archived_scope"])
        self.rows = s["rows"]
        self.stage_a_rows = s["stage_a_rows"]
        self.raw_step = np.asarray(s["raw_step"], dtype=float)
        self.noise_examples = np.asarray(s["noise_examples"], dtype=float)
        self.noise_vars = np.asarray(s["noise_vars"], dtype=float)
        self.seed = int(s["seed"])

    @classmethod
    def train(cls, seed: int, batches, calibration, steps: int):
        net = new_encoder(seed)
        history = []
        rows = []
        archived = None
        stage_a_rows = list(batches[0])
        for stage, block in enumerate(batches):
            rows += block
            _train_base(net, rows, steps)
            cur = export_net(net)
            if archived is None:
                archived = cur
            history.append({"stage": stage, "weights_sha256": digest(cur), "rows": len(rows)})
        archived_scope = ScopeModel.fit_empirical(stage_a_rows)
        groups = defaultdict(list)
        for r in calibration:
            groups[r["id"]].append(r)
        examples = xrows([rs[0] for rs in groups.values()])
        nvars = np.array([np.var([o["y"] for o in rs], axis=0, ddof=1) for rs in groups.values()], dtype=float)
        x = xrows(rows)
        tr = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 0.10, x.T @ np.asarray([r["x_next"] for r in rows]))
        state = {
            "seed": int(seed),
            "config": {"inputs": 5, "hidden": 20, "width": WIDTH, "outputs": 2, "beta": BETA},
            "current": cur,
            "archived": archived,
            "archived_scope": archived_scope.state(),
            "lineage": history,
            "stage_a_rows": stage_a_rows,
            "rows": rows,
            "raw_step": tr.tolist(),
            "calibration": calibration,
            "noise_examples": examples.tolist(),
            "noise_vars": nvars.tolist(),
            "rng_contract": "scoped torch init; deterministic full-batch AdamW; per-arm PCG64 separately sealed",
        }
        return cls({"model": state, "sha256": digest(state)})

    def observe(self, rows, content: str = "normal"):
        x = xrows(rows)
        with torch.no_grad():
            y, h = self.net(tensor(x))
            if content == "swap":
                mirror = x.copy()
                mirror[:, :2] *= -1.0
                mirror[:, 2:] = mirror[:, [4, 3, 2]]
                old, _ = self.archived(tensor(mirror))
            else:
                old, _ = self.archived(tensor(x))
        x_next = x @ self.raw_step
        return x, y.numpy(), old.numpy(), h.numpy(), x_next

    def noise(self, x: np.ndarray) -> np.ndarray:
        delta = x[:, None, :] - self.noise_examples[None, :, :]
        ix = np.argsort((delta ** 2).sum(2), axis=1)[:, :3]
        return np.maximum(0.004, self.noise_vars[ix].mean(1))

    def atoms(self, rows, content: str = "normal", include_archived_diff: bool = True):
        """Extract Core's accessible atomic feature matrix (N, 20) from observations + Warm encoder."""
        x, y, old, h, x_next = self.observe(rows, content=content)
        diff = (old - y)[:, :1] if include_archived_diff else np.zeros((len(x), 1))
        A = np.column_stack([x, h, y, diff])  # 5 + 12 + 2 + 1 = 20 atoms
        return A, x, y, old, h, x_next


# --- Disclosed Generic Computational Expression Evaluator (HUMAN_SPECIFIED_PRIOR ops) ---

def _apply_unary(v: np.ndarray, op: str) -> np.ndarray:
    if op == "id":
        return v
    if op == "sq":
        return np.clip(v * v, -10.0, 10.0)
    if op == "abs":
        return np.abs(v)
    if op == "tanh":
        return np.tanh(2.0 * v)
    if op == "relu_pos":
        return np.maximum(0.0, v)
    if op == "relu_neg":
        return np.maximum(0.0, -v)
    raise ValueError(f"Unknown unary op {op}")


def eval_term(A: np.ndarray, term: dict) -> np.ndarray:
    kind = term["kind"]
    if kind == "unary":
        return _apply_unary(A[:, term["a"]], term["op"])
    if kind == "prod":
        return _apply_unary(A[:, term["a"]], term.get("op_a", "id")) * _apply_unary(A[:, term["b"]], term.get("op_b", "id"))
    if kind == "local_gate":
        # Experience-discovered soft/hard threshold gate on atom v_idx at learned tau
        v = A[:, term["v"]]
        g = 1.0 / (1.0 + np.exp(-6.0 * term["dir"] * (v - term["tau"])))
        if "inner" in term and term["inner"] is not None:
            return g * eval_term(A, term["inner"])
        return g
    raise ValueError(f"Unknown term kind {kind}")


def eval_expr_design(A: np.ndarray, expr_spec: dict) -> np.ndarray:
    cols = [np.ones((len(A), 1), dtype=float)]
    for t in expr_spec["terms"]:
        cols.append(eval_term(A, t)[:, None])
    return np.hstack(cols)


class Ridge:
    """Robust recursive Ridge regression supporting exact Sherman-Morrison virtual updates."""

    def __init__(self, width: int, reg: float = 0.65):
        self.width = int(width)
        self.reg = float(reg)
        self.inv = np.eye(self.width, dtype=float) * self.reg
        self.weights = np.zeros((self.width, 2), dtype=float)
        self.updates = 0

    def prior(self, z: np.ndarray):
        a = z @ self.inv
        return z @ self.weights, np.maximum(0.0, np.sum(a * z, axis=1))

    def observe(self, z_row: np.ndarray, target: np.ndarray):
        base = z_row @ self.weights
        residual = target - base
        robust = min(1.0, BETA / max(1e-10, float(np.max(np.abs(residual)))))
        u = self.inv @ z_row
        den = 1.0 / robust + float(z_row @ u)
        self.weights += np.outer(u, residual) / den
        self.inv -= np.outer(u, u) / den
        self.updates += 1

    def virtual_after(self, z_row: np.ndarray, target: np.ndarray, z_pool: np.ndarray):
        """Exact rank-1 Sherman-Morrison virtual update without mutating self."""
        base = z_row @ self.weights
        residual = target - base
        robust = min(1.0, BETA / max(1e-10, float(np.max(np.abs(residual)))))
        u = self.inv @ z_row
        den = 1.0 / robust + float(z_row @ u)
        w_new = self.weights + np.outer(u, residual) / den
        # Updated leverage on pool: z^T (inv - u u^T / den) z = lev_old - (z @ u)^2 / den
        pred_pool = z_pool @ w_new
        zu = z_pool @ u
        a = z_pool @ self.inv
        lev_new = np.maximum(0.0, np.sum(a * z_pool, axis=1) - (zu ** 2) / den)
        return pred_pool, lev_new

    def state(self) -> dict:
        return {
            "width": self.width,
            "reg": self.reg,
            "inv": self.inv.tolist(),
            "weights": self.weights.tolist(),
            "updates": self.updates,
        }

    @classmethod
    def from_state(cls, d: dict):
        r = cls(d["width"], d["reg"])
        r.inv = np.asarray(d["inv"], dtype=float)
        r.weights = np.asarray(d["weights"], dtype=float)
        r.updates = int(d["updates"])
        return r


# --- Experience-Driven Dynamic Hypothesis Synthesis (Section 5) ---

def _corr_score(vec: np.ndarray, resid: np.ndarray, inv_noise: np.ndarray) -> float:
    v = vec - vec.mean()
    nv = float(np.sqrt(np.mean(v * v) + 1e-10))
    if nv < 1e-5:
        return 0.0
    vn = v / nv
    # Noise-weighted correlation across both output dimensions
    c0 = float(np.mean(vn * resid[:, 0] * inv_noise[:, 0]))
    c1 = float(np.mean(vn * resid[:, 1] * inv_noise[:, 1]))
    return abs(c0) + 0.5 * abs(c1)


def _greedy_select_terms(A: np.ndarray, resid: np.ndarray, inv_noise: np.ndarray, candidates: list, max_terms: int) -> list:
    chosen = []
    chosen_vecs = []
    cur_res = resid.copy()
    for _ in range(max_terms):
        best_s = 0.02
        best_t = None
        best_v = None
        for t in candidates:
            v = eval_term(A, t)
            # Check non-redundancy against already chosen terms
            if chosen_vecs:
                v0 = v - v.mean()
                vn = np.linalg.norm(v0)
                if vn < 1e-6:
                    continue
                if any(abs(float(np.dot(v0, c0))) / (vn * np.linalg.norm(c0) + 1e-8) > 0.92 for c0 in chosen_vecs):
                    continue
            s = _corr_score(v, cur_res, inv_noise)
            if s > best_s:
                best_s = s
                best_t = t
                best_v = v
        if best_t is None:
            break
        chosen.append(best_t)
        v0 = best_v - best_v.mean()
        chosen_vecs.append(v0)
        # Residualize cur_res via damped projection
        denom = float(np.dot(v0, v0)) + 1.5
        for j in range(2):
            cur_res[:, j] -= (float(np.dot(v0, cur_res[:, j])) / denom) * v0
    return chosen


def synthesize_hypotheses(
    warm: Warm,
    obs_rows: list,
    max_k: int = 4,
    include_archived_diff: bool = True,
    step_created: int = 0,
) -> tuple:
    """Construct up to max_k executable structural hypotheses dynamically from observed D residuals.

    Returns (list_of_expr_specs, diagnostics_dict).
    """
    A, x, y_base, old, h, _ = warm.atoms(obs_rows, include_archived_diff=include_archived_diff)
    y_obs = np.asarray([r["y"] for r in obs_rows], dtype=float)
    resid = y_obs - y_base
    nvar = warm.noise(x)
    inv_noise = 1.0 / np.sqrt(nvar + 0.01)
    std_r2 = float(np.mean((resid ** 2) / np.maximum(0.015, nvar)))
    excess_signal = std_r2 > 1.55

    # Build generic candidate term pool from disclosed primitives (atoms 0..19)
    n_atoms = A.shape[1]
    unary_pool = [{"kind": "unary", "a": i, "op": op} for i in range(n_atoms) for op in ("id", "tanh", "sq", "relu_pos")]
    # Select top 8 residual-correlated unary atoms to form pairwise products (keeps synthesis fast & general)
    top_atom_idx = sorted(range(n_atoms), key=lambda i: _corr_score(A[:, i], resid, inv_noise), reverse=True)[:8]
    prod_pool = [
        {"kind": "prod", "a": i, "b": j, "op_a": "id", "op_b": "id"}
        for idx_i, i in enumerate(top_atom_idx)
        for j in top_atom_idx[idx_i:]
    ]
    # Also include tanh(prod) proxies via unary-transformed products on top 5
    prod_nl_pool = [
        {"kind": "prod", "a": i, "b": j, "op_a": "tanh", "op_b": "id"}
        for i in top_atom_idx[:5]
        for j in top_atom_idx[:5]
        if i != j
    ]
    full_pool = unary_pool + prod_pool + prod_nl_pool

    specs = []
    # 1. Residual-driven nonlinear/interaction hypothesis (up to 4 terms -> 10 online weights)
    t1 = _greedy_select_terms(A, resid, inv_noise, full_pool, max_terms=4)
    if not t1:
        t1 = [{"kind": "unary", "a": top_atom_idx[0], "op": "id"}]
    specs.append({
        "name": f"dyn_nonlinear_s{step_created}",
        "family_kind": "residual_nonlinear",
        "origin": "PROTOMIND_CORE_GENERATED",
        "primitive_prior": "unary+prod",
        "terms": t1,
        "reg": 0.65,
        "trigger_std_r2": std_r2,
        "excess_signal": excess_signal,
        "step_created": step_created,
        "trigger_rows_sha256": digest(obs_rows),
    })

    # 2. Experience-discovered local counterexample gate hypothesis (learns split variable & tau from residuals!)
    best_split = (0, 1.0, 0.0, -1.0)
    r_mag = np.sum((resid ** 2) / np.maximum(0.015, nvar), axis=1)
    for v_idx in range(min(17, n_atoms)):
        vals = A[:, v_idx]
        if float(np.std(vals)) < 1e-4:
            continue
        for q in (0.30, 0.50, 0.70):
            tau = float(np.quantile(vals, q))
            for d in (1.0, -1.0):
                mask = (d * (vals - tau)) > 0
                if mask.sum() < 2 or (~mask).sum() < 2:
                    continue
                gain = float(r_mag[mask].mean() - r_mag[~mask].mean())
                if gain > best_split[3]:
                    best_split = (v_idx, d, tau, gain)
    v_best, d_best, tau_best, split_gain = best_split
    gate_term = {"kind": "local_gate", "v": int(v_best), "dir": float(d_best), "tau": float(tau_best), "inner": None}
    gated_pool = [
        {"kind": "local_gate", "v": int(v_best), "dir": float(d_best), "tau": float(tau_best), "inner": t}
        for t in (unary_pool[:24] + prod_pool[:20])
    ]
    t2 = [gate_term] + _greedy_select_terms(A, resid, inv_noise, gated_pool, max_terms=3)
    specs.append({
        "name": f"dyn_local_gate_s{step_created}",
        "family_kind": "residual_local_gate",
        "origin": "PROTOMIND_CORE_GENERATED",
        "primitive_prior": "local_gate+unary+prod",
        "learned_split": {"atom": int(v_best), "dir": float(d_best), "tau": float(tau_best), "gain": float(split_gain)},
        "terms": t2,
        "reg": 0.55,
        "trigger_std_r2": std_r2,
        "excess_signal": excess_signal,
        "step_created": step_created,
        "trigger_rows_sha256": digest(obs_rows),
    })

    # 3. Action-conditioned residual hypothesis (learns which action shows largest excess residual)
    act_scores = []
    for a_idx in range(3):
        mask = x[:, 2 + a_idx] > 0.5
        act_scores.append(float(r_mag[mask].mean()) if mask.any() else 0.0)
    hot_a = int(np.argmax(act_scores))
    act_pool = [
        {"kind": "prod", "a": 2 + hot_a, "b": j, "op_a": "id", "op_b": op}
        for j in top_atom_idx[:6]
        for op in ("id", "tanh")
        if j != 2 + hot_a
    ]
    t3 = [{"kind": "unary", "a": 2 + hot_a, "op": "id"}] + _greedy_select_terms(A, resid, inv_noise, act_pool, max_terms=3)
    specs.append({
        "name": f"dyn_action_cond_s{step_created}",
        "family_kind": "residual_action_cond",
        "origin": "PROTOMIND_CORE_GENERATED",
        "primitive_prior": "action_prod",
        "hot_action": hot_a,
        "terms": t3,
        "reg": 0.60,
        "trigger_std_r2": std_r2,
        "excess_signal": excess_signal,
        "step_created": step_created,
        "trigger_rows_sha256": digest(obs_rows),
    })

    # 4. Parsimonious low-complexity hypothesis (strong regularization to resist noise traps H14-G)
    t4 = _greedy_select_terms(A, resid, inv_noise, unary_pool, max_terms=2)
    if not t4:
        t4 = [{"kind": "unary", "a": top_atom_idx[0], "op": "id"}]
    specs.append({
        "name": f"dyn_parsimonious_s{step_created}",
        "family_kind": "residual_parsimonious",
        "origin": "PROTOMIND_CORE_GENERATED",
        "primitive_prior": "unary_compact",
        "terms": t4,
        "reg": 0.30,
        "trigger_std_r2": std_r2,
        "excess_signal": excess_signal,
        "step_created": step_created,
        "trigger_rows_sha256": digest(obs_rows),
    })

    diag = {
        "std_residual_sq": std_r2,
        "excess_signal": excess_signal,
        "n_obs_used": len(obs_rows),
        "n_specs_synthesized": min(max_k, len(specs)),
        "hot_action": hot_a,
        "best_split": {"atom": int(v_best), "dir": float(d_best), "tau": float(tau_best), "gain": float(split_gain)},
    }
    return specs[:max_k], diag


def fixed_matched_specs(max_k: int = 4) -> list:
    """Matched-capacity fixed human-specified 4-candidate library (exact same K=4 & <=40 weight cap)."""
    specs = [
        {
            "name": "fixed_linear_xy",
            "family_kind": "fixed_matched",
            "origin": "HUMAN_SPECIFIED_PRIOR",
            "terms": [
                {"kind": "unary", "a": 0, "op": "id"},
                {"kind": "unary", "a": 1, "op": "id"},
                {"kind": "unary", "a": 2, "op": "id"},
                {"kind": "unary", "a": 4, "op": "id"},
            ],
            "reg": 0.65,
        },
        {
            "name": "fixed_quadratic",
            "family_kind": "fixed_matched",
            "origin": "HUMAN_SPECIFIED_PRIOR",
            "terms": [
                {"kind": "unary", "a": 0, "op": "sq"},
                {"kind": "unary", "a": 1, "op": "sq"},
                {"kind": "prod", "a": 0, "b": 1, "op_a": "id", "op_b": "id"},
                {"kind": "prod", "a": 18, "b": 4, "op_a": "id", "op_b": "id"},
            ],
            "reg": 0.65,
        },
        {
            "name": "fixed_hidden_linear",
            "family_kind": "fixed_matched",
            "origin": "HUMAN_SPECIFIED_PRIOR",
            "terms": [
                {"kind": "unary", "a": 5, "op": "id"},
                {"kind": "unary", "a": 6, "op": "id"},
                {"kind": "unary", "a": 7, "op": "id"},
                {"kind": "unary", "a": 8, "op": "id"},
            ],
            "reg": 0.65,
        },
        {
            "name": "fixed_archived_action",
            "family_kind": "fixed_matched",
            "origin": "HUMAN_SPECIFIED_PRIOR",
            "terms": [
                {"kind": "unary", "a": 19, "op": "id"},
                {"kind": "prod", "a": 19, "b": 4, "op_a": "id", "op_b": "id"},
                {"kind": "unary", "a": 17, "op": "tanh"},
                {"kind": "unary", "a": 18, "op": "tanh"},
            ],
            "reg": 0.65,
        },
    ]
    return specs[:max_k]


def random_matched_specs(rng: np.random.Generator, max_k: int = 4, n_atoms: int = 20) -> list:
    """Matched-capacity random structures from exact same primitive space (K=4, <=40 online weights)."""
    specs = []
    for k in range(max_k):
        terms = []
        n_t = 4 if k < 3 else 2
        for _ in range(n_t):
            kind = str(rng.choice(["unary", "prod", "local_gate"]))
            if kind == "unary":
                terms.append({"kind": "unary", "a": int(rng.integers(n_atoms)), "op": str(rng.choice(["id", "sq", "tanh", "relu_pos"]))})
            elif kind == "prod":
                terms.append({"kind": "prod", "a": int(rng.integers(n_atoms)), "b": int(rng.integers(n_atoms)), "op_a": "id", "op_b": "id"})
            else:
                inner = {"kind": "unary", "a": int(rng.integers(n_atoms)), "op": "id"}
                terms.append({"kind": "local_gate", "v": int(rng.integers(n_atoms)), "dir": float(rng.choice([-1.0, 1.0])), "tau": float(rng.uniform(-0.5, 0.5)), "inner": inner})
        specs.append({
            "name": f"rand_struct_{k}",
            "family_kind": "random_matched",
            "origin": "RANDOM_STRUCTURE_CONTROL",
            "terms": terms,
            "reg": 0.60,
        })
    return specs


# --- Core Learner with Empirical Support, Scope, Dynamic Formation & Ablation Hooks ---

class HypothesisCore:
    """Adaptive hypothesis-forming learner with full SHA-256 sealing & causal ablation controls.

    Modes:
    - retains base (`retain_current`) + scope-aware archived (`retain_archived_scoped`)
    - plus up to K=4 executable residual-correction hypotheses (`expr_spec` + `Ridge`)
    - weights hypotheses by empirical Huber-loss support (`empirical_support`, NOT claimed strict Bayesian posterior)
    """

    def __init__(
        self,
        warm: Warm,
        specs: list,
        *,
        use_archive: bool = True,
        scope_aware_archive: bool = True,
        perturb_archive_scope: bool = False,
        archive_content: str = "normal",
        seed_offset: int = 0,
    ):
        self.warm = warm
        self.use_archive = bool(use_archive)
        self.scope_aware_archive = bool(scope_aware_archive)
        self.perturb_archive_scope = bool(perturb_archive_scope)
        self.archive_content = str(archive_content)
        self.seed_offset = int(seed_offset)
        self.rng = np.random.default_rng(warm.seed + 1009 * self.seed_offset)
        self.archive_scope = ScopeModel.from_state(warm.archived_scope.state())
        self.rows = []
        self.specs = deepcopy(specs)
        self.modes = ["retain_current"]
        if self.use_archive:
            self.modes.append("retain_archived")
        self.regressions = {}
        self.spec_by_name = {}
        for sp in self.specs:
            nm = sp["name"]
            self.modes.append(nm)
            self.spec_by_name[nm] = sp
            self.regressions[nm] = Ridge(1 + len(sp["terms"]), reg=sp.get("reg", 0.65))
        self.log_support = np.zeros(len(self.modes), dtype=float)
        # Slight prior bias favoring retain_current when no evidence yet (prevents noise-driven spurious shift)
        self.log_support[0] = 0.25
        self.synthesis_trace = []

    def online_param_count(self) -> int:
        return int(sum(r.width * 2 for r in self.regressions.values()))

    def empirical_support(self, blocked_names=None) -> np.ndarray:
        ls = self.log_support.copy()
        if blocked_names:
            for nm in blocked_names:
                if nm in self.modes:
                    ls[self.modes.index(nm)] = -1e9
        w = np.exp(ls - np.max(ls))
        s = float(w.sum())
        if s <= 0 or not np.isfinite(s):
            w = np.zeros_like(ls)
            w[0] = 1.0
            return w
        return w / s

    def _evaluate_modes(self, rows, *, archive_content_override=None, perturb_scope_override=None):
        ac = self.archive_content if archive_content_override is None else archive_content_override
        ps = self.perturb_archive_scope if perturb_scope_override is None else perturb_scope_override
        A, x, y_base, old, h, x_next = self.warm.atoms(rows, content=ac, include_archived_diff=self.use_archive)
        arch_rel = self.archive_scope.reliability(x, perturb_scope=ps) if self.scope_aware_archive else np.ones(len(x))
        preds = []
        levs = []
        designs = {}
        for nm in self.modes:
            if nm == "retain_current":
                preds.append(y_base)
                levs.append(np.full(len(x), 0.020))
            elif nm == "retain_archived":
                # Scope-aware blend: inside empirical scope uses archived; outside smoothly reverts to current
                p = arch_rel[:, None] * old + (1.0 - arch_rel[:, None]) * y_base
                # Higher uncertainty outside empirical scope
                lv = 0.025 + 0.25 * (1.0 - arch_rel)
                preds.append(p)
                levs.append(lv)
            else:
                z = eval_expr_design(A, self.spec_by_name[nm])
                corr, lv = self.regressions[nm].prior(z)
                preds.append(y_base + corr)
                levs.append(lv)
                designs[nm] = z
        return np.stack(preds), np.stack(levs), designs, x, y_base, old, x_next, arch_rel

    def forecast(self, rows, *, blocked_names=None, archive_content_override=None, perturb_scope_override=None):
        yp, lev, designs, x, y_base, old, x_next, arch_rel = self._evaluate_modes(
            rows,
            archive_content_override=archive_content_override,
            perturb_scope_override=perturb_scope_override,
        )
        w = self.empirical_support(blocked_names=blocked_names)
        mean = np.einsum("m,mij->ij", w, yp)
        between = np.einsum("m,mij->ij", w, (yp - mean) ** 2)
        within = 0.020 * np.einsum("m,mi->i", w, lev)[:, None]
        epi_sd = np.sqrt(np.maximum(0.0008, between + within))
        noise_var = self.warm.noise(x)
        noise_sd = np.sqrt(noise_var)
        scope_labels = self.archive_scope.classify(x, epi_sd, noise_sd)
        abstain = np.array([lbl == "UNIDENTIFIABLE" for lbl in scope_labels], dtype=bool)
        return {
            "mean": mean,
            "x_next": x_next,
            "mode_preds": yp,
            "mode_levs": lev,
            "designs": designs,
            "support": w,
            "epi_sd": epi_sd,
            "noise_sd": noise_sd,
            "scope_labels": scope_labels,
            "abstain": abstain,
            "archive_rel": arch_rel,
        }

    def update(self, row: dict):
        yp, _, designs, x, y_base, old, _, _ = self._evaluate_modes([row])
        y_obs = np.asarray(row["y"], dtype=float)
        nvar = self.warm.noise(x)[0]
        scale = np.sqrt(nvar + 0.028)
        # Update empirical scope validation for archived model
        self.archive_scope.record_validation(x[0], old[0], y_obs, nvar)
        # Update empirical model support using pre-update locked predictions!
        for i, nm in enumerate(self.modes):
            err = (y_obs - yp[i, 0]) / scale
            huber = np.where(np.abs(err) < 1.5, 0.5 * err ** 2, 1.5 * (np.abs(err) - 0.75))
            self.log_support[i] -= float(huber.mean()) * 0.85
            if nm in self.regressions:
                self.regressions[nm].observe(designs[nm][0], y_obs - y_base[0])
        self.log_support -= np.max(self.log_support)
        self.rows.append(deepcopy(row))

    def replace_dynamic_specs(self, new_specs: list, replay_rows: list):
        """Rebuild dynamic hypotheses from experience and replay accumulated D observations."""
        self.specs = deepcopy(new_specs)
        self.modes = ["retain_current"]
        if self.use_archive:
            self.modes.append("retain_archived")
        self.regressions = {}
        self.spec_by_name = {}
        for sp in self.specs:
            nm = sp["name"]
            self.modes.append(nm)
            self.spec_by_name[nm] = sp
            self.regressions[nm] = Ridge(1 + len(sp["terms"]), reg=sp.get("reg", 0.65))
        self.log_support = np.zeros(len(self.modes), dtype=float)
        self.log_support[0] = 0.25
        self.archive_scope = ScopeModel.from_state(self.warm.archived_scope.state())
        self.rows = []
        for r in replay_rows:
            self.update(r)

    def seal(self) -> dict:
        data = {
            "warm": self.warm.seal["sha256"],
            "use_archive": self.use_archive,
            "scope_aware_archive": self.scope_aware_archive,
            "perturb_archive_scope": self.perturb_archive_scope,
            "archive_content": self.archive_content,
            "seed_offset": self.seed_offset,
            "modes": self.modes,
            "specs": self.specs,
            "log_support": self.log_support.tolist(),
            "archive_scope": self.archive_scope.state(),
            "rng": self.rng.bit_generator.state,
            "rows": self.rows,
            "regressions": {k: v.state() for k, v in self.regressions.items()},
        }
        data = json.loads(canonical(data))
        return {"model": data, "sha256": digest(data)}

    @classmethod
    def restore(cls, warm: Warm, seal: dict):
        d = seal["model"]
        if digest(d) != seal["sha256"] or warm.seal["sha256"] != d["warm"]:
            raise ValueError("Tampered or mismatched H014 checkpoint")
        c = cls(
            warm,
            d["specs"],
            use_archive=d["use_archive"],
            scope_aware_archive=d["scope_aware_archive"],
            perturb_archive_scope=d["perturb_archive_scope"],
            archive_content=d["archive_content"],
            seed_offset=d["seed_offset"],
        )
        c.modes = list(d["modes"])
        c.log_support = np.asarray(d["log_support"], dtype=float)
        c.archive_scope = ScopeModel.from_state(d["archive_scope"])
        c.rows = deepcopy(d["rows"])
        c.rng.bit_generator.state = deepcopy(d["rng"])
        c.regressions = {k: Ridge.from_state(v) for k, v in d["regressions"].items()}
        return c


# --- Value-Based Inquiry & Stopping (Sections 7 & 9) ---

def _empirical_epistemic_scale(learner: HypothesisCore) -> float:
    """Estimate empirical excess residual variance above calibrated aleatoric noise (textbook Ridge scale)."""
    if not learner.rows:
        return 0.05
    x, y_base, _, _, _ = learner.warm.observe(learner.rows)
    y_obs = np.asarray([r["y"] for r in learner.rows], dtype=float)
    # Use current model predictions on observed D rows minus calibrated aleatoric noise variance
    fc = learner.forecast(learner.rows)
    res_mse = float(np.mean((y_obs - fc["mean"]) ** 2))
    noise_mse = float(np.mean(learner.warm.noise(x)))
    excess = max(0.0, res_mse - 0.90 * noise_mse)
    return float(np.clip(0.015 + 1.25 * excess, 0.015, 0.35))


def _pool_epistemic_loss(w: np.ndarray, yp: np.ndarray, lev: np.ndarray, epi_scale: float = 0.020) -> float:
    mean = np.einsum("m,mij->ij", w, yp)
    between = np.einsum("m,mij->ij", w, (yp - mean) ** 2)
    within = epi_scale * np.einsum("m,mi->i", w, lev)[:, None]
    return float(np.mean(between + within))


def score_queries(
    learner: HypothesisCore,
    menu: list,
    repeat_counts: dict,
    policy: str,
    *,
    ref_pool: list,
    query_cost: float = 0.004,
    blocked_names=None,
    allow_repeats: bool = False,
    max_repeats: int = 2,
    competitor: HypothesisCore = None,
):
    """Score every legal menu condition under the specified inquiry policy.

    NEVER accesses evaluator holdout truth; uses ONLY Core's accessible ref_pool.
    Returns (selected_id_or_None, decision_dict, all_scores_list, virtual_cpu_s).
    """
    t0 = time.process_time()
    fc_menu = learner.forecast(menu, blocked_names=blocked_names)
    yp_m = fc_menu["mode_preds"]
    mu_m = fc_menu["mean"]
    w_cur = fc_menu["support"]
    epi_m = fc_menu["epi_sd"]
    noise_m = fc_menu["noise_sd"]
    designs_m = fc_menu["designs"]
    n_menu = len(menu)

    legal = []
    for idx in range(n_menu):
        rc = repeat_counts.get(idx, 0)
        if allow_repeats:
            if rc < max_repeats:
                legal.append(idx)
        else:
            if rc == 0:
                legal.append(idx)

    if policy == "NO_QUERY" or not legal:
        return None, {"decision": "STOP", "reason": "no_query_or_exhausted", "scores": [0.0] * n_menu}, [0.0] * n_menu, time.process_time() - t0

    scores = np.full(n_menu, -np.inf, dtype=float)
    raw_values = np.zeros(n_menu, dtype=float)

    if policy == "RANDOM_QUERY":
        rv = learner.rng.random(n_menu)
        for idx in legal:
            scores[idx] = float(rv[idx])
            raw_values[idx] = float(rv[idx])

    elif policy == "ENSEMBLE_DISAGREEMENT":
        if competitor is not None:
            fc2 = competitor.forecast(menu)
            sc = np.mean(np.abs(mu_m - fc2["mean"]) + 0.65 * (epi_m + fc2["epi_sd"]), axis=1)
        else:
            sc = np.mean(epi_m, axis=1)
        for idx in legal:
            scores[idx] = float(sc[idx])
            raw_values[idx] = float(sc[idx])

    elif policy == "H013_NOISE_NORMALIZED":
        contrast = np.linalg.norm(yp_m - mu_m[None, :, :], axis=2)
        sc = ((contrast * w_cur[:, None]).sum(axis=0) + 0.25 * epi_m.mean(axis=1)) / (0.16 + noise_m.mean(axis=1))
        for idx in legal:
            scores[idx] = float(sc[idx])
            raw_values[idx] = float(sc[idx])

    elif policy in ("EXPECTED_INFORMATION_GAIN", "EXPECTED_FUTURE_LOSS_REDUCTION", "EVOI_STOP", "UNCERTAINTY_THRESHOLD_STOP"):
        fc_pool = learner.forecast(ref_pool, blocked_names=blocked_names)
        yp_p = fc_pool["mode_preds"]
        lev_p = fc_pool["mode_levs"]
        designs_p = fc_pool["designs"]
        base_p = fc_pool["mode_preds"][0]  # retain_current on ref_pool
        base_m = yp_m[0]  # retain_current on menu
        epi_scale = _empirical_epistemic_scale(learner)
        cur_loss = _pool_epistemic_loss(w_cur, yp_p, lev_p, epi_scale)
        cur_ent = float(-np.sum(w_cur * np.log(np.maximum(1e-12, w_cur))))

        # Active modes for fast virtual updates
        active_indices = [i for i, wv in enumerate(w_cur) if wv > 1e-4]
        for idx in legal:
            if policy == "UNCERTAINTY_THRESHOLD_STOP":
                # Generic uncertainty threshold baseline (uses epistemic excess over noise)
                val = float(np.mean(epi_m[idx]) - 0.35 * np.mean(noise_m[idx]))
                scores[idx] = val
                raw_values[idx] = val
                continue

            # 3-point outcome quadrature from predictive distribution at menu[idx]
            tot_sd = np.sqrt(epi_m[idx] ** 2 + noise_m[idx] ** 2)
            y_draws = [
                (0.50, mu_m[idx]),
                (0.25, mu_m[idx] + 1.4142 * tot_sd),
                (0.25, mu_m[idx] - 1.4142 * tot_sd),
            ]
            scale = np.sqrt(noise_m[idx] ** 2 + 0.028)
            exp_post_loss = 0.0
            exp_post_ent = 0.0
            for prob, y_tilde in y_draws:
                # 1. Virtual empirical support update
                ls_new = learner.log_support.copy()
                if blocked_names:
                    for bn in blocked_names:
                        if bn in learner.modes:
                            ls_new[learner.modes.index(bn)] = -1e9
                for m_i in range(len(learner.modes)):
                    if ls_new[m_i] <= -1e8:
                        continue
                    err = (y_tilde - yp_m[m_i, idx]) / scale
                    hub = np.where(np.abs(err) < 1.5, 0.5 * err ** 2, 1.5 * (np.abs(err) - 0.75))
                    ls_new[m_i] -= float(hub.mean()) * 0.85
                w_new = np.exp(ls_new - np.max(ls_new))
                w_new /= np.sum(w_new)

                if policy == "EXPECTED_INFORMATION_GAIN":
                    ent_new = float(-np.sum(w_new * np.log(np.maximum(1e-12, w_new))))
                    exp_post_ent += prob * ent_new
                else:
                    # 2. Exact Sherman-Morrison virtual Ridge updates on ref_pool
                    yp_new = yp_p.copy()
                    lev_new = lev_p.copy()
                    target_res = y_tilde - base_m[idx]
                    for m_i in active_indices:
                        nm = learner.modes[m_i]
                        if nm in learner.regressions:
                            pred_corr, lv_corr = learner.regressions[nm].virtual_after(
                                designs_m[nm][idx], target_res, designs_p[nm]
                            )
                            yp_new[m_i] = base_p + pred_corr
                            lev_new[m_i] = lv_corr
                    exp_post_loss += prob * _pool_epistemic_loss(w_new, yp_new, lev_new, epi_scale)

            if policy == "EXPECTED_INFORMATION_GAIN":
                val = max(0.0, cur_ent - exp_post_ent)
            else:
                # Gross expected future loss reduction minus pre-committed query cost
                gross_gain = max(0.0, cur_loss - exp_post_loss)
                val = gross_gain - query_cost
            scores[idx] = float(val)
            raw_values[idx] = float(val)
    else:
        raise ValueError(f"Unknown inquiry policy {policy}")

    best_idx = int(np.argmax(scores))
    best_val = float(scores[best_idx])
    virt_cpu = time.process_time() - t0

    # Autonomous STOP checks (Phase 3)
    if policy == "EVOI_STOP" and best_val <= 0.0:
        return None, {
            "decision": "STOP",
            "reason": "evoi_below_query_cost",
            "best_candidate": best_idx,
            "best_net_value": best_val,
            "query_cost": query_cost,
            "scores": raw_values.tolist(),
        }, raw_values.tolist(), virt_cpu

    if policy == "UNCERTAINTY_THRESHOLD_STOP" and best_val <= 0.05:
        return None, {
            "decision": "STOP",
            "reason": "uncertainty_below_threshold",
            "best_candidate": best_idx,
            "best_net_value": best_val,
            "scores": raw_values.tolist(),
        }, raw_values.tolist(), virt_cpu

    lock = {
        "decision": "QUERY",
        "policy": policy,
        "selected_id": best_idx,
        "repeat": int(repeat_counts.get(best_idx, 0)),
        "selected_score": best_val,
        "hypotheses": list(learner.modes),
        "empirical_support": w_cur.tolist(),
        "forecasts": yp_m[:, best_idx, :].tolist(),
        "selected_mean": mu_m[best_idx].tolist(),
        "epi_sd": epi_m[best_idx].tolist(),
        "noise_sd": noise_m[best_idx].tolist(),
        "scope_label": fc_menu["scope_labels"][best_idx],
    }
    return best_idx, lock, raw_values.tolist(), virt_cpu
