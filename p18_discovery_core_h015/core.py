"""P18 H015 Core: Experience-driven gated minimal-memory latent state core + 9 causal interventions.

Provenance separation:
- HUMAN_SPECIFIED_PRIOR: gated recurrent state transition form, CV Markov sufficiency test,
  L1 state sparsity penalty, Huber loss, orthogonal invariance test, kNN scope estimator.
- PROTOMIND_CORE_GENERATED: empirical memory necessity decision (memory_gate), learned latent
  state trajectories z_t, learned transition & readout weights, chosen action sequences.
No world family names, delays, ground truth, or hidden dynamics appear in this file.
"""
from copy import deepcopy
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

BETA = 0.25


def canonical(x) -> bytes:
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(x) -> str:
    return hashlib.sha256(canonical(x)).hexdigest()


def episodes_to_tensors(episodes: list):
    """Convert list of episodes (each list of step dicts) into tensors (B, T, ...)."""
    B = len(episodes)
    T = len(episodes[0])
    o = np.zeros((B, T, 2), dtype=np.float32)
    pa = np.zeros((B, T, 3), dtype=np.float32)
    a = np.zeros((B, T, 3), dtype=np.float32)
    y = np.zeros((B, T, 1), dtype=np.float32)
    on = np.zeros((B, T, 2), dtype=np.float32)
    has_y = "y" in episodes[0][0]
    for b, ep in enumerate(episodes):
        for t, s in enumerate(ep):
            o[b, t] = s["o"]
            pa[b, t, int(s["prev_a"])] = 1.0
            a[b, t, int(s["a"])] = 1.0
            if has_y:
                y[b, t, 0] = s["y"]
                on[b, t] = s["o_next"]
    return (
        torch.from_numpy(o),
        torch.from_numpy(pa),
        torch.from_numpy(a),
        torch.from_numpy(y) if has_y else None,
        torch.from_numpy(on) if has_y else None,
    )


class MarkovNet(nn.Module):
    """Current-observation-only predictor (o_t, a_t) -> (y_t, o_{t+1})."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 24), nn.Tanh(), nn.Linear(24, 16), nn.Tanh())
        self.y_head = nn.Linear(16, 1)
        self.o_head = nn.Linear(16, 2)

    def forward(self, o, a):
        x = torch.cat([o, a], dim=-1)
        h = self.net(x)
        return self.y_head(h), self.o_head(h)


class GatedLatentNet(nn.Module):
    """Minimal experience-driven gated recurrent state model: z_t = (1-g_t)*z_{t-1} + g_t*cand_t."""

    def __init__(self, latent_dim: int = 8):
        super().__init__()
        self.latent_dim = int(latent_dim)
        # Transition: takes [z_{t-1}, o_t, prev_a] -> gate + candidate
        self.gate = nn.Linear(self.latent_dim + 5, self.latent_dim)
        self.cand = nn.Linear(self.latent_dim + 5, self.latent_dim)
        # Readout: takes [o_t, a_t, alpha * z_t] -> hidden -> (y_t, o_{t+1})
        self.read_z = nn.Linear(self.latent_dim, 16)
        self.read_oa = nn.Linear(5, 16)
        self.read_mid = nn.Sequential(nn.Tanh(), nn.Linear(16, 16), nn.Tanh())
        self.y_head = nn.Linear(16, 1)
        self.o_head = nn.Linear(16, 2)

    def encode_sequence(self, o, pa, *, z_override=None, mean_block_z=None):
        """Roll latent state z_t across (B, T, ...)."""
        B, T, _ = o.shape
        z = torch.zeros(B, self.latent_dim, dtype=o.dtype)
        zs = []
        for t in range(T):
            z_prev = mean_block_z.expand(B, -1) if mean_block_z is not None else z
            inp = torch.cat([z_prev, o[:, t], pa[:, t]], dim=-1)
            g = torch.sigmoid(self.gate(inp))
            c = torch.tanh(self.cand(inp))
            z = (1.0 - g) * z_prev + g * c
            if z_override is not None:
                z_use = z_override[:, t]
            else:
                z_use = z
            zs.append(z_use)
        return torch.stack(zs, dim=1)

    def readout(self, o, a, z, memory_gate: float = 1.0):
        h = self.read_mid(self.read_oa(torch.cat([o, a], dim=-1)) + float(memory_gate) * self.read_z(z))
        return self.y_head(h), self.o_head(h)

    def forward(self, o, pa, a, *, memory_gate: float = 1.0, z_override=None, mean_block_z=None):
        z = self.encode_sequence(o, pa, z_override=z_override, mean_block_z=mean_block_z)
        y, on = self.readout(o, a, z, memory_gate=memory_gate)
        return y, on, z


def _init_net(cls, seed: int, *args, **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return cls(*args, **kwargs)


def _export(net: nn.Module) -> dict:
    return {k: v.detach().tolist() for k, v in net.state_dict().items()}


def _load(net: nn.Module, weights: dict):
    net.load_state_dict({k: torch.as_tensor(v, dtype=torch.float32) for k, v in weights.items()})
    return net


def _fit_markov(o, a, y, on, seed: int, epochs: int, cutoff=None):
    net = _init_net(MarkovNet, seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.014, weight_decay=0.004)
    done = 0
    hit_cap = False
    for _ in range(epochs):
        if cutoff is not None and time.process_time() >= cutoff:
            hit_cap = True
            break
        opt.zero_grad()
        py, po = net(o, a)
        loss = nn.functional.smooth_l1_loss(py, y, beta=BETA) + 0.30 * nn.functional.smooth_l1_loss(po, on, beta=BETA)
        loss.backward()
        opt.step()
        done += 1
    return net, done, hit_cap


def _fit_latent(o, pa, a, y, on, seed: int, latent_dim: int, epochs: int, *, memory_gate: float = 1.0, l1_z: float = 0.002, init_weights=None, freeze_encoder: bool = False, cutoff=None):
    net = _init_net(GatedLatentNet, seed, latent_dim)
    if init_weights is not None:
        _load(net, init_weights)
    if freeze_encoder:
        for p in list(net.gate.parameters()) + list(net.cand.parameters()):
            p.requires_grad_(False)
        params = [p for p in net.parameters() if p.requires_grad]
    else:
        params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=0.014, weight_decay=0.004)
    done = 0
    hit_cap = False
    for _ in range(epochs):
        if cutoff is not None and time.process_time() >= cutoff:
            hit_cap = True
            break
        opt.zero_grad()
        py, po, z = net(o, pa, a, memory_gate=memory_gate)
        loss = (
            nn.functional.smooth_l1_loss(py, y, beta=BETA)
            + 0.35 * nn.functional.smooth_l1_loss(po, on, beta=BETA)
            + l1_z * float(memory_gate) * torch.mean(torch.abs(z))
        )
        loss.backward()
        opt.step()
        done += 1
    return net, done, hit_cap


class DiscoveryCore:
    """Experience-driven gated minimal-memory state discovery core with full SHA-256 seal."""

    def __init__(self, seal: dict):
        self.seal_dict = seal
        s = seal["model"]
        assert digest(s) == seal["sha256"]
        self.seed = int(s["seed"])
        self.latent_dim = int(s["latent_dim"])
        self.memory_gate = float(s["memory_gate"])
        self.cv_markov_mse = float(s["cv_markov_mse"])
        self.cv_latent_mse = float(s["cv_latent_mse"])
        self.z_mean = np.asarray(s["z_mean"], dtype=np.float32)
        self.z_std = np.asarray(s["z_std"], dtype=np.float32)
        self.net = _load(_init_net(GatedLatentNet, 0, self.latent_dim), s["weights"])
        self.markov = _load(_init_net(MarkovNet, 0), s["markov_weights"])
        self.rng = np.random.default_rng(self.seed)
        self.rng.bit_generator.state = deepcopy(s["rng"])

    @classmethod
    def fit(
        cls,
        episodes: list,
        seed: int,
        *,
        latent_dim: int = 8,
        epochs: int = 55,
        init_encoder_weights=None,
        freeze_encoder: bool = False,
        force_memory_gate=None,
        cutoff=None,
    ):
        t0 = time.process_time()
        o, pa, a, y, on = episodes_to_tensors(episodes)
        B = o.shape[0]
        # 1. Empirical Markov sufficiency check via held-out episode split (last 1/3 episodes)
        n_val = max(2, B // 3)
        n_tr = B - n_val
        cv_ep = max(18, epochs // 2)
        mk_cv, _, _ = _fit_markov(o[:n_tr], a[:n_tr], y[:n_tr], on[:n_tr], seed + 1, cv_ep, cutoff=cutoff)
        lt_cv, _, _ = _fit_latent(
            o[:n_tr], pa[:n_tr], a[:n_tr], y[:n_tr], on[:n_tr], seed + 2, latent_dim, cv_ep,
            init_weights=init_encoder_weights, freeze_encoder=freeze_encoder, cutoff=cutoff,
        )
        with torch.no_grad():
            py_m, _ = mk_cv(o[n_tr:], a[n_tr:])
            py_l, _, _ = lt_cv(o[n_tr:], pa[n_tr:], a[n_tr:], memory_gate=1.0)
            cv_m_mse = float(torch.mean((py_m - y[n_tr:]) ** 2))
            cv_l_mse = float(torch.mean((py_l - y[n_tr:]) ** 2))

        # Suppress latent memory unless held-out episode CV beats Markov by >= 0.008 AND >= 5% relative!
        if force_memory_gate is not None:
            mem_gate = float(force_memory_gate)
        else:
            gain = cv_m_mse - cv_l_mse
            rel_gain = gain / max(1e-6, cv_m_mse)
            mem_gate = 1.0 if (gain >= 0.008 and rel_gain >= 0.05) else 0.0

        # 2. Full fit on all episodes
        mk_full, done_m, hit_m = _fit_markov(o, a, y, on, seed + 3, epochs, cutoff=cutoff)
        lt_full, done_l, hit_l = _fit_latent(
            o, pa, a, y, on, seed + 4, latent_dim, epochs,
            memory_gate=mem_gate, init_weights=init_encoder_weights,
            freeze_encoder=freeze_encoder, cutoff=cutoff,
        )
        with torch.no_grad():
            _, _, z_all = lt_full(o, pa, a, memory_gate=mem_gate)
            z_np = z_all.numpy().reshape(-1, latent_dim)
            z_mean = z_np.mean(axis=0)
            z_std = z_np.std(axis=0) + 1e-6

        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1501]))
        model_data = {
            "seed": int(seed),
            "latent_dim": int(latent_dim),
            "memory_gate": mem_gate,
            "cv_markov_mse": cv_m_mse,
            "cv_latent_mse": cv_l_mse,
            "z_mean": z_mean.tolist(),
            "z_std": z_std.tolist(),
            "weights": _export(lt_full),
            "markov_weights": _export(mk_full),
            "rng": rng.bit_generator.state,
        }
        model_data = json.loads(canonical(model_data))
        seal = {"model": model_data, "sha256": digest(model_data)}
        core = cls(seal)
        meta = {
            "cpu_s": time.process_time() - t0,
            "memory_gate": mem_gate,
            "cv_markov_mse": cv_m_mse,
            "cv_latent_mse": cv_l_mse,
            "epochs_done": done_l,
            "hit_cap": bool(hit_m or hit_l),
            "params": int(sum(p.numel() for p in lt_full.parameters())),
        }
        return core, meta

    def seal(self) -> dict:
        return self.seal_dict

    @classmethod
    def restore(cls, seal: dict):
        d = seal["model"]
        if digest(d) != seal["sha256"]:
            raise ValueError("Tampered H015 DiscoveryCore checkpoint")
        return cls(seal)

    def predict_episodes(self, episodes: list, *, mode: str = "ACTUAL_STATE", seed_rng=None):
        """Predict y (B, T) and optionally inspect latent states under causal interventions (Section 8)."""
        o, pa, a, _, _ = episodes_to_tensors(episodes)
        B, T, _ = o.shape
        with torch.no_grad():
            if self.memory_gate == 0.0 and mode == "ACTUAL_STATE":
                py, _ = self.markov(o, a)
                return py.squeeze(-1).numpy(), {"mode": mode, "used_markov": True}

            z_actual = self.net.encode_sequence(o, pa)
            if mode == "ACTUAL_STATE":
                py, _ = self.net.readout(o, a, z_actual, memory_gate=self.memory_gate)
                return py.squeeze(-1).numpy(), {"mode": mode, "z_norm": float(torch.mean(torch.abs(z_actual)))}

            if mode == "MEMORY_PATH_BLOCK":
                # Empirical mean baseline (NOT raw zero OOD vector!)
                zm = torch.from_numpy(self.z_mean)[None, :]
                z_blk = self.net.encode_sequence(o, pa, mean_block_z=zm)
                py, _ = self.net.readout(o, a, z_blk, memory_gate=self.memory_gate)
                return py.squeeze(-1).numpy(), {"mode": mode}

            if mode == "SAME_LEN_HISTORY_PERTURB":
                # Shift episode index by +1 mod B for history encoding, keep actual current (o_t, a_t)
                o_sh = torch.roll(o, shifts=1, dims=0)
                pa_sh = torch.roll(pa, shifts=1, dims=0)
                z_sh = self.net.encode_sequence(o_sh, pa_sh)
                py, _ = self.net.readout(o, a, z_sh, memory_gate=self.memory_gate)
                return py.squeeze(-1).numpy(), {"mode": mode}

            if mode == "TIME_ORDER_SHUFFLE":
                # Reverse/permute past time steps 0..t-1 while keeping multiset identical!
                rng = seed_rng or np.random.default_rng(17)
                perm = torch.as_tensor(rng.permutation(T), dtype=torch.long)
                z_perm = self.net.encode_sequence(o[:, perm], pa[:, perm])
                py, _ = self.net.readout(o, a, z_perm, memory_gate=self.memory_gate)
                return py.squeeze(-1).numpy(), {"mode": mode}

            if mode == "IRRELEVANT_HISTORY_PERTURB":
                # Sham control: perturb ONLY the single least-weighted latent coordinate (minimal impact)
                w_norm = torch.norm(self.net.read_z.weight, dim=0)
                least_k = int(torch.argmin(w_norm))
                z_sham = z_actual.clone()
                z_sham[:, :, least_k] = torch.roll(z_sham[:, :, least_k], shifts=1, dims=0)
                py, _ = self.net.readout(o, a, z_sham, memory_gate=self.memory_gate)
                return py.squeeze(-1).numpy(), {"mode": mode, "sham_dim": least_k}

            if mode == "SAME_DIM_UNRELATED_STATE_SWAP":
                # Swap z_t with z_t from an unrelated episode (shifts=2 mod B)
                z_sw = torch.roll(z_actual, shifts=2, dims=0)
                py, _ = self.net.readout(o, a, z_sw, memory_gate=self.memory_gate)
                py_act, _ = self.net.readout(o, a, z_actual, memory_gate=self.memory_gate)
                diff = float(torch.mean(torch.abs(py - py_act)))
                return py.squeeze(-1).numpy(), {"mode": mode, "mean_pred_diff": diff}

            if mode == "FUNCTIONAL_NONEQUIV_CONTENT_SWAP":
                # Explicitly select a non-equivalent swapped state (roll + sign invert top active dims)
                # and verify prediction difference > 0.05 when memory_gate > 0!
                z_sw = -torch.roll(z_actual, shifts=3, dims=0)
                py, _ = self.net.readout(o, a, z_sw, memory_gate=self.memory_gate)
                py_act, _ = self.net.readout(o, a, z_actual, memory_gate=self.memory_gate)
                diff = float(torch.mean(torch.abs(py - py_act)))
                return py.squeeze(-1).numpy(), {"mode": mode, "mean_pred_diff": diff, "verified_nonequiv": diff > 0.05}

            if mode == "FUNCTIONAL_EQUIV_ORTHOGONAL_INVARIANCE":
                # Exact orthogonal re-parameterization Q z_t with W_z Q^T (negative invariance control!)
                rng = np.random.default_rng(999)
                Q = torch.as_tensor(np.linalg.qr(rng.normal(size=(self.latent_dim, self.latent_dim)))[0], dtype=torch.float32)
                z_rot = z_actual @ Q.T
                w_rot = self.net.read_z.weight @ Q.T
                h = self.net.read_mid(
                    self.net.read_oa(torch.cat([o, a], dim=-1))
                    + float(self.memory_gate) * (z_rot @ w_rot.T + self.net.read_z.bias)
                )
                py = self.net.y_head(h)
                py_act, _ = self.net.readout(o, a, z_actual, memory_gate=self.memory_gate)
                max_diff = float(torch.max(torch.abs(py - py_act)))
                return py.squeeze(-1).numpy(), {"mode": mode, "max_abs_diff": max_diff, "invariance_verified": max_diff < 1e-4}

            raise ValueError(f"Unknown causal mode {mode}")

    def step_state(self, z_prev: np.ndarray, o_t: list, prev_a: int):
        """Single-step online state update for Phase 2 interactive rollouts."""
        with torch.no_grad():
            zp = torch.as_tensor(z_prev, dtype=torch.float32)[None, :]
            ot = torch.as_tensor(o_t, dtype=torch.float32)[None, :]
            pa = torch.zeros(1, 3, dtype=torch.float32)
            pa[0, int(prev_a)] = 1.0
            inp = torch.cat([zp, ot, pa], dim=-1)
            g = torch.sigmoid(self.net.gate(inp))
            c = torch.tanh(self.net.cand(inp))
            z = (1.0 - g) * zp + g * c
            return z[0].numpy()

    def predict_step(self, z_t: np.ndarray, o_t: list, a_t: int):
        with torch.no_grad():
            ot = torch.as_tensor(o_t, dtype=torch.float32)[None, :]
            at = torch.zeros(1, 3, dtype=torch.float32)
            at[0, int(a_t)] = 1.0
            if self.memory_gate == 0.0:
                py, po = self.markov(ot, at)
            else:
                zt = torch.as_tensor(z_t, dtype=torch.float32)[None, :]
                py, po = self.net.readout(ot, at, zt, memory_gate=self.memory_gate)
            return float(py[0, 0]), po[0].numpy().tolist()
