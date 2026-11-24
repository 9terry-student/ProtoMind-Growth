"""Fair Equal-Revision Neural Rivals (REPLAY_NEURAL_WITH_REVISION, MOE_WITH_REVISION) for P18 H008.

Information boundary guarantees:
- NEVER imports world or evaluator.
- NEVER accepts or inspects `family` string; planner takes ONLY public numeric `reward_weights`.
- Uses the EXACT SAME shift detector (win=5, q40 > 0.18, baseline_ratio >= 2.4) as FunctionalConceptCore!
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from p18_open_concept_h004.wire import digest
from .core import N_ACT, N_OUT, TransitionModel


class _DomainMLP(nn.Module):
    def __init__(self, hidden=36):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 + 3 + 3, hidden),  # x (3) + action one-hot (3) + domain one-hot (3)
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, N_OUT),
        )

    def forward(self, x):
        return self.net(x)


class _MoENet(nn.Module):
    def __init__(self, n_experts=3, hidden=24):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(3 + 3, 16), nn.Tanh(), nn.Linear(16, n_experts))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(3 + 3 + 3, hidden), nn.Tanh(), nn.Linear(hidden, N_OUT))
            for _ in range(n_experts)
        ])

    def forward(self, x):
        g = torch.softmax(self.gate(x[:, :6]), dim=-1)  # (N, E)
        outs = torch.stack([ex(x) for ex in self.experts], dim=-1)  # (N, 4, E)
        return torch.sum(outs * g[:, None, :], dim=-1)


def _encode_inputs(rows, dom_idx):
    X = np.asarray([r[0] for r in rows], dtype=np.float32)
    a = np.asarray([r[1] for r in rows], dtype=int)
    a_oh = np.eye(N_ACT, dtype=np.float32)[a]
    d_oh = np.zeros((len(rows), 3), dtype=np.float32)
    d_oh[:, dom_idx] = 1.0
    Y = np.asarray([r[2] for r in rows], dtype=np.float32)
    return torch.from_numpy(np.concatenate([X, a_oh, d_oh], axis=1)), torch.from_numpy(Y)


class NeuralRivalH8:
    """Equal-revision PyTorch rivals (REPLAY_NEURAL_WITH_REVISION, MOE_WITH_REVISION)."""
    def __init__(self, seed, identity, bounds, arm="REPLAY_NEURAL_WITH_REVISION", enable_revision=True):
        self.seed = int(seed)
        self.identity = identity
        self.bounds = bounds
        self.arm = arm
        self.enable_revision = bool(enable_revision)
        torch.manual_seed(self.seed)
        self.model = _MoENet() if "MOE" in arm else _DomainMLP()
        self.source_rows = {"A": [], "B": []}
        self.rows_T = []
        self.trans_T = TransitionModel()
        self.replay_buffer_rows = 0
        self.prospective_sq = {c: [] for c in range(N_OUT)}
        self.pre_baseline_sq = [None] * N_OUT
        self.shift_detected_at = None
        self.revision_events = []

    def checkpoint_digest(self):
        return digest({
            "arm": self.arm,
            "params": [p.detach().cpu().numpy().round(5).tolist() for p in self.model.parameters()],
            "src_A": digest(self.source_rows["A"]),
            "src_B": digest(self.source_rows["B"]),
        })

    def seal_checkpoint(self):
        snap = copy.deepcopy(self)
        return {"model": snap, "digest": snap.checkpoint_digest()}

    @staticmethod
    def branch_from_checkpoint(sealed, arm=None, enable_revision=None):
        m = copy.deepcopy(sealed["model"])
        assert m.checkpoint_digest() == sealed["digest"]
        if arm is not None:
            m.arm = arm
        if enable_revision is not None:
            m.enable_revision = bool(enable_revision)
        return m

    def _train(self, X, Y, epochs=110, lr=0.015):
        opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.SmoothL1Loss(beta=0.30)
        self.model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = loss_fn(self.model(X), Y)
            loss.backward()
            opt.step()

    def learn_source(self, phase, rows):
        self.source_rows[phase] = list(rows)
        if phase == "B":
            Xa, Ya = _encode_inputs(self.source_rows["A"], 0)
            Xb, Yb = _encode_inputs(self.source_rows["B"], 1)
            self._train(torch.cat([Xa, Xb], dim=0), torch.cat([Ya, Yb], dim=0), epochs=150, lr=0.015)
            if "REPLAY" in self.arm:
                self.replay_buffer_rows = len(self.source_rows["A"]) + len(self.source_rows["B"])

    def start_target(self, stage="C"):
        self.rows_T = []
        self.trans_T = TransitionModel()
        self.prospective_sq = {c: [] for c in range(N_OUT)}
        self.pre_baseline_sq = [None] * N_OUT
        self.shift_detected_at = None
        self.revision_events = []

    def observe_target(self, row, next_x=None):
        step = len(self.rows_T)
        if step >= 8:
            pred_b = self.predict([row[0]])[0, row[1]]
            sq = (pred_b - np.asarray(row[2])) ** 2
            for c in range(N_OUT):
                self.prospective_sq[c].append((step, float(sq[c])))

        self.rows_T.append(row)
        if next_x is not None:
            self.trans_T.observe(row[0], row[1], next_x)

        # EXACT SAME shift detector as FunctionalConceptCore (fair equal-revision rival!)
        win = int(self.bounds.get("revision_window", 5))
        abs_th = float(self.bounds.get("revision_abs_threshold", 0.18))
        ratio_th = float(self.bounds.get("revision_baseline_ratio", 2.4))
        if self.enable_revision and self.shift_detected_at is None and step >= 12:
            spiked = []
            for c in range(N_OUT):
                hist = self.prospective_sq[c]
                if len(hist) < win:
                    continue
                if self.pre_baseline_sq[c] is None:
                    self.pre_baseline_sq[c] = float(np.median([v for _, v in hist[:win]]))
                recent = sorted(v for _, v in hist[-win:])
                q40 = float(recent[1])
                base_ref = max(self.pre_baseline_sq[c], 0.03)
                if q40 > abs_th and (q40 / base_ref) >= ratio_th:
                    spiked.append(c)
            if spiked:
                self.shift_detected_at = max(0, len(self.rows_T) - win)
                self.revision_events.append({"step": step, "type": "NEURAL_POST_SHIFT_ADAPT", "spiked": spiked})

        n = len(self.rows_T)
        if n in (6, 12, 18, 24, 30, 36) or (self.shift_detected_at is not None and n >= self.shift_detected_at + 4 and n % 3 == 0):
            active_rows = self.rows_T[self.shift_detected_at:] if self.shift_detected_at is not None else self.rows_T
            Xt, Yt = _encode_inputs(active_rows, 2)
            if "REPLAY" in self.arm:
                Xa, Ya = _encode_inputs(self.source_rows["A"], 0)
                Xb, Yb = _encode_inputs(self.source_rows["B"], 1)
                # Upweight post-shift target rows cleanly while retaining A/B via replay!
                rep_n = 3 if self.shift_detected_at is not None else 2
                X_all = torch.cat([Xa, Xb] + [Xt] * rep_n, dim=0)
                Y_all = torch.cat([Ya, Yb] + [Yt] * rep_n, dim=0)
                self._train(X_all, Y_all, epochs=75, lr=0.012)
            else:
                self._train(Xt, Yt, epochs=75, lr=0.015)

    def _predict_dom(self, x, dom_idx):
        xs = np.asarray(x, dtype=np.float32)
        if xs.ndim == 1:
            xs = xs[None, :]
        n = len(xs)
        out = np.zeros((n, N_ACT, N_OUT), dtype=float)
        self.model.eval()
        with torch.no_grad():
            d_oh = np.zeros((n, 3), dtype=np.float32)
            d_oh[:, dom_idx] = 1.0
            for a in range(N_ACT):
                a_oh = np.zeros((n, N_ACT), dtype=np.float32)
                a_oh[:, a] = 1.0
                inp = torch.from_numpy(np.concatenate([xs, a_oh, d_oh], axis=1))
                out[:, a, :] = self.model(inp).numpy()
        return out

    def predict(self, x, ablate=None):
        return self._predict_dom(x, 2)

    def predict_domain(self, x, phase):
        return self._predict_dom(x, 0 if phase == "A" else 1)

    def choose_menu_query(self, menu_xs, rng, q_mode="Q_STRUCT_GUIDED"):
        return [int(rng.integers(len(menu_xs))), int(rng.integers(N_ACT))], "NEURAL_RANDOM"

    def synthesize_2step_probe(self, x0, rng, q_mode="Q_STRUCT_GUIDED"):
        a1, a2 = int(rng.integers(N_ACT)), int(rng.integers(N_ACT))
        x1_hat = self.trans_T.predict(x0, a1)
        p = self.predict([x1_hat])[0, a2].tolist()
        return [a1, a2], p, p, "NEURAL_2STEP"

    def plan_goal_action(self, x, reward_weights, remaining_steps, planner_mode="LOOKAHEAD_3"):
        """Strictly public numeric reward_weights — ZERO family-name leakage!"""
        rw = np.asarray(reward_weights, dtype=float)

        def rew(y):
            return float(np.dot(y, rw))

        if planner_mode == "GREEDY_1" or remaining_steps <= 1:
            pred = self.predict([x])[0]
            return int(np.argmax([rew(pred[a]) for a in range(N_ACT)]))

        def val(cx, depth):
            pred = self.predict([cx])[0]
            if depth <= 1:
                return max(rew(pred[a]) for a in range(N_ACT))
            return max(rew(pred[a]) + val(self.trans_T.predict(cx, a), depth - 1) for a in range(N_ACT))

        pred0 = self.predict([x])[0]
        return int(max(range(N_ACT), key=lambda a: rew(pred0[a]) + val(self.trans_T.predict(x, a), remaining_steps - 1)))

    def total_param_count(self):
        return int(sum(p.numel() for p in self.model.parameters()))

    def export(self):
        return {
            "id": self.identity,
            "arm": self.arm,
            "enable_revision": self.enable_revision,
            "param_count": self.total_param_count(),
            "replay_buffer_rows": self.replay_buffer_rows,
            "shift_detected_at": self.shift_detected_at,
            "revision_events": self.revision_events,
        }
