"""Strong neural rival baselines for H007 (Section 7):
1. MIXTURE_OF_EXPERTS: end-to-end differentiable 2-expert MLP + MLP gating network.
2. PRETRAINED_NEURAL: multi-domain A/B pretrained MLP + domain adapters adapted to C.
3. REPLAY_NEURAL: identical A/B pretrained MLP + explicit A/B experience replay buffer during C adaptation.
Never imports world or evaluator.
"""
import copy

import numpy as np
import torch
from torch import nn

from .core import N_ACT, N_OUT, TransitionModel


class MoENet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2))
        self.exp0 = nn.Sequential(nn.Linear(6, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, N_OUT))
        self.exp1 = nn.Sequential(nn.Linear(6, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, N_OUT))

    def forward(self, x, a_oh):
        g = torch.softmax(self.gate(x), dim=-1)  # (N, 2)
        inp = torch.cat([x, a_oh], dim=-1)
        y0 = self.exp0(inp)
        y1 = self.exp1(inp)
        return g[:, 0:1] * y0 + g[:, 1:2] * y1


class DomainAdapterMLP4(nn.Module):
    def __init__(self, width=36):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(6, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, N_OUT),
        )
        self.sensor_adapters = nn.ModuleDict()
        self.action_adapters = nn.ParameterDict()

    def ensure_domain(self, domain):
        if domain not in self.sensor_adapters:
            lin = nn.Linear(3, 3, bias=False)
            nn.init.eye_(lin.weight)
            self.sensor_adapters[domain] = lin
            self.action_adapters[domain] = nn.Parameter(torch.eye(3) * 2.0)

    def forward(self, x, a_oh, domain):
        z = self.sensor_adapters[domain](x)
        act_m = torch.softmax(self.action_adapters[domain], dim=-1)
        return self.backbone(torch.cat([z, a_oh @ act_m], dim=-1))


class NeuralRival:
    """Unified interface for MIXTURE_OF_EXPERTS, PRETRAINED_NEURAL, and REPLAY_NEURAL."""
    def __init__(self, seed, identity, arm):
        self.seed = int(seed)
        self.identity = identity
        self.token = id(self)
        self.arm = arm
        torch.manual_seed(seed)
        if arm == "MIXTURE_OF_EXPERTS":
            self.net = MoENet(width=32)
        else:
            self.net = DomainAdapterMLP4(width=36)
        self.rows = {"A": [], "B": [], "C": []}
        self.trans_C = TransitionModel()
        self.updates = 0
        self.replay_buffer_rows = 0

    def _to_tensors(self, rows):
        x = torch.tensor(np.asarray([r[0] for r in rows], dtype=np.float32))
        a = np.asarray([r[1] for r in rows], dtype=int)
        a_oh = torch.tensor(np.eye(N_ACT, dtype=np.float32)[a])
        y = torch.tensor(np.asarray([r[2] for r in rows], dtype=np.float32))
        return x, a_oh, y

    def learn_source(self, phase, rows):
        self.rows[phase] = list(rows)
        if self.arm == "MIXTURE_OF_EXPERTS":
            # MoE trains natively on C (or pretrains on A+B if desired; train C-focused MoE + A/B warmup)
            if phase == "B":
                xA, aA, yA = self._to_tensors(self.rows["A"])
                opt = torch.optim.Adam(self.net.parameters(), lr=0.015, weight_decay=1e-4)
                for _ in range(120):
                    opt.zero_grad(set_to_none=True)
                    (self.net(xA, aA) - yA).square().mean().backward()
                    opt.step()
                    self.updates += 1
            return

        if phase == "B":
            self.net.ensure_domain("A")
            self.net.ensure_domain("B")
            xA, aA, yA = self._to_tensors(self.rows["A"])
            xB, aB, yB = self._to_tensors(self.rows["B"])
            opt_a = torch.optim.Adam(
                list(self.net.backbone.parameters()) + list(self.net.sensor_adapters["A"].parameters()) + [self.net.action_adapters["A"]],
                lr=0.015, weight_decay=1e-4,
            )
            for _ in range(150):
                opt_a.zero_grad(set_to_none=True)
                (self.net(xA, aA, "A") - yA).square().mean().backward()
                opt_a.step()
                self.updates += 1

            # Multi-restart B alignment
            best_b = (float("inf"), None, None)
            for r_i in range(3):
                torch.manual_seed(self.seed + 300 + r_i)
                nn.init.orthogonal_(self.net.sensor_adapters["B"].weight)
                with torch.no_grad():
                    self.net.action_adapters["B"].copy_(torch.randn(3, 3) * 0.5)
                opt_b = torch.optim.Adam(list(self.net.sensor_adapters["B"].parameters()) + [self.net.action_adapters["B"]], lr=0.06)
                for _ in range(90):
                    opt_b.zero_grad(set_to_none=True)
                    loss_b = (self.net(xB, aB, "B") - yB).square().mean()
                    loss_b.backward()
                    opt_b.step()
                    self.updates += 1
                lv = float(loss_b.item())
                if lv < best_b[0]:
                    best_b = (lv, self.net.sensor_adapters["B"].weight.detach().clone(), self.net.action_adapters["B"].detach().clone())
            with torch.no_grad():
                self.net.sensor_adapters["B"].weight.copy_(best_b[1])
                self.net.action_adapters["B"].copy_(best_b[2])

            opt_ab = torch.optim.Adam(self.net.parameters(), lr=0.008, weight_decay=1e-4)
            for _ in range(90):
                opt_ab.zero_grad(set_to_none=True)
                loss = 0.5 * (self.net(xA, aA, "A") - yA).square().mean() + 0.5 * (self.net(xB, aB, "B") - yB).square().mean()
                loss.backward()
                opt_ab.step()
                self.updates += 1

            self.base_state = copy.deepcopy(self.net.state_dict())
            if self.arm == "REPLAY_NEURAL":
                self.replay_buffer_rows = len(self.rows["A"]) + len(self.rows["B"])

    def start_target(self):
        self.rows["C"] = []
        self.trans_C = TransitionModel()
        if self.arm != "MIXTURE_OF_EXPERTS":
            self.net.ensure_domain("C")

    def predict_domain(self, x, domain="C"):
        xs = np.repeat(np.asarray(x, dtype=np.float32), N_ACT, axis=0)
        a_oh = np.tile(np.eye(N_ACT, dtype=np.float32), (len(x), 1))
        with torch.no_grad():
            if self.arm == "MIXTURE_OF_EXPERTS":
                p = self.net(torch.tensor(xs), torch.tensor(a_oh)).numpy().reshape(-1, N_ACT, N_OUT)
            else:
                p = self.net(torch.tensor(xs), torch.tensor(a_oh), domain).numpy().reshape(-1, N_ACT, N_OUT)
        return p

    def predict(self, x, ablate=None):
        return self.predict_domain(x, "C")

    def choose_menu_query(self, menu_xs, rng, q_mode="RANDOM_Q"):
        return [int(rng.integers(len(menu_xs))), int(rng.integers(N_ACT))], "NEURAL_UNIFORM"

    def synthesize_2step_probe(self, x0, rng, q_mode="RANDOM_Q"):
        a1, a2 = int(rng.integers(N_ACT)), int(rng.integers(N_ACT))
        x1 = self.trans_C.predict(x0, a1)
        p = self.predict([x1])[0, a2].tolist()
        return [a1, a2], p, p, "NEURAL_UNIFORM_2STEP"

    def observe_target(self, row, next_x=None):
        self.rows["C"].append(row)
        if next_x is not None:
            self.trans_C.observe(row[0], row[1], next_x)
        n = len(self.rows["C"])
        if n not in (6, 12, 18, 24, 30, 36):
            return

        xC, aC, yC = self._to_tensors(self.rows["C"])
        if self.arm == "MIXTURE_OF_EXPERTS":
            # Train MoE from fresh seed on C rows (clean, strong MoE baseline!)
            torch.manual_seed(self.seed + 700 + n)
            self.net = MoENet(width=32)
            opt = torch.optim.Adam(self.net.parameters(), lr=0.025, weight_decay=1e-3)
            for _ in range(140):
                opt.zero_grad(set_to_none=True)
                (self.net(xC, aC) - yC).square().mean().backward()
                opt.step()
                self.updates += 1
            return

        # PretrainedNeural / ReplayNeural: multi-restart C adapter selection + fine-tune
        val_idx = [i for i in range(n) if i % 3 == 2]
        fit_idx = [i for i in range(n) if i % 3 != 2]
        best_c = (float("inf"), None, None)
        for r_i in range(4):
            self.net.load_state_dict(self.base_state, strict=False)
            torch.manual_seed(self.seed + 900 + 17 * n + r_i)
            nn.init.orthogonal_(self.net.sensor_adapters["C"].weight)
            with torch.no_grad():
                self.net.action_adapters["C"].copy_(torch.randn(3, 3) * 0.5)
            opt_c = torch.optim.Adam(
                list(self.net.sensor_adapters["C"].parameters()) + [self.net.action_adapters["C"]],
                lr=0.07, weight_decay=1e-3,
            )
            for _ in range(55):
                opt_c.zero_grad(set_to_none=True)
                (self.net(xC[fit_idx], aC[fit_idx], "C") - yC[fit_idx]).square().mean().backward()
                opt_c.step()
                self.updates += 1
            with torch.no_grad():
                vl = float((self.net(xC[val_idx], aC[val_idx], "C") - yC[val_idx]).square().mean().item())
            if vl < best_c[0]:
                best_c = (vl, self.net.sensor_adapters["C"].weight.detach().clone(), self.net.action_adapters["C"].detach().clone())

        self.net.load_state_dict(self.base_state, strict=False)
        with torch.no_grad():
            self.net.sensor_adapters["C"].weight.copy_(best_c[1])
            self.net.action_adapters["C"].copy_(best_c[2])

        xA, aA, yA = self._to_tensors(self.rows["A"])
        xB, aB, yB = self._to_tensors(self.rows["B"])
        opt_j = torch.optim.Adam([
            {"params": list(self.net.sensor_adapters["C"].parameters()) + [self.net.action_adapters["C"]], "lr": 0.035},
            {"params": list(self.net.backbone.parameters()), "lr": 0.008},
        ], weight_decay=2e-3)
        for _ in range(45):
            opt_j.zero_grad(set_to_none=True)
            loss = (self.net(xC, aC, "C") - yC).square().mean()
            if self.arm == "REPLAY_NEURAL":
                # Explicit A/B experience replay to suppress catastrophic forgetting!
                loss_ab = 0.5 * (self.net(xA, aA, "A") - yA).square().mean() + 0.5 * (self.net(xB, aB, "B") - yB).square().mean()
                loss = loss + 0.8 * loss_ab
            loss.backward()
            opt_j.step()
            self.updates += 1

    def plan_goal_action(self, x, goal_idx, family, remaining_steps, planner_mode="LOOKAHEAD_3"):
        def reward_of(y):
            if family in ("W5_B", "W5_E"):
                return float(0.55 * y[goal_idx % 4] + 0.45 * y[(goal_idx + 1) % 4])
            return float(y[goal_idx % 4])

        if planner_mode == "GREEDY_1" or remaining_steps <= 1:
            pred = self.predict([x])[0]
            return int(np.argmax([reward_of(pred[a]) for a in range(N_ACT)]))

        def val(curr_x, depth):
            pred = self.predict([curr_x])[0]
            if depth <= 1:
                return max(reward_of(pred[a]) for a in range(N_ACT))
            return max(reward_of(pred[a]) + val(self.trans_C.predict(curr_x, a), depth - 1) for a in range(N_ACT))

        pred0 = self.predict([x])[0]
        return int(max(range(N_ACT), key=lambda a: reward_of(pred0[a]) + val(self.trans_C.predict(x, a), remaining_steps - 1)))

    def total_param_count(self):
        return int(sum(p.numel() for p in self.net.parameters()))

    def export(self):
        return {
            "id": self.identity,
            "arm": self.arm,
            "runtime_token": self.token,
            "param_count": self.total_param_count(),
            "updates": self.updates,
            "replay_buffer_rows": self.replay_buffer_rows,
        }
