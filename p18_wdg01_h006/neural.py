"""Fair general neural network baselines pretrained on identical A/B experience.

Supports two evaluation contracts required by H006 Section 8:
1. PRETRAINED_NEURAL_ADAPT: pretrained on identical A/B experience, adapted on identical C budget.
2. PRETRAINED_NEURAL_TOTAL: pretrained on identical A/B experience, given multi-restart C adaptation
   budget matching or exceeding Core's total A/B+C CPU expenditure.
Never imports world or evaluator.
"""
import copy

import numpy as np
import torch
from torch import nn


class DomainAdapterBackbone(nn.Module):
    """Shared MLP backbone with per-domain linear sensor adapter and soft action mixing."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.backbone = nn.Sequential(
            nn.Linear(6, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 2),
        )
        self.sensor_adapters = nn.ModuleDict()
        self.action_adapters = nn.ParameterDict()

    def ensure_domain(self, domain, init_eye=True):
        if domain not in self.sensor_adapters:
            lin = nn.Linear(3, 3, bias=False)
            if init_eye:
                nn.init.eye_(lin.weight)
            else:
                nn.init.orthogonal_(lin.weight)
            self.sensor_adapters[domain] = lin
            eye = torch.eye(3) * (2.5 if init_eye else 0.0)
            self.action_adapters[domain] = nn.Parameter(eye)

    def forward(self, x, a_onehot, domain):
        z = self.sensor_adapters[domain](x)
        act_mat = torch.softmax(self.action_adapters[domain], dim=-1)
        a_mapped = a_onehot @ act_mat
        return self.backbone(torch.cat([z, a_mapped], dim=-1))


class PretrainedNeural:
    """General neural learner pretrained on identical A/B rows, then adapted to C."""
    def __init__(self, seed, identity, recipe, mode="ADAPT"):
        self.seed = seed
        self.identity = identity
        self.token = id(self)
        self.mode = mode  # "ADAPT" (Contract 1) or "TOTAL" (Contract 2)
        width, lr_pre, lr_adapt, n_restarts = recipe
        self.width = int(width)
        self.lr_pre = float(lr_pre)
        self.lr_adapt = float(lr_adapt)
        self.n_restarts = int(n_restarts) if mode == "TOTAL" else 1
        torch.manual_seed(seed)
        self.net = DomainAdapterBackbone(self.width)
        self.rows = {"A": [], "B": [], "C": []}
        self.events = []
        self.models = {}
        self.mapper = None
        self.updates = 0
        self.training_terms = 0
        self.eval_context_actions = 0
        self.forward_terms = 3 * 3 + 3 * 3 + 6 * self.width + self.width * self.width + 2 * self.width
        self.pretrained_state = None
        self.adapt_epochs_per_step = 18 if mode == "ADAPT" else 30

    def _tensors(self, rows):
        x = torch.tensor(np.asarray([r[0] for r in rows], dtype=np.float32))
        a = np.asarray([r[1] for r in rows], dtype=int)
        a_oh = torch.tensor(np.eye(3, dtype=np.float32)[a])
        y = torch.tensor(np.asarray([r[2] for r in rows], dtype=np.float32))
        return x, a_oh, y

    def pretrain_on_sources(self, rows_A, rows_B):
        """Train shared backbone + A/B domain adapters on exact same A/B experience as Core."""
        self.rows["A"] = list(rows_A)
        self.rows["B"] = list(rows_B)
        torch.manual_seed(self.seed + 101)
        self.net.ensure_domain("A", init_eye=True)
        self.net.ensure_domain("B", init_eye=True)
        xA, aA, yA = self._tensors(rows_A)
        xB, aB, yB = self._tensors(rows_B)

        # Stage 1: train backbone + A adapter on A
        opt_a = torch.optim.Adam(
            list(self.net.backbone.parameters()) + list(self.net.sensor_adapters["A"].parameters()) + [self.net.action_adapters["A"]],
            lr=self.lr_pre,
            weight_decay=1e-4,
        )
        for _ in range(160):
            opt_a.zero_grad(set_to_none=True)
            loss = (self.net(xA, aA, "A") - yA).square().mean()
            loss.backward()
            opt_a.step()
            self.updates += 1
            self.training_terms += len(xA) * self.forward_terms

        # Stage 2: align B adapter to frozen backbone (multi-restart to avoid local minima)
        best_b_loss = float("inf")
        best_b_state = None
        for r_idx in range(4):
            torch.manual_seed(self.seed + 200 + r_idx)
            nn.init.orthogonal_(self.net.sensor_adapters["B"].weight)
            with torch.no_grad():
                self.net.action_adapters["B"].copy_(torch.randn(3, 3) * 0.5)
            opt_b = torch.optim.Adam(
                list(self.net.sensor_adapters["B"].parameters()) + [self.net.action_adapters["B"]],
                lr=0.06,
            )
            for _ in range(100):
                opt_b.zero_grad(set_to_none=True)
                loss_b = (self.net(xB, aB, "B") - yB).square().mean()
                loss_b.backward()
                opt_b.step()
                self.updates += 1
                self.training_terms += len(xB) * self.forward_terms
            val = float(loss_b.item())
            if val < best_b_loss:
                best_b_loss = val
                best_b_state = (
                    self.net.sensor_adapters["B"].weight.detach().clone(),
                    self.net.action_adapters["B"].detach().clone(),
                )
        with torch.no_grad():
            self.net.sensor_adapters["B"].weight.copy_(best_b_state[0])
            self.net.action_adapters["B"].copy_(best_b_state[1])

        # Stage 3: joint fine-tuning on A + B
        opt_ab = torch.optim.Adam(self.net.parameters(), lr=self.lr_pre * 0.5, weight_decay=1e-4)
        for _ in range(100):
            opt_ab.zero_grad(set_to_none=True)
            loss = 0.5 * (self.net(xA, aA, "A") - yA).square().mean() + 0.5 * (self.net(xB, aB, "B") - yB).square().mean()
            loss.backward()
            opt_ab.step()
            self.updates += 1
            self.training_terms += (len(xA) + len(xB)) * self.forward_terms

        self.pretrained_state = copy.deepcopy(self.net.state_dict())

    def start_target(self, treatment=None):
        self.rows["C"] = []
        self.net.ensure_domain("C", init_eye=True)
        # Preserve A/B adapters and backbone snapshot
        self.base_backbone_state = copy.deepcopy(self.net.backbone.state_dict())

    def predict_domain(self, x, domain):
        xs = np.repeat(np.asarray(x, dtype=np.float32), 3, axis=0)
        a_oh = np.tile(np.eye(3, dtype=np.float32), (len(x), 1))
        with torch.no_grad():
            p = self.net(torch.tensor(xs), torch.tensor(a_oh), domain).numpy().reshape(-1, 3, 2)
        self.eval_context_actions += 3 * len(x)
        return p

    def alternatives(self, x):
        p = self.predict_domain(x, "C")
        return p, np.zeros_like(p), np.zeros_like(p)

    def predict(self, x, blocked=()):
        return self.alternatives(x)[0]

    def question(self, xs, rng, guided):
        p, s, v = self.alternatives(xs)
        return [int(rng.integers(len(xs))), int(rng.integers(3))], p, s, v, np.zeros(p.shape[:2])

    def _fit_c_on_rows(self, rows_c):
        """Adapt C domain adapter (multi-restart in TOTAL mode) + mild backbone fine-tune."""
        n = len(rows_c)
        xC, aC, yC = self._tensors(rows_c)
        # Split for adapter selection when n >= 6 so neural baseline also avoids blind overfitting
        if n >= 6:
            val_idx = [i for i in range(n) if i % 3 == 2]
            fit_idx = [i for i in range(n) if i % 3 != 2]
        else:
            fit_idx = list(range(n))
            val_idx = list(range(n))

        best_val = float("inf")
        best_c_params = None
        # Phase 1: train C adapter keeping pretrained backbone frozen
        for r_idx in range(self.n_restarts):
            self.net.backbone.load_state_dict(self.base_backbone_state)
            torch.manual_seed(self.seed + 500 + 31 * n + r_idx)
            if r_idx == 0:
                nn.init.eye_(self.net.sensor_adapters["C"].weight)
                with torch.no_grad():
                    self.net.action_adapters["C"].copy_(torch.eye(3) * 1.5)
            else:
                nn.init.orthogonal_(self.net.sensor_adapters["C"].weight)
                with torch.no_grad():
                    self.net.action_adapters["C"].copy_(torch.randn(3, 3) * 0.6)

            opt_c = torch.optim.Adam(
                list(self.net.sensor_adapters["C"].parameters()) + [self.net.action_adapters["C"]],
                lr=self.lr_adapt,
                weight_decay=1e-3,
            )
            steps = self.adapt_epochs_per_step * (2 if n in (12, 18, 24) else 1)
            for _ in range(steps):
                opt_c.zero_grad(set_to_none=True)
                loss = (self.net(xC[fit_idx], aC[fit_idx], "C") - yC[fit_idx]).square().mean()
                loss.backward()
                opt_c.step()
                self.updates += 1
                self.training_terms += len(fit_idx) * self.forward_terms
            with torch.no_grad():
                v_loss = float((self.net(xC[val_idx], aC[val_idx], "C") - yC[val_idx]).square().mean().item())
            if v_loss < best_val:
                best_val = v_loss
                best_c_params = (
                    self.net.sensor_adapters["C"].weight.detach().clone(),
                    self.net.action_adapters["C"].detach().clone(),
                )

        # Load best adapter and polish on all C rows + optional gentle backbone fine-tune
        self.net.backbone.load_state_dict(self.base_backbone_state)
        with torch.no_grad():
            self.net.sensor_adapters["C"].weight.copy_(best_c_params[0])
            self.net.action_adapters["C"].copy_(best_c_params[1])

        opt_joint = torch.optim.Adam([
            {"params": list(self.net.sensor_adapters["C"].parameters()) + [self.net.action_adapters["C"]], "lr": self.lr_adapt * 0.5},
            {"params": list(self.net.backbone.parameters()), "lr": self.lr_adapt * 0.12},
        ], weight_decay=2e-3)
        polish_steps = 25 if n in (12, 18, 24) else 8
        for _ in range(polish_steps):
            opt_joint.zero_grad(set_to_none=True)
            loss = (self.net(xC, aC, "C") - yC).square().mean()
            loss.backward()
            opt_joint.step()
            self.updates += 1
            self.training_terms += len(xC) * self.forward_terms

    def learn_target(self, row, committed_source, enable_shift_monitor=False):
        self.rows["C"].append(row)
        n = len(self.rows["C"])
        # Refit cleanly at checkpoints & every 3 steps (keeps CPU fast & accurate)
        if n in (1, 3, 6, 9, 12, 15, 18, 21, 24):
            self._fit_c_on_rows(self.rows["C"])

    def export(self):
        return {
            "id": self.identity,
            "runtime_token": self.token,
            "mode": self.mode,
            "width": self.width,
            "n_restarts": self.n_restarts,
            "updates": self.updates,
            "training_terms": self.training_terms,
            "state_dict_keys": sorted(self.net.state_dict().keys()),
        }
