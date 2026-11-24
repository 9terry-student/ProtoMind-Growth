"""Neural history encoder and a diagonal observation distribution."""
import numpy as np
import torch
from torch import nn

from .environment import ACTIONS, OBS
from .representation import WIDTH


class Predictor(nn.Module):
    def __init__(self, hidden=40):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(WIDTH, hidden), nn.SiLU(), nn.Linear(hidden, 24), nn.SiLU())
        self.transition = nn.Sequential(nn.Linear(24+ACTIONS, hidden), nn.SiLU(), nn.Linear(hidden, 2*OBS))

    def forward(self, histories, actions):
        latent = self.encoder(histories)
        onehot = nn.functional.one_hot(actions, ACTIONS).to(histories.dtype)
        delta, logvar = self.transition(torch.cat((latent, onehot), -1)).chunk(2, dim=-1)
        return histories[:, :OBS]+delta, logvar.clamp(-7., 2.), latent


class WorldModel:
    def __init__(self, device, learn=True, hidden=40):
        self.net = Predictor(hidden).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.003)
        self.device = device
        self.learn = learn
        self.updates = 0
        self.rows = 0
        self.inference_rows = 0

    @property
    def parameters(self):
        return sum(p.numel() for p in self.net.parameters()) if self.learn else 0

    def tensors(self, x, a):
        return (torch.as_tensor(x, dtype=torch.float32, device=self.device),
                torch.as_tensor(a, dtype=torch.long, device=self.device))

    @torch.no_grad()
    def predict(self, x, a):
        self.inference_rows += len(a)
        if not self.learn:
            return x[:, :OBS].copy(), np.ones((len(a), OBS)), np.empty((len(a), 0))
        mean, logvar, latent = self.net(*self.tensors(x, a))
        return mean.cpu().numpy(), logvar.exp().cpu().numpy(), latent.cpu().numpy()

    def train_batch(self, x, a, y):
        if not self.learn:
            return None
        mean, logvar, _ = self.net(*self.tensors(x, a))
        y = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        squared = (mean-y).square()
        loss = squared.mean() + 0.12*(logvar + squared*logvar.neg().exp()).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 3.)
        self.optimizer.step()
        self.updates += 1
        self.rows += len(a)
        return float(loss.detach())

    def state(self):
        return dict(net=self.net.state_dict(), optimizer=self.optimizer.state_dict(),
                    updates=self.updates, rows=self.rows, inference_rows=self.inference_rows)

    def restore(self, state):
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates, self.rows = state["updates"], state["rows"]
        self.inference_rows = state["inference_rows"]

