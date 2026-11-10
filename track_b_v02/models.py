"""An un-routed predictor with the same adjustable scalar ceiling as six residual cells."""
import torch
from torch import nn

from track_b_origin.environment import ACTIONS, OBS
from track_b_origin.world_model import Predictor, WorldModel


class DenseCapacityPredictor(Predictor):
    def __init__(self, hidden=40):
        super().__init__(hidden)
        self.extra = nn.Sequential(nn.Linear(24+ACTIONS, 13), nn.SiLU(), nn.Linear(13, OBS, bias=False))

    def forward(self, histories, actions):
        mean, logvar, latent = super().forward(histories, actions)
        onehot = nn.functional.one_hot(actions, ACTIONS).to(histories.dtype)
        return mean+self.extra(torch.cat((latent, onehot), -1)), logvar, latent


def dense_model(device, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = WorldModel(device)
        torch.manual_seed(seed)
        model.net = DenseCapacityPredictor().to(device)
        model.optimizer = torch.optim.Adam(model.net.parameters(), lr=.003)
    return model


def optimizer_bytes(model):
    return sum(v.numel()*v.element_size() for state in model.optimizer.state.values()
               for v in state.values() if isinstance(v, torch.Tensor))

def portable_state(checkpoint, key="model"):
    """Load trained weights and Adam moments for device migration. Use exact resume for RNG replay."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload["schema"] != 1:
        raise ValueError("Unsupported checkpoint schema")
    return payload["state"][key]
