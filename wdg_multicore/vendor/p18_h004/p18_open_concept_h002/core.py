"""DEVELOPMENT_ONLY minimal learner: no environment oracle imported.

Human priors: numeric observations, two discrete probe actions, neural architecture,
1-dim bottleneck, gradient descent, a discrepancy-based question scoring rule,
and validation selection. The representation weights and concrete questions are learned.
"""
from __future__ import annotations
import copy
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

PROVENANCE = {
    "algorithm": "HUMAN_SPECIFIED_PRIOR",
    "weights_and_questions": "PROTOMIND_CORE_GENERATED",
    "world_truth": "EVALUATOR_ONLY",
    "research_hypothesis": "EXTERNAL_RESEARCH_AGENT",
}


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class SharedRepresentation(nn.Module):
    """Learn a single scalar latent feeding two action-dependent prediction heads."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 1), nn.Tanh())
        self.head = nn.Linear(1, 2)

    def forward(self, x):
        return self.head(self.encoder(x))


class IndependentPredictor(nn.Module):
    """Capacity-matched independent predictors: 122 vs shared 125 parameters."""
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 1)) for _ in range(2)])

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)


def fit(model, observed, seed, steps=250):
    torch.manual_seed(int(seed))
    x = torch.tensor(np.stack([r["x"] for r in observed]), dtype=torch.float32)
    a = torch.tensor([r["action"] for r in observed], dtype=torch.long)
    y = torch.tensor([r["y"] for r in observed], dtype=torch.float32)
    optim = torch.optim.Adam(model.parameters(), lr=0.025)
    model.train()
    for _ in range(steps):
        optim.zero_grad(set_to_none=True)
        val = model(x).gather(1, a[:, None])[:, 0]
        loss = torch.mean((val-y)**2)
        loss.backward()
        optim.step()
    model.eval()
    return model


def predict(model, x):
    with torch.no_grad():
        return model(torch.tensor(np.asarray(x), dtype=torch.float32)).cpu().numpy()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def begin(seed, observed, steps=250):
    torch.manual_seed(seed)
    sm = fit(SharedRepresentation(), observed, seed+7, steps=steps)
    torch.manual_seed(seed+1)
    im = fit(IndependentPredictor(), observed, seed+8, steps=steps)
    return sm, im


def propose_question(x, shared, independent, action_counts, *, active=True, rng=None):
    """Self-issued probe: choose the action that best separates learned rival predictions."""
    if not active:
        action = int(rng.integers(2))
        return {"action": action, "trigger": "RANDOM_CONTROL", "scores": None,
                "provenance": "HUMAN_SPECIFIED_PRIOR"}
    p, q = predict(shared, [x])[0], predict(independent, [x])[0]
    scores = np.abs(p-q) + 0.07/np.sqrt(np.array(action_counts, dtype=float) + 1)
    action = int(np.argmax(scores))
    return {"action": action, "trigger": "RIVAL_PREDICTION_DISAGREEMENT",
            "scores": scores.tolist(), "rival_predictions": [p.tolist(), q.tolist()],
            "provenance": "PROTOMIND_CORE_GENERATED"}


@dataclass
class ConceptLedger:
    """Versioned dependencies: concept revision contests related descendants only."""
    records: dict
    snapshots: list
    events: list

    @classmethod
    def empty(cls):
        return cls({}, [], [])

    def publish(self, key, *, depends_on=(), evidence=None):
        old = self.records.get(key)
        if old:
            self.snapshots.append(copy.deepcopy(old))
        revision = 1 if not old else old["revision"]+1
        if old:
            for name, node in self.records.items():
                if name != key and node["status"] == "LIVE" and any(dep == key for dep, _ in node["depends_on"]):
                    node["status"] = "HOLD"
                    self.events.append({"event": "DEPENDENT_HOLD", "key": name, "cause": key})
        refs = [(k, self.records[k]["revision"]) for k in depends_on]
        if any(self.records[k]["status"] != "LIVE" for k in depends_on):
            raise ValueError("cannot bind a held dependency")
        self.records[key] = {"key": key, "revision": revision, "status": "LIVE",
                             "depends_on": refs, "evidence": evidence,
                             "provenance": "PROTOMIND_CORE_GENERATED"}
        self.events.append({"event": "PUBLISHED", "key": key, "revision": revision})

    def usable(self, key):
        rec = self.records[key]
        return rec["status"] == "LIVE" and all(self.records[dep]["revision"] == rev and
                    self.records[dep]["status"] == "LIVE" for dep, rev in rec["depends_on"])
