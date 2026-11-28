"""Evaluator-only task remixes and action counterfactuals over the SFK simulator."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
SFK = REPO / "research/omega_v30_sfk_neon/src"
sys.path.insert(0, str(SFK))
from world_sfk import DELAY, INTEGRATOR, MIXED, NULL, READ, STEPS, batch, seed
from core_sfk import trace_of

CONTRACT = STUDY / "OMEGA_V31_RSL_DEV_CONTRACT.json"
SPEC = json.loads(CONTRACT.read_bytes())
PLAN = SPEC["open_loop"]
PHASE = PLAN["phase_blocks"]
LIFE = PLAN["total_blocks"]
HYBRID = "RSL_hybrid_dev"
STREAMS = {"train":2101,"selection":2203,"validation":2309,"heldout":2423,"intervention":2539,
           "independent":2609,"unrelated_control":2707,"witness":2819}


def check_dev(family, root, stage):
    roots = SPEC["roots"]
    valid = SPEC["negative_worlds"] if stage == "null" else SPEC["worlds"]
    if family not in valid or root not in roots[stage] or any(lo <= root <= hi for lo, hi in roots["sealed"]):
        raise ValueError("Unregistered DEV task")


def make(family, root, stream, block, count, intervention=None):
    phase = PLAN["phases"][block // PHASE]
    sid = STREAMS[stream]
    domain = {"source":"source","unrelated":"unrelated","changed":"changed"}.get(phase,"target")
    if stream == "unrelated_control":
        domain = "unrelated"
    if family == HYBRID:
        obs, act = batch(INTEGRATOR, root, sid, block, count, domain, intervention=intervention)
        other, _ = batch(DELAY, root, sid, block, count, domain, intervention=intervention)
        latch = (obs[:, :4, 0].mean(1) > 0).float()
        obs = torch.lerp(other, obs, (0.22 + 0.56 * latch)[:, None, None])
    else:
        obs, act = batch(family, root, sid, block, count, domain, intervention=intervention)
    sign = {"related1":1.,"related2":-1.,"related3":1.}.get(phase)
    if sign is not None and family != NULL and stream != "unrelated_control":
        angle = 0.30
        a, b = float(np.cos(angle)), sign * float(np.sin(angle))
        x, y = (0,1) if phase != "related3" else (2,3)
        v, w = obs[:, READ, x].clone(), obs[:, READ, y].clone()
        obs[:, READ, x], obs[:, READ, y] = a*v-b*w, b*v+a*w
        v, w = obs[:, [t+1 for t in READ], x].clone(), obs[:, [t+1 for t in READ], y].clone()
        obs[:, [t+1 for t in READ], x], obs[:, [t+1 for t in READ], y] = a*v-b*w, b*v+a*w
    return obs, act, trace_of(obs, act)


def counterfactual(family, root, block):
    size = PLAN["episodes"]["intervention"]
    low = make(family, root, "intervention", block, size, -0.62)
    high = make(family, root, "intervention", block, size, 0.62)
    t = READ[0]
    if not torch.equal(low[0][:, :t+1], high[0][:, :t+1]):
        raise RuntimeError("Counterfactuals must have identical prior history")
    return low, high, high[0][:,t+1] - low[0][:,t+1]
