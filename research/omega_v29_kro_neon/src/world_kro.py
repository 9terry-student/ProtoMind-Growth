"""DEV-only worlds for v2.9 KRO.

K1 dynamics are ported verbatim from envs_v26_krc.KRCWorld (same hashed latent parameters per root).
New K1X families keep K1 for blocks < OPEN and then, from the pre-registered block OPEN, alternate the
stage-3 action pattern (half of every 32-step episode) with a new action region whose dynamics define
the condition. Core never sees the condition, mechanism identity, or the opening block.

  K1X_related   : new co-activation a0>0 & a2>0 with a C13 coupling built from M1 and M3 (existing
                  knowledge is functionally involved).
  K1X_unrelated : new region a1<0 with mechanism M5 whose form shares nothing with M1..M4.
  K1X_invalid   : old M1 region a0>0 returns with M1's sign flipped (existing knowledge invalidated).
  K1X_null      : new region a0<0 & a1<0 adds zero-mean heteroscedastic latent noise (nothing to learn
                  beyond variance).
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np

OBS_DIM, ACT_DIM, HID_DIM = 4, 3, 6
OPEN = 48
K1 = "K1_recursive_chain_matched"
CONDITIONS = ("K1X_related", "K1X_unrelated", "K1X_invalid", "K1X_null")
FAMILIES = (K1,) + CONDITIONS

SEALED_RANGES = ((62001, 62012), (72001, 72012), (82001, 82012), (92001, 92012), (94101, 94112), (96101, 96116),
                 (98101, 98116))  # last range: v2.9 reserved confirmation set, never executed in DEV
LOCKED_WORLDS = frozenset({"novel_coupled_probe_B_confirm", "compositional_probe_B_confirm", "action_disambig_confirm",
                           "V2_chain_confirm", "E7_disambig_confirm", "K1_chain_confirm", "K2_closed_loop_confirm",
                           "V28_switchback_confirm", "V27_interleaved_confirm"})


def seed_u32(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def stream_family(family, block, context):
    """Pre-opening blocks share one data stream across all K1X conditions (paired fork at OPEN)."""
    return K1 if (context is None and int(block) < OPEN) else family


def guard(family, root):
    if family in LOCKED_WORLDS or "confirm" in family.lower() or family not in FAMILIES:
        raise ValueError(f"Protected or unknown world {family}")
    if any(lo <= int(root) <= hi for lo, hi in SEALED_RANGES):
        raise ValueError(f"Protected confirmation root {root}")


class World:
    def __init__(self, family, root, stream=0):
        guard(family, root)
        self.family, self.root, self.stream = family, int(root), int(stream)
        rng = np.random.default_rng(seed_u32("v26_world_init", K1, root))  # identical K1 latent draw per root
        A_raw = rng.normal(0.0, 0.38, size=(HID_DIM, HID_DIM))
        u, _, vt = np.linalg.svd(A_raw)
        rng.normal(0.0, 0.42, size=(HID_DIM, ACT_DIM))
        rng.normal(0.0, 0.28, size=(HID_DIM, HID_DIM))
        rng.normal(0.0, 0.35, size=(HID_DIM, HID_DIM))
        rng.normal(0.0, 0.45, size=(HID_DIM, ACT_DIM))
        self.m_w = rng.uniform(1.10, 1.45, size=(4,))
        self.m_g = rng.uniform(0.68, 0.86, size=(4,))
        r5 = np.random.default_rng(seed_u32("kro_m5", root))
        self.m5_w = r5.uniform(1.15, 1.45)
        self.m5_g = r5.uniform(0.68, 0.86)
        self.z = np.zeros(HID_DIM)
        self.t = 0
        self.block = 0
        self.context = None
        self.ep_rng = None

    def reset(self, block, episode, context=None):
        self.block, self.context = int(block), context
        self.ep_rng = np.random.default_rng(seed_u32("kro_ep", stream_family(self.family, block, context), self.root,
                                                     self.stream, block, episode, context or ""))
        self.z = self.ep_rng.normal(0.0, 0.45, size=(HID_DIM,))
        self.t = 0
        return self.observe()

    def observe(self):
        z = self.z
        obs = np.array([z[0] + 0.14 * z[4], z[1] + 0.14 * z[5], z[2] - 0.10 * z[4], z[3] + 0.10 * z[5]])
        obs = obs + self.ep_rng.normal(0.0, 0.025, size=(OBS_DIM,))
        return np.clip(obs, -6.0, 6.0).astype(np.float32)

    @staticmethod
    def gate(v, th=0.25):
        return 1.0 / (1.0 + math.exp(-7.0 * (v - th)))

    def m1(self, z, a, sign=1.0):
        g = self.gate(a[0]); d = np.zeros(HID_DIM)
        d[0] = sign * self.m_g[0] * g * (math.sin(self.m_w[0] * z[0] + 0.75 * a[0]) - 0.30 * z[4])
        d[4] = sign * self.m_g[0] * g * (0.60 * math.cos(self.m_w[0] * z[0]) + 0.50 * a[0])
        return d

    def m2(self, z, a):
        g = self.gate(a[1]); d = np.zeros(HID_DIM)
        d[1] = self.m_g[1] * g * (math.tanh(1.15 * z[1] + 0.85 * a[1]) + 0.50 * z[5])
        d[5] = self.m_g[1] * g * (0.55 * a[1] - 0.42 * math.tanh(z[1]))
        return d

    def m3(self, z, a):
        g = self.gate(a[2]); d = np.zeros(HID_DIM)
        d[2] = self.m_g[2] * g * (math.sin(self.m_w[2] * z[2] + 0.65 * z[3]) + 0.65 * a[2])
        d[3] = self.m_g[2] * g * (0.55 * math.tanh(z[2] * a[2]) - 0.30 * z[3])
        return d

    def m4(self, z, a):
        g = self.gate(-a[0]); d = np.zeros(HID_DIM)
        d[3] = self.m_g[3] * g * (math.cos(self.m_w[3] * z[3] - 0.70 * a[0]) + 0.45 * z[0])
        d[0] = self.m_g[3] * g * (-0.45 * math.tanh(z[3] * a[0]) + 0.30 * z[2])
        return d

    def m5(self, z, a):
        g = self.gate(-a[1]); d = np.zeros(HID_DIM)
        d[1] = self.m5_g * g * (math.cos(self.m5_w * z[3] + 0.8 * a[1]) - 0.40 * z[1])
        d[3] = self.m5_g * g * (0.50 * math.tanh(z[1] * a[1]) + 0.30 * math.sin(z[0]))
        return d

    def stage(self):
        if self.context is not None:
            return self.context
        if self.block < 12:
            return "s1"
        if self.block < 24:
            return "s2"
        if self.block < OPEN or self.family == K1:
            return "s3"
        return "s4"

    def sample_action(self, rng):
        st = self.stage()
        half = (self.t // 8) % 2
        U = rng.uniform
        if st == "s1":
            a = [U(0.45, 1.35), U(-0.2, 0.15), U(-0.2, 0.15)] if half == 0 else [U(-0.2, 0.15), U(0.45, 1.35), U(-0.2, 0.15)]
        elif st == "s2":
            a = [U(0.45, 1.35), U(0.45, 1.35), U(-0.2, 0.15)] if half == 0 else [U(-0.2, 0.15), U(-0.2, 0.15), U(0.45, 1.35)]
        elif st in ("s3", "old"):
            a = self._s3(U, half)
        elif st == "new":
            a = self._new(U)
        else:  # s4: two quarters old pattern, two quarters new region
            q = (self.t // 8) % 4
            a = self._s3(U, q) if q < 2 else self._new(U)
        return np.clip(np.array(a), -1.5, 1.5).astype(np.float32)

    @staticmethod
    def _s3(U, half):
        if half == 0:
            return [U(-0.2, 0.15), U(0.45, 1.35), U(0.45, 1.35)]
        return [U(-1.35, -0.45), U(-0.2, 0.15), U(-0.2, 0.15)]

    def _new(self, U):
        f = self.family
        if f == "K1X_related":
            return [U(0.45, 1.35), U(-0.2, 0.15), U(0.45, 1.35)]
        if f == "K1X_unrelated":
            return [U(-0.2, 0.15), U(-1.35, -0.45), U(-0.2, 0.15)]
        if f == "K1X_invalid":
            return [U(0.45, 1.35), U(-0.2, 0.15), U(-0.2, 0.15)]
        if f == "K1X_null":
            return [U(-1.35, -0.45), U(-1.35, -0.45), U(-0.2, 0.15)]
        raise ValueError(f)

    def changed(self):
        return self.family != K1 and (self.stage() in ("s4", "new", "old"))

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.5, 1.5)
        z = self.z
        f = self.family
        base = 0.68 * z + 0.12 * np.array([a[0], a[1], a[2], 0.4 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
        post = self.changed()
        sign = -1.0 if (post and f == "K1X_invalid") else 1.0
        d1, d2, d3, d4 = self.m1(z, a, sign), self.m2(z, a), self.m3(z, a), self.m4(z, a)
        c12 = np.zeros(HID_DIM); c12[0] = 0.65 * d1[0] * d2[1]; c12[1] = -0.55 * d1[0] * math.tanh(d2[1])
        c23 = np.zeros(HID_DIM); c23[2] = 0.65 * d2[1] * d3[2]; c23[3] = -0.55 * d3[2] * math.tanh(d2[1])
        nz = base + d1 + d2 + d3 + d4 + c12 + c23
        if post and f == "K1X_related":
            c13 = np.zeros(HID_DIM)
            c13[0] = 0.65 * d1[0] * d3[2]
            c13[2] = -0.55 * d1[0] * math.tanh(d3[2])
            nz = nz + c13
        if post and f == "K1X_unrelated":
            nz = nz + self.m5(z, a)
        if post and f == "K1X_null":
            g = self.gate(-a[0], 0.45) * self.gate(-a[1], 0.45)
            nz = nz + g * self.ep_rng.normal(0.0, 0.30, size=HID_DIM)
        self.z = np.clip(nz, -4.5, 4.5)
        self.t += 1
        return self.observe()


def experience(family, root, stream, block, *, episodes=4, steps=32, context=None):
    """Same structure as world_v28.experience: action randomness isolated from physical noise."""
    w = World(family, root, stream)
    O, A = [], []
    for ep in range(episodes):
        first = w.reset(block, ep, context)
        actor = np.random.default_rng(seed_u32("kro_action", stream_family(family, block, context), root, stream, block,
                                               ep, context or ""))
        obs, acts = [first], []
        for _ in range(steps):
            a = w.sample_action(actor)
            acts.append(a)
            obs.append(w.step(a))
        O.append(np.stack(obs)); A.append(np.stack(acts))
    return {"obs": np.stack(O).astype(np.float64), "act": np.stack(A).astype(np.float64)}


def new_mask(steps=32):
    """Transitions whose action comes from the post-opening new region (quarters 2,3 of each 32 steps)."""
    return ((np.arange(steps) // 8) % 4) >= 2


def action_pairs(family, root, stream, context="new"):
    """Paired interventions at equal latent state with common exogenous randomness."""
    w = World(family, root, stream)
    rng = np.random.default_rng(seed_u32("kro_paired", family, root, stream, context))
    X, L, H, E = [], [], [], []
    for ep in range(24):
        X.append(w.reset(OPEN + 12, ep, context))
        twin = copy.deepcopy(w)
        a = w.sample_action(rng)
        b = a.copy(); b[ep % 3] = -b[ep % 3]
        L.append(a); H.append(b)
        E.append(twin.step(b) - w.step(a))
    return tuple(np.stack(r)[:, None].astype(np.float64) for r in (X, L, H, E))


def trajectory_sha256(batches):
    h = hashlib.sha256()
    for b in batches:
        h.update(np.ascontiguousarray(b["obs"]).tobytes())
        h.update(np.ascontiguousarray(b["act"]).tobytes())
    return h.hexdigest()
