"""Ten diverse dynamical world families (30 chains) + exact FULL-INFO and LIMITED-INFO Bayesian oracles
for H-B-INQUIRY-023 (Autonomous Latent-State Formation & Recurrent Operator Discovery).

True hidden state `z_t` is NEVER passed to the worker; it exists ONLY in the host/evaluator.
"""
import math
from collections import deque

from world_discovery_b.worlds import stream

P_HI = 0.94
P_LO = 0.06


def _clamp(p, eps=1e-6):
    return eps if p < eps else (1.0 - eps if p > 1.0 - eps else p)


class DynamicalWorld23:
    """Executable dynamical environment with 2-bit observation o_t (0..3), 2-bit action a_t (0..3),
    hidden state z_t in {0..Z-1}, and binary outcome y_t in {0, 1}.
    """

    def __init__(self, ident, family, variant, n_states, memory_needed):
        self.ident = ident
        self.family = family
        self.variant = variant
        self.n_states = n_states
        self.memory_needed = memory_needed

    @classmethod
    def generate(cls, ident, family):
        idx_num = int(ident[-2:]) if ident[-2:].isdigit() else 1
        v = (idx_num - 1) % 3
        n_states_map = {
            "memoryless_nonlinear": (1, False),
            "finite_delay_window": (1, False),
            "long_horizon_latch_reset": (2, True),
            "action_conditional_dynamics": (2, True),
            "multistate_4state_dynamics": (4, True),
            "stochastic_transition_dynamics": (2, True),
            "partial_obs_sensory_aliasing": (2, True),
            "unidentifiable_hidden": (2, False),
            "iid_null": (1, False),
            "regression_t02_021": (2, True),
        }
        Z, mem = n_states_map[family]
        return cls(ident, family, v, Z, mem)

    def emit_prob(self, z, o, a, hist_oa=None):
        """Exact true P(y_t = 1 | z_t, o_t, a_t, finite_hist)."""
        o0, o1 = o & 1, (o >> 1) & 1
        a0, a1 = a & 1, (a >> 1) & 1
        z0, z1 = z & 1, (z >> 1) & 1
        v = self.variant
        f = self.family

        if f == "iid_null":
            return 0.5

        if f == "unidentifiable_hidden":
            # Hidden state z_t is completely unidentifiable from allowed (o, a, y) history!
            if v == 1:
                return 0.5
            bit = z0 if v == 0 else (z0 ^ o0)
            return P_HI if bit else P_LO

        if f == "memoryless_nonlinear":
            if v == 0:
                bit = (o0 ^ a0) & (o1 | a1)
            elif v == 1:
                bit = a0 if o0 else (o1 ^ a1)
            else:
                bit = 1 if (o0 + o1 + a0 + a1) >= 3 else 0
            return P_HI if bit else P_LO

        if f == "finite_delay_window":
            # Depends strictly on lags t-1 and t-2 (NO unbounded latent state!)
            o_p1, a_p1 = hist_oa[-1] if (hist_oa and len(hist_oa) >= 1) else (0, 0)
            o_p2, a_p2 = hist_oa[-2] if (hist_oa and len(hist_oa) >= 2) else (0, 0)
            if v == 0:
                bit = o0 ^ (a_p1 & 1)
            elif v == 1:
                bit = (o_p2 & 1) if (a_p1 & 1) else o1
            else:
                bit = (o_p1 & 1) & (((a_p2 >> 1) & 1) | o0)
            return P_HI if bit else P_LO

        if f == "long_horizon_latch_reset":
            if v == 0:
                bit = z0 ^ o0
            elif v == 1:
                bit = o0 if z0 else o1
            else:
                bit = z0 ^ (o0 & o1)
            return P_HI if bit else P_LO

        if f == "action_conditional_dynamics":
            if v == 0:
                bit = z0 ^ o0
            elif v == 1:
                bit = z0 ^ o1
            else:
                bit = o1 if z0 else (1 - o0)
            return P_HI if bit else P_LO

        if f == "multistate_4state_dynamics":
            if v == 0:
                # 2-bit mod-4 counter: y depends on MSB z1 ^ o0 (requires tracking LSB z0 phase!)
                bit = z1 ^ o0
            elif v == 1:
                # Dual independent latent registers z0 ^ z1
                bit = z0 ^ z1
            else:
                # 4-state shift register: y depends on shifted z1 ^ o0
                bit = z1 ^ o0
            return P_HI if bit else P_LO

        if f == "stochastic_transition_dynamics":
            if v == 0:
                bit = z0 ^ o0
            elif v == 1:
                bit = z0 ^ o1
            else:
                bit = z0 ^ (o0 | a1)
            return P_HI if bit else P_LO

        if f == "partial_obs_sensory_aliasing":
            # Severe sensory aliasing: o0, o1 do NOT distinguish z; only action/outcome history does!
            if v == 0:
                bit = z0
            elif v == 1:
                bit = z0 ^ a0
            else:
                bit = z0 ^ a1
            return P_HI if bit else P_LO

        if f == "regression_t02_021":
            # Mechanistic 021/022 t02 regression under 023 sensors and streams: y_t = (o0_t ^ o0_{t-1}) ^ z_t, z_{t+1} = z_t ^ a0_t
            o_p1 = hist_oa[-1][0] if (hist_oa and len(hist_oa) >= 1) else 0
            bit = (o0 ^ (o_p1 & 1)) ^ z0
            return P_HI if bit else P_LO

        raise ValueError(f"unknown family: {f}")

    def trans_probs(self, z, o, a):
        """Exact transition probability list P(z_{t+1} = z' | z_t = z, o_t = o, a_t = a) of length self.n_states."""
        Z = self.n_states
        if Z == 1:
            return [1.0]
        o0, o1 = o & 1, (o >> 1) & 1
        a0, a1 = a & 1, (a >> 1) & 1
        z0, z1 = z & 1, (z >> 1) & 1
        v = self.variant
        f = self.family

        if f == "unidentifiable_hidden":
            if v == 1:
                p = [0.0, 0.0]
                p[z] = 1.0
                return p
            # Rapid unobservable action-independent mixing (p=0.5) -> strictly unidentifiable!
            return [0.5, 0.5]

        if f == "long_horizon_latch_reset":
            # Non-toggle Set-Reset Latch!
            if v == 0:
                zn = 1 if a0 else (0 if a1 else z0)
            elif v == 1:
                zn = 1 if (a0 & o0) else (0 if a1 else z0)
            else:
                zn = 1 if a0 else (0 if (a1 & o1) else z0)
            return [1.0, 0.0] if zn == 0 else [0.0, 1.0]

        if f == "action_conditional_dynamics":
            if v == 0:
                zn = (z0 ^ a0) if (a1 == 0) else a0
            elif v == 1:
                zn = z0 if (a1 == 0) else (o0 if a0 else (1 - z0))
            else:
                zn = (z0 ^ a1) if a0 else (z0 & (1 - a1))
            return [1.0, 0.0] if zn == 0 else [0.0, 1.0]

        if f == "multistate_4state_dynamics":
            if v == 0:
                # 2-bit modulo-4 counter incremented by a0, reset by a1
                if a1:
                    zn = 0
                elif a0:
                    zn = (z + 1) & 3
                else:
                    zn = z
            elif v == 1:
                # Dual independent registers: z0 = latch(a0 set, o1 reset), z1 = toggle(a1)
                z0n = 1 if a0 else (0 if o1 else z0)
                z1n = z1 ^ a1
                zn = z0n | (z1n << 1)
            else:
                # 4-state shift register: when a0==1, (z0', z1') = (a1, z0) else hold
                if a0:
                    z0n, z1n = a1, z0
                else:
                    z0n, z1n = z0, z1
                zn = z0n | (z1n << 1)
            out = [0.0] * 4
            out[zn] = 1.0
            return out

        if f == "stochastic_transition_dynamics":
            if v == 0:
                det = 1 if a0 else (0 if a1 else z0)
                slip = 0.14
            elif v == 1:
                det = z0 ^ a0
                slip = 0.12
            else:
                det = o0 if a0 else z0
                slip = 0.14
            return [1.0 - slip, slip] if det == 0 else [slip, 1.0 - slip]

        if f == "partial_obs_sensory_aliasing":
            if v == 0:
                zn = 1 if a0 else (0 if a1 else z0)
            elif v == 1:
                zn = z0 ^ a0
            else:
                zn = o0 if a0 else z0
            return [1.0, 0.0] if zn == 0 else [0.0, 1.0]

        if f == "regression_t02_021":
            zn = z0 ^ a0
            return [1.0, 0.0] if zn == 0 else [0.0, 1.0]

        raise ValueError(f"unknown family: {f}")

    def sample_action(self, rng_a, mode="train", step_idx=0):
        """Sample exogenous action sequence.
        - `train` / `eval`: includes realistic multi-step hold runs (a=(0,0) ~45%) so long-horizon states
          persist strictly beyond FIXED-WINDOW-LONG (W=6)!
        - `unseen_path`: novel structured action pattern (long hold blocks + paired pulse bursts) never seen in training!
        """
        if mode == "unseen_path":
            # Structured novel action path: 8-step hold, then double-action burst, alternating!
            phase = step_idx % 12
            if phase == 0:
                return 1  # a0=1, a1=0
            if phase == 1:
                return 3 if (step_idx // 12) % 2 == 0 else 1
            if phase == 10:
                return 2  # a0=0, a1=1
            return 0  # 8 consecutive hold steps (> W=6!)
        # Standard mixed rollout with ~45% hold actions so long horizons occur naturally
        r = rng_a.random()
        if r < 0.45:
            return 0
        if r < 0.68:
            return 1
        if r < 0.88:
            return 2
        return 3

    def simulate_trajectory(self, n_steps, tag, action_mode="train"):
        """Simulate trajectory with unknown random initial state z_0.
        Returns list of dicts `{t, o, a, y, true_z, true_p_full}` (true_z NEVER sent to worker!).
        """
        chain = LiveChain(self, tag)
        return [chain.step(chain.action(action_mode, t)) for t in range(n_steps)]

    def limited_info_oracle_predictions(self, traj, open_loop_start=None):
        """Exact LIMITED-INFO-ORACLE (Evaluator Only!):
        Starts from uniform prior b_0 = [1/Z..1/Z] and conditions ONLY on the exact same
        observations/actions/outcomes visible to Core (withholding y_t for t >= open_loop_start!).
        """
        Z = self.n_states
        b = [1.0 / Z] * Z
        hist_oa = []
        preds = []
        entropies = []
        for step in traj:
            t, o, a, y = step["t"], step["o"], step["a"], step["y"]
            p_z = [self.emit_prob(z, o, a, hist_oa) for z in range(Z)]
            p_hat = _clamp(sum(b[z] * p_z[z] for z in range(Z)))
            preds.append(p_hat)
            ent = -sum(bz * math.log(max(bz, 1e-12)) for bz in b)
            entropies.append(ent)

            # Bayesian measurement update ONLY when outcome y_t is revealed!
            if open_loop_start is None or t < open_loop_start:
                post = [b[z] * (p_z[z] if y else (1.0 - p_z[z])) for z in range(Z)]
                s = sum(post)
                b = [v / s for v in post] if s > 1e-15 else [1.0 / Z] * Z

            # Forward transition step b_{t+1}(z') = sum_z b(z) T(z' | z, o, a)
            b_next = [0.0] * Z
            for z in range(Z):
                tp = self.trans_probs(z, o, a)
                for zn in range(Z):
                    b_next[zn] += b[z] * tp[zn]
            s2 = sum(b_next)
            b = [v / s2 for v in b_next] if s2 > 1e-15 else [1.0 / Z] * Z
            hist_oa.append((o, a))
        return preds, entropies


class LiveChain:
    """Host-only state, stepped after prediction locks and kept across policy actions."""
    def __init__(self, world, tag):
        self.world = world
        self.z = stream(world.ident, f"di23-z0/{tag}").randrange(world.n_states)
        self.o_rng = stream(world.ident, f"di23-o/{tag}")
        self.a_rng = stream(world.ident, f"di23-a/{tag}")
        self.y_rng = stream(world.ident, f"di23-y/{tag}")
        self.t_rng = stream(world.ident, f"di23-tr/{tag}")
        self.history = deque(maxlen=2)
        self.time = 0
        self.observation = self.o_rng.randrange(4)

    def action(self, mode="train", index=0):
        return self.world.sample_action(self.a_rng, mode, index)

    def path(self, actions):
        # The sensor stream is exogenous and therefore safe to announce in an open-loop task.
        from copy import copy
        rng = copy(self.o_rng)
        obs = [self.observation, *(rng.randrange(4) for _ in range(len(actions)-1))]
        return [{"o": o, "a": a} for o, a in zip(obs, actions)]

    def step(self, action):
        o = self.observation
        p = self.world.emit_prob(self.z, o, action, self.history)
        result = {"t": self.time, "o": o, "a": action, "y": int(self.y_rng.random() < p),
                  "true_z": self.z, "true_p_full": p}
        kernel = self.world.trans_probs(self.z, o, action)
        u = self.t_rng.random()
        for z, prob in enumerate(kernel):
            u -= prob
            if u < 0:
                self.z = z
                break
        self.history.append((o, action))
        self.time += 1
        self.observation = self.o_rng.randrange(4)
        return result
