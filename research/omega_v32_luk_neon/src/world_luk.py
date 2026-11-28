"""Torch-free port of world_sfk.batch / world_rsl.make (byte-identical generators, float32 outputs).

The v3.0/v3.1 simulators were NumPy float64 and converted to float32 tensors; this module keeps the
same NumPy code and returns float32 arrays. v3.2 adds evaluator-side task variants (new contexts)
built only from the same physical generator with different registered stream ids / domain remixes.
"""
import numpy as np

from nn_np import F32, READ, seed, trace_of

DELAY = "SFK_delay_dev"
INTEGRATOR = "SFK_integrator_dev"
MIXED = "SFK_mixed_dev"
NULL = "SFK_strict_null_dev"
HYBRID = "RSL_hybrid_dev"
STEPS = 48
PHASE = 22
PHASES = ["source", "related1", "related2", "unrelated", "changed", "related3"]
LIFE = 132
EPISODES = {"train": 8, "selection": 8, "certification": 12, "heldout": 24, "intervention": 32}
STREAMS = {"train": 2101, "selection": 2203, "validation": 2309, "heldout": 2423, "intervention": 2539,
           "independent": 2609, "unrelated_control": 2707, "witness": 2819}


def transition_signal(family, state, action, domain):
    x, y = state.T
    a, b, _ = action.T
    if domain == "unrelated":
        return np.stack((0.75 * np.sin(2 * a), 0.62 * b**2, -0.32 * a * b, 0.36 * np.cos(2 * b)), axis=-1)
    if domain == "source":
        return np.stack((0.85 * x * (0.65 + a), 0.80 * y * (0.65 - b), 0.40 * x - 0.32 * y, 0.36 * y * a), axis=-1)
    if family == INTEGRATOR:
        signal = (0.84 * x * np.cos(y + a), 0.76 * y * np.sin(x - b),
                  0.60 * (x * y + 0.4 * a), -0.42 * (x + y) * b)
    else:
        signal = (0.90 * (x + 0.55 * y) * a, 0.75 * (y - 0.30 * x) * (0.65 - b),
                  0.58 * x * y + 0.15 * a, 0.52 * np.tanh(x + y) * a * b)
    output = np.stack(signal, axis=-1)
    if domain == "changed":
        output[:, 0] = np.where(a > 0.0, -output[:, 0], output[:, 0])
    return output


def batch(family, root, stream, index, episodes, domain="target", *, intervention=None):
    env = np.random.default_rng(seed("physical", family, root, stream, index))
    actor = np.random.default_rng(seed("action", family, root, stream, index))
    geometry = np.random.default_rng(seed("world", family, root))
    action = actor.uniform(-0.70, 0.70, (episodes, STEPS, 3))
    action[:, READ, 2] = actor.uniform(0.86, 1.25, (episodes, len(READ)))
    if intervention is not None:
        action[:, READ[0], 0] = float(intervention)
    if family == NULL:
        return env.normal(0.0, 0.42, (episodes, STEPS + 1, 4)).astype("float32"), action.astype("float32")
    noise = env.normal(0.0, 0.036, (episodes, STEPS + 1, 4))
    state = env.normal(0, 0.86, (episodes, 2)).clip(-1.7, 1.7)
    if family != INTEGRATOR:
        state = np.sign(state) * (0.65 + 0.26 * np.abs(state))
    obs = noise.copy()
    obs[:, :4, :2] += state[:, None, :] * np.array([1.05, 0.80, 1.00, 0.58])[None, :, None]
    obs[:, :4, 3] += 0.30
    driver = geometry.uniform(-0.7, 0.7, (3, 2))
    mixing = np.eye(4) + geometry.normal(0.0, 0.08, (4, 4))
    for t in range(4, STEPS):
        a = action[:, t]
        obs[:, t + 1, :3] += 0.08 * np.sin(a)
        if t in READ:
            y = transition_signal(family, state, a, domain)
            obs[:, t + 1] += y @ mixing
            if family == MIXED:
                obs[:, t + 1, 3] += env.normal(0, 0.55, episodes)
        pulse = np.tanh(a @ driver)
        if family == INTEGRATOR:
            state = 0.986 * state + 0.27 * pulse + 0.07 * np.sin(2 * state)
            state = state.clip(-1.5, 1.5)
        elif 7 <= t <= 18:
            state = state + 0.11 * pulse
    return obs.astype("float32"), action.astype("float32")


def _rotate(obs, phase):
    sign = {"related1": 1., "related2": -1., "related3": 1.}[phase]
    angle = 0.30
    a, b = F32(np.cos(angle)), F32(sign * float(np.sin(angle)))
    x, y = (0, 1) if phase != "related3" else (2, 3)
    for rows in (list(READ), [t + 1 for t in READ]):
        v, w = obs[:, rows, x].copy(), obs[:, rows, y].copy()
        obs[:, rows, x], obs[:, rows, y] = a * v - b * w, b * v + a * w
    return obs


def torch_lerp(start, end, w):
    """torch CPU lerp with (B,1,1) weight: AVX fmadd body (one rounding) and scalar tail of each row."""
    B = start.shape[0]
    d = end - start
    small = np.abs(w) < F32(0.5)
    coeff = np.where(small, w, w - F32(1)).astype(np.float64)
    base = np.where(small, start, end).astype(np.float64)
    vec = (coeff * d.astype(np.float64) + base).astype(F32).reshape(B, -1)
    sca = np.where(small, start + w * d, end - d * (F32(1) - w)).astype(F32).reshape(B, -1)
    n = vec.shape[1]
    r = n % 16
    if r:
        vec[:, n - r:] = sca[:, n - r:]
    return vec.reshape(start.shape)


def make(family, root, stream, block, count, intervention=None, phase=None, sid=None):
    """Exact v3.1 make(); `phase`/`sid` overrides let evaluator tasks reuse the generator."""
    phase = PHASES[block // PHASE] if phase is None else phase
    sid = STREAMS[stream] if sid is None else sid
    domain = {"source": "source", "unrelated": "unrelated", "changed": "changed"}.get(phase, "target")
    if stream == "unrelated_control":
        domain = "unrelated"
    if family == HYBRID:
        obs, act = batch(INTEGRATOR, root, sid, block, count, domain, intervention=intervention)
        other, _ = batch(DELAY, root, sid, block, count, domain, intervention=intervention)
        latch = (obs[:, :4, 0].mean(1) > 0).astype(F32)
        w = (F32(0.22) + F32(0.56) * latch)[:, None, None]
        obs = torch_lerp(other, obs, (F32(0.22) + F32(0.56) * latch)[:, None, None])
    else:
        obs, act = batch(family, root, sid, block, count, domain, intervention=intervention)
    if phase in ("related1", "related2", "related3") and family != NULL and stream != "unrelated_control":
        obs = _rotate(obs, phase)
    return obs, act, trace_of(obs, act)


def counterfactual(family, root, block, phase=None, sid=None):
    size = EPISODES["intervention"]
    low = make(family, root, "intervention", block, size, -0.62, phase=phase, sid=sid)
    high = make(family, root, "intervention", block, size, 0.62, phase=phase, sid=sid)
    t = READ[0]
    if not np.array_equal(low[0][:, :t + 1], high[0][:, :t + 1]):
        raise RuntimeError("Counterfactuals must have identical prior history")
    return low, high, high[0][:, t + 1] - low[0][:, t + 1]


def byte_hash(arrays):
    import hashlib
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
