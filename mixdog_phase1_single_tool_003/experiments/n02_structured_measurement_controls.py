"""Stress-test positive N01 results with stronger structure-aware closed-form controls."""

from mixdog_phase1_single_tool_003.experiments import n01_measurement_opportunity as n01

import json
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_info, threadpool_limits

from mixdog_phase1_single_tool.core.co_jepa_acor import (
    COJEPALearner, _extract_kstep, _extract_transitions, _fit_operators_ols,
)
from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool_003.eval.opportunity_worlds import build_opportunity_world


EXTRA = {
    "wide_distractors": ("temporal_linear", "temporal_rank1_RKHS"),
    "phase_entangled": ("quadratic_null_tensor_RKHS",),
}
OUTPUT = n01.OUTPUT.with_name("n02_structured_measurement_controls_nonreporting.json")


def observable_arrays(encoder, ds):
    x0, a, x1 = _extract_transitions(ds)
    x02, a2, x2 = _extract_kstep(ds, 2)
    return encoder(x0), a, encoder(x1), encoder(x02), a2, encoder(x2)


def fit_scalar_and_score(encoder, tr, sel):
    train_view = observable_arrays(encoder, tr)
    ops = _fit_operators_ols(*train_view[:3], tr.n_actions)
    score, _ = n01.observable_scores(*observable_arrays(encoder, sel), ops, tr.n_actions)
    return score, ops


def temporal_directions(batch):
    x = n01.flat(batch)
    xc = x - x.mean(axis=0)
    within = (batch.obs - batch.obs.mean(axis=1, keepdims=True)).reshape(x.shape)
    cov_w = within.T @ within / len(within)
    cov_x = xc.T @ xc / len(xc)
    _, axes = np.linalg.eigh(cov_x)
    _, time_axes = np.linalg.eigh(cov_w)
    yield "low_marginal_variance", axes[:, 0]
    yield "high_within_episode_variance", time_axes[:, -1]
    for ridge in (0.0001, 0.01, 0.10):
        _, vec = eigh(cov_w, cov_x + ridge * np.trace(cov_x) / batch.obs_dim * np.eye(batch.obs_dim))
        yield f"generalized_within_ridge_{ridge:g}", vec[:, -1]
    base = x @ time_axes[:, -1]
    z = base.reshape(batch.n_episodes, -1)
    a = batch.actions
    mask = a[:, :, None] == np.arange(batch.n_actions)
    counts = np.maximum(mask.sum(axis=1), 1)
    means = [np.einsum("et,eta->ea", v, mask) / counts for v in (z[:, :-1], z[:, 1:])]
    centered = [np.where(mask, v[:, :, None] - m[:, None, :], 0.0)
                for v, m in zip((z[:, :-1], z[:, 1:]), means, strict=True)]
    powers = (centered[0] ** 2).sum(axis=(0, 1))
    slopes = np.maximum(0.05, (centered[0] * centered[1]).sum(axis=(0, 1)) / powers)
    x0, a0, x1 = _extract_transitions(batch)
    residual = x1 - slopes[a0, None] * x0
    residual -= np.stack([residual[a0 == j].mean(axis=0) for j in range(batch.n_actions)])[a0]
    _, residual_axes = np.linalg.eigh(residual.T @ residual)
    yield "action_scaling_residual", residual_axes[:, 0]


class TemporalCoordinate:
    def fit(self, batch):
        tr, sel, cert = [batch.slice_episodes(j) for j in n01.episode_splits(batch)]
        self.n_actions_ = batch.n_actions
        candidates = []
        for name, direction in temporal_directions(tr):
            direction = direction / (n01.flat(tr) @ direction).std()
            score, ops = fit_scalar_and_score(lambda x: x @ direction, tr, sel)
            if np.isfinite(score):
                candidates.append((score, name, direction, ops))
        if not candidates:
            return {"status": "UNAVAILABLE", "reason": "no_valid_temporal_projection"}
        _, name, self.direction, self.operators_ = max(candidates, key=lambda row: row[0])
        _, cert_r2 = n01.observable_scores(
            *observable_arrays(self.encode, cert), self.operators_, self.n_actions_,
        )
        approved = all(r >= t for r, t in zip(cert_r2, (0.70, 0.70, 0.65), strict=True))
        return {"status": "APPROVED" if approved else "ABSTAIN", "reason": "observable_cert_gate",
                "selected_projection": name, "cert_r2": cert_r2}

    def encode(self, x):
        return x @ self.direction

    rollout_latent = COJEPALearner.rollout_latent


class TemporalRKHS:
    def fit(self, batch):
        self.projection = TemporalCoordinate()
        result = self.projection.fit(batch)
        if result["status"] == "UNAVAILABLE":
            return result
        self.base = n01.DEFAULT_B2()
        diag = self.base.fit(
            EpisodeBatch(self.projection.encode(batch.obs)[..., None], batch.actions, batch.n_actions),
        )
        self.n_actions_, self.operators_ = batch.n_actions, self.base.operators_
        return {"status": diag.status, "reason": diag.reason, "selected_projection": result["selected_projection"]}

    def encode(self, x):
        return self.base.encode(self.projection.encode(x)[..., None])

    rollout_latent = COJEPALearner.rollout_latent


class QuadraticNullTensor:
    def fit(self, x):
        self.mean = x.mean(axis=0)
        scale = np.sqrt(np.mean(np.var(x, axis=0)))
        z = (x - self.mean) / scale
        i, j = np.triu_indices(x.shape[1])
        norm = np.where(i == j, 1.0, np.sqrt(2))
        lift = np.column_stack((z[:, i] * z[:, j] * norm, z))
        lift -= lift.mean(axis=0)
        _, modes = np.linalg.eigh(lift.T @ lift)
        mix = modes[:len(i), :3] @ np.array([1.0, 1.7, 2.9])
        form = np.zeros((x.shape[1], x.shape[1]))
        form[i, j] = mix / norm
        form[j, i] = form[i, j]
        vals, vec = np.linalg.eigh(form)
        order = np.argsort(np.abs(vals))[::-1]
        carrier = order[:6]
        carrier = carrier[np.argsort(vals[carrier])]
        self.axes = vec[:, np.concatenate((carrier, order[6:]))]
        planes = ((x - self.mean) @ self.axes[:, :6]).reshape(len(x), 3, 2)
        self.centers = np.stack([
            np.linalg.lstsq(np.column_stack((2 * p, np.ones(len(p)))), (p * p).sum(axis=1), rcond=None)[0][:2]
            for p in planes.transpose(1, 0, 2)
        ])

    def encode(self, x):
        z = (x - self.mean) @ self.axes
        planes = z[..., :6].reshape(*z.shape[:-1], 3, 2) - self.centers
        phase = planes / np.maximum(np.linalg.norm(planes, axis=-1, keepdims=True), 0.1)
        a, b, c = np.moveaxis(phase, -2, 0)
        tensor = np.einsum("...i,...j,...k,...l->...ijkl", a, b, c, z[..., 6:])
        return tensor.reshape(*z.shape[:-1], -1)


class QuadraticTensorRKHS:
    def fit(self, batch):
        self.projector = QuadraticNullTensor()
        tr = batch.slice_episodes(n01.episode_splits(batch)[0])
        self.projector.fit(n01.flat(tr))
        self.base = n01.DEFAULT_B2()
        diag = self.base.fit(EpisodeBatch(self.projector.encode(batch.obs), batch.actions, batch.n_actions))
        self.n_actions_, self.operators_ = batch.n_actions, self.base.operators_
        return diag

    def encode(self, x):
        return self.base.encode(self.projector.encode(x))

    rollout_latent = COJEPALearner.rollout_latent


def main():
    payload = json.loads(n01.OUTPUT.read_text(encoding="utf-8"))
    assert tuple(payload["roots"]) == n01.ROOTS
    previous = payload["compute"]["cpu_seconds"]
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        assert pools and all(p["num_threads"] == 1 for p in pools)
        for row in payload["runs"]:
            root = row["root"]
            for regime, arms in EXTRA.items():
                bundle = build_opportunity_world(root, regime).bundle
                models = (TemporalCoordinate(), TemporalRKHS()) if regime == "wide_distractors" else (QuadraticTensorRKHS(),)
                for name, model in zip(arms, models, strict=True):
                    result = n01.fit_arm(model, bundle.train.batch)
                    result["metrics"] = n01.score(model, model, bundle, result["status"])
                    row["regimes"][regime]["arms"][name] = result
                assert previous + process_time() - n01.START_CPU < 1440
            print(f"{root}: {process_time() - n01.START_CPU:.2f} additional CPU s", flush=True)
        payload["summary"] = n01.summarize(payload["runs"], EXTRA)
    payload["experiment"] = "N01+N02"
    payload["methods"]["structured_followup"] = (
        "Added after observing the initial gaps, on the same eight paired roots; not independent confirmation. "
        "Wide: low marginal variance, within-episode PCA/generalized eigenvectors, and residual PCA from "
        "same-episode repeated-action slopes; select by held-out observable action/state prediction, with "
        "linear and rank-1-before-kernel readouts. Phase: learn approximate constant-radius quadratic forms "
        "by a null-space eigensolve; use their planes to form a tensor bank for frozen B2. "
        "These controls encode regime-matched structural priors, not the true sensor map or evaluator states."
    )
    payload["methods"]["initial_result_path"] = n01.OUTPUT.name
    compute = payload["compute"]
    phase2 = process_time() - n01.START_CPU
    compute["n01_cpu_seconds"] = previous
    compute["n02_cpu_seconds"] = phase2
    compute["n02_wall_seconds"] = perf_counter() - n01.START_WALL
    compute["cpu_seconds"] = previous + phase2
    compute["wall_seconds"] += compute["n02_wall_seconds"]
    compute["n02_threadpools"] = pools
    compute["torch_loaded"] = compute["torch_loaded"] or "torch" in n01.sys.modules
    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(n01.json_compatible(payload), handle, allow_nan=False, indent=2)
        handle.write("\n")
    for regime in EXTRA:
        print(regime, payload["summary"][regime]["gates"], flush=True)


if __name__ == "__main__":
    main()
