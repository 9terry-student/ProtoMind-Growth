"""Operating learner. The interface contains only measured features, costs, and outcomes."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp

QX, QW = hermgauss(11)
QX, QW = np.sqrt(2) * QX, QW / np.sqrt(np.pi)


@dataclass(frozen=True)
class Interface:
    features: np.ndarray
    noise: np.ndarray
    cost: np.ndarray
    use: np.ndarray

    @property
    def gram(self):
        return self.features.T @ (self.use[:, None] * self.features)


class Learner:
    def __init__(self, interface, parents, horizon=6):
        self.interface = interface
        self.horizon = horizon
        d = interface.features.shape[1]
        self.mean = np.concatenate([np.asarray(parents).reshape(-1, d), np.zeros((1, d))])
        self.cov = np.array([.045 * np.eye(d)] * (len(self.mean) - 1) + [.55 * np.eye(d)])
        self.log_weight = np.log(np.full(len(self.mean), 1 / len(self.mean)))
        self.probe = np.zeros(len(self.mean))
        self.probe_n = 0
        self.counts = np.zeros(len(interface.use), dtype=int)
        self.observations = []

    @property
    def weights(self):
        return np.exp(self.log_weight)

    def predictive(self, a):
        x = self.interface.features[a]
        cross = self.cov @ x
        variance = cross @ x + self.interface.noise[a]
        return self.mean @ x, variance, cross

    def observe(self, a, y):
        m, v, cross = self.predictive(a)
        err = y - m
        if len(self.observations) >= 4:
            self.probe += err ** 2
            self.probe_n += 1
        self.log_weight -= .5 * (np.log(v) + err ** 2 / v)
        self.log_weight -= logsumexp(self.log_weight)
        self.mean += cross / v[:, None] * err[:, None]
        self.cov -= cross[:, :, None] * cross[:, None, :] / v[:, None, None]
        self.counts[a] += 1
        self.observations.append((int(a), float(y)))

    def state(self):
        return {k: getattr(self, k).tolist() for k in ("mean", "cov", "log_weight", "probe", "counts")} | {
            "horizon": self.horizon, "probe_n": self.probe_n, "observations": self.observations[:]
        }

    @classmethod
    def restore(cls, interface, state):
        learner = cls(interface, [], state["horizon"])
        for k in ("mean", "cov", "log_weight", "probe", "counts"):
            setattr(learner, k, np.array(state[k]))
        learner.probe_n = state["probe_n"]
        learner.observations = [tuple(pair) for pair in state["observations"]]
        return learner

    def loss_matrices(self, mean, cov):
        """Loss if a selected model is committed now and updated on a future soft design.

        Fractional counts give a deterministic approximation to the expected future design.
        The final adapted loss integrates the Gaussian sufficient statistic on that design.
        """
        ip = self.interface
        gram = ip.gram
        precision = self.horizon * ip.features.T @ ((ip.use / ip.noise)[:, None] * ip.features)
        d = gram.shape[0]
        attenuation = np.linalg.inv(np.eye(d) + cov @ precision)
        gain = attenuation @ cov
        metrics = attenuation.swapaxes(-1, -2) @ gram @ attenuation
        delta = mean[..., None, :, :] - mean[..., :, None, :]
        bias = np.einsum("...ijd,idk,...ijk->...ij", delta, metrics, delta)
        truth_uncertainty = np.einsum("idk,jkd->ij", metrics, cov)
        learning_noise = np.einsum("dk,ikd->i", gram, gain @ precision @ gain.swapaxes(-1, -2))
        return bias + truth_uncertainty + learning_noise[:, None]

    def decisions(self):
        return self.loss_matrices(self.mean, self.cov) @ self.weights

    def pick(self, mode):
        if mode == "direct":
            return len(self.mean) - 1
        if mode == "likelihood":
            return int(np.argmax(self.log_weight))
        if mode == "probe":
            return int(np.argmin(self.probe))
        return int(np.argmin(self.decisions()))

    def scores(self, policy):
        ip = self.interface
        x = ip.features
        vx = np.einsum("kij,aj->kai", self.cov, x)
        var = np.einsum("kai,ai->ka", vx, x)
        disagreement = np.var(self.mean[:-1] @ x.T, axis=0) if len(self.mean) > 2 else np.zeros(len(x))
        if policy == "info":
            return np.log1p(var[-1] / ip.noise) / 2
        if policy == "least":
            return -self.counts.astype(float)
        if policy == "disagree":
            return disagreement
        if policy == "edi":
            # Gaussian analog of the old posterior-weighted integrated variance and
            # disagreement reduction. The original EDI implementation is kept intact.
            center = int(np.argmax(self.log_weight))
            pred = self.mean @ x.T
            disagree = np.average((pred - pred[center]) ** 2, axis=0, weights=self.weights)
            reduction = np.einsum("ai,ij,aj->a", vx[center], ip.gram, vx[center])
            return (reduction + disagree * var[center]) / (ip.noise + var[center])
        if policy == "probe_value":
            return np.array([self.one_step(a, "probe") for a in range(len(x))])
        if policy == "dki":
            return np.array([self.one_step(a, "decision") for a in range(len(x))])
        raise ValueError(policy)

    def one_step(self, a, mode):
        mu, var, cross = self.predictive(a)
        y = (mu[:, None] + np.sqrt(var[:, None]) * QX).ravel()
        err = y[:, None] - mu
        logp = self.log_weight - .5 * (np.log(var) + err ** 2 / var)
        logp -= logsumexp(logp, axis=1, keepdims=True)
        cov = self.cov - cross[:, :, None] * cross[:, None, :] / var[:, None, None]
        mean = self.mean + err[..., None] * (cross / var[:, None])
        risk = np.einsum("sij,sj->si", self.loss_matrices(mean, cov), np.exp(logp))
        if mode == "probe":
            chosen = np.argmin(self.probe + err ** 2, axis=1)
            risk_after = risk[np.arange(len(y)), chosen]
            risk_now = self.decisions()[self.pick("probe")]
        else:
            risk_after = np.min(risk, axis=1)
            risk_now = np.min(self.decisions())
        return float(risk_now - (self.weights[:, None] * QW).ravel() @ risk_after)

    def decision_regret(self, chosen):
        loss = self.decisions()
        return float(loss[chosen] - min(loss))
