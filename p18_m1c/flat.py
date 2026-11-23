"""Flat all-sensor sign and numerical polynomial comparator."""
import numpy as np
from sklearn.linear_model import OrthogonalMatchingPursuit, Ridge
from sklearn.preprocessing import PolynomialFeatures

from .planner import GroundedPlanner


class FlatQualified(GroundedPlanner):
    def flat_fit(self):
        data = {a: rows for a, rows in self.rows.items() if len(rows) >= 24}
        self.records = {}
        self.snapshots = {}
        self.pending = {}
        self.attempted = []
        self.trial_log = []
        for key, rows in data.items():
            a = int(key)
            recent = [r for r in rows if r[0] >= 320]
            if not self.config["episodic"] and len(recent) >= 24:
                rows = recent
            x = np.asarray([r[1] for r in rows])
            after = np.asarray([r[2] for r in rows])
            valid = np.arange(len(x)) % 4 == 0
            if valid.sum() < 6:
                continue
            for target in range(self.width):
                alpha = 1.0 if self.config["episodic"] else self._claim_xy(a, target)[2]
                y = after[:,target] - alpha*x[:,target]
                if y.std() < 0.12 or target in self.direct_controllable_sensors():
                    continue
                fits = []
                for signed in (False, True):
                    basis = PolynomialFeatures(degree=3, include_bias=False, interaction_only=signed)
                    u = basis.fit_transform(np.where(x >= 0, 1., -1.) if signed else x)
                    models = [Ridge(alpha=v) for v in (0.01, 0.2, 1.5)]
                    if signed:
                        models.append(OrthogonalMatchingPursuit(n_nonzero_coefs=min(5, int((~valid).sum())-1)))
                    for model in models:
                        model.fit(u[~valid], y[~valid])
                        self.evaluations += 1
                        loss = float(np.mean((model.predict(u[valid])-y[valid])**2))
                        fits.append((loss,signed,basis.powers_.tolist(),model.coef_.tolist(),float(model.intercept_)))
                mse,signed,powers,coeff,center=min(fits,key=lambda v:v[0])
                constant = float(np.mean((float(y[~valid].mean()) - y[valid])**2))
                if mse < 0.16 and mse < 0.72 * constant:
                    descriptor = {"op": "FLAT_DEGREE3", "decay_alpha":alpha,"signed":signed,
                                  "powers":powers,"coef":coeff,"intercept":center}
                    self._register(f"{a}:{target}",a,target,descriptor,[],
                                   {"context":"FLAT_HELDOUT_PREDICTION","mse":mse})

    def predict_record(self, record, obs, **kwargs):
        m = record["model"]
        if m["op"] != "FLAT_DEGREE3":
            return super().predict_record(record, obs, **kwargs)
        x = np.where(np.asarray(obs)>=0,1.,-1.) if m["signed"] else np.asarray(obs)
        return float(np.dot(np.prod(np.power(x, m["powers"]),axis=1), m["coef"]) + m["intercept"])

    def raw_inputs(self, record):
        if record["model"]["op"] == "FLAT_DEGREE3":
            return [i for i in range(self.width) if i != record["target"]]
        return super().raw_inputs(record)

    def cell(self, record, obs):
        if record["model"]["op"] == "FLAT_DEGREE3":
            return "".join("1" if x >= 0 else "0" for x in obs)
        return super().cell(record, obs)
