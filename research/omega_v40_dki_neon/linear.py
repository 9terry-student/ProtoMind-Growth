"""Randomized linear controls, paired acquisition and evaluator-only outcomes."""
from dataclasses import dataclass
from time import process_time_ns

import numpy as np

from core import Interface, Learner

WORLDS = ("aligned", "partial", "separate", "small", "equal", "wrong", "alias", "info")
OPERATING = ("stable", "change", "wrong", "alias", "cost")


@dataclass
class World:
    ip: Interface
    all_sources: np.ndarray
    unrelated: np.ndarray
    direction: np.ndarray
    theta: np.ndarray
    recent_use: np.ndarray
    defaults: np.ndarray
    shocks: np.ndarray
    random_actions: np.ndarray
    off_grid: np.ndarray
    future: np.ndarray
    tags: dict

    @classmethod
    def make(cls, root, name):
        variant = WORLDS.index(name)
        seeds = np.random.SeedSequence([root, variant, 402]).spawn(10)
        geom, explanations, use, noise, cost, truth, source, defaults, potential, evaluate = map(np.random.default_rng, seeds)
        angles = {"aligned": 0., "partial": np.pi / 4, "separate": np.pi / 2,
                  "small": np.pi / 2, "equal": np.pi / 2, "wrong": np.pi / 2,
                  "alias": np.pi / 2, "info": 0.}
        angle = angles[name]
        q, _ = np.linalg.qr(geom.normal(size=(4, 4)))
        axes = np.array([[1, 0, 0, 0], [0, 1.9, 0, 0], [0, 0, .64, 0],
                         [0, 0, 0, 1.12], [-.8, 0, 0, 0], [.8, 0, 0, 0],
                         [0, 1.3, .18, 0], [0, 0, .48, .35]], dtype=float)
        axes *= geom.uniform(.87, 1.13, (len(axes), 1))
        if name == "alias":
            axes[:, 2] = 0
        order = geom.permutation(len(axes))
        x = axes[order] @ q
        decision = np.array([0, np.cos(angle), np.sin(angle), 0.])
        # Two close prediction families and one distractor family. All fits receive
        # the same source ancestry design, independently observed under sensor noise.
        amplitude = explanations.uniform(.34, .54)
        center = explanations.normal(0, .13, 4)
        center[3] *= .3
        sign = truth.choice([-1, 1])
        families = center + np.array([-1, 1, 1])[:, None] * amplitude * decision
        families[:, 3] += explanations.choice([-1, 1]) * np.array([-.26, -.26, .64])
        theta = center + sign * amplitude * decision + truth.normal(0, .050, 4)
        theta[3] -= np.sign(families[2, 3] - families[0, 3]) * .26
        if name == "small":
            families[:, :3] = center[:3] + np.array([-1, 1, 1])[:, None] * (.72 * amplitude * decision[:3])
            theta[:3] = center[:3] + sign * .72 * amplitude * decision[:3] + truth.normal(0, .035, 3)
        if name == "wrong":
            theta[2] += sign * 1.05
        if name == "info":
            theta = truth.normal(0, .60, 4)
        if name == "equal":
            families[:, 0] = center[0]
        use_primary = np.array([.06, .61, .06, .02, .08, .08, .06, .03])
        use_secondary = np.array([.06, .015, .68, .015, .08, .08, .015, .055])
        p = (1 - np.sin(angle)) * use_primary + np.sin(angle) * use_secondary
        if name == "equal":
            p = np.array([.36, 0, 0, 0, .32, .32, 0, 0])
        if name == "alias":
            p = np.array([.26, .02, .20, .02, .24, .24, .01, .01])
        p = (p * use.uniform(.8, 1.2, 8))[order]
        p /= p.sum()
        warm = np.array([.36, .0, .0, .0, .32, .32, .0, .0])[order]
        follow = (.86 * warm + .14 * p)
        calibration = noise.uniform(.020, .070, 8)
        # Independent unlabeled duplicate sensor differences calibrate noise.
        observed_noise = (calibration * noise.chisquare(48, 8) / 48).clip(.008, None)
        prices = cost.uniform(.001, .006, 8)
        requests = use.choice(len(x), size=24, p=p)
        ip = Interface(x, observed_noise, prices, np.bincount(requests, minlength=len(x)) / len(requests))
        sx = source.normal(size=(3, 32, 4))
        sy = np.einsum("ksd,kd->ks", sx, families @ q) + source.normal(0, .13, sx.shape[:2])
        sx_other = source.normal(size=sx.shape)
        sy_other = np.einsum("ksd,kd->ks", sx_other, source.normal(0, .5, (3, 4))) + source.normal(0, .13, sx.shape[:2])
        da = np.r_[defaults.choice(8, 20, p=warm), defaults.choice(8, 12, p=follow)]
        grid = evaluate.choice(8, 180, p=p)
        off_grid = x[grid] + evaluate.normal(0, .11, (len(grid), 4))
        return cls(ip, np.stack((sx, np.broadcast_to(sy[..., None], sx.shape)), axis=-1),
                   np.stack((sx_other, np.broadcast_to(sy_other[..., None], sx.shape)), axis=-1),
                   decision @ q, theta @ q, requests, da, potential.normal(size=(32, 8)) * np.sqrt(calibration),
                   potential.integers(0, 8, 32), off_grid, grid,
                   {"angle": float(angle), "menu_rank": int(np.linalg.matrix_rank(x)),
                    "direction_support": float(np.linalg.norm(x @ (decision @ q))),
                    "initial_decision_use": float((x @ (decision @ q)) ** 2 @ p),
                    "true_noise": calibration.tolist(), "true_use": p.tolist(),
                    "scramble_seed": int(potential.integers(2 ** 24))})

    def source_centres(self, kind):
        bank = self.unrelated if kind == "unrelated" else self.all_sources
        sx, sy = bank[..., 0], bank[..., 0, 1]
        gram = sx.swapaxes(1, 2) @ sx
        parents = np.linalg.solve(gram + .12 * np.eye(sx.shape[-1]), (sx.swapaxes(1, 2) @ sy[..., None]))[..., 0]
        if kind == "random":
            random = np.random.default_rng(self.tags["scramble_seed"]).normal(size=parents.shape)
            parents = np.linalg.norm(parents, axis=1)[:, None] * random / np.linalg.norm(random, axis=1)[:, None]
        if kind == "none":
            return parents[:0]
        if kind == "blocked":
            centered = parents - parents.mean(axis=0)
            parents = parents - (centered @ self.direction)[:, None] * self.direction
        return parents

    def act(self, t, a, theta=None):
        return float(self.ip.features[a] @ (self.theta if theta is None else theta) + self.shocks[t, a])

    def risks(self, estimates, theta=None):
        err = estimates - (self.theta if theta is None else theta)
        return np.mean((err @ self.ip.features[self.future].T) ** 2, axis=-1)


def action_for(learner, w, policy, t, default):
    if policy == "random":
        return int(w.random_actions[t])
    if policy == "uniform":
        return int((w.random_actions[0] + t - 16) % len(w.ip.use))
    return int(np.argmax(learner.scores(policy)))


def run_arm(w, policy, final, knowledge="real", yoke=None):
    start = process_time_ns()
    parents = w.source_centres(knowledge)
    real = w.source_centres("real")
    model_parents = real if final != "direct" else real[:0]
    q_model = Learner(w.ip, parents)
    d_model = Learner(w.ip, model_parents)
    source_cpu = process_time_ns() - start
    cpu, env_cpu, eval_cpu = 0, 0, 0
    rows, curve = [], []
    plan, deployed, asks, spend = None, None, 0, 0.
    checkpoint = None
    session = {"rows": rows}
    for t, default in enumerate(w.defaults[:26]):
        a, ask, advantages = int(default), False, None
        start = process_time_ns()
        if t == 20:
            deployed = d_model.pick(final)
            estimated_risk = float(d_model.decisions()[deployed])
        eligible = (4 <= t < 20 and asks < 4) if policy == "selective" else 16 <= t < 20
        if yoke is not None:
            a, ask = yoke[t]["action"], yoke[t]["ask"]
        elif eligible and policy != "passive":
            effective_policy = "dki" if policy in ("selective", "plan") else policy
            if policy == "selective":
                scores = q_model.scores("dki")
                advantages = scores - scores[default] - w.ip.cost
                choice = int(np.argmax(advantages))
                if advantages[choice] > 0 and choice != default:
                    a, ask = choice, True
            else:
                choice = action_for(q_model, w, effective_policy, t, default)
                if policy == "plan":
                    plan = choice if plan is None else plan
                    choice = plan
                a, ask = choice, True
        cpu += process_time_ns() - start
        start = process_time_ns()
        y = w.act(t, a)
        env_cpu += process_time_ns() - start
        if yoke is not None:
            assert y.hex() == yoke[t]["y"].hex()
        start = process_time_ns()
        prediction, sensor_variance, _ = d_model.predictive(a)
        q_model.observe(a, y)
        d_model.observe(a, y)
        if ask:
            asks += 1
            spend += w.ip.cost[a]
        chosen = deployed if deployed is not None else d_model.pick(final)
        cpu += process_time_ns() - start
        if t == 15:
            checkpoint = {"question": q_model.state(), "deployment": d_model.state(), "asked": asks, "spent": float(spend),
                          "plan": plan, "model": None, "policy": policy, "selector": final, "knowledge": knowledge}
        start = process_time_ns()
        curve.append([t + 1, float(w.risks(d_model.mean[chosen])), cpu, float(spend)])
        eval_cpu += process_time_ns() - start
        rows.append({"action": int(a), "default": int(default), "ask": bool(ask), "y": y,
                     "prediction": prediction.tolist(), "variance": sensor_variance.tolist(),
                     "net_value": None if advantages is None else advantages.tolist()})
    start = process_time_ns()
    terminal = w.risks(d_model.mean)
    # Compare the committed model to the direct model on exactly the same acquisition.
    risk = float(terminal[deployed])
    cost_avoidance = float(sum(w.ip.cost[r["action"]] for r in rows if r["ask"]))
    session.update(risk=risk, offgrid=float(np.mean((w.off_grid @ (d_model.mean[deployed] - w.theta)) ** 2)),
                   regret=risk - float(np.min(terminal)), harm=risk - float(terminal[-1]),
                   chosen=deployed, estimated_risk=estimated_risk, asks=asks, spend=cost_avoidance,
                   curve=curve, cpu=cpu, source_cpu=source_cpu, env_cpu=env_cpu,
                   checkpoint=checkpoint, final_state=d_model.state(), query_state=q_model.state())
    session["eval_cpu"] = eval_cpu + process_time_ns() - start
    return session


ARMS = {
    "passive": ("passive", "decision"), "random": ("random", "decision"),
    "uniform": ("uniform", "decision"), "least": ("least", "decision"),
    "disagree": ("disagree", "decision"), "edi_probe": ("edi", "probe"),
    "edi_likelihood": ("edi", "likelihood"), "edi_decision": ("edi", "decision"),
    "probe_value": ("probe_value", "probe"),
    "info": ("info", "decision"), "info_probe": ("info", "probe"),
    "info_likelihood": ("info", "likelihood"), "info_direct": ("info", "direct"),
    "dki": ("dki", "decision"), "dki_probe": ("dki", "probe"), "dki_likelihood": ("dki", "likelihood"),
    "dki_direct": ("dki", "direct"), "plan": ("plan", "decision"),
    "selective": ("selective", "decision"), "unrelated": ("dki", "decision", "unrelated"),
    "random_knowledge": ("dki", "decision", "random"), "blocked": ("dki", "decision", "blocked"),
    "restored": ("dki", "decision", "restored"),
}


def battery(root):
    result = {}
    for name in WORLDS:
        w = World.make(root, name)
        arms = {arm: run_arm(w, *params) for arm, params in ARMS.items()}
        arms["dki_yoked_direct"] = run_arm(w, "dki", "direct", yoke=arms["dki"]["rows"])
        arms["info_yoked_direct"] = run_arm(w, "info", "direct", yoke=arms["info"]["rows"])
        assert arms["dki"]["rows"] == arms["restored"]["rows"]
        for stem in ("dki", "info"):
            assert arms[stem + "_direct"]["risk"] == arms[stem + "_yoked_direct"]["risk"]
        result[name] = {"arms": arms, "design": w.tags, "observed_use": w.recent_use.tolist(),
                        "source": w.all_sources[..., 0].tolist(),
                        "source_y": w.all_sources[..., 0, 1].tolist(),
                        "unrelated_source": w.unrelated[..., 0].tolist(), "unrelated_y": w.unrelated[..., 0, 1].tolist(),
                        "interface": {"features": w.ip.features.tolist(), "noise": w.ip.noise.tolist(),
                                      "cost": w.ip.cost.tolist(), "use": w.ip.use.tolist()}}
    return result


def stop_arm(w, name, rule, restore=False):
    ip = w.ip
    if name == "cost":
        ip = Interface(ip.features, ip.noise, ip.cost * 4, ip.use)
    tick = process_time_ns()
    learner = Learner(ip, w.source_centres("real"), horizon=0)
    cpu = process_time_ns() - tick
    env_cpu, eval_cpu, cost = 0, 0, 0.
    stopped, recent, rows, checks, snapshot = None, [], [], [], None
    before = w.theta
    after = before + .65 * w.direction if name == "change" else before
    for t, default in enumerate(w.defaults[:28]):
        theta = before if t < 13 else after
        tick = process_time_ns()
        a = action_for(learner, w, "info", t, default) if t >= 8 else int(default)
        model = learner.pick("decision")
        mu, var, _ = learner.predictive(a)
        cpu += process_time_ns() - tick
        tick = process_time_ns()
        y = w.act(t, a, theta)
        env_cpu += process_time_ns() - tick
        tick = process_time_ns()
        recent.append((y - mu[model]) ** 2 / var[model])
        learner.observe(a, y)
        cost += ip.cost[a]
        model = learner.pick("decision")
        loss = learner.decisions()[model]
        uncertainty = float(np.trace(ip.gram @ learner.cov[model]))
        cv = float(np.mean(recent[-8:]))
        value = float(learner.scores("dki").max()) if t >= 15 and rule == "decision" else None
        if t >= 15 and cv <= 2:
            if rule == "variance" and uncertainty <= .010:
                stopped = t + 1
            if rule == "decision" and loss <= .020 and value <= max(.0018, float(ip.cost[a]) * .2):
                stopped = t + 1
        cpu += process_time_ns() - tick
        tick = process_time_ns()
        risk = float(w.risks(learner.mean[model], theta))
        eval_cpu += process_time_ns() - tick
        rows.append([a, y])
        checks.append([float(loss), uncertainty, cv, value, risk, model])
        if t == 11:
            snapshot = {"model": learner.state(), "row": t + 1, "recent": recent[:], "cost": float(cost),
                        "rule": rule, "stopped": None}
            if restore:
                learner = Learner.restore(ip, snapshot["model"])
                recent = snapshot["recent"][:]
                cost = snapshot["cost"]
                assert learner.state() == snapshot["model"]
        if stopped is not None:
            break
    return {"stopped": stopped, "n": len(rows), "met": stopped is not None and risk <= .020,
            "cost": float(cost), "risk": risk, "deployed": model, "frozen": learner.mean[model].tolist(),
            "rows": rows, "checks": checks, "checkpoint": snapshot, "cpu": cpu, "env_cpu": env_cpu, "eval_cpu": eval_cpu}


def operations(root, verify_resume):
    result = {}
    for name in OPERATING:
        w = World.make(root, name if name in ("wrong", "alias") else "separate")
        variance = stop_arm(w, name, "variance")
        decision = stop_arm(w, name, "decision")
        n = min(variance["n"], decision["n"])
        assert variance["rows"][:n] == decision["rows"][:n]
        if verify_resume:
            replay = stop_arm(w, name, "decision", restore=True)
            for key in ("rows", "checks", "deployed", "frozen", "met"):
                assert decision[key] == replay[key]
        result[name] = {"variance": variance, "decision": decision, "resume_verified": verify_resume}
    return result
