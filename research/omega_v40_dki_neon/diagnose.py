"""Read-only DEV diagnostics. Evaluator-only counterfactuals never return to a Core."""
import argparse
import json
from pathlib import Path

from runner import read_root, write_json_new, digest, kst
import core
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp

from core import Interface, Learner
from linear import World
from dynamic import ACTIONS, DynamicWorld, fit, representation
from novel import WORLDS, effect, interaction_space, expanded_fit, fit_feature


def sampling_loss(learner, a, y):
    means, var, cross = learner.predictive(a)
    err = y[:, None] - means
    logp = learner.log_weight - .5 * (np.log(var) + err ** 2 / var)
    logp -= logsumexp(logp, axis=1, keepdims=True)
    cov = learner.cov - cross[:, :, None] * cross[:, None, :] / var[:, None, None]
    mean = learner.mean + err[..., None] * (cross / var[:, None])
    risk = np.einsum("sij,sj->si", learner.loss_matrices(mean, cov), np.exp(logp))
    return risk, cov, mean


def reference(learner, world, a):
    xq, wq = hermgauss(51)
    xq, wq = np.sqrt(2) * xq, wq / np.sqrt(np.pi)
    mu, var, _ = learner.predictive(a)
    y = (mu[:, None] + np.sqrt(var[:, None]) * xq).ravel()
    integration = (learner.weights[:, None] * wq).ravel()
    risks, _, _ = sampling_loss(learner, a, y)
    current = learner.decisions()
    i = int(np.argmin(current))
    fixed = current[i] - integration @ risks[:, i]
    switching = integration @ (risks[:, i] - risks.min(axis=1))
    switch_p = integration @ (np.argmin(risks, axis=1) != i)
    # The evaluator conditions on the true law, uses the registered future soft
    # design, and evaluates every accessible action at the same true law.
    actual_y = world.ip.features[a] @ world.theta + np.sqrt(world.tags["true_noise"][a]) * xq
    irisk, cov, mean = sampling_loss(learner, a, actual_y)
    g = world.ip.features.T @ (np.asarray(world.tags["true_use"])[:, None] * world.ip.features)
    f = learner.horizon * world.ip.features.T @ ((world.ip.use / world.ip.noise)[:, None] * world.ip.features)
    att = np.linalg.inv(np.eye(len(g)) + cov @ f)
    gain = att @ cov
    err = np.einsum("kij,skj->ski", att, mean - world.theta)
    e = np.einsum("ski,ij,skj->sk", err, g, err)
    e += np.einsum("ij,kji->k", g, gain @ f @ gain.swapaxes(-1, -2))
    chosen = irisk.argmin(axis=1)
    return [float(v) for v in (fixed, switching, switch_p, wq @ e[np.arange(len(wq)), chosen], wq @ e.min(axis=1))]


def linear_readback(raw, world_name):
    l = raw["linear"][world_name]
    world = World.make(raw["root"], world_name)
    interface = Interface(**{key: np.array(value) for key, value in l["interface"].items()})
    model = Learner.restore(interface, l["arms"]["dki"]["checkpoint"]["question"])
    score = model.scores("dki")
    info = model.scores("info")
    risk = np.array([reference(model, world, a) for a in range(len(score))])
    return {"dki_score": score.tolist(), "info_score": info.tolist(), "reference": risk.tolist(),
            "dki_action": int(score.argmax()), "info_action": int(info.argmax()),
            "reference_action": int((risk[:, 0] + risk[:, 1]).argmax()),
            "cheap_action": int(risk[:, 0].argmax()), "realized_oracle_action": int(risk[:, 3].argmin()),
            "oracle_reference_gain": float(risk[score.argmax(), 3] - risk[:, 3].min()),
            "quadrature_max_error": float(np.max(abs(score - risk[:, 0] - risk[:, 1])))}


def novelty_readback(raw, kind):
    n = raw["novelty"][kind]
    root = raw["root"]
    world = DynamicWorld.make(root, "delayed")
    random = np.random.default_rng(np.random.SeedSequence([root, WORLDS.index(kind), 404]).spawn(3)[0])
    true = world.base[ACTIONS:] + effect(world, random, kind)
    indices = np.array([r["pair"] for r in n["rows"]])
    ys = np.array([r["y"] for r in n["rows"]])
    validation_n = 2 * len(n["partitions"]["validation"])
    fit_idx, fit_y = indices[:-validation_n], ys[:-validation_n]
    base = representation(world, "learned")[ACTIONS:]
    retain = base @ fit(base, fit_idx, fit_y)
    proposed = np.array(n["features"]["counterexample"])
    added = expanded_fit(base, proposed, fit_idx, fit_y)
    fit_err = fit_y - base[fit_idx] @ fit(base, n["partitions"]["anchor"], ys[:len(n["partitions"]["anchor"])])
    sentinel = np.isin(fit_idx, n["partitions"]["sentinel"])
    discovery = np.flatnonzero(np.isin(fit_idx, n["partitions"]["discovery"]))
    replacement = np.resize(discovery, len(fit_idx))
    replacement[~sentinel] = np.flatnonzero(~sentinel)
    scrub, _ = fit_feature(interaction_space(world), fit_idx[replacement], fit_err[replacement])
    held = n["heldout"]
    gains = (retain[indices[-validation_n:]] - ys[-validation_n:]) ** 2 - (added[indices[-validation_n:]] - ys[-validation_n:]) ** 2
    accepted = n["trigger"] and float(np.mean(gains)) > .012
    candidate = expanded_fit(base, proposed, indices, ys) if accepted else base @ fit(base, indices, ys)
    counterfactual = expanded_fit(base, scrub, indices, ys)
    return {"equal_fit_validation_gain": float(gains.mean()), "accepted": accepted,
            "counterexample_test_mse": float(np.mean((candidate[held] - true[held]) ** 2)),
            "equal_count_scrub_test_mse": float(np.mean((counterfactual[held] - true[held]) ** 2))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    pk = json.loads((args.run / "PROVENANCE.json").read_text(encoding="utf8"))
    assert pk["stage"] == "rep" and not pk["witness_only"]
    rows = {}
    for file in sorted(args.run.glob("root-*.json.gz")):
        raw = read_root(file)
        rows[raw["root"]] = {"linear": {c: linear_readback(raw, c) for c in ("aligned", "separate", "small", "equal", "alias", "info")},
                             "novelty": {c: novelty_readback(raw, c) for c in WORLDS}}
    worlds = {}
    for c in next(iter(rows.values()))["linear"]:
        cells = [r["linear"][c] for r in rows.values()]
        worlds[c] = {
            "q11_reference_agree": float(np.mean([r["dki_action"] == r["reference_action"] for r in cells])),
            "fixed_only_reference_agree": float(np.mean([r["cheap_action"] == r["reference_action"] for r in cells])),
            "dki_oracle_agree": float(np.mean([r["dki_action"] == r["realized_oracle_action"] for r in cells])),
            "dki_switching_mean": float(np.mean([r["reference"][r["dki_action"]][1] for r in cells])),
            "dki_fixed_mean": float(np.mean([r["reference"][r["dki_action"]][0] for r in cells])),
            "dki_switch_probability": float(np.mean([r["reference"][r["dki_action"]][2] for r in cells])),
            "oracle_reference_gain": float(np.mean([r["oracle_reference_gain"] for r in cells])),
            "mean_max_q11_error": float(np.mean([r["quadrature_max_error"] for r in cells])),
        }
    nsummary = {c: {key: float(np.mean([r["novelty"][c][key] for r in rows.values()]))
                    for key in next(iter(rows.values()))["novelty"][c]} for c in WORLDS}
    write_json_new(args.output, {"id": "dkiDecisionAudit001", "at": kst(), "read_only_rep_roots": len(rows),
                   "source": {"diagnose.py": digest(Path(__file__)), "core.py": digest(Path(core.__file__)),
                              "provenance": digest(args.run / "PROVENANCE.json")},
                   "summary": worlds, "novelty_summary": nsummary, "rows": rows})


if __name__ == "__main__":
    main()
