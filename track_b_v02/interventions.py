"""Read-only preregistration and intervention with separate prediction and execution paths."""
from dataclasses import replace

import numpy as np

from track_b_origin.concepts import Intervention
from track_b_origin.environment import ACTIONS, EPISODE, OBS
from track_b_origin.persistence import write_json
from track_b_origin.representation import key


def donor_for(cell, live):
    return min((other for other in live if other.identity != cell.identity),
               key=lambda other: (other.action != cell.action, np.linalg.norm(other.center-cell.center)),
               default=None)


def role_record(cell, fit):
    ids = set(cell.evidence)
    evidence = np.stack([x for x, i in zip(fit.x, fit.ids) if i in ids])
    k = key(evidence)
    center = k-cell.center
    # Deliberately compress the learned role to a constant untapered effect over its evidence.
    effect = np.column_stack((np.ones(len(k)), center)) @ cell.coefficients
    return dict(cell=cell.description(), numeric_min=k.min(axis=0), numeric_max=k.max(axis=0),
                mean_effect=effect.mean(axis=0), fit_rows=len(k))


def predict_effects(x, a, base, cells, roles, target, donor, operator):
    """Independent scalar route selection and analytic intervention, plus a compressed explanation."""
    k = key(x)
    target_cell = next(cell for cell in cells if cell.identity == target)
    distances = np.stack([np.sqrt(np.sum((k-cell.center)**2, axis=1)) for cell in cells], axis=1)
    margins = 1-distances / np.array([cell.radius for cell in cells])
    margins = np.where(a[:, None] == np.array([cell.action for cell in cells]), np.maximum(0., margins), 0.)
    target_index = next(j for j, cell in enumerate(cells) if cell.identity == target)
    predicted, compact, winner_ids = [], [], []
    for i, row in enumerate(margins):
        before = int(np.argmax(row))
        edited = row.copy()
        if operator == "remove":
            edited[target_index] = 0.
        winner = int(np.argmax(edited))
        winner_ids.append(cells[winner].identity if edited[winner] > 0 else -1)
        if before != target_index or row[before] <= 0:
            predicted.append(np.zeros(OBS))
            compact.append(np.zeros(OBS))
            continue
        old_taper = min(1., 3*row[before])
        old = np.r_[1., k[i]-target_cell.center] @ target_cell.coefficients * old_taper
        old_summary = roles[target]["mean_effect"]*old_taper
        if operator == "swap":
            new = np.r_[1., k[i]-target_cell.center] @ donor.coefficients * old_taper
            summary = roles[donor.identity]["mean_effect"]*old_taper
        elif edited[winner] > 0:
            fallback = cells[winner]
            taper = min(1., 3*edited[winner])
            new = np.r_[1., k[i]-fallback.center] @ fallback.coefficients * taper
            summary = roles[fallback.identity]["mean_effect"]*taper
        else:
            new = summary = np.zeros(OBS)
        # Match the observable quantization at the output interface.
        predicted.append((base[i]+new.astype(base.dtype))-(base[i]+old.astype(base.dtype)))
        compact.append(summary-old_summary)
    return np.stack(predicted), np.stack(compact), np.asarray(winner_ids)


def preregister(agent, data, fit, path):
    x, a = data.x, data.a
    base = agent.model.predict(x, a)[0]
    before, winners, scores, cells = agent.bank.route(x, a, base)
    roles = {cell.identity: role_record(cell, fit) for cell in cells}
    trials = []
    for j, cell in enumerate(cells):
        donor = donor_for(cell, cells)
        for operator in (("remove", "swap") if donor else ("remove",)):
            predicted, summary, route = predict_effects(x, a, base, cells, roles, cell.identity, donor, operator)
            trials.append(dict(target=cell.identity, revision=cell.revision, donor=donor.identity if donor else None,
                               operator=operator, delta=predicted, role_delta=summary, predicted_route=route,
                               natural_support=winners == cell.identity, score=scores[:, j]))
    manifest = dict(ids=data.ids, roles=roles, base=base, before=before, winners=winners, trials=trials)
    write_json(path, manifest)
    return manifest


def block_ci(values, seed):
    block = np.asarray(values).reshape(-1, EPISODE).mean(axis=1)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(block), size=(512, len(block)))
    return np.quantile(block[draws].mean(axis=1), [.025, .975])


def run_trials(agent, data, prereg, fit):
    x, a, y = data.arrays()
    before, base = prereg["before"], prereg["base"]
    cells = list(agent.bank.live.values())
    before_loss = ((before-y)**2).mean(axis=1)
    results = []
    for trial in prereg["trials"]:
        identity = trial["target"]
        cell = agent.bank.live[identity]
        donor = agent.bank.live.get(trial["donor"])
        if trial["operator"] == "remove":
            actual, routes, _, _ = agent.bank.route(x, a, base, intervention=Intervention("ablate", identity))
        else:
            replacement = replace(cell, coefficients=donor.coefficients)
            actual, routes, _, _ = agent.bank.route(x, a, base, cells=[
                replacement if c.identity == identity else c for c in cells])
        actual_delta = actual-before
        gain = before_loss-((actual-y)**2).mean(axis=1)
        supported = trial["natural_support"]
        fallback = supported & (routes >= 0)
        error = trial["delta"]-actual_delta
        summary_error = trial["role_delta"]-actual_delta

        def mean_on(values, mask):
            return float(values[mask].mean()) if mask.any() else None

        trial_result = dict(target=identity, revision=cell.revision, operator=trial["operator"],
                            donor=trial["donor"], actual_delta=actual_delta, routes=routes, mse_gain=float(gain.mean()),
                            gain_ci95=block_ci(gain, identity+11), supported_rows=int(supported.sum()),
                            affected_rows=int((np.max(np.abs(actual_delta), axis=1)>1e-7).sum()),
                            prediction_max_abs=float(np.max(np.abs(error))),
                            route_agreement=float(np.mean(trial["predicted_route"] == routes)),
                            role_rmse=(float(np.sqrt(np.mean(summary_error[supported]**2))) if supported.any() else None),
                            zero_delta_rmse=(float(np.sqrt(np.mean(actual_delta[supported]**2))) if supported.any() else None),
                            boundary_gain=mean_on(gain, supported & (trial["score"] < 1/3)),
                            core_gain=mean_on(gain, supported & (trial["score"] >= 1/3)),
                            fallback_gain=mean_on(gain, fallback), no_fallback_gain=mean_on(gain, supported & ~fallback),
                            counterexamples=[dict(id=data.ids[i], y=y[i], before=before[i], after=actual[i],
                                                  delta_mse=gain[i])
                                             for i in np.argsort(-gain)[:5] if gain[i] > 0])
        if trial["operator"] == "remove":
            retained = [c for c in cells if c.identity != identity]
            # Refit the same historical evidence on the current backbone and compare to the stored coefficients.
            from track_b_origin.concepts import Discovery, Gate

            indices = [i for i, row in enumerate(fit.ids) if row in set(cell.evidence)]
            fx, fa, fy = fit.batch(indices)
            fb = agent.model.predict(fx, fa)[0]
            residual = fy-agent.bank.route(fx, fa, fb, cells=retained)[0]
            refit = Discovery(Gate())._fit(identity, cell.revision, cell.action, cell.center, cell.radius,
                                           key(fx), residual, cell.evidence)
            refit_pred = agent.bank.route(x, a, base, cells=[*retained, refit])[0]
            trial_result["refit_mse"] = float(((refit_pred-y)**2).mean())
            trial_result["live_mse"] = float(before_loss.mean())
            trial_result["snapshot_mse"] = {
                revision: float(((agent.bank.route(x, a, base, cells=[
                    snapshot if c.identity == identity else c for c in cells])[0]-y)**2).mean())
                for (i, revision), snapshot in agent.bank.snapshots.items() if i == identity
            }
        results.append(trial_result)
    return results

def behavior_trials(config, agent, fit, variant, folder):
    from hashlib import sha256
    from track_b_origin.environment import World
    from track_b_origin.representation import advance, initial

    es = config.environment_seed+150_000+variant
    world = World(config.kind, es, variant)
    rng = np.random.default_rng(es+1000)
    cells = list(agent.bank.live.values())
    if not cells or agent.policy.name == "random":
        return dict(environment_steps=0, cases=[], prereg_sha256=None)
    roles = {cell.identity: role_record(cell, fit) for cell in cells}
    registers, branches = [], []
    actions = np.arange(ACTIONS)
    for _ in range(4):
        history = initial(world.reset())
        for _ in range(8):
            branch_index = len(branches)
            branches.append(world.clone())
            mean, _, _, base, winners, _, _ = agent.options(history)
            ordinary = int(agent.policy.scores(history, mean)[0].argmax())
            x = np.repeat(history[None], ACTIONS, axis=0)
            for target in sorted(set(winners.tolist())-{-1}):
                cell = agent.bank.live[target]
                donor = donor_for(cell, cells)
                for operator in (("remove", "swap") if donor else ("remove",)):
                    delta, _, _ = predict_effects(x, actions, base, cells, roles, target, donor, operator)
                    expected = mean+delta
                    intended = int(agent.policy.scores(history, expected)[0].argmax())
                    registers.append(dict(branch=branch_index, history=history, target=target,
                                          donor=donor.identity if donor else None, operator=operator,
                                          baseline_action=ordinary, predicted_action=intended,
                                          predicted_next_delta=expected[intended]-mean[ordinary]))
            action = int(rng.integers(ACTIONS))
            history = advance(history, action, world.step(action))
    path = folder/f"preregistered_behavior_{variant}.json"
    write_json(path, registers)
    digest = sha256(path.read_bytes()).hexdigest()
    results = {}
    cases = []
    for record in registers:
        t, target = record["branch"], record["target"]
        h = record["history"]
        x = np.repeat(h[None], ACTIONS, axis=0)
        if record["operator"] == "remove":
            edited = [c for c in cells if c.identity != target]
        else:
            donor = agent.bank.live[record["donor"]]
            edited = [replace(c, coefficients=donor.coefficients) if c.identity == target else c for c in cells]
        mean = agent.bank.route(x, actions, agent.model.predict(x, actions)[0], cells=edited)[0]
        actual = int(agent.policy.scores(h, mean)[0].argmax())
        original = record["baseline_action"]
        for a in {original, actual}:
            if (t, a) not in results:
                results[t, a] = branches[t].clone().step(a)
        observed_delta = results[t, actual]-results[t, original]
        cases.append(dict(branch=t, target=target, operator=record["operator"], baseline_action=original,
                          predicted_action=record["predicted_action"], actual_action=actual,
                          observed_delta=observed_delta, actual_observation=results[t, actual],
                          baseline_observation=results[t, original],
                          prediction_mse=float(np.mean((observed_delta-record["predicted_next_delta"])**2)),
                          zero_delta_mse=float(np.mean(observed_delta**2))))
    return dict(environment_steps=len(branches)+len(results), cases=cases, prereg_sha256=digest)
