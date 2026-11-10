"""Researcher-side read-only contrasts and preregistered functional trials."""
from dataclasses import replace

import numpy as np
import torch

from track_b_origin.concepts import Intervention, Registry
from track_b_origin.environment import ACTIONS, OBS
from track_b_origin.representation import initial, key
from track_b_origin.world_model import WorldModel

from .lifecycle import snapshot_key
from .worlds import world


def frozen(model):
    return {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}


def evaluator(weights, device):
    # Evaluation must not advance the experiment RNG when allocating a network.
    with torch.random.fork_rng(devices=[]):
        model = WorldModel(device)
    model.net.load_state_dict(weights)
    return model


def diagnostic(model, birth_model, cell, original, birth_cells, current, refit, data, variant):
    x, a, y = data.arrays()
    bank = Registry()
    keys = key(x)
    same = cell.score(keys, a) > 0
    old_base = birth_model.predict(x, a)[0]
    live_base = model.predict(x, a)[0]
    error = lambda p: ((p-y)**2).mean(axis=1)
    old_map = {c.identity: c for c in birth_cells}
    live_map = {c.identity: c for c in current}
    _, birth_winners, _, _ = bank.route(x, a, old_base, cells=birth_cells)
    _, live_winners, _, _ = bank.route(x, a, live_base, cells=current)
    rows = {}
    predictions = {}
    # Freeze actual router winner and score at the corresponding epoch, then
    # intervene on the focal cell's coefficients using a common current peer set.
    for backbone, base in (("birth", old_base), ("live", live_base)):
        for state, target in (("original", original), ("live", cell), ("refit", refit), ("removed", None)):
            for route, membership, winners in (("birth", old_map, birth_winners), ("live", live_map, live_winners)):
                output = base.copy()
                for identity, geometry in membership.items():
                    take = winners == identity
                    c = target if identity == cell.identity else live_map.get(identity)
                    if c is not None and take.any():
                        score = geometry.score(keys[take], a[take])
                        output[take] += c.correction(keys[take], score).astype(output.dtype)
                label = f"{backbone}/{state}/{route}"
                rows[label] = error(output)
                predictions[label] = output
    live_pred, winners, _, _ = bank.route(x, a, live_base, cells=current)
    alternate, alternatives, _, _ = bank.route(x, a, live_base, cells=current,
                                               intervention=Intervention("ablate", cell.identity))
    forced = bank.route(x, a, live_base, cells=current, intervention=Intervention("force", cell.identity))[0]
    narrower = [replace(c, radius=c.radius*.8) if c is cell else c for c in current]
    narrow = bank.route(x, a, live_base, cells=narrower)[0]
    lost = same & (winners != cell.identity)
    routed = winners == cell.identity
    rows.update(natural=error(live_pred), alternative=error(alternate), forced=error(forced), narrow=error(narrow))
    def mean(values, mask):
        return float(values[mask].mean()) if mask.any() else None
    scores = {name: dict(mse=float(values.mean()), inside=mean(values, same),
                         outside=mean(values, ~same), routed=mean(values, routed),
                         overlap_lost=mean(values, lost)) for name, values in rows.items()}
    return dict(variant=variant, cell=snapshot_key(cell), original=snapshot_key(original), ids=data.ids,
                n_inside=int(same.sum()), n_routed=int(routed.sum()), n_overlap_lost=int(lost.sum()),
                birth_residual=y-old_base, live_residual=y-live_base, errors=rows, metrics=scores,
                routes=np.stack((birth_winners, winners, alternatives), axis=-1),
                predicted_delta=predictions["live/live/live"]-live_base)


def preregister(cells, fit, model, bank):
    x, a, y = fit.arrays()
    keys = key(x)
    base = model.predict(x, a)[0]
    out = []
    for cell in cells:
        own = np.array([i for i, identity in enumerate(fit.ids) if identity in cell.evidence], dtype=int)
        if len(own) == 0:
            continue
        others = [c for c in cells if c.identity != cell.identity]
        p, winners, _, _ = bank.route(x, a, base, cells=cells)
        q = bank.route(x, a, base, cells=others)[0]
        out.append(dict(cell=cell.description(), fit_ids=[fit.ids[i] for i in own],
                        overlap=[dict(cell=snapshot_key(c), rows=int(np.sum(
                            (c.score(keys[own], a[own])>0) & (cell.score(keys[own], a[own])>0))))
                                 for c in others],
                        fitted_action_delta=np.mean(y[own]-x[own, :OBS], axis=0),
                        fit_prediction_delta=np.mean((p-q)[own], axis=0),
                        fit_routed=int(np.sum(winners[own] == cell.identity))))
    return out


def manual_predict(history, base, cells):
    keys = key(np.repeat(history[None], ACTIONS, axis=0))
    prediction = base.copy()
    for a in range(ACTIONS):
        scores = [max(0., 1.-float(np.linalg.norm(keys[a]-c.center))/c.radius) if c.action == a else 0.
                  for c in cells]
        if scores and max(scores)>0:
            i = int(np.argmax(scores))
            c = cells[i]
            prediction[a] += (np.r_[1., keys[a]-c.center] @ c.coefficients *
                              min(1., 3*scores[i])).astype(base.dtype)
    return prediction


def functional(kind, variant, seed, model, cells, prereg, register, starts=48):
    bank = Registry()
    simulator = world(kind, seed, variant)
    rng = np.random.default_rng(seed+13)
    roles = {record["cell"]["cell_id"]: record for record in prereg}
    rows, branches = [], []
    for episode in range(starts):
        history = initial(simulator.reset())
        # Include both reset and visited states without conditioning on the tested cells.
        from track_b_origin.representation import advance
        for _ in range(episode % 8):
            action = int(rng.integers(ACTIONS))
            history = advance(history, action, simulator.step(action))
        x, a = np.repeat(history[None], ACTIONS, axis=0), np.arange(ACTIONS)
        base = model.predict(x, a)[0]
        live, winners, _, _ = bank.route(x, a, base, cells=cells)
        manual = manual_predict(history, base, cells)
        for cell in cells:
            if cell.identity not in roles:
                continue
            # Intervention on the model can change an action. Actual effect is
            # measured by independently branching the same environment state.
            reduced = [c for c in cells if c.identity != cell.identity]
            removed = bank.route(x, a, base, cells=reduced)[0]
            manual_removed = manual_predict(history, base, reduced)
            action = cell.action
            other = (action+1) % ACTIONS
            choose = lambda p: int(np.argmax(((p-history[:OBS])**2).mean(axis=1)))
            picked, ablated = choose(live), choose(removed)
            branches.append((simulator.clone(), action, other, picked, ablated, live[action], removed[action]))
            rows.append(dict(id=f"functional/{variant}/{episode}/{cell.identity}", cell=snapshot_key(cell),
                             history=history, variant=variant, routed=bool(winners[action]==cell.identity),
                             inside=bool(cell.score(key(x), a)[action]>0),
                             functional_pred=roles[cell.identity]["fitted_action_delta"],
                             predicted_action_contrast=manual[action]-manual[other],
                             actions=[picked, ablated], mechanical_max=float(
                                 np.max(np.abs((manual-manual_removed)-(live-removed)))),
                             predicted_behavior_delta=manual[picked]-manual_removed[ablated],
                             same_action_delta=live[action]-removed[action]))
    register(rows)
    for row, (sim, action, other, picked, ablated, live, removed) in zip(rows, branches, strict=True):
        same = sim.clone().step(action)
        alternative = sim.clone().step(other)
        before_y, after_y = sim.clone().step(picked), sim.clone().step(ablated)
        row.update(observed_action_delta=same-row["history"][:OBS], observed_action_contrast=same-alternative,
                   observed_behavior_delta=before_y-after_y, loss_live=float(np.mean((live-same)**2)),
                   loss_removed=float(np.mean((removed-same)**2)))
    return rows



def hypotheses(conditions):
    """Registered diagnostic contrasts. Multiple compatible findings may coexist."""
    def gain(rows, old, new, field="routed"):
        a, b = (rows["metrics"][name][field] for name in (old, new))
        return None if a is None or b is None else a-b

    result = []
    for rows in conditions:
        checks = {
            "BACKBONE_DRIFT": gain(rows, "live/original/live", "live/refit/live"),
            "SUPPORT_MISMATCH": gain(rows, "natural", "narrow"),
            "ROUTING_CONFLICT": gain(rows, "natural", "forced", "overlap_lost"),
            "REVISION_REGRESSION": gain(rows, "live/live/live", "live/original/live"),
            "ENVIRONMENT_SHIFT": None,
            "REDUNDANT_CONCEPT": gain(rows, "alternative", "natural"),
        }
        # Refit must repair a stale coefficient and the frozen old backbone must
        # improve its old coefficient's marginal value for a drift attribution.
        old_value = gain(rows, "birth/removed/live", "birth/original/live")
        new_value = gain(rows, "live/removed/live", "live/original/live")
        drift_interaction = None if old_value is None else old_value-new_value
        alt = rows["routes"][:,2]
        routed = rows["routes"][:,1] == rows["cell"][0]
        other = int(np.sum(routed & (alt>=0)))
        eligible = rows["n_routed"] >= 4
        evidence = []
        for name, difference in checks.items():
            supported = difference is not None and difference > .0001
            if name == "BACKBONE_DRIFT":
                supported &= drift_interaction is not None and drift_interaction > .0001
            if name == "ROUTING_CONFLICT":
                supported &= rows["n_overlap_lost"] >= 4
            if name == "REDUNDANT_CONCEPT":
                supported = other >= 4 and difference is not None and abs(difference) <= .0001
            if name != "ENVIRONMENT_SHIFT":
                evidence.append(dict(hypothesis=name, delta=difference, supports=bool(eligible and supported)))
        evidence.append(dict(hypothesis="INSUFFICIENT_EVIDENCE", supports=not eligible))
        result.append(dict(variant=rows["variant"], eligible=eligible, backbone_interaction=drift_interaction,
                           alternate_routed_rows=other, evidence=evidence))
    matched = (conditions[0]["routes"][:,1] == conditions[0]["cell"][0]) & (
               conditions[1]["routes"][:,1] == conditions[1]["cell"][0])
    shift = None
    if matched.sum() >= 4:
        benefit = [float((r["errors"]["alternative"]-r["errors"]["natural"])[matched].mean())
                   for r in conditions]
        shift = benefit[0]-benefit[1]
    for result_row in result:
        evidence = result_row["evidence"]
        evidence.append(dict(hypothesis="ENVIRONMENT_SHIFT", delta=shift, matched_rows=int(matched.sum()),
                             supports=shift is not None and abs(shift)>.0001))
        evidence.append(dict(hypothesis="UNRESOLVED", supports=not any(e["supports"] for e in evidence)))
    return result
