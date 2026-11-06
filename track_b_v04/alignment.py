"""Unpaired action-conditioned moment alignment and held-out identity tests."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from track_b_origin.environment import ACTIONS, OBS
from track_b_origin.representation import HISTORY, key
from track_b_origin.world_model import WorldModel
from track_b_v03.lifecycle import Candidate, snapshot_key

from .decision import route, as_numpy
from .representations import fit_representation


@dataclass(frozen=True)
class Alignment:
    matrix: np.ndarray
    bias: np.ndarray

    def histories(self, x):
        result = x.copy()
        observed = result[:, :HISTORY*OBS].reshape(-1, HISTORY, OBS)
        known = np.ones(observed.shape[:2], dtype=bool)
        for step in range(1, HISTORY):
            known[:, step] = x[:, HISTORY*OBS+(step-1)*ACTIONS:HISTORY*OBS+step*ACTIONS].any(1)
        observed[known] = observed[known]@self.matrix+self.bias
        return result

    def outcomes(self, y):
        return np.linalg.solve(self.matrix.T, (y-self.bias).T).T


def moments(data):
    x, a, y = data.arrays()
    obs = x[:, :OBS].astype(np.float64)
    y = y.astype(np.float64)
    center = obs.mean(0)
    eig, vectors = np.linalg.eigh(np.cov(obs, rowvar=False)+1e-5*np.eye(OBS))
    root = (vectors*np.sqrt(eig))@vectors.T
    whiten = (vectors/np.sqrt(eig))@vectors.T
    prev = (obs-center)@whiten
    nxt = (y-center)@whiten
    delta = nxt-prev
    global_delta = delta.mean(0)
    signatures = []
    for action in range(ACTIONS):
        chosen = a==action
        if chosen.sum()<8:
            raise ValueError("Alignment requires eight observed examples per action")
        # First moments and action-specific changes in the local observations
        # measured along the common mean-effect directions.
        signatures.append(delta[chosen].mean(0)-global_delta)
    means = np.stack(signatures)
    for action in range(ACTIONS):
        chosen = a==action
        coordinates = prev[chosen]@means.T
        signatures.extend((coordinates.T@delta[chosen])/chosen.sum())
    return center, root, whiten, np.stack(signatures)


def learn(source, target):
    """No pairing, names, hidden state or environment transform enter this routine."""
    s_center, s_root, _, source_signature = moments(source)
    t_center, _, t_whiten, target_signature = moments(target)
    u, _, vh = np.linalg.svd(target_signature.T@source_signature)
    matrix = t_whiten@(u@vh)@s_root
    return Alignment(matrix, s_center-t_center@matrix)


def geometry(mapping, data):
    x, a, y = data.arrays()
    mapped = mapping.histories(x)[:, :OBS]
    delta = y@mapping.matrix+mapping.bias-mapped
    var = np.linalg.eigvalsh(np.cov(mapped, rowvar=False))
    prototypes = np.stack([delta[a==i].mean(0) for i in range(ACTIONS)])
    rank = int(np.linalg.matrix_rank(mapping.matrix))
    nondegenerate = rank==OBS and (var>1e-7).sum()==OBS and np.var(prototypes, axis=0).sum()>1e-6
    return dict(observation_rank=int((var>1e-7).sum()), covariance_eigenvalues=var,
                mapping_rank=rank, nondegenerate=bool(nondegenerate),
                inverse_error=float(np.max(np.abs(mapping.outcomes(mapped)-x[:, :OBS]))) if rank==OBS else None,
                action_separation=float(np.var(prototypes, axis=0).sum()),
                action_classification=float((np.argmin(np.square(
                    delta[:, None]-prototypes[None]).sum(2), axis=1)==a).mean()))


@torch.no_grad()
def prediction(model, mapping, cells, x, a, force=None):
    transformed = mapping.histories(x)
    inputs, actions = model.tensors(transformed, a)
    base = model.net(inputs, actions)[0]
    pred, ids, scores, delta = route(inputs, actions, base, cells)
    if force is not None:
        only, forced, _, _ = route(inputs, actions, base, (force,))
        pred = torch.where((forced>=0)[:, None], only, pred)
        ids = torch.where(forced>=0, forced, ids)
    return mapping.outcomes(as_numpy(pred)), as_numpy(ids), as_numpy(scores), as_numpy(delta)


def mse(y, p):
    return float(np.square(p-y).mean())


def identity_check(model, mapping, cells, data):
    x, a, y = data.arrays()
    base, *_ = prediction(model, mapping, (), x, a)
    records = []
    for cell in cells:
        corrected, routed, _, _ = prediction(model, mapping, (cell,), x, a)
        use = routed==cell.identity
        before = mse(y[use], base[use]) if use.any() else None
        after = mse(y[use], corrected[use]) if use.any() else None
        persistence = mse(y[use], x[use, :OBS]) if use.any() else None
        gain = None if before is None else before-after
        approve = bool(use.sum()>=8 and gain>.035*before and after<.85*persistence and
                       mse(y, corrected)<=1.015*mse(y, base))
        records.append(dict(cell=snapshot_key(cell), approve=approve, support=int(use.sum()),
                            before=before, after=after, gain=gain, persistence=persistence,
                            evidence=[data.ids[i] for i in np.flatnonzero(use)]))
    return records


def target_refits(model, mapping, cells, data, gate, basis):
    from track_b_origin.concepts import Discovery
    from track_b_v02.evidence import Evidence

    x, a, y = data.arrays()
    mapped = Evidence()
    hx, my = mapping.histories(x), y@mapping.matrix+mapping.bias
    for xi, ai, yi, identity in zip(hx, a, my, data.ids, strict=True):
        mapped.add(xi, ai, yi, identity)
    keys = key(hx)
    fitter = Discovery(gate)
    results = []
    for cell in cells:
        rows = np.flatnonzero(cell.score(keys, a)>0)
        if len(rows)<8:
            continue
        base = model.predict(hx[rows], a[rows])[0]
        child = fitter._fit(cell.identity, cell.revision+1, cell.action, cell.center, cell.radius,
                            keys[rows], my[rows]-base, [data.ids[i] for i in rows])
        candidate = Candidate("REVISE", (cell,), (child,))
        result = fit_representation(candidate, None, model, mapped,
                                    getattr(cell, "representation", "residual"), basis, gate)
        results.extend(result.children)
    return tuple(results)


def experiment(config, model, bank, source, basis, archive, preregister):
    from track_b_v03.experiment import train
    from .sensor_env import branches, collect_sensor, oracle_coefficients

    start = perf_counter()
    results = {}
    identity = Alignment(np.eye(OBS), np.zeros(OBS))
    for condition, kind in enumerate(("E4", "E4-Negative")):
        seed = config.environment_seed+700000+condition*10000
        data = {}
        for i, (role, episodes) in enumerate((("align", 24), ("revalidate", 8), ("final", 16))):
            tag = f"{config.name}/{kind}/{role}"
            data[role] = collect_sensor(kind, seed+i, tag, episodes)
            archive(tag, data[role], seed+i, role, 0)
        started = perf_counter()
        mapping = learn(source, data["align"])
        alignment_seconds = perf_counter()-started
        # The experiment is after the source run, so reseeding cannot affect its checkpoints.
        torch.manual_seed(config.model_seed+41)
        target = WorldModel(model.device)
        train(target, data["align"], config.model_seed+41, model.updates)
        cells = tuple(bank.live.values())
        rnd, _ = np.linalg.qr(np.random.default_rng(seed+11).normal(size=(OBS, OBS)))
        randomized = Alignment(rnd, data["align"].arrays()[0][:,:OBS].mean(0)@(-rnd)+
                               source.arrays()[0][:,:OBS].mean(0))
        shuffled = Alignment(mapping.matrix[:, ::-1].copy(), mapping.bias[::-1].copy())
        validations = identity_check(model, mapping, cells, data["revalidate"])
        approved = {r["cell"][0] for r in validations if r["approve"]}
        revised = target_refits(model, mapping, cells, data["align"], config.gate, basis)
        revised_reviews = identity_check(model, mapping, revised, data["revalidate"])
        revised_approved = {r["cell"][0] for r in revised_reviews if r["approve"]}
        methods = {
            "direct": (model, identity, cells), "scratch": (target, identity, ()),
            "learned": (model, mapping, cells), "random": (model, randomized, cells),
            "alignment_perturbed": (model, shuffled, cells),
            "revalidated": (model, mapping, tuple(c for c in cells if c.identity in approved)),
            "revised": (model, mapping, tuple(c for c in revised if c.identity in revised_approved)),
            "cells_blocked": (model, mapping, ()),
        }
        # The only use of the evaluator transform is in this separate arm.
        methods["Oracle Upper Bound"] = (model, Alignment(*oracle_coefficients()), cells)
        x, a, y = data["final"].arrays()
        r = dict(geometry=geometry(mapping, data["final"]), alignment_matrix=mapping.matrix,
                 alignment_bias=mapping.bias, alignment_parameters=mapping.matrix.size+mapping.bias.size,
                 alignment_seconds=alignment_seconds, source_alignment_ids=source.ids,
                 actions={k:len(v) for k,v in data.items()}, validations=validations,
                 revision_validations=revised_reviews,
                 revised=[c.description() for c in revised], modes={}, interventions={},
                 source_cells=[snapshot_key(c) for c in cells], total_scratch_updates=target.updates)
        # Register selected actions and predicted costs before scoring actual branch outcomes.
        stimuli = list(branches(kind, seed+9, 64))
        histories = np.repeat(np.stack([h for h, _, _ in stimuli]), ACTIONS, axis=0)
        actions = np.tile(np.arange(ACTIONS), len(stimuli))
        goals = np.stack([g for _, _, g in stimuli])
        truth = np.stack([obs for _, obs, _ in stimuli])
        plans = {}
        for mode, (predictor, transform, enabled) in methods.items():
            began = perf_counter()
            p, routed, _, _ = prediction(predictor, transform, enabled, x, a)
            branch, _, _, _ = prediction(predictor, transform, enabled, histories, actions)
            scores = np.square(branch.reshape(truth.shape)-goals[:, None]).mean(2)
            plans[mode] = dict(action=scores.argmin(1), scores=scores, predictions=branch.reshape(truth.shape))
            r["modes"][mode] = dict(mse=mse(y, p), routed=int((routed>=0).sum()),
                                    inference_seconds=perf_counter()-began)
        for cell in cells:
            if cell.identity not in approved:
                continue
            forced, route_ids, _, _ = prediction(model, mapping, cells, histories, actions, force=cell)
            blocked, _, _, _ = prediction(model, mapping, tuple(c for c in cells if c is not cell),
                                           histories, actions)
            for name, values in (("force", forced), ("block", blocked)):
                score = np.square(values.reshape(truth.shape)-goals[:, None]).mean(2)
                plans[f"{cell.identity}/{name}"] = dict(action=score.argmin(1), scores=score,
                                                        predictions=values.reshape(truth.shape))
            r["interventions"][str(cell.identity)] = dict(forced_rows=int((route_ids==cell.identity).sum()))
        preregister(kind, dict(seed=seed+9, histories=histories, goals=goals, plans=plans))
        for mode, plan in plans.items():
            choices = plan["action"]
            actual = truth[np.arange(len(stimuli)), choices]
            metrics = dict(action=choices, actual_goal_mse=mse(goals, actual),
                           action_changes_vs_learned=int((choices!=plans["learned"]["action"]).sum()),
                           predicted_effect_mse=mse(truth[:, 1:]-truth[:, :1],
                                                  plan["predictions"][:, 1:]-plan["predictions"][:, :1]))
            if mode in r["modes"]:
                r["modes"][mode].update(metrics)
            else:
                cell, intervention = mode.split("/")
                r["interventions"][cell][intervention] = metrics
        r["branch_outcomes"] = truth
        r["independent_identity_audit"] = identity_check(model, mapping, cells, data["final"])
        results[kind] = r
    return dict(conditions=results, seconds=perf_counter()-start)

