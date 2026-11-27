"""Common-evaluation losses and probe costs on independent DEV problem instances."""
import copy
import math
import time

import numpy as np
import torch

from core_v28 import _seed_int
from envs_v26_krc import trajectory_sha256
from world_v28 import K1, K1_MATCHED, SWITCH, action_pairs, experience

VARIANCE = 0.20
TAU = 0.82
PROBE_STEPS = 12


def difference_metrics(model, mean, logvar, target):
    squares = (target - mean).square()
    mse = float(squares.mean())
    var = float((target - target.mean(dim=(0, 1), keepdim=True)).square().mean())
    standard = (target - mean) * torch.exp(-0.5 * logvar)
    return {
        "nll": float(model.gaussian_nll_per_step(mean, logvar, target).mean()),
        "fixed_nll": (math.log(2 * math.pi * VARIANCE) + mse / VARIANCE) / 2,
        "mse": mse, "nmse": mse / max(var, 1e-10),
        "coverage90": float((standard.abs() <= 1.644854).float().mean()),
    }


@torch.no_grad()
def evaluate(model, data):
    out = model.forward_sequence(data["obs"], data["act"])
    return difference_metrics(model, out["mu"], out["logvar"], data["obs"][:, 1:])


@torch.no_grad()
def intervention_mse(model, paired):
    x, a, b, observed = paired
    obs = torch.cat((x, x), dim=1)
    mean_a = model.forward_sequence(obs, a)["mu"]
    mean_b = model.forward_sequence(obs, b)["mu"]
    return float((observed - (mean_b - mean_a)).square().mean())


@torch.no_grad()
def focal(model, key, data, mode):
    with model.evaluate_edge(key, mode):
        obs, act = data["obs"], data["act"]
        target = obs[:, 1:]
        out = model.forward_sequence(obs, act)
        active = model.revision_at(key, archived=False)
        others = [value for i, value in out["rev_deltas"].items()
                  if (model.revisions[i].concept_id, model.revisions[i].rev_num) != key]
        component = sum(others, torch.zeros_like(target))
        background = model.mean_with_knowledge(out, component, bool(others))
        if active is not None and active.status in ("SHADOW_HOLD", "PROVISIONAL", "CERTIFIED"):
            trace = out["x_trace"]
            cache = model.eval_archived_dag(trace)
            if active.status == "CERTIFIED":
                context, _, effect = cache[key]
            else:
                bus = model._assemble_parent_bus(trace, active.parent_revs, cache)
                context, _, effect = active.forward_rev(trace, bus)
            combined = model.mean_with_knowledge(out, component + context * effect, True)
        else:
            combined = background
        return {
            "status": active.status if active is not None else None,
            "focal": difference_metrics(model, combined, out["logvar"], target),
            "background": difference_metrics(model, background, out["logvar"], target),
            "native": difference_metrics(model, out["mu"], out["logvar"], target),
        }


def problems(family, root):
    result = []
    problem_family = K1_MATCHED if family == K1 else family
    for ident in range(2):
        # A new latent world per problem, with predeclared stream separation.
        instance = 160000 + 4 * (root - 93000) + ident
        context = (3 + ident) if family == SWITCH else None
        train = [experience(problem_family, instance, 801, block, context=context, mode="uniform")
                 for block in range(PROBE_STEPS)]
        valid = experience(problem_family, instance, 841, 0, episodes=8, context=context, mode="uniform")
        test = experience(problem_family, instance, 861, 0, episodes=8, context=context, mode="uniform")
        interventions = action_pairs(problem_family, instance, 881, context=context)
        result.append((ident, train, valid, test, interventions, trajectory_sha256(train + [valid, test])))
    return result


def adapt(model, problem, flat=False):
    ident, train, valid, test, paired, data_hash = problem
    probe = copy.deepcopy(model)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_seed_int("crg_probe", model.root_seed, ident))
        if probe.reparam_bank is not None:
            probe.reparam_bank.reset_bank_adapter()
            probe.probe_mode_active = True
            probe.probe_anchor_keys = sorted(probe.certified_archive)
    probe.replay_rng = np.random.default_rng(_seed_int("crg_probe_replay", model.root_seed, ident))
    probe.flat_probe = flat
    parameters = list(probe._base_parameters())
    if probe.reparam_bank is not None:
        parameters += list(probe.reparam_bank.parameters())
    optimizer = torch.optim.Adam(parameters, lr=probe.cfg.lr_probe)
    curve, cpu, proxy = [], 0.0, 0.0
    scored = []
    for block in range(PROBE_STEPS + 1):
        score = evaluate(probe, valid)
        scored.append(score["fixed_nll"])
        curve.append({"block": block, "test": evaluate(probe, test), "validation": score,
                      "training_cpu": cpu, "compute_proxy": proxy})
        if block == PROBE_STEPS:
            break
        obs, act = train[block]["obs"], train[block]["act"]
        started = time.process_time()
        for _ in range(probe.cfg.probe_epochs_per_block):
            optimizer.zero_grad()
            result = probe.forward_sequence(obs, act)
            loss = probe.gaussian_nll_per_step(result["mu"], result["logvar"], obs[:, 1:]).mean()
            replay = probe._sample_replay(2, obs.device)
            n_steps = act.shape[0] * act.shape[1]
            if replay is not None:
                ro, ra = replay
                rout = probe.forward_sequence(ro, ra)
                loss = loss + probe.cfg.replay_weight * probe.gaussian_nll_per_step(
                    rout["mu"], rout["logvar"], ro[:, 1:],
                ).mean()
                n_steps += ra.shape[0] * ra.shape[1]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 3.0)
            optimizer.step()
            proxy += probe._step_flops(is_backward=True) * n_steps
        cpu += time.process_time() - started
    hit = next((b for b in range(1, len(scored)) if scored[b - 1] <= TAU and scored[b] <= TAU), None)
    restricted = PROBE_STEPS if hit is None else hit
    return {
        "problem": ident, "data_sha256": data_hash, "curve": curve, "time": restricted, "censored": hit is None,
        "experience_cost": 128 * restricted, "cpu_time_cost": curve[restricted]["training_cpu"],
        "compute_cost_proxy": curve[restricted]["compute_proxy"], "intervention_mse": intervention_mse(probe, paired),
        "probe_parameter_count": sum(p.numel() for p in parameters),
    }
