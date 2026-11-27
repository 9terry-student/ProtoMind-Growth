"""Limited v2.6 audit on the four registered legacy DEV roots."""
import copy

import torch

from omega_v26_krc_core import (
    FunctionalRevision, OmegaV26KRCModel, compute_non_copy_novelty, compute_ridge_relevance_r2, make_arm_config,
)
from envs_v26_krc import trajectory_sha256
from krc_interventions_v26 import run_child_creation_causal_test, run_krc_probe_intervention
from world_v27 import K1, K1_MATCHED, K1_UNSEEN, collect


def raw_relevance(model, keys, trace, cache, target):
    return {
        str(key): compute_ridge_relevance_r2(torch.cat((cache[key][0] * cache[key][1], cache[key][0] * cache[key][2]), dim=-1), target)
        for key in keys
    }


def train_crossed(model, initial_child, keys, train, valid, ood, *, epochs=8, alternatives=(),
                  alternative_label="disjoint_matched"):
    """All learners get the same target, initial weights and common evaluation conditions."""
    def prepare(batch):
        with torch.no_grad():
            out = model.forward_sequence(batch["obs"], batch["act"])
            x = out["x_trace"]
            target = batch["obs"][:, 1:]
            archive = model.eval_archived_dag(x)
            real = model._assemble_parent_bus(x, keys, archive)
            return x, out["mu"], out["logvar"], target, real, archive

    training = [prepare(batch) for batch in train]
    validation = prepare(valid)
    external = prepare(ood)
    modes = ["real", "blocked", "sham", "misaligned"]
    if alternatives:
        modes.append(alternative_label)

    def evaluation_buses(data):
        buses = {"real": data[4], "blocked": None}
        if alternatives:
            buses[alternative_label] = model._assemble_parent_bus(data[0], alternatives, data[-1])
        return buses

    def score(child, data, bus):
        x, base, lv, target, _, _ = data
        context, _, effect = child.forward_rev(x, bus)
        return model.gaussian_nll_per_step(base + context * effect, lv, target).mean()

    base_score = float(model.gaussian_nll_per_step(validation[1], validation[2], validation[3]).mean())
    tau = base_score - 0.15
    with torch.no_grad():
        initial_context, _, initial_effect = initial_child.forward_rev(validation[0], validation[4])
        child_initial_out = initial_context * initial_effect
    results = {}
    for mode in modes:
        child = copy.deepcopy(initial_child)
        child.requires_grad_(True)
        opt = torch.optim.Adam(child.parameters(), lr=8e-3)
        curves = {name: [] for name in evaluation_buses(validation)}
        for block in range(len(training) + 1):
            with torch.no_grad():
                for name, bus in evaluation_buses(validation).items():
                    curves[name].append(float(score(child, validation, bus)))
            if block == len(training):
                break
            data = training[block]
            bus = data[4]
            if mode == "blocked":
                bus = None
            elif mode == "sham":
                bus = model._assemble_parent_bus(data[0], keys, data[-1], override_mode="ConstNorm_Sham_Parents",
                                                 sham_seed=101 + block)
            elif mode == "misaligned" and bus is not None:
                generator = torch.Generator().manual_seed(model.root_seed * 101 + 37 * block)
                rows = bus.flatten(0, 1)
                bus = rows[torch.randperm(len(rows), generator=generator)].reshape_as(bus)
            elif mode == alternative_label:
                bus = model._assemble_parent_bus(data[0], alternatives, data[-1])
            for _ in range(epochs):
                opt.zero_grad()
                score(child, data, bus).backward()
                torch.nn.utils.clip_grad_norm_(child.parameters(), 3.0)
                opt.step()
        with torch.no_grad():
            x, base, lv, target, real_bus, archive = validation
            context, _, effect = child.forward_rev(x, real_bus)
            contribution = context * effect
            parent_outputs = [archive[k][0] * archive[k][2] for k in keys]
            end = {name: float(score(child, external, bus)) for name, bus in evaluation_buses(external).items()}
            hit = next((i for i, nll in enumerate(curves["real"][1:], 1) if nll <= tau), None)
            results[mode] = {
                "curves": curves, "ood": end, "tau_time": hit if hit is not None else len(training), "tau_censored": hit is None,
                "b0_to_b8_rms_delta_change": float((contribution - child_initial_out).square().mean().sqrt()),
                "noncopy": compute_non_copy_novelty(parent_outputs, contribution),
                "random_noncopy": compute_non_copy_novelty(parent_outputs, torch.randn(
                    contribution.shape, generator=torch.Generator().manual_seed(model.root_seed))),
            }
    return {"results": results, "tau": tau, "base_nll": base_score}


def run_audit(root, *, faithful=False):
    model = OmegaV26KRCModel(make_arm_config("KRC_Unified"), root_seed=root)
    for block in range(36):
        if faithful and block in (0, 12, 24):
            # The inherited probe changes the global PyTorch RNG used by later revision initialization.
            run_krc_probe_intervention(model, K1_MATCHED, root, n_probe_blocks=8)
        tr = collect(K1, root, 101, block)
        va = collect(K1, root, 151, block, n_episodes=3)
        model.train_lifetime_block(tr["obs"], tr["act"], va["obs"], va["act"])
    legacy = run_child_creation_causal_test(model, K1_MATCHED, K1_UNSEEN, root)
    keys = [tuple(k) for k in legacy["real_parents"]]
    old_alt = [tuple(k) for k in legacy["irrelevant_parents"]]
    train = [collect(K1_MATCHED, root, 701, i) for i in range(8)]
    valid = collect(K1_MATCHED, root, 751, 0)
    external = collect(K1_UNSEEN, root, 771, 0, mode="eval_c13_c24")
    model.probe_mode_active = True
    model.probe_anchor_keys = []
    with torch.no_grad():
        start = model.forward_sequence(train[0]["obs"], train[0]["act"], mediation_mode="Knowledge_Blocked")
        trace = start["x_trace"]
        cache = model.eval_archived_dag(trace)
        relevance = raw_relevance(model, list(cache), trace, cache, train[0]["obs"][:, 1:] - start["mu"])
    pool = set(cache).difference(keys)
    alternatives = []
    for key in keys:
        peers = [p for p in pool if model.certified_archive[p].dag_depth == model.certified_archive[key].dag_depth
                 and relevance[str(p)] < model.cfg.parent_select_r2_thresh]
        if not peers:
            alternatives = []
            break
        selected = min(peers, key=lambda p: (relevance[str(p)], p))
        alternatives.append(selected)
        pool.remove(selected)
    torch.manual_seed((root * 13331 + 42) % (2**31 - 1))
    child = FunctionalRevision(rank=model.cfg.rev_rank, ctx_hidden=model.cfg.ctx_hidden)
    crossed = train_crossed(model, child, keys, train, valid, external, alternatives=alternatives)
    return {"legacy_f2": legacy, "faithful_legacy_probe_schedule": faithful,
            "legacy_overlap": sorted(set(keys).intersection(old_alt)),
            "legacy_count_matched": len(old_alt) == len(keys), "low_relevance_same_depth": alternatives,
            "conditional_eligible": bool(keys), "seed_relevance": relevance, "crossed": crossed,
            "trajectory_sha256": trajectory_sha256(train + [valid, external]), "natural_events": model.event_log}
