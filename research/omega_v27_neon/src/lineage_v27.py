"""Fixed-state intervention on naturally born immutable revisions."""
import torch

from omega_v26_krc_core import compute_ridge_relevance_r2


@torch.no_grad()
def lineage_effects(model, batch):
    if not model.certified_archive:
        return []
    obs, act = batch["obs"], batch["act"]
    out = model.forward_sequence(obs, act)
    trace = out["x_trace"]
    full = model.counterfactual_dag(trace)
    target = obs[:, 1:]
    rows = []
    for key, rev in model.certified_archive.items():
        parents = tuple(rev.parent_revs)
        ancestors = set()
        frontier = list(parents)
        while frontier:
            for ancestor in model.certified_archive[frontier.pop()].parent_revs:
                if ancestor not in ancestors:
                    frontier.append(ancestor)
                    ancestors.add(ancestor)
        root_context = sum(
            (value for i, value in out["rev_deltas"].items()
             if (model.revisions[i].concept_id, model.revisions[i].rev_num) != key),
            torch.zeros_like(target),
        )

        def score(operator):
            ctx, _, delta = operator
            mean = model.mean_with_knowledge(out, root_context + ctx * delta, True)
            return float(model.gaussian_nll_per_step(mean, out["logvar"], target).mean())

        def score_without():
            n_active = len(out["rev_deltas"])
            focal_active = any((model.revisions[i].concept_id, model.revisions[i].rev_num) == key for i in out["rev_deltas"])
            mean = model.mean_with_knowledge(out, root_context, n_active > int(focal_active))
            return float(model.gaussian_nll_per_step(mean, out["logvar"], target).mean())

        natural = score(full[key])
        edge_blocked = model.counterfactual_dag(trace, blocked_edges={(key, p) for p in parents})
        direct_removed = model.counterfactual_dag(trace, excluded=set(parents))
        ancestor_removed = model.counterfactual_dag(trace, excluded=ancestors)
        pool = set(full).difference({key}, parents, ancestors)
        # Require disjoint keys, same depth per slot, and no dependence on the focal child.
        def depends_on_focal(candidate):
            return any(p == key or depends_on_focal(p) for p in model.certified_archive[candidate].parent_revs)

        replacements = []
        for parent in parents:
            peers = [p for p in sorted(pool) if model.certified_archive[p].dag_depth ==
                     model.certified_archive[parent].dag_depth and not depends_on_focal(p)]
            if peers:
                candidate = peers[0]
                replacements.append(candidate)
                pool.remove(candidate)
        alt = None
        if parents and len(replacements) == len(parents):
            bus = model._assemble_parent_bus(trace, replacements, full)
            alt = score(rev.forward_rev(trace, bus)) - natural
        rows.append({
            "key": key, "depth": rev.dag_depth, "parents": parents, "ancestors_including_overlapping_direct": sorted(ancestors),
            "focal_nll": natural, "child_removed_nats": score_without() - natural,
            "direct_removed_nats": score(direct_removed[key]) - natural,
            "ancestor_removed_nats": score(ancestor_removed[key]) - natural,
            "direct_call_blocked_nats": score(edge_blocked[key]) - natural,
            "restored_delta_nats": score(model.counterfactual_dag(trace)[key]) - natural,
            "disjoint_same_depth_keys": replacements, "alternative_nats": alt,
            "alternative_relevance": [compute_ridge_relevance_r2(full[p][0] * full[p][2], target - out["mu_base_only"])
                                      for p in replacements],
        })
    return rows
