"""Native-device gate evaluation and frozen replay of every fitted competitor."""
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from track_b_origin.environment import OBS
from track_b_v03.lifecycle import proposed, snapshot_key


def tensor(value, like):
    return torch.tensor(value, dtype=like.dtype, device=like.device)


def route(x, a, base, cells):
    keys = torch.cat((x[:, :OBS], .4*(x[:, :OBS]-x[:, OBS:2*OBS])), dim=1)
    cells = tuple(cells)
    if not cells:
        empty = x.new_empty((len(a), 0))
        return base, torch.full_like(a, -1), empty, torch.zeros_like(base)
    distances = [torch.linalg.vector_norm(keys-tensor(c.center, x), dim=1) for c in cells]
    scores = torch.stack([(1-distance/c.radius).clamp_min(0)*(a==c.action)
                          for c, distance in zip(cells, distances)], dim=1)
    # Max selects the first cell in publication order on exact ties, matching v0.3.
    top, indices = scores.max(dim=1)
    ids = torch.tensor([c.identity for c in cells], device=x.device)
    selected = torch.where(top>0, ids[indices], -1)
    result = base.clone()
    correction = torch.zeros_like(base)
    for i, c in enumerate(cells):
        mask = (indices == i) & (top > 0)
        features = torch.cat((x.new_ones((len(a), 1)), keys-tensor(c.center, x)), dim=1)
        value = features@tensor(c.coefficients, x)
        if getattr(c, "basis", None) is not None:
            value = value@tensor(c.basis.T, x)+tensor(c.offset, x)
        taper = (3*scores[:, i:i+1]).clamp_max(1.)
        if getattr(c, "reference", None) is not None:
            value = features@tensor(c.reference, x)+value
            delta = taper*(value-base)
        elif getattr(c, "representation", "") == "effect":
            delta = taper*(x[:, :OBS]+value-base)
        else:
            delta = taper*value
        correction = torch.where(mask[:, None], delta, correction)
    result += correction
    return result, selected, scores, correction


def gate_margins(stats, gate, candidate):
    near = stats["near"]
    retirement = candidate.operation == "RETIRE"
    margins = {"near_support": (near["support"], gate.min_local_rows, False, "rows")}
    if near["support"]:
        margins["local_gain"] = (near["local_gain"], gate.min_improvement*near["local_before"], True, "loss")
    if not retirement:
        margins["ablation_gain"] = (near["removed"]-near["after"], 0., True, "loss")
    for role, row in stats.items():
        margins[role+"_protection"] = (row["before"]*(1+gate.max_regression)-row["after"], 0., False, "loss")
    if candidate.operation == "SPLIT":
        margins["child_support"] = (min(near["child_support"].values()), 4, False, "rows")
    return {name: dict(value=value, threshold=threshold, distance=value-threshold, strict=strict, unit=unit)
            for name, (value, threshold, strict, unit) in margins.items()}


def verdict(margins, safety=0., abstain=False, perturb=0., blocked=False):
    adjusted = [(row["distance"]+(perturb if name=="local_gain" else 0.),
                 row["strict"], row["unit"]) for name, row in margins.items()]
    if blocked or any(value<0 for value, _, unit in adjusted if unit=="rows"):
        return "REJECT"
    if abstain and any(abs(value)<=safety for value, _, unit in adjusted if unit=="loss"):
        if all(value>=-safety for value, _, unit in adjusted if unit=="loss"):
            return "HOLD"
    return "REJECT" if any(value < (safety if unit=="loss" else 0.) or
                           (strict and value == (safety if unit=="loss" else 0.))
                           for value, strict, unit in adjusted) else "APPROVE"


def as_numpy(tensor_value):
    return tensor_value.detach().cpu().numpy()


@torch.no_grad()
def measure(net, splits, before, candidate, reserved=(), details=False, frames=None):
    ids = [i for data in splits.values() for i in data.ids]
    fit = {i for c in candidate.children for i in c.evidence}
    if len(ids)!=len(set(ids)) or (fit | set(reserved)).intersection(ids):
        raise ValueError("Hold roles must be independent of fitting, training and one another")
    after = proposed(before, candidate)
    parents = {c.identity for c in candidate.parents}
    children = {c.identity for c in candidate.children}
    ablated = [c for c in before if c.identity not in parents]
    reference = next(net.parameters())
    stats = {}
    intermediates = {}
    for role, data in splits.items():
        x, a, y = data.arrays()
        x, y = tensor(x, reference), tensor(y, reference)
        a = torch.as_tensor(a, device=x.device, dtype=torch.long)
        base, _, encoded = frames[role] if frames is not None else net(x, a)
        old, old_ids, old_scores, old_delta = route(x, a, base, before)
        new, new_ids, new_scores, new_delta = route(x, a, base, after)
        no_cell, _, _, _ = route(x, a, base, ablated)
        selected = new_ids if children else old_ids
        chosen = torch.zeros(len(a), dtype=torch.bool, device=a.device)
        for identity in children or parents:
            chosen |= selected==identity
        first, second, removed = ((prediction-y).square().mean(1) for prediction in (old, new, no_cell))
        margin = None
        if len(after)>1:
            highest = new_scores.topk(2, dim=1).values
            competed = highest[:, 1]>0
            if competed.any():
                margin = float((highest[:, 0]-highest[:, 1])[competed].min())
        row = dict(ids=list(data.ids), support=int(chosen.sum()), before=float(first.mean()),
                   after=float(second.mean()), removed=float(removed.mean()),
                   local_gain=float((first-second)[chosen].mean()) if chosen.any() else None,
                   local_before=float(first[chosen].mean()) if chosen.any() else None,
                   child_support={c.identity: int((new_ids==c.identity).sum()) for c in candidate.children},
                   router_margin=margin)
        if details:
            order = torch.argsort(new_scores, dim=1, descending=True, stable=True)
            row.update(before_candidates=[snapshot_key(c) for c in before],
                       after_candidates=[snapshot_key(c) for c in after],
                       before_scores=as_numpy(old_scores), after_scores=as_numpy(new_scores),
                       after_rank_indices=as_numpy(order),
                       before_route=as_numpy(old_ids), after_route=as_numpy(new_ids),
                       losses=as_numpy(torch.stack((first, second, removed), dim=1)),
                       matched_ids=[data.ids[i] for i in np.flatnonzero(as_numpy(chosen))],
                       reconstruction_max_abs=float((base+new_delta-new).abs().max()))
            intermediates[role] = {
                "encoder": as_numpy(encoded), "backbone": as_numpy(base),
                "residual": as_numpy(torch.stack((old_delta, new_delta), dim=1)),
                "router_scores": as_numpy(new_scores), "router_ranks": as_numpy(order),
                "router_choices": as_numpy(new_ids), "losses": row["losses"],
            }
        stats[role] = row
    return stats, intermediates


def blocked(candidate, protected):
    return candidate.operation=="RETIRE" and any(c.identity==identity
                for c in candidate.parents for identity, _ in protected)


def frame_evaluation(model, frame, gate, dtype=torch.float32):
    from copy import deepcopy
    from track_b_origin.world_model import Predictor

    started = perf_counter()
    net = Predictor().to(device=model, dtype=dtype).eval()
    net.load_state_dict(deepcopy(frame["weights"]))
    output = []
    for candidate in frame["candidates"]:
        stats, stages = measure(net, frame["splits"], frame["before"], candidate, details=True)
        margins = gate_margins(stats, gate, candidate)
        guard = blocked(candidate, frame["protected"])
        options = {policy: verdict(margins, width, hold, blocked=guard) for policy, width, hold in
                   (("hard", 0., False), ("safety", 1e-5, False), ("abstain", 1e-5, True))}
        perturbation = {str(eps): verdict(margins, perturb=eps, blocked=guard)
                        for eps in (-1e-5, -1e-7, 0., 1e-7, 1e-5)}
        output.append(dict(stages=stages, margins=margins, options=options, perturbation=perturbation))
    return output, perf_counter()-started


def diff(left, right):
    stages = ("encoder", "backbone", "residual", "router_scores", "router_ranks", "router_choices", "losses")
    diffs = {}
    for role in left["stages"]:
        per_role = {}
        for name in stages:
            a, b = left["stages"][role][name], right["stages"][role][name]
            mismatch = a!=b
            per_role[name] = dict(changed=int(mismatch.sum()), total=a.size,
                                  max_abs=float(np.max(np.abs(a-b))) if a.size else 0.)
        diffs[role] = per_role
    first = next((name for name in stages if any(r[name]["changed"] for r in diffs.values())), None)
    margin = {k: [r["distance"], right["margins"][k]["distance"]]
              for k, r in left["margins"].items() if k in right["margins"]}
    return dict(stages=diffs, first_numeric_stage=first, margins=margin,
                decisions=[left["options"], right["options"]],
                perturbation=[left["perturbation"], right["perturbation"]])


def frozen_report(frames, gate, device):
    rows, timing = [], Counter()
    for frame in frames:
        paths = [("cpu32", "cpu", torch.float32), ("cpu64", "cpu", torch.float64),
                 ("cpu_repeat", "cpu", torch.float32)]
        if device.startswith("cuda"):
            paths += [("cuda32", device, torch.float32), ("cuda64", device, torch.float64),
                      ("cuda_repeat", device, torch.float32)]
        evaluations = {}
        for name, location, dtype in paths:
            evaluations[name], elapsed = frame_evaluation(location, frame, gate, dtype)
            timing[name] += elapsed
        comparisons = [("cpu32", "cpu64"), ("cpu32", "cpu_repeat")]
        if "cuda32" in evaluations:
            comparisons += [("cpu32", "cuda32"), ("cpu64", "cuda64"), ("cuda32", "cuda_repeat")]
        for i, candidate in enumerate(frame["candidates"]):
            rows.append(dict(cycle=frame["cycle"], rank=i+1, operation=candidate.operation,
                             anchor=candidate.anchor, evidence=[c.evidence for c in candidate.children],
                             comparisons={a+"/"+b: diff(evaluations[a][i], evaluations[b][i])
                                          for a, b in comparisons}))
    return dict(rows=rows, seconds=dict(timing))
