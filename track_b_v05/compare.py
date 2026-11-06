"""Checkpoint transplants, ID-independent comparison and frozen evaluation."""
import argparse
import gzip
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_origin.world_model import WorldModel

from .core import Relations, propose, ref
from .environment import Episode, collect
from .experiment import COUNTS, mse, optimizer_probe, outcomes
from .planning import Prediction


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)["state"]


def responses(predictor, episodes):
    out, routed = [], []
    for episode in episodes:
        values = episode.histories()
        actions = episode.actions
        _, _, ids = predictor.nodes(values, actions)
        previous = np.r_[-1, ids[:-1]]
        y, nodes, _ = predictor.predict(values, actions, previous)
        out.extend(y)
        routed.extend(nodes)
    return np.asarray(out), np.asarray(routed)


def signatures(cells, model, episodes):
    baseline, _ = responses(Prediction(model), episodes)
    return {ref(cell): (cell.action, responses(Prediction(model, (cell,)), episodes)[0]-baseline)
            for cell in cells}


def correspond(left, right):
    distances = []
    for a, (action_a, values_a) in left.items():
        for b, (action_b, values_b) in right.items():
            if action_a == action_b:
                scale = max(mse(values_a, 0), mse(values_b, 0), 1e-12)
                distances.append((mse(values_a, values_b)/scale, a, b))
    mapping, used = {}, set()
    for distance, a, b in sorted(distances):
        if a not in mapping and b not in used and distance <= .25:
            mapping[a] = b
            used.add(b)
    return mapping, distances


def fixed_episodes(path):
    parts = {"edge_fit": {}, "edge_hold": {}}
    with gzip.open(path/"experience.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["role"] in parts:
                identity = row["id"].rsplit("/", 1)[0]
                parts[row["role"]].setdefault(identity, []).append(row)
    return {role: tuple(Episode(identity, np.asarray(rows[0]["history"], dtype=np.float32),
                                np.array([r["action"] for r in rows]),
                                np.array([r["observed"] for r in rows], dtype=np.float32))
                        for identity, rows in eps.items()) for role, eps in parts.items()}


def frozen_candidates(predictor, partitions):
    registry = Relations()
    propose(predictor.cells, predictor.samples(partitions["edge_fit"]),
            predictor.samples(partitions["edge_hold"]), registry)
    return {(e.source, e.target): e for e in registry.history.values() if e.method=="interaction"}


def fixed_comparison(before, after, match):
    pairs = [(e, after[(match[s], match[t])]) for (s,t), e in before.items()
             if s in match and t in match and (match[s], match[t]) in after]
    return dict(counts=[len(before),len(after)], matched=len(pairs),
                verdict_matches=sum(l.status==r.status for l,r in pairs),
                ordered_rank_matches=sum(l.identity==r.identity for l,r in pairs),
                deltas=[dict(edge=l.token, score=l.score-r.score,
                             loss=l.validation["after"]-r.validation["after"]
                             if l.validation["after"] is not None and r.validation["after"] is not None else None)
                        for l,r in pairs])


def compare(cpu, gpu, device, left_device="cpu"):
    a, b = [load(root/"graph_checkpoint.pt") for root in (cpu, gpu)]
    kind, (_, seed), _ = a["protocol"]
    # Fixed behavior probes from an evaluator stream distinct from fitted and held data.
    episodes = tuple(collect(kind, seed+23000, f"device_probe/{kind}/{seed}", 18))
    models = [WorldModel(d) for d in (left_device, device)]
    for model, state in zip(models, (a, b), strict=True):
        model.restore(deepcopy(state["model"]))
    cells = [tuple(state["bank"].live.values()) for state in (a, b)]
    edges = [state["graph"].approved(bank) for state, bank in zip((a, b), cells, strict=True)]
    match, distances = correspond(*(signatures(c, m, episodes) for c, m in zip(cells, models, strict=True)))
    candidates = [{(e.source, e.target): e for e in s["graph"].history.values() if e.method=="interaction"}
                  for s in (a, b)]
    matched = [(e, candidates[1][(match[s], match[t])])
               for (s, t), e in candidates[0].items()
               if s in match and t in match and (match[s], match[t]) in candidates[1]]
    same_approval = sum(l.status==r.status for l, r in matched)
    approved_matched = sum(l.status==r.status=="APPROVED" for l, r in matched)
    result_a = json.loads((cpu/"result.json").read_text(encoding="utf-8"))
    result_b = json.loads((gpu/"result.json").read_text(encoding="utf-8"))
    prediction_a, _ = responses(Prediction(models[0], cells[0], edges[0]), episodes)
    prediction_b, _ = responses(Prediction(models[1], cells[1], edges[1]), episodes)
    common = fixed_episodes(cpu)
    same_data = [frozen_candidates(Prediction(model, bank), common)
                 for model, bank in zip(models, cells, strict=True)]
    frozen = []
    for label, state, original_model, bank, edge_set, target in (
        ("cpu_to_device", a, models[0], cells[0], edges[0], device),
        ("device_to_left", b, models[1], cells[1], edges[1], left_device),
    ):
        transplanted = WorldModel(target)
        transplanted.restore(deepcopy(state["model"]))
        before, _ = responses(Prediction(original_model, bank, edge_set), episodes)
        after, _ = responses(Prediction(transplanted, bank, edge_set), episodes)
        report = optimizer_probe(state["model"], target)
        # Verify restored moments against source tensors, independently of target ownership.
        moment_errors = []
        for name, tensors in transplanted.optimizer.state_dict()["state"].items():
            for key in ("exp_avg", "exp_avg_sq"):
                moment_errors.append(float(torch.max(torch.abs(
                    tensors[key].cpu()-state["model"]["optimizer"]["state"][name][key]))))
        fixed = fixed_comparison(frozen_candidates(Prediction(original_model, bank), common),
                                 frozen_candidates(Prediction(transplanted, bank), common),
                                 {ref(c):ref(c) for c in bank})
        frozen.append(dict(direction=label, max_prediction_difference=float(np.max(abs(before-after))),
                           same_experience=fixed,
                           optimizer=report, moment_max_abs=max(moment_errors)))
    return dict(kind=kind, experience_equal=result_a["experience_sha256"]==result_b["experience_sha256"],
                same_backbone_hash=result_a["model_sha256"]==result_b["model_sha256"],
                functional_nodes=[dict(cpu=l, device=r) for l, r in match.items()],
                functional_distances=distances, candidates=[len(c) for c in candidates],
                candidate_matches=len(matched), candidate_union=sum(map(len,candidates))-len(matched),
                verdict_matches=same_approval, approved_matches=approved_matched,
                approved_union=sum(map(len,edges))-approved_matched,
                score_differences=[dict(cpu=l.token, device=r.token, status=[l.status,r.status],
                    ranking_score_delta=l.score-r.score,
                    validation_loss_delta=(l.validation["after"]-r.validation["after"])
                    if l.validation["after"] is not None and r.validation["after"] is not None else None)
                    for l,r in matched],
                earliest_divergence=("nodes" if len(match)!=max(map(len,cells)) else
                                     "edge_candidates" if len(matched)!=max(map(len,candidates)) else
                                     "edge_verdict" if same_approval!=len(matched) else None),
                independent_function_mse=mse(prediction_a,prediction_b), frozen=frozen,
                independent_models_same_experience=fixed_comparison(*same_data, match))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cpu", type=Path)
    parser.add_argument("device_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--left-device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = {p.name: compare(args.cpu/p.name, p, args.device, args.left_device)
            for p in sorted(args.device_root.iterdir()) if (p/"result.json").is_file() and (args.cpu/p.name/"result.json").is_file()}
    if not rows:
        raise ValueError("No finished device runs")
    write_json(args.output, rows)


if __name__=="__main__":
    main()

