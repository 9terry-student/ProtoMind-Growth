"""Locked confirmation pipeline. Outcome partitions are seeded before data collection."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from track_b_origin.concepts import Discovery, Gate
from track_b_origin.environment import OBS
from track_b_origin.persistence import encode, load_checkpoint, save_checkpoint, write_json
from track_b_origin.representation import key
from track_b_origin.world_model import WorldModel
from track_b_v03.experiment import train
from track_b_v04.alignment import Alignment, identity_check, learn
from track_b_v04.representations import StableBank
from track_b_v03.lifecycle import Candidate
from track_b_v04.decision import gate_margins, measure, verdict

from .core import Relations, decision, effect, features, fit_edge, independent, propose, ref, rows_for, shuffled, validate_fit
from .environment import Episode, collect, evidence, execute, scenarios, simulator
from .planning import Prediction, best, matched_head, reconstruct_masked, score


SEEDS = ((157, 8101), (283, 9301), (409, 10901))
KINDS = ("E2", "E5", "E5-Null")
COUNTS = dict(train=64, node_fit=48, node_hold=48, edge_fit=108, edge_hold=96, final=48)
RESULT = "result.json"


def mse(actual, expected):
    return float(np.square(actual-expected).mean())


def model_digest(model):
    digest = hashlib.sha256()
    for weight in model.net.state_dict().values():
        digest.update(weight.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def build_nodes(model, fit, hold):
    """Numerical residual search across observed action strata with independent node Hold."""
    x, a, y = fit.arrays()
    geometry = key(x)
    residual = y-model.predict(x, a)[0]
    gate = Gate(min_local_rows=12)
    fitter, bank = Discovery(gate), StableBank()
    candidates = []
    for action in np.unique(a):
        mask = a == action
        if mask.sum() < 24:
            continue
        local = geometry[mask]
        center = np.mean(local, axis=0)
        radius = float(np.quantile(np.linalg.norm(local-center, axis=1), .95)*1.8+.05)
        identity = bank.next_id
        bank.next_id += 1
        cell = fitter._fit(identity, 1, action, center, radius, local, residual[mask],
                           np.asarray(fit.ids)[mask])
        candidate = Candidate("CREATE", (), (cell,), cell.evidence[0], float(np.square(residual[mask]).mean()))
        stats, _ = measure(model.net, {"near": hold}, (), candidate, set(fit.ids))
        # This experiment uses one episode-disjoint Hold pool for the creation gate.
        margins = gate_margins(stats, gate, candidate)
        status = verdict(margins)
        candidates.append(dict(cell=cell.description(), hold_ids=hold.ids, margins=margins,
                               status=status, trigger="observed_action_residual"))
        if status == "APPROVE":
            bank.publish_candidate(candidate, dict(version=model.updates))
    return bank, candidates


def active_test(model, cells, edge, kind, seed):
    """Choose actions by one-step disagreement on fresh, separately metered episodes."""
    from track_b_origin.environment import ACTIONS
    from track_b_origin.representation import initial, advance

    env = simulator(kind, seed)
    rng = np.random.default_rng(seed+11)
    plain, hypothesis = Prediction(model, cells), Prediction(model, cells, (edge,))
    records = []
    for episode in range(12):
        history = initial(env.reset())
        previous = -1
        for step in range(12):
            x = np.repeat(history[None], ACTIONS, axis=0)
            a = np.arange(ACTIONS)
            baseline, targets, _ = plain.predict(x, a, np.full(ACTIONS, previous))
            prediction, _, _ = hypothesis.predict(x, a, np.full(ACTIONS, previous))
            disagreement = np.square(prediction-baseline).mean(axis=1)
            # An exploratory step can activate a source cell for the next test.
            action = int(np.argmax(disagreement) if disagreement.max() > 0 else rng.integers(ACTIONS))
            actual = env.step(action)
            records.append(dict(id=f"active/{kind}/{seed}/{episode}/{step}", history=history, action=action,
                                observed=actual, node_prediction=baseline[action],
                                edge_prediction=prediction[action], disagreement=disagreement,
                                edge=edge.token, chosen_by_disagreement=bool(disagreement.max()>0)))
            history = advance(history, action, actual)
            previous = targets[action]
    return records


def outcomes(samples, edges):
    pred = np.zeros_like(samples.residual)
    records = []
    for edge in edges:
        mask = rows_for(samples.source, samples.target, (edge.source[0], edge.target[0]))
        delta = effect(samples.x[mask], edge)
        pred[mask] += delta
        records.append(dict(edge=edge.token, evidence=samples.ids[mask],
                            observed=samples.y[mask], predicted_correction=delta,
                            statistics=validate_fit(delta, samples.residual[mask], samples.ids[mask])))
    actual = samples.residual
    if samples.scoring_transform is not None:
        actual = actual @ samples.scoring_transform
        pred = pred @ samples.scoring_transform
    return dict(node_mse=mse(actual, 0), edge_mse=mse(actual, pred),
                rows=len(samples.a), edges=records)


def randomized_edges(edges, cells, ranked, fit, hold, seed):
    refs = {c.identity: ref(c) for c in cells}
    available = [r for r in ranked if r["pair"] not in {(e.source[0], e.target[0]) for e in edges}]
    rng = np.random.default_rng(seed)
    rng.shuffle(available)
    result = []
    for edge in edges:
        if not available:
            break
        count = len(edge.fit_ids)
        row = min(available, key=lambda r: abs(r["frequency"]-count))
        available.remove(row)
        random = fit_edge(edge.identity, row["pair"], refs, fit, hold)
        result.append(replace(random, method="random_control", status="HOLD"))
    return tuple(result)


def counterfactual(model, cells, edges, kind, seed):
    """Paired order swaps from fresh reset states with evaluator-owned RNG."""
    predictor = Prediction(model, cells, edges)
    baseline = Prediction(model, cells)
    by_ref = {ref(c): c for c in cells}
    pairs = [((by_ref[e.source].action, by_ref[e.target].action), e.token) for e in edges]
    records = []
    for index, (env, start, *_unused) in enumerate(scenarios(kind, seed, 12, 2)):
        for actions, token in pairs:
            sequences = [actions, actions[::-1]]
            expected = np.stack([execute(env, start, a) for a in sequences])
            predicted, _, used = predictor.rollout(start, sequences)
            no_edges, _, _ = baseline.rollout(start, sequences)
            observed = expected[0, -1]-expected[1, -1]
            records.append(dict(index=index, edge=token, start=start, actions=sequences,
                                outcome=expected, observed=observed,
                                graph=predicted[0, -1]-predicted[1, -1],
                                node=no_edges[0, -1]-no_edges[1, -1], used=used))
    return records


def write_trace(folder, partitions):
    raw = folder/"experience.jsonl"
    index = {}
    with raw.open("wb") as f:
        for role, episodes in partitions.items():
            for ep in episodes:
                for identity, x, a, y in zip(ep.ids, ep.histories(), ep.actions, ep.outcomes, strict=True):
                    index[identity] = f.tell()
                    f.write((encode(dict(id=identity, role=role, history=x, action=a, observed=y))+"\n").encode())
    with raw.open("rb") as f, (folder/"experience.jsonl.gz").open("wb") as gz:
        with gzip.GzipFile(fileobj=gz, mode="wb", mtime=0, filename="") as out:
            for line in f:
                out.write(line)
    raw.unlink()
    write_json(folder/"experience_index.json", index)
    return index


def planning(model, cells, edges, coactivation, random_edges, fixed_edges, shuffle, dense, kind, seed, folder, registry):
    rng = np.random.default_rng(seed)
    replacement = tuple(replace(e, coefficients=tuple(map(tuple,
        rng.normal(0., np.std(e.coefficients), np.shape(e.coefficients))))) for e in edges)
    arms = dict(noncell=Prediction(model), node=Prediction(model, cells),
                disabled=Prediction(model, cells, edges, masked=[e.token for e in edges]),
                graph=Prediction(model, cells, edges), coactivation=Prediction(model, cells, coactivation),
                fixed_expert=Prediction(model, cells, fixed_edges),
                random_edges=Prediction(model, cells, random_edges), shuffle=Prediction(model, cells, shuffle),
                replacement=Prediction(model, cells, replacement), matched_noncell=Prediction(model, dense=dense))
    for edge in edges:
        arms[f"mask:{edge.identity}"] = Prediction(model, cells, edges, masked=(edge.token,))
        arms[f"node_mask:{edge.identity}"] = Prediction(
            model, [c for c in cells if c.identity != edge.source[0]],
            [e for e in edges if edge.source not in (e.source, e.target)])
    rows, prereg, pending = [], [], []
    for horizon in (2, 3, 4):
        for env, start, sequences, axis, goal, tol, one_step, oracle in scenarios(kind, seed+horizon, 10, horizon):
            case = len(prereg)
            paths = {name: arm.rollout(start, sequences) for name, arm in arms.items()
                     if not name.startswith("mask:")}
            graph, _, used = paths["graph"]
            graph_best = best(graph, axis, goal)
            anticipated = {}
            # Separate numerical reconstruction using the unmasked graph and its signed effects.
            for edge in edges:
                remaining = tuple(e for e in edges if e.token != edge.token)
                counter = reconstruct_masked(model, cells, remaining, start, sequences)
                choice = best(counter, axis, goal)
                anticipated[str(edge.identity)] = dict(choice=sequences[choice],
                    fixed_sequence_delta=counter[graph_best]-graph[graph_best],
                    score_delta=float(score(counter, axis, goal)[choice]-score(graph, axis, goal)[graph_best]))
            prereg.append(dict(case=case, start=start, horizon=horizon, goal=goal, graph=sequences[graph_best],
                               masks=anticipated, model_sha256=model_digest(model)))
            pending.append((deepcopy(env), start, sequences, axis, goal, tol, one_step, oracle, paths, graph_best))
    write_json(folder/"preregistered_interventions.json", prereg)

    for case, (env, start, sequences, axis, goal, tol, one_step, oracle, paths, graph_best) in enumerate(pending):
        paths.update({name: arm.rollout(start, sequences) for name, arm in arms.items() if name.startswith("mask:")})
        selected = {name: best(roll, axis, goal) for name, (roll, _, _) in paths.items()}
        selected.update(oracle=int(np.argmin(abs(oracle-goal))), random=int(rng.integers(len(sequences))))
        first = Prediction(model, cells).rollout(start, [(a,) for a in range(len(one_step))])[0]
        choice = best(first, axis, goal)
        # Greedy baseline recomputes one-step predictions after each real observation.
        from track_b_origin.representation import advance
        greedy_env = deepcopy(env)
        hx = start.copy()
        greedy = []
        for step in range(len(sequences[0])):
            if step:
                first = Prediction(model, cells).rollout(hx, [(a,) for a in range(len(one_step))])[0]
                choice = best(first, axis, goal)
            greedy.append(choice)
            hx = advance(hx, choice, greedy_env.step(choice))
        selected["greedy"] = sequences.index(tuple(greedy))
        row = dict(case=case, goal=goal, tolerance=tol, start=start, horizon=len(sequences[0]),
                   one_step_reachable=bool(np.min(abs(np.stack(one_step)[:, axis]-goal))<=tol),
                   reachable=bool(np.min(abs(oracle-goal))<=tol), arms={})
        for name, choice in selected.items():
            seq = sequences[choice]
            actual = execute(env, start, seq)
            output = dict(actions=seq, actual=actual, success=bool(abs(actual[-1, axis]-goal)<=tol))
            if name in paths:
                predicted, nodes, used = paths[name]
                output.update(predicted=predicted[choice], nodes=nodes[choice], edges=used[choice],
                              rollout_mse=mse(actual, predicted[choice]), score=float(score(predicted, axis, goal)[choice]))
            row["arms"][name] = output
        if row["arms"]["oracle"]["success"] != row["reachable"]:
            raise RuntimeError("Oracle reachability and executed branch disagree")
        graph_out = row["arms"]["graph"]
        for edge in edges:
            token = str(edge.identity)
            changed = row["arms"][f"mask:{token}"]
            fixed = paths[f"mask:{token}"][0][graph_best]-paths["graph"][0][graph_best]
            expected = prereg[case]["masks"][token]
            impact = registry.impacts.setdefault(edge.token, Counter())
            impact["first_action_changed"] += int(changed["actions"][0] != graph_out["actions"][0])
            impact["action_sequence_changed"] += int(changed["actions"] != graph_out["actions"])
            impact["success_delta"] += int(graph_out["success"])-int(changed["success"])
            impact["prediction_changed"] += int(np.max(abs(fixed))>1e-7)
            impact["anticipated_match"] += int(changed["actions"] == expected["choice"] and
                                                 abs(changed["score"]-graph_out["score"]-expected["score_delta"])<=5e-7 and
                                                 np.max(abs(fixed-expected["fixed_sequence_delta"]))<=5e-7)
            impact["cases"] += 1
            row["arms"][f"mask:{token}"]["fixed_sequence_delta"] = fixed
        for used in graph_out["edges"]:
            if used > 0:
                token = next(e.token for e in edges if e.identity == used)
                registry.usage[token] = registry.usage.get(token, 0)+1
        rows.append(row)
    return rows, {name: arm.budget() for name, arm in arms.items()}



def transfer(model, cells, source_data, graph, kind, seed, folder):
    if kind == "E2":
        targets = ("E4", "E4-Negative")
    elif kind == "E5":
        targets = ("E5-Shift", "E5-Changed", "E5-Null")
    else:
        return {}
    result = {}
    for offset, target in enumerate(targets):
        began = perf_counter()
        prefix = f"{target}/{seed}/transfer"
        pools = {role: tuple(collect(target, seed+100*offset+j, prefix+"/"+role, n))
                 for j, (role, n) in enumerate((("align", 48), ("fit", 96), ("hold", 96), ("final", 48)))}
        mapping = (learn(source_data, evidence(pools["align"])) if kind == "E2"
                   else Alignment(np.eye(OBS), np.zeros(OBS)))
        hold_data, final_data = evidence(pools["hold"]), evidence(pools["final"])
        node_hold = identity_check(model, mapping, cells, hold_data)
        node_final = identity_check(model, mapping, cells, final_data)
        passing = {tuple(row["cell"]) for row in node_hold if row["approve"]}
        kept = tuple(c for c in cells if ref(c) in passing)
        reg = deepcopy(graph)
        reg.invalidate(kept)
        original = graph.approved(cells)
        only_nodes = reg.approved(kept)
        predictor = Prediction(model, kept, mapping=mapping)
        fit, hold, final = [predictor.samples(pools[r]) for r in ("fit", "hold", "final")]
        independent(fit.ids, hold.ids, final.ids)
        updated, rechecked = [], []
        for edge in only_nodes:
            pair = (edge.source[0], edge.target[0])
            mask = rows_for(hold.source, hold.target, pair)
            stats = validate_fit(effect(hold.x[mask], edge), hold.residual[mask], hold.ids[mask])
            if decision(stats) == "APPROVED":
                rechecked.append(edge)
            reg.events.append(dict(edge=edge.token, state=decision(stats), stage="transfer_recheck", statistics=stats,
                                   evidence=hold.ids[mask]))
            fit_mask = rows_for(fit.source, fit.target, pair)
            if fit_mask.sum() >= 16:
                child = fit_edge(edge.identity, pair, {c.identity: ref(c) for c in kept},
                                 fit, hold, parent=edge)
                reg.record(child, kept)
                if child.status == "APPROVED":
                    updated.append(child)
        fresh = Relations()
        propose(kept, fit, hold, fresh)
        scratch = WorldModel(model.device)
        train(scratch, evidence(pools["fit"]), seed+offset, updates=96)
        raw_predictor = Prediction(model, cells)
        mapped_predictor = Prediction(model, cells, mapping=mapping)
        modes = dict(direct=outcomes(raw_predictor.samples(pools["final"]), original),
                     reuse=outcomes(mapped_predictor.samples(pools["final"]), original),
                     node_aligned=outcomes(final, only_nodes), aligned_nodes_only=outcomes(final, ()),
                     rechecked=outcomes(final, rechecked), refitted=outcomes(final, updated),
                     relearned=outcomes(final, fresh.approved(kept)),
                     scratch=outcomes(Prediction(scratch).samples(pools["final"]), ()))
        # Evaluate every arm on identical target-space goals and the same frozen initial condition.
        plans = []
        transfer_arms = dict(reuse=Prediction(model, cells, original, mapping),
                             direct=Prediction(model, cells, original), node_aligned=Prediction(model, kept, only_nodes, mapping),
                             aligned_nodes_only=predictor, rechecked=Prediction(model, kept, rechecked, mapping),
                             refitted=Prediction(model, kept, updated, mapping),
                             relearned=Prediction(model, kept, fresh.approved(kept), mapping), scratch=Prediction(scratch))
        for env, start, seq, axis, goal, tol, _, oracle in scenarios(target, seed+2000+offset, 8, 2):
            row = dict(start=start, axis=axis, goal=goal, tolerance=tol,
                       reachable=bool(np.min(abs(oracle-goal))<=tol), arms={})
            for name, arm in transfer_arms.items():
                roll, nodes, used = arm.rollout(start, seq)
                chosen = best(roll, axis, goal)
                actual = execute(env, start, seq[chosen])
                row["arms"][name] = dict(actions=seq[chosen], actual=actual, predicted=roll[chosen],
                                         nodes=nodes[chosen], edges=used[chosen],
                                         success=bool(abs(actual[-1, axis]-goal)<=tol))
            plans.append(row)
        write_trace(folder/target, pools)
        result[target] = dict(node_hold=node_hold, node_final=node_final,
                              mapping=dict(matrix=mapping.matrix, bias=mapping.bias), comparisons=modes, plans=plans,
                              original_edges=len(original), node_pass_edges=len(only_nodes),
                              rechecked_edges=len(rechecked), revised_edges=len(updated),
                              fresh_edges=len(fresh.live), event_history=reg.events,
                              revisions=[asdict(e) for e in reg.history.values()],
                              fresh_history=[asdict(e) for e in fresh.history.values()],
                              budget={role: sum(len(ep.actions) for ep in episodes) for role, episodes in pools.items()},
                              seconds=perf_counter()-began)
    return result


def optimizer_probe(state, device):
    one, two = WorldModel(device), WorldModel(device)
    one.restore(deepcopy(state))
    two.restore(deepcopy(state))
    states = [list(m.optimizer.state.values()) for m in (one, two)]
    moments = [(a["exp_avg"], b["exp_avg"]) for a, b in zip(*states, strict=True)]
    return dict(moment_count=len(moments),
                equal=all(torch.equal(a, b) for a, b in moments),
                independent=all(a.data_ptr() != b.data_ptr() for a, b in moments),
                devices=sorted({str(a.device) for a, _ in moments}))


def run(kind, seeds, folder, device="cpu", stop=False, resume=False):
    from track_b_v02.experiment import peak_rss
    from track_b_v02.models import optimizer_bytes

    began = perf_counter()
    model_seed, seed = seeds
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(model_seed)
    model = WorldModel(device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    checkpoint = folder/"checkpoint.pt"
    config = (kind, seeds, COUNTS)
    initial = dict(concepts=0, edges=0, external_relationships=0)
    if resume and checkpoint.exists():
        state = load_checkpoint(checkpoint, device)
        if state["config"] != config:
            raise ValueError("Checkpoint protocol mismatch")
        model.restore(state["model"])
        training = state["training"]
        training_seconds = state["training_seconds"]
    else:
        training = tuple(collect(kind, seed, f"{kind}/{seed}/train", COUNTS["train"]))
        train(model, evidence(training), model_seed, updates=96)
        training_seconds = perf_counter()-began
        save_checkpoint(checkpoint, dict(config=config, model=model.state(), training=training,
                                         training_seconds=training_seconds), device)
    if stop:
        return

    parts = {"train": training, **{role: tuple(collect(kind, seed+1000*i, f"{kind}/{seed}/{role}", n,
                       model if role == "edge_fit" else None))
                                   for i, (role, n) in enumerate(COUNTS.items()) if role != "train"}}
    independent(*(tuple(i for ep in episodes for i in ep.ids) for episodes in parts.values()))
    data = {r: evidence(parts[r]) for r in ("node_fit", "node_hold")}
    bank, node_trace = build_nodes(model, data["node_fit"], data["node_hold"])
    cells = tuple(bank.live.values())
    predictor = Prediction(model, cells)
    fit, hold, final = [predictor.samples(parts[r]) for r in ("edge_fit", "edge_hold", "final")]
    graph = Relations()
    coactivation, ranked = propose(cells, fit, hold, graph)
    coactivation = coactivation[:max(1, len(graph.live))]
    edges = graph.approved(cells)
    if edges:
        graph.protected.add(edges[0].token)
    random_edges = randomized_edges(edges, cells, ranked, fit, hold, seed)
    frequency = {r["pair"]: r["frequency"] for r in ranked}
    shuffle = shuffled(edges, cells, frequency, seed)
    refs = {c.identity: ref(c) for c in cells}
    fixed_pairs = sorted(row["pair"] for row in ranked)[:len(edges)]
    fixed_edges = tuple(fit_edge(i, pair, refs, fit, hold) for i, pair in enumerate(fixed_pairs, 1))
    width = len(edges)*features(fit.x[:1]).shape[1]
    # Matched trainable correction coefficients; fixed projection is separately accounted for.
    base_fit = Prediction(model).samples(parts["edge_fit"])
    dense = matched_head(base_fit, width, model_seed)
    learning_seconds = perf_counter()-began
    fingerprint = model_digest(model)
    paths, budget = planning(model, cells, edges, coactivation, random_edges, fixed_edges, shuffle, dense,
                             kind, seed+8001, folder, graph)
    planning_seconds = perf_counter()-began-learning_seconds
    for target in ("E4", "E4-Negative") if kind == "E2" else (
            ("E5-Shift", "E5-Changed", "E5-Null") if kind == "E5" else ()):
        (folder/target).mkdir(exist_ok=True)
    target_results = transfer(model, cells, evidence(parts["edge_fit"]), graph, kind, seed+12000, folder)
    assert model_digest(model) == fingerprint
    index = write_trace(folder, parts)
    for edge in graph.history.values():
        assert set(edge.fit_ids+edge.hold_ids) <= index.keys()
    write_json(folder/"node_lineage.json", dict(events=[dict(child=k, parents=v) for k,v in bank.lineage.items()],
               snapshots=[c.description() for c in bank.snapshots.values()], proposals=node_trace))
    write_json(folder/"functional_graph.json", dict(candidates=ranked,
               edges=[asdict(e) for e in graph.history.values()], events=graph.events,
               live=list(graph.live.values()), protected=sorted(graph.protected),
               usage=[dict(edge=k, steps=v) for k, v in graph.usage.items()],
               interventions=[dict(edge=k, **v) for k, v in graph.impacts.items()],
               random_control=[asdict(e) for e in random_edges],
               fixed_experts=[asdict(e) for e in fixed_edges], shuffled_control=[asdict(e) for e in shuffle]))
    write_json(folder/"planning.json", paths)
    write_json(folder/"transfer.json", target_results)
    leading = next((edge for edge in graph.history.values() if edge.method=="interaction"), None)
    active = active_test(model, cells, leading, kind, seed+9101) if leading else []
    write_json(folder/"active_relation_testing.json", active)
    order = counterfactual(model, cells, edges, kind, seed+9010)
    write_json(folder/"counterfactual.json", order)
    audit = {name: outcomes(final, current) for name, current in
             (("graph", edges), ("coactivation", coactivation), ("random", random_edges),
              ("fixed_expert", fixed_edges), ("shuffled", shuffle))}
    write_json(folder/"edge_audit.json", audit)
    snapshot = folder/"graph_checkpoint.pt"
    save_checkpoint(snapshot, dict(model=model.state(), bank=bank, graph=graph, protocol=config), device)
    plan_actions = sum(r["horizon"]*(len(r["arms"])+1+5**r["horizon"])+5 for r in paths)
    transfer_actions = sum(sum(t["budget"].values())+8*(5+2*(25+len(t["plans"][0]["arms"])))
                           for t in target_results.values())
    order_actions = 12*(5+2*25)+len(order)*4
    result = dict(kind=kind, seeds=seeds, device=device, initial=initial, resumed=resume,
                  edges=dict(Counter(e.status for e in graph.history.values() if e.method=="interaction")),
                  coactivation=len(coactivation), random=len(random_edges), shuffled=len(shuffle), nodes=len(cells),
                  node_mse=audit["graph"]["node_mse"], graph_mse=audit["graph"]["edge_mse"],
                  active_actions=len(active), active_discriminating=sum(r["chosen_by_disagreement"] for r in active),
                  order_pairs=len(order), order_mse=dict(graph=np.mean([mse(r["graph"], r["observed"]) for r in order]),
                      nodes=np.mean([mse(r["node"], r["observed"]) for r in order])) if order else None,
                  planning={name: dict(success=sum(r["arms"][name]["success"] for r in paths),
                                       count=len(paths),
                                       rollout_mse=np.mean([r["arms"][name]["rollout_mse"] for r in paths])
                                       if "rollout_mse" in paths[0]["arms"][name] else None)
                            for name in paths[0]["arms"]},
                  transfer={name: {k:v for k,v in t.items() if k.endswith("edges")} for name,t in target_results.items()},
                  cost=dict(action_counts={r: sum(len(ep.actions) for ep in es) for r,es in parts.items()},
                            planning_environment_actions=plan_actions, counterfactual_environment_actions=order_actions,
                            active_environment_actions=len(active), transfer_environment_actions=transfer_actions,
                            total_environment_actions=sum(len(ep.actions) for eps in parts.values() for ep in eps)+
                            plan_actions+order_actions+len(active)+transfer_actions,
                            planning_budget=budget, backbone_parameters=model.parameters,
                            backbone_updates=model.updates, backbone_training_rows=model.rows,
                            backbone_optimizer_bytes=optimizer_bytes(model),
                            edge_parameters=width*OBS, node_parameters=sum(c.coefficients.size for c in cells),
                            dense_fixed_weights=dense[0].size if dense else 0, candidate_count=len(graph.history),
                            verification_count=len(graph.history), cpu_peak_rss=peak_rss(),
                            gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None,
                            snapshot_bytes=snapshot.stat().st_size,
                            compressed_trace_bytes=(folder/"experience.jsonl.gz").stat().st_size,
                            training_seconds=training_seconds, local_search_and_validation_seconds=learning_seconds,
                            planning_seconds=planning_seconds, wall_seconds=perf_counter()-began),
                  optimizer_probe=optimizer_probe(model.state(), device), model_sha256=fingerprint,
                  experience_sha256=hashlib.sha256((folder/"experience.jsonl.gz").read_bytes()).hexdigest())
    write_json(folder/RESULT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, nargs="+", choices=range(3), default=range(3))
    parser.add_argument("--environment", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for i in args.seed:
        for kind in args.environment:
            seeds = (113+i, 9701+i) if args.pilot else SEEDS[i]
            folder = args.out/f"{kind}-m{seeds[0]}-e{seeds[1]}"
            if not (args.resume and (folder/RESULT).exists()):
                result = run(kind, seeds, folder, args.device, args.stop, args.resume)
                print(folder.name, "checkpointed" if args.stop else result["edges"], flush=True)


if __name__ == "__main__":
    main()

