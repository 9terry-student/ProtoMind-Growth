"""Matched cross-family transfer and planning with independent physical branches."""
from itertools import product

import numpy as np
import torch

from track_b_origin.concepts import Registry
from track_b_origin.environment import ACTIONS, OBS
from track_b_origin.persistence import write_json
from track_b_origin.representation import advance, initial
from track_b_origin.world_model import WorldModel
from track_b_v02.evidence import Evidence, Lifecycle

from .analysis import frozen
from .lifecycle import Bank, Candidate, Edits, assess, reasons
from .worlds import collect, extend, oracle_branches, shared_probe, world


def transfer(config, source, source_bank, folder, journal):
    from .experiment import current_frame, logged, train

    target = {"E0": "E2", "E1": "E3"}[config.kind]
    old = tuple(source_bank.live.values())
    records = []
    for variant in (0, 1):
        seed = config.environment_seed+170000+variant*2000
        blocks = []
        for stage in range(4):
            train_block = {}
            for i, role in enumerate(("train", "fit", "near", "robust", "past")):
                kind = config.kind if role == "past" else target
                regime = 0 if role == "past" else (1-variant if role == "robust" else variant)
                offset = seed+stage*10+i
                prefix = f"{config.name}/transfer/{target}/{variant}/{stage}/{role}"
                train_block[role] = collect(kind, regime, offset, prefix, 2)
                logged(train_block[role], folder/"evidence"/f"transfer_{variant}_{stage}_{role}.npz", journal,
                       "transfer_online", kind, regime, offset, role=role)
            blocks.append(train_block)
        final = collect(target, variant, seed+200, f"{config.name}/transfer/{variant}/final", 12)
        logged(final, folder/"evidence"/f"transfer_{variant}_final.npz", journal,
               "evaluator", target, variant, seed+200, role="transfer_final")
        x, a, y = final.arrays()
        adapted = WorldModel(source.device)
        adapted.net.load_state_dict(frozen(source))
        torch.manual_seed(config.model_seed)
        fresh = WorldModel(source.device)
        empty = Registry()
        readout = []
        fit = Evidence()
        rechecked = Bank()
        rechecked.next_id = source_bank.next_id
        rechecked.snapshots = dict(source_bank.snapshots)
        rechecked.lineage = dict(source_bank.lineage)
        rechecked.birth = dict(source_bank.birth)
        relearned = Bank()
        fresh_cells = Bank()
        edit = Edits(config.gate)
        new_life = Lifecycle(config.gate, "dynamic")
        fresh_life = Lifecycle(config.gate, "dynamic")

        def record(stage, name, model, cells):
            base = model.predict(x, a)[0]
            pred, ids, _, _ = empty.route(x, a, base, cells=cells)
            axis = 0 if target == "E2" else 3
            intended = np.isin(a, [0, 1] if target == "E2" else [4])
            errors = (pred-y)**2
            readout.append(dict(stage=stage, mode=name, mse=float(errors.mean()),
                                component_mse=float(errors[intended, axis].mean()),
                                routed=int((ids>=0).sum()), cells=[(c.identity,c.revision) for c in cells],
                                per_action={int(action): float(errors[a==action].mean()) for action in np.unique(a)},
                                new_target_updates=model.updates if model is not source else 0))

        record(0, "direct_cells", source, old)
        record(0, "direct_ablation", source, ())
        record(0, "fresh_noncell", fresh, ())
        changes = []
        for stage, block in enumerate(blocks, 1):
            for model in (adapted, fresh):
                train(model, block["train"], config.model_seed+170+stage)
            extend(fit, block["fit"])
            splits = {r: block[r] for r in ("near", "robust", "past")}
            rechecked.live = {}
            for cell in old:
                before = list(rechecked.live.values())
                proposal = Candidate("REUSE", (), (cell,))
                stats = assess(adapted, rechecked, splits, before, proposal)
                why = reasons(stats, config.gate)
                if not why:
                    rechecked.live[cell.identity] = cell
                changes.append(dict(stage=stage, operation="REUSE", accepted=not why,
                                    parents=[(cell.identity, cell.revision)], reasons=why, stats=stats))
            if stage > 1:
                # Trial revisions begin from the original cells independently in
                # each stage, including cells that failed unchanged revalidation.
                modified = Bank()
                modified.live = dict(rechecked.live)
                modified.snapshots = dict(rechecked.snapshots)
                modified.lineage = dict(rechecked.lineage)
                modified.birth = dict(rechecked.birth)
                modified.next_id = rechecked.next_id
                for cell in old:
                    # Rejected originals can be used as geometry proposals, but
                    # their modified children must beat the admitted configuration.
                    was_live = cell.identity in modified.live
                    if not was_live and len(modified.live) == config.gate.max_live:
                        continue
                    if not was_live:
                        modified.live[cell.identity] = cell
                    proposals = edit.candidates(adapted, modified, cell, fit, ("REVISE", "SPLIT"))
                    if not was_live:
                        modified.live.pop(cell.identity)
                    before = list(modified.live.values())
                    for p in proposals:
                        if not was_live:
                            p = Candidate(p.operation, (), p.children)
                        stats = assess(adapted, modified, splits, before, p)
                        why = reasons(stats, config.gate)
                        if p.operation == "SPLIT" and min(stats["near"]["child_support"].values()) < 4:
                            why.append("child_low_support")
                        changes.append(dict(stage=stage, operation=p.operation, accepted=not why,
                                            parents=[(cell.identity, cell.revision)], reasons=why,
                                            children=[c.description() for c in p.children], stats=stats))
                        if not why:
                            modified.publish_candidate(p, current_frame(adapted, before, stage, variant))
                            break
                record(stage, "modified", adapted, tuple(modified.live.values()))
            for model, bank, lifecycle in ((adapted, relearned, new_life), (fresh, fresh_cells, fresh_life)):
                before = list(bank.live.values())
                p = lifecycle.propose(model, bank, fit, stage, False)
                if p is not None:
                    proposal = Candidate("RELEARN", () if p.old is None else (p.old,), (p.cell,))
                    stats = assess(model, bank, splits, before, proposal)
                    why = reasons(stats, config.gate)
                    if not why:
                        bank.publish_candidate(proposal, current_frame(model, before, stage, variant))
                    changes.append(dict(stage=stage, operation="RELEARN", fresh=model is fresh, accepted=not why,
                                        reasons=why, children=[p.cell.description()], stats=stats))
            record(stage, "frozen_cells", adapted, old)
            record(stage, "revalidated", adapted, tuple(rechecked.live.values()))
            record(stage, "clear_noncell", adapted, ())
            record(stage, "clear_relearn", adapted, tuple(relearned.live.values()))
            record(stage, "fresh_noncell", fresh, ())
            record(stage, "fresh_cells", fresh, tuple(fresh_cells.live.values()))
        write_json(folder/f"transfer_{variant}_decisions.json", changes)
        records.append(dict(source=config.kind, target=target, variant=variant, candidate_cells=len(old),
                            shared_component_probe=shared_probe(seed), results=readout,
                            actions_per_target_stage=320))
    return records


def plan(model, bank, cells, history, horizon, target):
    actions = np.array(list(product(range(ACTIONS), repeat=horizon)))
    h = np.repeat(history[None], len(actions), axis=0)
    predictions, routes = [], []
    for step in range(horizon):
        a = actions[:, step]
        out = model.predict(h, a)[0]
        out, ids, _, _ = bank.route(h, a, out, cells=cells)
        predictions.append(out)
        routes.append(ids)
        h = advance(h, a, out)
    best = np.argmin(np.abs(predictions[-1][:,2]-target))
    return actions[best], [p[best] for p in predictions], [r[best] for r in routes], len(actions)*horizon


def planning(config, model, bank, folder):
    live = tuple(bank.live.values())
    original = tuple(bank.snapshots[(c.identity,1)] for c in live)
    target, tolerance = 1.2, .18
    raw = []
    rng = np.random.default_rng(config.environment_seed+121000)
    held = Registry()
    relationships = {}
    # Discover co-activation from fit episodes only, in their original order.
    from .worlds import subset
    from track_b_v02.evidence import Evidence
    from track_b_origin.representation import WIDTH
    for path in sorted((folder/"evidence").glob("c*_fit.npz")):
        with np.load(path) as block:
            x, a = block["history"], block["action"]
        if x.shape[1] != WIDTH:
            raise ValueError("Invalid history")
        base = model.predict(x, a)[0]
        winners = held.route(x, a, base, cells=live)[1]
        for start in range(0, len(a), 32):
            for i,j in zip(winners[start:start+31], winners[start+1:start+32]):
                if i>=0 and j>=0 and i!=j:
                    pair = f"{i}/{j}"
                    relationships[pair] = relationships.get(pair, 0)+1
    related = min(relationships, key=lambda pair: (-relationships[pair], pair)) if relationships else None
    pair = [int(x) for x in related.split("/")] if related is not None and relationships[related]>=3 else []
    write_json(folder/"relation_prereg.json", dict(counts=relationships, pair=pair, minimum=3))
    modes = dict(noncell=(), cells=live, original=original,
                 relation_ablation=tuple(c for c in live if c.identity not in pair),
                 ablation=tuple(c for c in live if c is not (live[0] if live else None)))
    if pair:
        modes["relation_left_only"] = tuple(c for c in live if c.identity != pair[1])
        modes["relation_right_only"] = tuple(c for c in live if c.identity != pair[0])
    for variant in (0, 1):
        sim = world("E2", config.environment_seed+120000+variant, variant)
        for episode in range(48):
            h = initial(sim.reset())
            feasible_one = any(ok for _,ok in oracle_branches(sim, 1, target, tolerance))
            feasible_two = any(ok for _,ok in oracle_branches(sim, 2, target, tolerance))
            for mode, cells in {**modes, "random": (), "greedy": live}.items():
                branch = sim.clone()
                history = h.copy()
                rows, cost = [], 0
                for step in range(2):
                    if mode == "random":
                        a, prediction, routed = int(rng.integers(ACTIONS)), None, -1
                    else:
                        horizon = 1 if mode == "greedy" else 2-step
                        actions, forecasts, ids, n = plan(model, held, cells, history, horizon, target)
                        a, prediction, routed = int(actions[0]), forecasts[0], int(ids[0])
                        cost += n
                    observed = branch.step(a)
                    rows.append(dict(action=a, predicted=prediction, observed=observed, routed=routed))
                    history = advance(history, a, observed)
                raw.append(dict(variant=variant, episode=episode, mode=mode, oracle_one=feasible_one,
                                oracle_two=feasible_two, rows=rows, cost=cost, success=bool(
                                    abs(float(rows[-1]["observed"][2])-target)<=tolerance),
                                path_mse=float(np.mean([np.mean((r["predicted"]-r["observed"])**2)
                                                       for r in rows])) if mode!="random" else None))
    write_json(folder/"planning.json", raw)
    return [dict(variant=variant, mode=mode, cases=len(group), successes=sum(r["success"] for r in group),
                 actual_actions=sum(len(r["rows"]) for r in group), simulated_rows=sum(r["cost"] for r in group),
                 used_cells=sum(any(s["routed"]>=0 for s in r["rows"]) for r in group),
                 relation_used=sum(bool(pair) and [s["routed"] for s in r["rows"]]==pair for r in group),
                 path_mse=float(np.mean([r["path_mse"] for r in group])) if mode!="random" else None,
                 relation=pair) for variant in (0,1)
            for mode in sorted({r["mode"] for r in raw})
            if (group := [r for r in raw if r["variant"]==variant and r["mode"]==mode and
                          r["oracle_two"] and not r["oracle_one"]])]
