"""Matched environment runs, numeric learning, and post-training causal audits."""
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from track_b_origin.concepts import Gate, Registry
from track_b_origin.environment import EPISODE
from track_b_origin.persistence import Journal, load_checkpoint, save_checkpoint, write_json
from track_b_origin.representation import key
from track_b_origin.world_model import WorldModel
from track_b_v02.evidence import Evidence, Lifecycle
from track_b_v02.experiment import SEEDS, peak_rss, save_split
from track_b_v02.models import optimizer_bytes

from .analysis import diagnostic, evaluator, frozen, functional, preregister
from .lifecycle import Bank, Candidate, Edits, assess, reasons, snapshot_key
from .validation import crossed, independent
from .worlds import collect, extend

CONTROLS = {
    "noncell": (), "no_generation": (), "dynamic": ("legacy",), "fixed_slots": ("fixed",),
    "fixed_geometry": ("fixed",), "no_gate": ("legacy",), "frozen": (),
    "revision": ("REVISE",), "refit": ("REFIT",), "split_merge": ("SPLIT", "MERGE"),
    "retire": ("RETIRE",), "full": ("REFIT", "REVISE", "SPLIT", "MERGE", "RETIRE"),
}


@dataclass(frozen=True)
class Config:
    kind: str
    model_seed: int
    environment_seed: int
    cycles: int = 8
    gate: Gate = Gate()

    @property
    def name(self):
        return f"{self.kind}-m{self.model_seed}-e{self.environment_seed}"


def train(model, data, seed, updates=32):
    x, a, y = data.arrays()
    rng = np.random.default_rng(seed)
    for _ in range(updates):
        indices = rng.integers(len(a), size=32)
        model.train_batch(x[indices], a[indices], y[indices])


def logged(data, path, journal, source, kind, variant, seed, policy="random", role=None):
    save_split(path, data)
    journal.emit("EXPERIENCE_BLOCK", evidence=dict(path=path.name, ids=data.ids, count=len(data),
                                                  source=source, environment=kind, variant=variant,
                                                  seed=seed, policy=policy, role=role))


def current_frame(model, cells, cycle, variant):
    return dict(weights=frozen(model), version=model.updates, cells=tuple(cells), cycle=cycle, variant=variant)


def confirm(config, folder, device, resume=False, stop_at=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.model_seed)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    folder = Path(folder)
    data_dir = folder/"evidence"
    data_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = folder/"checkpoint.pt"
    model = WorldModel(device)
    banks = {name: Bank() for name in CONTROLS}
    discovery = {name: Lifecycle(config.gate, name if name.startswith("fixed") else "dynamic")
                 for name in CONTROLS}
    edits = {name: Edits(config.gate) for name in CONTROLS}
    fit, reserved, reviews, events, diagnostics = Evidence(), set(), [], [], []
    start, previous, trace = 0, 0., None
    if resume:
        s = load_checkpoint(checkpoint, device)
        if s["config"] != config:
            raise ValueError("Checkpoint configuration mismatch")
        model.restore(s["model"])
        start, previous, trace = s["cycle"], s["seconds"], s["trace"]
        banks, discovery, edits = s["banks"], s["discovery"], s["edits"]
        fit, reserved, reviews, events, diagnostics = (s[k] for k in
                                                       ("fit", "reserved", "reviews", "events", "diagnostics"))
    journal = Journal(folder/"trace.jsonl", config.name, trace)
    began = perf_counter()
    try:
        for cycle in range(start+1, config.cycles+1):
            journal.step = cycle
            variant = int(config.kind in ("E0", "E1") and cycle > 3*config.cycles//4)
            seed = config.environment_seed + 100*cycle
            prefix = f"{config.name}/c{cycle}"
            pools = {}
            for i, (role, regime, episodes) in enumerate((
                ("train", variant, 2), ("fit", variant, 2), ("near", variant, 2),
                ("robust", 1-variant, 2), ("past", 0, 2),
            )):
                pools[role] = collect(config.kind, regime, seed+i, f"{prefix}/{role}", episodes)
                logged(pools[role], data_dir/f"c{cycle}_{role}.npz", journal, "online", config.kind,
                       regime, seed+i, role=role)
            extend(fit, pools["fit"])
            reserved.update(pools["train"].ids)
            reserved.update(pools["fit"].ids)
            train(model, pools["train"], config.model_seed+cycle)
            splits = {r: pools[r] for r in ("near", "robust", "past")}
            for name, flags in CONTROLS.items():
                bank, life, edit = banks[name], discovery[name], edits[name]
                before = list(bank.live.values())
                options = []
                if name not in ("noncell", "no_generation"):
                    p = life.propose(model, bank, fit, cycle, False)
                    if p is not None and (p.old is None or ("legacy" in flags or "fixed" in flags)):
                        options.append(Candidate("CREATE" if p.old is None else "REVISE",
                                                 () if p.old is None else (p.old,), (p.cell,), p.anchor, p.priority))
                if before and flags and flags[0] not in ("legacy", "fixed"):
                    focal = before[(cycle-2) % len(before)]
                    options = edit.candidates(model, bank, focal, fit, flags) + options
                accepted = False
                for j, candidate in enumerate(options):
                    stats = assess(model, bank, splits, before, candidate, reserved)
                    why = reasons(stats, config.gate, retirement=candidate.operation == "RETIRE")
                    if candidate.operation == "SPLIT" and min(stats["near"]["child_support"].values()) < 4:
                        why.append("child_low_support")
                    if candidate.operation == "RETIRE" and any(
                        c.identity == i for i, _ in bank.protected for c in candidate.parents
                    ):
                        why.append("protected_reference")
                    eligible = (not why or name == "no_gate")
                    decision = candidate.operation if eligible and not accepted else "HOLD"
                    if eligible and accepted:
                        why.append("one_transaction_per_cycle")
                    record = dict(structure=name, cycle=cycle, version=model.updates, decision=decision,
                                  attempted=candidate.operation, parents=[snapshot_key(c) for c in candidate.parents],
                                  children=[c.description() for c in candidate.children], anchor=candidate.anchor,
                                  priority=candidate.priority, reasons=why, stats=stats)
                    if name == "full":
                        weights = current_frame(model, before, cycle, variant)
                        reviews.append((cycle, j, candidate, weights, decision, None))
                        if candidate.operation == "CREATE":
                            grid, raw = crossed(config.kind, variant, seed+50, f"{prefix}/cross{j}", model,
                                                bank, candidate, config.gate, reserved)
                            reviews[-1] = (cycle, j, candidate, weights, decision, grid)
                            for tag, block in raw.items():
                                policy, role = tag.split("/")[-2:]
                                offset = ("near", "same", "shifted", "past").index(role)
                                regime = (variant, variant, 1-variant, 0)[offset]
                                logged(block, data_dir/f"c{cycle}_cross{j}_{policy}_{role}.npz", journal,
                                       "external_hold" if policy == "random" else "policy_hold", config.kind,
                                       regime, seed+50+offset, policy, role)
                    if decision != "HOLD":
                        bank.publish_candidate(candidate, current_frame(model, before, cycle, variant))
                        # Store the published router membership beside the exact fitting weights.
                        published = tuple(bank.live.values())
                        for child in candidate.children:
                            bank.birth[snapshot_key(child)]["published"] = published
                        if name in ("retire", "full") and not bank.protected and published:
                            bank.protected.add(snapshot_key(published[0]))
                        accepted = True
                    events.append(record)
                    touched = (candidate.parents or candidate.children)[0]
                    journal.emit("CONCEPT_DECISION", candidate.anchor or None, touched.identity, evidence=record)
                if name in ("full", "retire", "refit", "revision", "split_merge"):
                    for cell in bank.live.values():
                        if any(e["decision"] != "HOLD" and cell.identity in
                               [c["cell_id"] for c in e["children"]] for e in events
                               if e["cycle"] == cycle and e["structure"] == name):
                            continue
                        reduced = [c for c in bank.live.values() if c is not cell]
                        incumbent = Candidate("KEEP", (), (cell,))
                        stats = assess(model, bank, splits, reduced, incumbent, reserved)
                        why = reasons(stats, config.gate)
                        journal.emit("INCUMBENT_REVIEW", cell_id=cell.identity, evidence=dict(
                            structure=name, decision="HOLD" if why else "KEEP",
                            revision=cell.revision, version=model.updates, reasons=why, stats=stats))
            journal.emit("CHECKPOINT", evidence=dict(cycle=cycle, version=model.updates))
            save_checkpoint(checkpoint, dict(config=config, cycle=cycle, seconds=previous+perf_counter()-began,
                            trace=journal.state(), model=model.state(), banks=banks, discovery=discovery, edits=edits,
                            fit=fit, reserved=reserved, reviews=reviews, events=events, diagnostics=diagnostics), device)
            if stop_at == cycle and cycle < config.cycles:
                return None
        start_eval = perf_counter()
        result = finish(config, folder, model, banks, discovery, edits, fit, reviews, events, journal)
        result.update(device=device, torch=str(torch.__version__), initial_cells=0, pretrained_weights=0,
                      wall_seconds=previous+perf_counter()-began, eval_seconds=perf_counter()-start_eval,
                      gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None,
                      gpu_name=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                      process_peak_rss=peak_rss(), checkpoint_bytes=checkpoint.stat().st_size)
        journal.file.close()
        from .viewer import build_index
        result["trace"] = build_index(folder)
        write_json(folder/"result.json", result)
        return result
    finally:
        journal.file.close()


def finish(config, folder, model, banks, discovery, edits, fit, reviews, events, journal):
    from .transfer import planning, transfer
    from .worlds import subset

    kind, seed = config.kind, config.environment_seed
    bank = banks["full"]
    live = tuple(bank.live.values())
    costs = {}
    final = {}
    read_only = Registry()
    evaluation = {}
    for variant in (0, 1):
        data = collect(kind, variant, seed+80000, f"{config.name}/final/{variant}", 12)
        logged(data, folder/"evidence"/f"final_{variant}.npz", journal, "evaluator", kind, variant,
               seed+80000, role="final")
        evaluation[variant] = data
        x, a, y = data.arrays()
        base = model.predict(x, a)[0]
        final[str(variant)] = {}
        for name, b in banks.items():
            pred, routed, _, _ = b.route(x, a, base)
            final[str(variant)][name] = dict(mse=float(((pred-y)**2).mean()), routed=int((routed>=0).sum()))
    for name, b in banks.items():
        life, edit = discovery[name], edits[name]
        costs[name] = dict(parameters=model.parameters, updates=model.updates, train_rows=model.rows,
                           train_actions=config.cycles*64, fit_actions=config.cycles*64,
                           hold_actions=config.cycles*192, learning_shared=True,
                           active=len(b.live), active_coefficients=sum(c.coefficients.size for c in b.live.values()),
                           snapshot_count=len(b.snapshots), archived_coefficients_bytes=sum(
                               c.coefficients.nbytes+c.center.nbytes for c in b.snapshots.values()),
                           router_rows=b.score_rows, router_seconds=b.seconds,
                           fit_rows=life.fit_rows+edit.fit_rows, fits=life.fits+edit.fits,
                           search_rows=life.search_rows+edit.search_rows,
                           search_and_edit_seconds=life.search_seconds+edit.seconds,
                           optimizer_bytes=optimizer_bytes(model))
    audit, diags = [], []
    for cycle, j, candidate, frame, decision, grid in reviews:
        check = evaluator(frame["weights"], model.device)
        check_bank = Bank()
        check_bank.live = {c.identity: c for c in frame["cells"]}
        variant = frame["variant"]
        audit_seed = seed+95000+cycle*100+j*3
        checked, raw = independent(kind, variant, audit_seed, f"{config.name}/audit/{cycle}/{j}",
                                   check, check_bank, candidate, config.gate)
        for i, (r, block) in enumerate(raw.items()):
            regime = (variant, 1-variant, 0)[i]
            logged(block, folder/"evidence"/f"audit_{cycle}_{j}_{r}.npz", journal, "evaluator", kind,
                   regime, audit_seed+i, role=r)
        audit.append(dict(cycle=cycle, candidate=j, attempted=candidate.operation, actual_decision=decision,
                          parents=[snapshot_key(c) for c in candidate.parents],
                          children=[snapshot_key(c) for c in candidate.children], variant=variant,
                          audit=checked, grid=grid))
    for cell in live:
        versions = sorted(version for version in bank.snapshots if version[0]==cell.identity)
        original = bank.snapshots[versions[0]]
        born = bank.birth[versions[0]]
        fit_ids = set(original.evidence)
        fit_rows = [i for i, identity in enumerate(fit.ids) if identity in fit_ids]
        x, a, y = fit.batch(fit_rows)
        prior = evaluator(born["weights"], model.device)
        birth_residual = y-read_only.route(x, a, prior.predict(x, a)[0], cells=born["cells"])[0]
        retained = [c for c in live if c is not cell]
        live_residual = y-read_only.route(x, a, model.predict(x, a)[0], cells=retained)[0]
        from track_b_origin.concepts import Discovery
        refit = Discovery(config.gate)._fit(cell.identity, cell.revision, original.action, original.center,
                                           original.radius, key(x), live_residual, [fit.ids[i] for i in fit_rows])
        diags.append(dict(cell=snapshot_key(cell), original=snapshot_key(original),
                          original_description=original.description(), live_description=cell.description(),
                          fit_ids=refit.evidence, birth_residual=birth_residual, live_residual=live_residual,
                          birth_cycle=born["cycle"], birth_version=born["version"], live_version=model.updates,
                          conditions=[diagnostic(model, prior, cell, original, born["published"], live, refit,
                                                 data, variant) for variant, data in evaluation.items()]))
    prereg = preregister(live, fit, model, read_only)
    write_json(folder/"preregistered_roles.json", prereg)
    trials = [row for v in (0, 1) for row in functional(kind, v, seed+115000, model, live, prereg,
              lambda predictions: write_json(folder/f"functional_preregistered_{v}.json", predictions))]
    write_json(folder/"functional.json", trials)
    from .analysis import hypotheses
    for entry in diags:
        entry["hypotheses"] = hypotheses(entry["conditions"])
    write_json(folder/"diagnostics.json", diags)
    write_json(folder/"audit.json", audit)
    write_json(folder/"lineage.json", [dict(cell=c.description(), parents=bank.lineage[k],
                                           active=k[0] in bank.live and snapshot_key(bank.live[k[0]])==k,
                                           protected=k in bank.protected,
                                           creation_cycle=bank.birth[k]["cycle"],
                                           backbone_version=bank.birth[k]["version"]) for k, c in bank.snapshots.items()])
    plans = planning(config, model, bank, folder) if kind == "E2" else []
    transfers = transfer(config, model, bank, folder, journal) if kind in ("E0", "E1") else []
    write_json(folder/"decisions.json", events)
    return dict(config=asdict(config), run=config.name, final=final, costs=costs,
                model_parameters=model.parameters, model_updates=model.updates,
                model_inference_rows=model.inference_rows, fit_rows=len(fit),
                decisions=dict(Counter(e["decision"] for e in events if e["structure"]=="full")),
                online_rows=config.cycles*320, transfer=transfers, planning=plans,
                audit_labels=dict(Counter(row["audit"]["label"] for row in audit)),
                crossed_candidates=sum(row["grid"] is not None for row in audit), functional_rows=len(trials),
                diagnostic_cells=len(diags))

