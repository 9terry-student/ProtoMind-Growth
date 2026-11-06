"""Matched experience runs, transactional decisions and independent audits."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from track_b_origin.concepts import Gate
from track_b_origin.persistence import Journal, load_checkpoint, save_checkpoint, write_json
from track_b_origin.world_model import Predictor, WorldModel
from track_b_v02.evidence import Evidence
from track_b_v02.experiment import SEEDS, peak_rss, save_split
from track_b_v02.models import optimizer_bytes
from track_b_v03.experiment import train
from track_b_v03.lifecycle import Candidate, Edits, assess, proposed, reasons, snapshot_key
from track_b_v03.worlds import collect, extend

from . import alignment
from .adaptive import collect_validation
from .decision import blocked, frozen_report, gate_margins, measure, route, verdict
from .discovery import TracedDiscovery
from .representations import StableBank, fit_representation, latent_basis

MODES = ("residual", "anchored", "effect", "combined", "fixed_slots", "no_gate", "adaptive")
EDIT_FLAGS = ("REFIT", "REVISE", "SPLIT", "MERGE", "RETIRE")


@dataclass(frozen=True)
class Config:
    kind: str
    model_seed: int
    environment_seed: int
    cycles: int = 8
    gate: Gate = Gate()
    shadow: bool = False

    @property
    def name(self):
        return f"{self.kind}-m{self.model_seed}-e{self.environment_seed}"


def evidence_digest(data):
    hash_state = hashlib.sha256()
    for array in data.arrays():
        hash_state.update(np.ascontiguousarray(array).tobytes())
    hash_state.update("\n".join(data.ids).encode())
    return hash_state.hexdigest()


def weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.net.state_dict().items()}


def candidate_id(candidate):
    body = [candidate.operation, candidate.anchor,
            [[c.action, list(c.evidence)] for c in candidate.parents],
            [[c.action, list(c.evidence)] for c in candidate.children]]
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()[:24]


def options(model, bank, discovery, edits, fit, cycle, mode, basis, gate):
    before = tuple(bank.live.values())
    p = discovery.propose(model, bank, fit, cycle, False)
    if p is not None and (p.old is None or mode in ("no_gate", "fixed_slots")):
        candidates = [Candidate("CREATE" if p.old is None else "REVISE",
                                () if p.old is None else (p.old,), (p.cell,), p.anchor, p.priority)]
    else:
        candidates = []
    if before and mode not in ("no_gate", "fixed_slots"):
        focal = before[(cycle-2)%len(before)]
        candidates = edits.candidates(model, bank, focal, fit, EDIT_FLAGS)+candidates
    return [fit_representation(c, bank, model, fit, mode, basis, gate, discovery)
            if mode in ("anchored", "effect", "combined") else c for c in candidates]


def compress_trace(folder):
    raw = folder/"trace.jsonl"
    packed = folder/"trace.jsonl.gz"
    index = {}
    with raw.open("rb") as stream, packed.open("wb") as dest:
        with gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as zipped:
            shutil.copyfileobj(stream, zipped)
    with gzip.open(packed, "rb") as zipped, raw.open("rb") as stream:
        for number, row in enumerate(stream, 1):
            if row != zipped.readline():
                raise ValueError("Compressed trace changed a record")
            event = json.loads(row)
            evidence = event["evidence"] or {}
            if event["event"]=="DECISION":
                for cell in [*evidence["parents"], *evidence["proposed_children"]]:
                    index.setdefault(f'{evidence["mode"]}/{cell[0]}/{cell[1]}', []).append(number)
            elif event["event"]=="EXPERIENCE":
                index[evidence["prefix"]] = number
        if zipped.read(1):
            raise ValueError("Trailing compressed trace data")
    write_json(folder/"trace_index.json", index)
    return dict(raw_bytes=raw.stat().st_size, gzip_bytes=packed.stat().st_size,
                index_bytes=(folder/"trace_index.json").stat().st_size)


def version_diagnostics(model, final, banks, history):
    results = {}
    for mode, bank in banks.items():
        tests = []
        for identity, cell in bank.live.items():
            revisions = [c for (i, _), c in bank.snapshots.items() if i==identity]
            original = revisions[0]
            birth = bank.birth[snapshot_key(original)]
            native = Predictor().to(model.device).eval()
            native.load_state_dict(history[birth["cycle"]-1]["weights"])
            for role, data in final.items():
                x, a, y = data.arrays()
                inputs, actions = model.tensors(x, a)
                truth = torch.as_tensor(y, device=inputs.device)
                with torch.no_grad():
                    base = model.net(inputs, actions)[0]
                    prior = native(inputs, actions)[0]
                    p_old, r_old, _, _ = route(inputs, actions, prior, (original,))
                    p_now, r_now, _, _ = route(inputs, actions, base, (original,))
                    p_rev, r_rev, _, _ = route(inputs, actions, base, (cell,))
                    p_live, r_live, _, _ = route(inputs, actions, base, bank.live.values())
                    p_removed, _, _, _ = route(inputs, actions, base,
                                              [c for i,c in bank.live.items() if i!=identity])
                    # Preserve support and action for within-ID and across-version contrasts.
                    matched = (r_old>=0) & (r_now>=0) & (r_rev>=0)
                    use = (r_live==identity)
                    if not matched.any():
                        continue
                    error = lambda prediction: float((prediction[matched]-truth[matched]).square().mean())
                    old_effect = p_old[matched]-inputs[matched,:truth.shape[1]]
                    current_effect = p_rev[matched]-inputs[matched,:truth.shape[1]]
                    scale = max(float(old_effect.square().mean()), 1e-12)
                    identity_drift = float((old_effect-current_effect).square().mean())/scale
                    base_error = error(base)
                    local_error = error(p_rev)
                    row = dict(cell=snapshot_key(cell), original=snapshot_key(original), role=role,
                               action=cell.action, birth_version=birth["version"],
                               anchor_version=getattr(cell, "anchor_version", None),
                               support=int(matched.sum()), actual_routed=int(use.sum()),
                               evidence=[data.ids[i] for i in np.flatnonzero(matched.cpu().numpy())],
                               birth_backbone_mse=error(prior), birth_cell_mse=error(p_old),
                               current_backbone_mse=base_error, old_cell_current_mse=error(p_now),
                               current_cell_mse=local_error, live_mse=error(p_live),
                               removed_mse=error(p_removed), effect_drift_ratio=identity_drift,
                               identity_supported=identity_drift<=.25 and local_error<base_error)
                    if getattr(original, "reference", None) is not None:
                        from track_b_origin.representation import key
                        features = np.column_stack((np.ones(len(x)), key(x)-original.center))
                        approximation = torch.as_tensor(features@original.reference,
                                                        dtype=prior.dtype, device=prior.device)
                        row["compact_reference_mse_vs_full"] = float(
                            (approximation[matched]-prior[matched]).square().mean())
                        row["compact_reference_bytes"] = original.reference.nbytes
                        row["full_reference_weights_bytes"] = sum(t.numel()*t.element_size()
                                                                  for t in native.parameters())
                    tests.append(row)
        results[mode] = tests
    return results


def run(config, folder, device="cpu", resume=False, stop_at=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.model_seed)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    folder = Path(folder)
    evidence = folder/"evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    checkpoint = folder/"checkpoint.pt"
    model = WorldModel(device)
    modes = ("residual",) if config.shadow else MODES
    banks = {name: StableBank() for name in modes}
    discovery = {name: TracedDiscovery(config.gate, name) for name in modes}
    edits = {name: Edits(config.gate) for name in modes}
    fit, source = Evidence(), Evidence()
    frames, records, online = [], [], []
    basis, explained = None, None
    reserved, progress = set(), None
    start, prior_seconds = 0, 0.
    if resume:
        state = load_checkpoint(checkpoint, device)
        if state["config"]!=config:
            raise ValueError("Checkpoint config mismatch")
        model.restore(deepcopy(state["model"]))
        banks, discovery, edits = (state[k] for k in ("banks","discovery","edits"))
        for bank in banks.values():
            bank.restore_protection()
        fit, source, frames, records, online, basis, explained, reserved = (
            state[k] for k in ("fit","source","frames","records","online","basis","explained","reserved"))
        start, progress, prior_seconds = state["cycle"], state["trace"], state["seconds"]
    journal = Journal(folder/"trace.jsonl", config.name, progress)
    began = perf_counter()

    def archive(prefix, data, seed, role, variant):
        path = evidence/(hashlib.sha256(prefix.encode()).hexdigest()[:24]+".npz")
        save_split(path, data)
        digest = evidence_digest(data)
        journal.emit("EXPERIENCE", evidence=dict(prefix=prefix, path=path.relative_to(folder).as_posix(),
                     sha256=digest, ids=data.ids, rows=len(data), seed=seed, role=role, variant=variant))
        return digest

    try:
        for cycle in range(start+1, config.cycles+1):
            journal.step = cycle
            seed = config.environment_seed+100*cycle
            variant = int(config.kind in ("E0","E1") and cycle>3*config.cycles//4)
            prefix = f"{config.name}/c{cycle}"
            pools = {}
            for i, (role, regime) in enumerate((("train", variant), ("fit", variant), ("near", variant),
                                               ("robust", 1-variant), ("past", 0))):
                tag = f"{prefix}/{role}"
                pools[role] = collect(config.kind, regime, seed+i, tag, 2)
                online.append(archive(tag, pools[role], seed+i, role, regime))
            extend(fit, pools["fit"])
            extend(source, pools["train"])
            reserved.update(pools["train"].ids)
            reserved.update(pools["fit"].ids)
            if basis is None:
                x, _, y = fit.arrays()
                basis, explained = latent_basis(x, y)
            train(model, pools["train"], config.model_seed+cycle)
            frame_weights = weights(model)
            splits = {r:pools[r] for r in ("near", "robust", "past")}
            for name in modes:
                bank = banks[name]
                before = tuple(bank.live.values())
                candidates = options(model, bank, discovery[name], edits[name], fit, cycle, name,
                                     basis, config.gate)
                if name=="residual":
                    frames.append(dict(cycle=cycle, weights=frame_weights, before=before,
                                       candidates=candidates, splits=splits, protected=tuple(bank.protected)))
                candidates_rows = []
                for i, candidate in enumerate(candidates):
                    tag = f"{prefix}/{name}/candidate{i}"
                    stats, _ = measure(model.net, splits, before, candidate, reserved, details=True)
                    margins = gate_margins(stats, config.gate, candidate)
                    guard = blocked(candidate, bank.protected)
                    raw = verdict(margins, blocked=guard)
                    alternatives = dict(hard=raw, safety=verdict(margins, 1e-5, blocked=guard),
                                        abstain=verdict(margins, 1e-5, True, blocked=guard))
                    audit = None
                    validations = {}
                    if name in ("residual", "adaptive") and not config.shadow:
                        validation_seed = seed+10000+i*20
                        if name=="residual":
                            validations["matched_fixed"] = collect_validation(
                                config, model, bank, before, candidate, variant, validation_seed,
                                tag+"/fixed", reserved, archive, False)
                        validations["sequential"] = collect_validation(
                            config, model, bank, before, candidate, variant, validation_seed,
                            tag+"/sequential", reserved, archive, True)
                    if name=="residual":
                        # The original v0.3 arithmetic and gate on exactly this fitted
                        # candidate and incumbent bank. The online v0.3 replay is separate.
                        from track_b_v03.lifecycle import Bank
                        legacy_bank = Bank()
                        legacy_stats = assess(model, legacy_bank, splits, before, candidate, reserved)
                        why = reasons(legacy_stats, config.gate, retirement=candidate.operation=="RETIRE")
                        if candidate.operation=="SPLIT" and min(legacy_stats["near"]["child_support"].values())<4:
                            why.append("child_low_support")
                        if guard:
                            why.append("protected_reference")
                        alternatives["v03_gate"] = "REJECT" if why else "APPROVE"
                    gate_decision = (validations["sequential"]["decision"] if name=="adaptive" else
                                     "APPROVE" if name=="no_gate" else raw)
                    if not config.shadow or gate_decision=="APPROVE":
                        roles = {}
                        for j, (role, regime) in enumerate((("near", variant), ("robust", 1-variant), ("past", 0))):
                            audit_seed = seed+20000+i*40+j
                            audit_tag = f"{tag}/audit/{role}"
                            roles[role] = collect(config.kind, regime, audit_seed, audit_tag, 4)
                            archive(audit_tag, roles[role], audit_seed, "audit_"+role, regime)
                        audit_stats, _ = measure(model.net, roles, before, candidate, reserved)
                        audit_margins = gate_margins(audit_stats, config.gate, candidate)
                        audit = dict(label=("unresolved" if audit_stats["near"]["support"]<config.gate.min_local_rows
                                             else "useful" if verdict(audit_margins, blocked=guard)=="APPROVE"
                                             else "harm"),
                                     margins=audit_margins, stats=audit_stats)
                    candidates_rows.append(dict(candidate=candidate, candidate_id=candidate_id(candidate),
                        rank=i+1, priority=candidate.priority, attempted=candidate.operation, anchor=candidate.anchor,
                        parents=[snapshot_key(c) for c in candidate.parents],
                        proposed_children=[snapshot_key(c) for c in candidate.children],
                        children=[c.description() for c in candidate.children], stats=stats, margins=margins,
                        alternatives=alternatives, eligibility=gate_decision, validation=validations,
                        audit=audit, protected_retirement=guard))
                winner = next((r for r in candidates_rows if r["eligibility"]=="APPROVE"), None)
                if winner is not None:
                    bank.publish_candidate(winner["candidate"], dict(cycle=cycle, version=model.updates))
                    if not bank.protected and bank.live:
                        bank.protected.add(snapshot_key(next(iter(bank.live.values()))))
                competitors = [{k:r[k] for k in ("candidate_id","rank","attempted","priority","eligibility")}
                               for r in candidates_rows]
                journal.emit("SEARCH", evidence=dict(mode=name, cycle=cycle, version=model.updates,
                            search=discovery[name].search, edit_candidates=competitors,
                            incumbents=[snapshot_key(c) for c in before]))
                for row in candidates_rows:
                    candidate = row.pop("candidate")
                    applied = row is winner
                    row.update(mode=name, cycle=cycle, version=model.updates, device=device,
                               model_seed=config.model_seed, environment_seed=config.environment_seed,
                               decision=candidate.operation if applied else
                               "HOLD" if row["eligibility"]=="APPROVE" else row["eligibility"],
                               applied_revisions=row["proposed_children"] if applied else [],
                               competitors=[r for r in competitors if r["candidate_id"]!=row["candidate_id"]],
                               reason=("published" if applied else "competing_transaction" if
                                       row["eligibility"]=="APPROVE" else "gate_or_insufficient_evidence"))
                    journal.emit("DECISION", candidate.anchor or None,
                                 (candidate.parents or candidate.children)[0].identity, evidence=row)
                    records.append({k:row[k] for k in ("candidate_id","mode","cycle","version","rank","attempted",
                                   "parents","proposed_children","decision","eligibility","applied_revisions",
                                   "margins","alternatives")} | {
                                   "audit":audit_label(row), "validation":validation_summary(row)})
            journal.emit("CHECKPOINT", evidence=dict(cycle=cycle, version=model.updates))
            save_checkpoint(checkpoint, dict(config=config, cycle=cycle, trace=journal.state(),
                            seconds=prior_seconds+perf_counter()-began, model=model.state(), banks=banks,
                            discovery=discovery, edits=edits, fit=fit, source=source, frames=frames,
                            records=records, online=online, basis=basis, explained=explained,
                            reserved=reserved), device)
            if stop_at==cycle and cycle<config.cycles:
                return
        result = finish(config, folder, model, banks, discovery, edits, frames, records, online,
                        source, basis, explained, archive, journal, prior_seconds, began)
    finally:
        journal.file.close()
    result["trace"] = compress_trace(folder)
    write_json(folder/"result.json", result)
    return result


def audit_label(row):
    return row["audit"]["label"] if row["audit"] else None


def validation_summary(row):
    return {k:dict(decision=v["decision"], actions=v["actions"], seconds=v["seconds"],
                   stage_count=len(v["stages"])) for k,v in row["validation"].items()}


def finish(config, folder, model, banks, discovery, edits, frames, records, online, source, basis,
           explained, archive, journal, prior_seconds, began):
    journal.step = config.cycles+1
    final = {}
    outcomes = {}
    early = Predictor().to(model.device).eval()
    early.load_state_dict(frames[max(0, config.cycles//2-1)]["weights"])
    for variant, label in enumerate(("return", "shift")):
        seed = config.environment_seed+80000+variant
        prefix = f"{config.name}/final/{label}"
        data = collect(config.kind, variant, seed, prefix, 12)
        archive(prefix, data, seed, "final", variant)
        final[label] = data
        x, a, y = data.arrays()
        inputs, actions = model.tensors(x, a)
        with torch.no_grad():
            target = torch.as_tensor(y, device=model.device)
            base = model.net(inputs, actions)[0]
            frozen = early(inputs, actions)[0]
            outcomes[label] = {}
            for name, bank in [("noncell", StableBank()), *banks.items()]:
                started = perf_counter()
                pred, ids, _, delta = route(inputs, actions, base, bank.live.values())
                elapsed = perf_counter()-started
                old, old_ids, _, _ = route(inputs, actions, frozen, bank.live.values())
                row = dict(mse=float((pred-target).square().mean()), frozen_mse=float((old-target).square().mean()),
                           routing_changes_backbone_freeze=int((ids!=old_ids).sum()),
                           routed=int((ids>=0).sum()), inference_seconds=elapsed,
                           reconstructed_max=float((pred-(base+delta)).abs().max()))
                outcomes[label][name] = row
                journal.emit("USE", evidence=dict(mode=name, role=label, ids=data.ids,
                             selected=ids.cpu().numpy(), active=[snapshot_key(c) for c in bank.live.values()],
                             predictions=pred.cpu().numpy(), outcomes=y, backbone=base.cpu().numpy()))
    frozen = None if config.shadow else frozen_report(frames, config.gate, model.device)
    if frozen is not None:
        write_json(folder/"frozen_replay.json", frozen)
    diagnostics = {} if config.shadow else version_diagnostics(model, final, banks, frames)
    write_json(folder/"concept_identity.json", diagnostics)
    if not config.shadow:
        from .interventions import causal_probe, compare_identity
        write_json(folder/"functional_identity_pairs.json", compare_identity(model, banks, final["return"]))
        causal = causal_probe(config, model, banks["residual"],
                              lambda plan: write_json(folder/"causal_plans_before_scoring.json", plan))
        write_json(folder/"causal_interventions.json", causal)
    transferred = None
    if config.kind=="E2" and not config.shadow:
        def preregister(kind, plan):
            write_json(folder/f"{kind}_plans_before_scoring.json", plan)

        transferred = alignment.experiment(config, model, banks["combined"], source, basis, archive, preregister)
        for condition, row in transferred["conditions"].items():
            journal.emit("TRANSFER_REVALIDATION", evidence=dict(mode="combined", condition=condition,
                         alignment=row["alignment_matrix"], validations=row["validations"],
                         revisions=row["revision_validations"], independent=row["independent_identity_audit"]))
        write_json(folder/"alignment.json", transferred)
    costs = {}
    for name, bank in banks.items():
        archive_bytes = sum(sum(a.nbytes for a in (c.center, c.coefficients, getattr(c,"reference",None),
                             getattr(c,"basis",None),getattr(c,"offset",None)) if a is not None)
                            for c in bank.snapshots.values())
        live = list(bank.live.values())
        costs[name] = dict(parameters=model.parameters, active=len(live),
                           learned_head_coefficients=sum(c.coefficients.size for c in live),
                           snapshot_bytes=archive_bytes,
                           anchor_bytes=sum(c.reference.nbytes for c in bank.snapshots.values()
                                            if getattr(c,"reference",None) is not None),
                           snapshots=len(bank.snapshots), search_rows=discovery[name].search_rows+edits[name].search_rows,
                           fits=discovery[name].fits+edits[name].fits,
                           fit_rows=discovery[name].fit_rows+edits[name].fit_rows,
                           search_and_edit_seconds=discovery[name].search_seconds+edits[name].seconds,
                           router_candidate_rows=bank.score_rows, router_seconds=bank.seconds)
    lineage = {name:[dict(cell=c.description(), parents=bank.lineage[k], birth=bank.birth[k],
                          protected=k in bank.protected, active=bank.live.get(k[0]) is c)
                     for k,c in bank.snapshots.items()] for name,bank in banks.items()}
    write_json(folder/"lineage.json", lineage)
    write_json(folder/"decisions.json", records)
    return dict(config=asdict(config), device=model.device, torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu_name=torch.cuda.get_device_name(model.device) if model.device.startswith("cuda") else None,
                online_hashes=online, initial_cells=0, external_concepts=0, pretrained_weights=0,
                final=outcomes, costs=costs, optimizer_bytes=optimizer_bytes(model),
                model_parameters=model.parameters, model_updates=model.updates, training_rows=model.rows,
                common_online_actions=config.cycles*320, replay_bytes=source.logical_bytes(),
                cpu_peak_rss_bytes=peak_rss(), checkpoint_bytes=(folder/"checkpoint.pt").stat().st_size,
                gpu_peak_bytes=torch.cuda.max_memory_allocated(model.device)
                if model.device.startswith("cuda") else None,
                gpu_reserved_bytes=torch.cuda.max_memory_reserved(model.device)
                if model.device.startswith("cuda") else None,
                decisions=dict(Counter(r["decision"] for r in records if r["mode"]=="residual")),
                latent_explained_variance=explained, wall_seconds=prior_seconds+perf_counter()-began)

