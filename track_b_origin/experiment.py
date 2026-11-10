"""Run one isolated arm. Environment metadata is confined to the driver and evaluator."""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .agent import Agent
from .analysis import causal, dataset, metrics
from .baselines import ARMS
from .concepts import Discovery, Gate
from .environment import EPISODE, World
from .persistence import Journal, load_checkpoint, save_checkpoint, write_json
from .representation import advance, initial


@dataclass(frozen=True)
class Config:
    kind: str
    arm: str
    model_seed: int
    environment_seed: int
    steps: int = 1024
    trace: bool = True
    gate: Gate = Gate()

    @property
    def identifier(self):
        return f"{self.kind}-{self.arm}-m{self.model_seed}-e{self.environment_seed}"


def execute(config, folder, device="cpu", *, resume=False, stop_at=None):
    if config.steps < 128 or config.steps % 128:
        raise ValueError("steps must be a positive multiple of 128")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data_dir = folder/"splits"
    data_dir.mkdir(exist_ok=True)
    checkpoint = folder/"checkpoint.pt"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if str(device).startswith("cuda"):
        torch.cuda.set_device(device)
    torch.manual_seed(config.model_seed)
    arm = ARMS[config.arm]
    agent = Agent(device, arm.policy, config.model_seed, arm.learn)
    env_seed = config.environment_seed
    start = 0
    drift = (config.steps*3//4//32)*32
    world = World(config.kind, env_seed)
    history = initial(world.reset())
    discovery = Discovery(config.gate)
    count, phase_count, uses, reused, seen = Counter(), Counter(), Counter(), Counter(), set()
    curve = {}
    previous_seconds = 0.
    if resume:
        saved = load_checkpoint(checkpoint, device)
        if saved["config"] != config:
            raise ValueError("Checkpoint configuration differs")
        (start, world, history, discovery, count, phase_count, uses, reused, seen, curve, previous_seconds,
         agent.replay, agent.bank, agent.policy, agent.replay_rng) = saved["state"]
        agent.model.restore(saved["model"])
    journal = Journal(folder/"trace.jsonl", config.identifier, saved["trace"] if resume else None, config.trace)
    began = perf_counter()
    try:
        return _loop(config, arm, agent, world, history, discovery, count, phase_count, uses, reused, seen,
                     curve, journal, folder, data_dir, checkpoint, device, start, drift, previous_seconds,
                     began, resume, stop_at)
    finally:
        journal.file.close()


def _loop(config, arm, agent, world, history, discovery, count, phase_count, uses, reused, seen, curve,
          journal, folder, data_dir, checkpoint, device, start, drift, previous_seconds, began, resume, stop_at):
    emit = journal.emit
    es = config.environment_seed
    def split(name, offset, variant, episodes=10):
        data = dataset(config.kind, es+offset, variant, name, episodes)
        data.save(data_dir/(name+".npz"))
        return data

    def save(step, experience_id):
        emit("MEMORY_CHECKPOINT", experience_id, before=step, after=step,
             evidence=dict(file=checkpoint.name, live={i:c.revision for i,c in agent.bank.live.items()}))
        state = (step, world, history, discovery, count, phase_count, uses, reused, seen, curve,
                 previous_seconds+perf_counter()-began, agent.replay, agent.bank, agent.policy, agent.replay_rng)
        save_checkpoint(checkpoint, dict(config=config, state=state, model=agent.model.state(),
                                         trace=journal.state()), device)

    monitor = split("monitor", 10_000, 0, 6)
    shift_monitor = split("shift_monitor", 20_000, 1, 6)
    if resume:
        journal.step = start
        emit("MODEL_RESTORED", agent.replay.ids[-1], before="disk", after="online",
             evidence=dict(checkpoint_step=start, live={i:c.revision for i,c in agent.bank.live.items()}))
    else:
        write_json(folder/"config.json", dict(config=asdict(config), device=device, initial_cells=len(agent.bank.live),
                                            policy_seed=config.model_seed+1, replay_seed=config.model_seed+2,
                                            drift_step=drift, external_labels=0))
        curve[0] = [metrics(agent, monitor), metrics(agent, shift_monitor)]

    for t in range(start, config.steps):
        journal.step = t+1
        if t == drift:
            world = World(config.kind, es+30_000, 1)
        if t % EPISODE == 0:
            history = initial(world.reset())
        experience = f"{config.identifier}/online/{t+1}"
        emit("OBSERVATION", experience, evidence=dict(history=history, seed=world.seed, episode_step=t%EPISODE))
        mean, variance, latent, base, selected, routing, cells = agent.options(history)
        emit("PREDICTION", experience, evidence=dict(mean=mean, base=base, variance=variance, latent=latent,
             router_cells=[(c.identity, c.revision) for c in cells], router_scores=routing, selected=selected))
        action, scores, estimates, random_draw = agent.policy.select(history, mean)
        identity = int(selected[action])
        cell = agent.bank.live.get(identity)
        margin = None
        if routing.shape[1]:
            order = sorted(routing[action], reverse=True)
            margin = float(order[0]-(order[1] if len(order)>1 else 0.))
        emit("ACTION_SELECTED", experience, cell.identity if cell else None,
             evidence=dict(action=action, policy=arm.policy, scores=scores, estimates=estimates,
                           randomized=random_draw, router_margin=margin, revision=cell.revision if cell else None))
        bucket = agent.policy.bin(history)
        if cell:
            revision = (cell.identity, cell.revision)
            other_context = any(k[:2] == revision and k[2:] != (bucket, world.variant) for k in seen)
            context = (*revision, bucket, world.variant)
            uses[cell.identity] += 1
            emit("CONCEPT_ACTIVATED", experience, cell.identity, evidence=dict(
                 revision=cell.revision, action=action, correction=mean[action]-base[action],
                 contributed=bool(np.any(mean[action] != base[action])), scored_branch=not random_draw))
            if context not in seen and other_context:
                reused[cell.identity] += 1
                emit("CONCEPT_REUSED", experience, cell.identity, evidence=dict(
                     revision=cell.revision, numeric_context=bucket, evaluator_variant=world.variant))
            seen.add(context)
        category, regime = world.audit(action)
        observed = world.step(action)
        emit("ACTION_EXECUTED", experience, cell.identity if cell else None, before=history[:len(observed)],
             after=observed, evidence=dict(action=action, source="policy_online", seed=world.seed,
                                           audit_category=category, evaluator_regime=regime))
        squared = (mean[action]-observed)**2
        emit("PREDICTION_ERROR", experience, cell.identity if cell else None, evidence=dict(
             mse=float(squared.mean()), squared=squared, base_mse=float(((base[action]-observed)**2).mean())))
        loss = agent.learn(history, action, observed, mean[action], experience)
        if loss is not None:
            emit("WORLD_MODEL_UPDATED", experience, before=agent.model.updates-1, after=agent.model.updates,
                 evidence=dict(loss=loss, total_training_rows=agent.model.rows))
        count[category] += 1
        phase_count[f"{world.variant}/{category}"] += 1
        history = advance(history, action, observed)
        step = t+1
        if arm.generate and step % 128 == 0:
            fold = step//128
            validation = split(f"hold_{fold:02}", 40_000+fold, world.variant)
            transfer = split(f"hold_transfer_{fold:02}", 50_000+fold, 1-world.variant)
            protected = split(f"hold_past_{fold:02}", 60_000+fold, 0)
            discovery.review(agent, validation, transfer, protected, emit, experience)
        if step in {128, drift, config.steps//2, config.steps}:
            curve[step] = [metrics(agent, monitor), metrics(agent, shift_monitor)]
        if step % 128 == 0 or step == stop_at:
            save(step, experience)
        if step == stop_at and step < config.steps:
            return None

    final = split("final", 80_000, 0, 16)
    transfer = split("transfer_final", 90_000, 2, 16)
    final_metrics = metrics(agent, final)
    transfer_metrics = metrics(agent, transfer)
    off = metrics(agent, final, no_cells=True)
    off_transfer = metrics(agent, transfer, no_cells=True)
    trials = causal(agent, final, config.kind, es+95_000, 0) if arm.generate else None
    if trials is not None:
        write_json(folder/"interventions.json", trials)
        write_json(folder/"transfer_interventions.json",
                   causal(agent, transfer, config.kind, es+96_000, 2, episodes=0))
    journal.state()
    experience_hash = hashlib.sha256()
    for x, a, y in zip(agent.replay.x, agent.replay.a, agent.replay.y):
        experience_hash.update(x.tobytes())
        experience_hash.update(bytes([a]))
        experience_hash.update(y.tobytes())
    increase = {str(c): curve[config.steps][0]["category_mse"][c]-loss
                for c, loss in curve[drift][0]["category_mse"].items()}
    evaluator_steps = 0
    for path in data_dir.glob("*.npz"):
        with np.load(path) as archive:
            evaluator_steps += len(archive["action"])
    result = dict(run=config.identifier, config=asdict(config), device=device, torch=str(torch.__version__),
                  gpu_name=torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
                  gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None,
                  initial_cells=0, experiences=len(agent.replay), experience_sha256=experience_hash.hexdigest(),
                  external_labels=0, pattern_counts=dict(count), phase_counts=dict(phase_count),
                  state_diversity=len(set(tuple(np.floor(x[:6]*3).astype(int)) for x in agent.replay.x)),
                  curve=curve, final=final_metrics, transfer=transfer_metrics, same_replay_cell_off=off,
                  same_replay_transfer_cell_off=off_transfer, forgetting_mse_by_category=increase,
                  learning_mse_shift=curve[config.steps][1]["mse"]-curve[drift][1]["mse"],
                  live={i:c.description() for i,c in agent.bank.live.items()},
                  candidate_id_count=agent.bank.next_id-1, approved_revisions=len(agent.bank.snapshots),
                  activation_counts=dict(uses), distinct_context_reuse_counts=dict(reused),
                  learning_steps=agent.model.updates, train_rows=agent.model.rows,
                  inference_rows=agent.model.inference_rows, trainable_parameters=agent.model.parameters,
                  live_residual_coefficients=sum(c.coefficients.size for c in agent.bank.live.values()),
                  snapshot_coefficient_bytes=sum(c.coefficients.nbytes for c in agent.bank.snapshots.values()),
                  candidate_ridge_fits=discovery.fits, candidate_fit_rows=discovery.fit_rows,
                  hold_reviews=discovery.reviews, review_seconds=discovery.seconds,
                  wall_seconds=previous_seconds+perf_counter()-began, trace_seconds=journal.seconds,
                  trace_bytes=(folder/"trace.jsonl").stat().st_size, trace_events=journal.count,
                  checkpoint_bytes=checkpoint.stat().st_size,
                  evaluator_dataset_steps=evaluator_steps,
                  branch_steps=trials["branch_environment_steps"] if trials else 0)
    write_json(folder/"result.json", result)
    return result

