"""Origin v0.2 driver. Simulator handles and evaluator datasets remain here."""
from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from track_b_origin.agent import Agent
from track_b_origin.analysis import dataset
from track_b_origin.concepts import Gate
from track_b_origin.environment import ACTIONS, EPISODE, World
from track_b_origin.persistence import Journal, load_checkpoint, save_checkpoint, write_json
from track_b_origin.representation import advance, initial
from .evidence import APPROVAL, BLOCKS, CountedRegistry, Evidence, Lifecycle, validation_action
from .models import dense_model, optimizer_bytes
from .progress import ProbePolicy

CYCLE = len(BLOCKS)*EPISODE
ARMS = {
    "external": ("external", "progress", "dynamic"),
    "self": ("self", "progress", "dynamic"),
    "active": ("active", "progress", "dynamic"),
    "random": ("self", "random", "dynamic"),
    "error": ("self", "error", "dynamic"),
    "probe": ("self", "probe_progress", "dynamic"),
    "robust": ("self", "robust_progress", "dynamic"),
    "structure": ("external", "random", "dynamic"),
}
STRUCTURES = ("dynamic", "fixed_slots", "fixed_geometry", "no_gate", "noncell", "no_generation", "capacity")
SEEDS = ((137, 2101), (271, 3301), (389, 4901))


@dataclass(frozen=True)
class Config:
    kind: str
    arm: str
    model_seed: int
    environment_seed: int
    steps: int = 1024
    stage: str = "confirm"
    gate: Gate = Gate()

    @property
    def name(self):
        return f"{self.kind}-{self.arm}-m{self.model_seed}-e{self.environment_seed}"


@dataclass
class Run:
    world: World
    past: World
    history: np.ndarray
    rng: np.random.Generator
    policy: ProbePolicy
    banks: dict
    lifecycles: dict
    evidence: dict = field(default_factory=lambda: {r: Evidence() for r in set(BLOCKS)})
    window: Evidence = field(default_factory=Evidence)
    proposals: dict = field(default_factory=dict)
    reviews: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    probe_order: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    role_counts: Counter = field(default_factory=Counter)
    actions: Counter = field(default_factory=Counter)
    support_actions: Counter = field(default_factory=Counter)
    visits: set = field(default_factory=set)
    predictable_visits: set = field(default_factory=set)
    previous_seconds: float = 0.
    experience_hash: str = ""


def frozen_weights(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.net.state_dict().items()}


def peak_rss():
    if platform.system() == "Windows":
        import ctypes
        from ctypes import wintypes

        class Memory(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak", "working", "quota_peak", "quota", "page_peak", "page", "swap", "swap_peak")]
        info = Memory()
        info.size = ctypes.sizeof(info)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(Memory), wintypes.DWORD)
        if get_info(get_process(), ctypes.byref(info), info.size):
            return info.peak
        return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if platform.system() == "Darwin" else rss*1024


def execute(config, folder, device="cpu", *, resume=False, stop_at=None):
    if config.steps < CYCLE or config.steps % CYCLE:
        raise ValueError("steps must be a positive multiple of one collection cycle")
    from .evaluation import evaluate

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"splits").mkdir(exist_ok=True)
    checkpoint = folder/"checkpoint.pt"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(config.model_seed)
    source, policy_name, _ = ARMS[config.arm]
    agent = Agent(device, policy_name, config.model_seed)
    capacity = dense_model(device, config.model_seed) if config.arm == "structure" else None
    structures = STRUCTURES if capacity else ("dynamic",)
    es = config.environment_seed
    world = World(config.kind, es)
    state = Run(world, World(config.kind, es+36_000), initial(world.reset()),
                np.random.default_rng(config.model_seed+3), ProbePolicy(policy_name, config.model_seed+1),
                {s: CountedRegistry() for s in structures}, {s: Lifecycle(config.gate, s) for s in structures})
    first = 0
    restored_trace = None
    if resume:
        saved = load_checkpoint(checkpoint, device)
        if config != saved["config"]:
            raise ValueError("Checkpoint configuration differs")
        first, state, restored_trace = saved["step"], saved["state"], saved["journal"]
        agent.model.restore(saved["model"])
        agent.replay_rng = saved["replay_rng"]
        if capacity:
            capacity.restore(saved["capacity"])
    agent.bank = state.banks["dynamic"]
    agent.policy = state.policy
    agent.replay = state.evidence["train"]
    journal = Journal(folder/"trace.jsonl", config.name, restored_trace)
    start = perf_counter()
    try:
        if resume:
            journal.step = first
            journal.emit("MODEL_RESTORED", evidence={"step": first, "updates": agent.model.updates})
        else:
            write_json(folder/"config.json", dict(config=asdict(config), device=device, torch=str(torch.__version__),
                       platform=platform.platform(), initial_cells=0, external_labels=0,
                       block_roles=BLOCKS, probe_seed=config.model_seed+3, replay_seed=config.model_seed+2))
            state.frames.append(frame(agent, 0))
        for t in range(first, config.steps):
            journal.step = t+1
            interact(config, source, agent, capacity, state, t, journal)
            step = t+1
            if step % CYCLE == 5*EPISODE:
                prepare(config, source, agent, state, journal)
            if step % CYCLE == 0:
                review(config, source, agent, state, step//CYCLE, folder/"splits", journal)
                frozen = frame(agent, step)
                frozen["window"] = state.window
                state.frames.append(frozen)
                state.window = Evidence()
            if step % CYCLE == 0 or step == stop_at:
                journal.emit("MEMORY_CHECKPOINT", evidence=dict(step=step, updates=agent.model.updates))
                state.previous_seconds += perf_counter()-start
                start = perf_counter()
                save_checkpoint(checkpoint, dict(config=config, step=step, state=state, journal=journal.state(),
                                                model=agent.model.state(), replay_rng=agent.replay_rng,
                                                capacity=capacity.state() if capacity else None), device)
            if step == stop_at and step < config.steps:
                return None

        for role, evidence in state.evidence.items():
            if len(evidence):
                save_split(folder/"splits"/f"online_{role}.npz", evidence)
        write_json(folder/"self_probe.json", state.policy.snapshots)
        costs = {s: cost(state, s, capacity if s == "capacity" else agent.model) for s in structures}
        online_seconds = state.previous_seconds + perf_counter()-start
        result = evaluate(config, agent, capacity, state, folder)
        result.update(run=config.name, config=asdict(config), device=device, torch=str(torch.__version__),
                      gpu_name=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                      gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None,
                      process_peak_rss=peak_rss(), initial_cells=0, external_labels=0, experiences=config.steps,
                      experience_sha256=state.experience_hash, counts=state.counts, roles=state.role_counts,
                      actions=state.actions, state_diversity=len(state.visits),
                      predictable_diversity=len(state.predictable_visits), costs=costs,
                      validation_actions=state.actions["targeted"], probe_action_order=state.probe_order,
                      wall_seconds=state.previous_seconds+perf_counter()-start, online_seconds=online_seconds,
                      probe_seconds=agent.policy.probe_seconds, trace_seconds=journal.seconds,
                      trace_bytes=(folder/"trace.jsonl").stat().st_size, checkpoint_bytes=checkpoint.stat().st_size,
                      split_bytes=sum(p.stat().st_size for p in (folder/"splits").glob("*.npz")))
        write_json(folder/"result.json", result)
        return result
    finally:
        journal.file.close()


def interact(config, source, agent, capacity, state, t, journal):
    role = BLOCKS[(t % CYCLE)//EPISODE]
    drift = (config.steps*3//4//CYCLE)*CYCLE
    if t == drift and t:
        state.world = World(config.kind, config.environment_seed+30_000, 1)
    world = state.past if role == "past" else state.world
    if t % EPISODE == 0:
        state.history = initial(world.reset())
        if role == "probe" and not len(state.evidence["probe"]):
            state.probe_order = state.rng.permutation(np.arange(EPISODE) % ACTIONS).tolist()
    history = state.history
    experience = f"{config.name}/online/{t+1}"
    mean, var, latent, base, selected, routing, cells = agent.options(history)
    pending = state.proposals.get("dynamic")
    targeting = source == "active" and pending is not None and role == "near"
    if role == "probe" and t < CYCLE:
        action = int(state.probe_order[t % EPISODE])
        decision = dict(rule="balanced_self_probe")
    elif targeting:
        actions = [state.support_actions[a] for a in range(ACTIONS)]
        action, utility, direct, next_support, random = validation_action(
            history, mean, base, agent.bank, pending.cell, actions, state.rng)
        state.support_actions[action] += 1
        state.actions["targeted"] += 1
        decision = dict(rule="candidate_test", candidate=pending.cell.identity, utility=utility,
                        disagreement=direct, predicted_support=next_support, randomized=random)
    else:
        action, scores, estimates, random = agent.policy.select(history, mean)
        decision = dict(rule=agent.policy.name, scores=scores, estimates=estimates, randomized=random)
    identity = int(selected[action])
    cell = agent.bank.live.get(identity)
    category, regime = world.audit(action)
    observed = world.step(action)
    mse = float(((mean[action]-observed)**2).mean())
    journal.emit("TRANSITION", experience, identity if cell else None, evidence=dict(
        episode=t//EPISODE, role=role, source="policy_online", history=history, action=action,
        observed=observed, means=mean, backbone=base, variance=var, latent=latent,
        route_scores=routing, route_candidates=[(c.identity, c.revision) for c in cells],
        selected=selected, revision=cell.revision if cell else None, decision=decision, mse=mse,
        audit_category=category, evaluator_variant=world.variant, evaluator_regime=regime))
    state.window.add(history, action, observed, experience)
    state.evidence[role].add(history, action, observed, experience)
    state.counts[category] += 1
    state.role_counts[role] += 1
    state.actions[f"action_{action}"] += 1
    state.actions["noise_targeted" if targeting else "noise_other"] += int(category == "noise")
    state.visits.add(tuple(np.floor(history[:6]*3).astype(int)))
    if category != "noise":
        state.predictable_visits.add(tuple(np.floor(history[:5]*3).astype(int)))
    state.experience_hash = sha256(bytes.fromhex(state.experience_hash)+history.tobytes()
                                  +bytes([action])+observed.tobytes()).hexdigest()
    if role == "train":
        agent.policy.observe(history, action, mse)
        replay = agent.replay
        n = len(replay)
        if n >= 16 and n % 2 == 0:
            indices = agent.replay_rng.integers(n, size=32)
            indices[0] = n-1
            batch = replay.batch(indices)
            loss = agent.model.train_batch(*batch)
            cap_loss = capacity.train_batch(*batch) if capacity else None
            journal.emit("WORLD_MODEL_UPDATED", experience, evidence=dict(loss=loss, capacity_loss=cap_loss,
                         train_ids=[replay.ids[i] for i in indices], updates=agent.model.updates))
    state.history = advance(history, action, observed)


def prepare(config, source, agent, state, journal):
    cycle = journal.step//CYCLE+1
    for name, life in state.lifecycles.items():
        proposal = life.propose(agent.model, state.banks[name], state.evidence["fit"], cycle, source == "active")
        if proposal is not None:
            state.proposals[name] = proposal
            journal.emit("CONCEPT_PROPOSED", proposal.anchor, proposal.cell.identity, evidence=dict(
                structure=name, trigger=proposal.trigger, priority=proposal.priority,
                prior_revision=proposal.old.revision if proposal.old else None, cell=proposal.cell.description()))
    probe = state.evidence["probe"]
    x, a, y = probe.batch(range(EPISODE))
    mean = agent.model.predict(x, a)[0]
    mean = agent.bank.route(x, a, mean)[0]
    agent.policy.measure(probe.ids[:EPISODE], a, mean, y, journal.step)
    journal.emit("SELF_PROBE", evidence=agent.policy.snapshots[-1])


def save_split(path, split):
    x, a, y = split.arrays()
    np.savez_compressed(path, history=x, action=a, next_observation=y, id=split.ids)


def review(config, source, agent, state, cycle, data_dir, journal):
    splits = []
    if any(s != "no_gate" for s in state.proposals):
        for j, role in enumerate(APPROVAL):
            if source == "external":
                variant = state.world.variant if role == "near" else 1-state.world.variant if role == "robust" else 0
                name = f"external_{cycle}_{role}"
                split = dataset(config.kind, config.environment_seed+40_000+100*cycle+j, variant, name, 1)
                split.save(data_dir/(name+".npz"))
            else:
                split = Evidence()
                evidence = state.evidence[role]
                for i in range(len(evidence)-EPISODE, len(evidence)):
                    split.add(evidence.x[i], evidence.a[i], evidence.y[i], evidence.ids[i])
            splits.append(split)
    if source != "external":
        reserved = {i for role in ("train", "fit", "probe") for i in state.evidence[role].ids}
        if reserved.intersection(i for split in splits for i in split.ids):
            raise ValueError("Approval split includes learning or probe experience")
    for name, proposal in state.proposals.items():
        life, bank = state.lifecycles[name], state.banks[name]
        decision, stats, before, after = life.judge(agent.model, bank, proposal, splits, name != "no_gate")
        event = dict(structure=name, source=source, decision=decision, cycle=cycle,
                     context_variant=state.world.variant, cell=proposal.cell.description(), **stats)
        journal.emit("CONCEPT_DECISION", proposal.anchor, proposal.cell.identity, evidence=event)
        state.reviews.append(dict(event=event, before=before, after=after, weights=frozen_weights(agent.model)))
    state.proposals.clear()


def frame(agent, step):
    return dict(step=step, weights=frozen_weights(agent.model), cells=list(agent.bank.live.values()),
                online_estimates=[agent.policy._estimate(None, a)[0] for a in range(ACTIONS)])


def cost(state, name, model):
    bank, life = state.banks[name], state.lifecycles[name]
    return dict(backbone_parameters=model.parameters, fit_coefficients=sum(c.coefficients.size for c in bank.live.values()),
                geometry_scalars=sum(c.center.size+1 for c in bank.live.values()),
                fit_budget_rows=life.reviews*life.gate.neighbors, fits=life.fits, fit_rows=life.fit_rows,
                search_distance_rows=life.search_rows, router_score_rows=bank.score_rows,
                search_seconds=life.search_seconds, review_seconds=life.seconds, optimizer_bytes=optimizer_bytes(model), routing_seconds=bank.seconds,
                replay_bytes=state.evidence["train"].logical_bytes(), fit_bytes=state.evidence["fit"].logical_bytes(),
                probe_bytes=state.evidence["probe"].logical_bytes(),
                snapshot_evidence_bytes=sum(sum(len(i.encode()) for i in c.evidence) for c in bank.snapshots.values()),
                snapshot_numeric_bytes=sum(c.coefficients.nbytes+c.center.nbytes+8 for c in bank.snapshots.values()),
                inference_rows=model.inference_rows, learning_steps=model.updates, train_rows=model.rows,
                decisions=life.decisions, active_cells=[c.description() for c in bank.live.values()])
