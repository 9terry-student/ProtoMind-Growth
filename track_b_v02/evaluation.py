"""Independent datasets are opened after the online state and approval trace are committed."""
from collections import Counter
from hashlib import sha256

import numpy as np

from track_b_origin.agent import Agent
from track_b_origin.analysis import causal, dataset, metrics
from track_b_origin.environment import ACTIONS
from track_b_origin.persistence import write_json
from .evidence import contrast
from .interventions import behavior_trials, preregister, run_trials
from .planning import planning


def errors(model, bank, data, cells):
    x, a, y = data.arrays()
    mean = bank.route(x, a, model.predict(x, a)[0], cells=cells)[0]
    return ((mean-y)**2).mean(axis=1)


def progress_diagnostic(config, evaluator, state, monitor, shift_monitor):
    def estimate(frame, data):
        evaluator.model.net.load_state_dict(frame["weights"])
        return errors(evaluator.model, evaluator.bank, data, frame["cells"])

    def visits(data):
        return Counter((tuple(np.signbit(x[:3])), a) for x, a in zip(data.x, data.a))

    def tv(old, new):
        p, q = visits(old), visits(new)
        return .5*sum(abs(p[k]/len(old)-q[k]/len(new)) for k in p.keys() | q.keys())

    readings = []
    for i, frame in enumerate(state.frames):
        fixed = estimate(frame, monitor)
        row = dict(step=frame["step"], fixed_mse=float(fixed.mean()), fixed_shift_mse=float(estimate(frame, shift_monitor).mean()),
                   fixed_action_mse=[float(fixed[monitor.a == a].mean()) for a in range(ACTIONS)],
                   window_scores=frame["online_estimates"])
        if i >= 2:
            prev = state.frames[i-1]
            old, new = prev["window"], frame["window"]
            a, b, c, d = [float(estimate(f, split).mean()) for f, split in
                          ((prev, old), (prev, new), (frame, old), (frame, new))]
            row.update(visit_tv=tv(old, new), window_error_gain=a-d,
                       symmetric_model_gain=.5*((a-c)+(b-d)), symmetric_distribution_gain=.5*((a-b)+(c-d)),
                       probe_gain=readings[-1]["fixed_mse"]-row["fixed_mse"])
        readings.append(row)
    threshold = .02 if config.kind == "E0" else .08
    first = next((r["step"] for r in readings if r["fixed_mse"] <= threshold), None)
    return dict(checkpoints=readings, action_threshold=threshold, first_steps_under_threshold=first)


def evaluate(config, agent, capacity, state, folder):
    count = Counter()
    def split(name, offset, variant, episodes):
        d = dataset(config.kind, config.environment_seed+offset, variant, name, episodes)
        count[name] = len(d.ids)
        d.save(folder/"splits"/f"{name}.npz")
        return d

    final = split("final", 80_000, 0, 16)
    transfer = split("transfer", 90_000, 2, 16)
    monitor = split("fixed_probe", 10_000, 0, 8)
    shift_monitor = split("fixed_probe_shift", 20_000, 1, 8)
    audit0 = split("approval_audit_0", 110_000, 0, 20)
    audit1 = split("approval_audit_1", 120_000, 1, 20)
    evaluator = Agent(agent.model.device, "random", config.model_seed)
    diagnostic = progress_diagnostic(config, evaluator, state, monitor, shift_monitor)
    audits = []
    for record in state.reviews:
        event = record["event"]
        evaluator.model.net.load_state_dict(record["weights"])
        identity = event["cell"]["cell_id"]
        before, after = record["before"], record["after"]
        retained = [c for c in before if c.identity != identity]
        audit = audit0 if event["context_variant"] == 0 else audit1
        stats = contrast(evaluator.model, evaluator.bank, audit, before, after, retained, identity)
        past = contrast(evaluator.model, evaluator.bank, audit0, before, after, retained, identity)
        verdict = ("unresolved" if stats["support"] < 4 else
                   "harm_or_no_gain" if (stats["local_gain"] <= 0 or stats["after_mse"] >= stats["removed_mse"]
                                         or past["after_mse"] > past["before_mse"]*1.015) else "gain")
        audits.append(dict(event=event, audit=stats, past_audit=past, verdict=verdict))
    write_json(folder/"approval_audit.json", audits)
    results = {}
    for structure, bank in state.banks.items():
        evaluator.bank = bank
        evaluator.model = capacity if structure == "capacity" else agent.model
        results[structure] = dict(final=metrics(evaluator, final), transfer=metrics(evaluator, transfer))
    results["same_experience_bypass"] = dict(final=metrics(agent, final, no_cells=True),
                                            transfer=metrics(agent, transfer, no_cells=True))
    prereg_final = preregister(agent, final, state.evidence["fit"], folder/"preregistered_final.json")
    prereg_transfer = preregister(agent, transfer, state.evidence["fit"], folder/"preregistered_transfer.json")
    prereg_hashes = {phase: sha256((folder/f"preregistered_{phase}.json").read_bytes()).hexdigest()
                     for phase in ("final", "transfer")}
    direct = run_trials(agent, final, prereg_final, state.evidence["fit"])
    shifted = run_trials(agent, transfer, prereg_transfer, state.evidence["fit"])
    write_json(folder/"interventions_final.json", direct)
    write_json(folder/"interventions_transfer.json", shifted)
    branches = causal(agent, final, config.kind, config.environment_seed+95_000, 0, episodes=4)
    write_json(folder/"behavior_branches.json", branches)
    count["behavior_branches"] = branches["branch_environment_steps"]
    for variant in (0, 2):
        trials = behavior_trials(config, agent, state.evidence["fit"], variant, folder)
        write_json(folder/f"behavior_trials_{variant}.json", trials)
        count[f"preregistered_behavior_{variant}"] = trials["environment_steps"]
    plans = planning(config, agent, capacity) if capacity else []
    if plans:
        write_json(folder/"planning.json", plans)
        count["planning"] = sum(len(row["steps"]) for row in plans)
    external_ids = set()
    self_ids = set()
    for row in audits:
        e = row["event"]
        for item in e.get("splits", {}).values():
            ids = external_ids if e["source"] == "external" else self_ids
            ids.update(item["ids"])
    counts = Counter((row["event"]["structure"], row["event"]["decision"], row["verdict"]) for row in audits)
    return dict(models=results, progress=diagnostic, preregistration_sha256=prereg_hashes,
                decisions=[dict(structure=s, decision=d, verdict=v, count=n) for (s, d, v), n in counts.items()],
                external_approval_rows=len(external_ids), self_approval_rows=len(self_ids),
                evaluator_actions=count, environment_actions=config.steps+len(external_ids)+sum(count.values()),
                removal_gain_final={r["target"]: r["mse_gain"] for r in direct if r["operator"] == "remove"},
                removal_gain_transfer={r["target"]: r["mse_gain"] for r in shifted if r["operator"] == "remove"})
