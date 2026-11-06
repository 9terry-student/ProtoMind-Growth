"""Independent validation blocks and a bounded empirical sequential rule."""
from time import perf_counter

import numpy as np

from track_b_origin.environment import ACTIONS
from track_b_origin.representation import advance, initial, key
from track_b_v02.evidence import Evidence
from track_b_v03.lifecycle import proposed
from track_b_v03.worlds import extend, world

from .decision import blocked, gate_margins, measure, verdict

ROLES = ("near", "robust", "past")
STAGES = (1, 2, 4)
ROWS_PER_BLOCK = 16


def block(kind, variant, seed, prefix, model, bank, before, candidate, focus):
    environment = world(kind, seed, variant)
    rng = np.random.default_rng(seed+13)
    history = initial(environment.reset())
    data = Evidence()
    counts = np.zeros(ACTIONS, dtype=int)
    after = proposed(before, candidate)
    for i in range(ROWS_PER_BLOCK):
        action = int(rng.integers(ACTIONS))
        if focus and rng.random()>=.20:
            histories = np.repeat(history[None], ACTIONS, axis=0)
            actions = np.arange(ACTIONS)
            base = model.predict(histories, actions)[0]
            old = bank.route(histories, actions, base, cells=before)[0]
            new = bank.route(histories, actions, base, cells=after)[0]
            next_histories = advance(histories, actions, new)
            support = [c.score(key(next_histories), np.full(ACTIONS, c.action))
                       for c in candidate.children or candidate.parents]
            utility = np.square(new-old).mean(1)+.002/np.sqrt(counts+1)
            if support:
                utility += .018*np.max(support, axis=0)
            action = int(np.argmax(utility))
        observed = environment.step(action)
        counts[action] += 1
        data.add(history, action, observed, f"{prefix}/{i}")
        history = advance(history, action, observed)
    return data


def risk(margins, stats, duplicate=False):
    near = stats["near"]
    risks = [k for k, row in margins.items() if row["distance"] <= (2 if row["unit"]=="rows" else 1e-5)]
    if near["router_margin"] is not None and near["router_margin"] < .02:
        risks.append("routing_competition")
    if duplicate:
        risks.append("possible_duplicate")
    return risks


def collect_validation(config, model, bank, before, candidate, variant, seed, prefix,
                       reserved, archive, sequential):
    """Each role/block has a fresh reset, action RNG and immutable experience ID."""
    started = perf_counter()
    stages = []
    datasets = {role: Evidence() for role in ROLES}
    seen = set(reserved)
    guard = blocked(candidate, bank.protected)
    blocks = []
    previous = 0
    decision = "HOLD"
    regimes = (variant, 1-variant, 0)
    duplicate = any(c.action==other.action and c.identity!=other.identity and
                    np.linalg.norm(c.center-other.center)<.2*min(c.radius, other.radius)
                    for c in candidate.children for other in before)
    for total in STAGES if sequential else (4,):
        for index in range(previous, total):
            group = {}
            for i, (role, regime) in enumerate(zip(ROLES, regimes, strict=True)):
                offset = seed+3*index+i
                tag = f"{prefix}/{index}/{role}"
                data = block(config.kind, regime, offset, tag, model, bank, before,
                             candidate, role=="near")
                if seen.intersection(data.ids):
                    raise ValueError("Sequential block reused")
                seen.update(data.ids)
                archive(tag, data, offset, role, regime)
                extend(datasets[role], data)
                group[role] = data
            blocks.append(group)
        previous = total
        stats, _ = measure(model.net, datasets, before, candidate, reserved)
        margins = gate_margins(stats, config.gate, candidate)
        risks = risk(margins, stats, duplicate)
        raw = verdict(margins, blocked=guard)
        checks = []
        if sequential and raw=="APPROVE" and total>=2:
            for group in blocks:
                local, _ = measure(model.net, group, before, candidate, reserved)
                checks.append({r: dict(before=v["before"], after=v["after"], support=v["support"],
                                      local_gain=v["local_gain"]) for r,v in local.items()})
        if not sequential or guard:
            decision = raw
        elif total==1 and any(row["distance"] < -max(.002, .30*stats[name.split("_")[0]]["before"])
                              for name, row in margins.items() if name.endswith("_protection")):
            decision = "REJECT"
        elif raw=="APPROVE" and checks:
            positive = sum(row["near"]["local_gain"] is not None and row["near"]["local_gain"]>0
                           for row in checks)
            # Heuristic caution for repeated looks, with whole-reset concordance.
            # A single block cannot approve. Stage two needs both blocks and an
            # extra margin. Stage three can approve if most blocks corroborate.
            safety = .00005 if total==2 else 0.
            protected = all(row["past"]["after"] <= row["past"]["before"]*1.10+1e-5 for row in checks)
            decision = ("APPROVE" if positive > total//2 and protected and
                        verdict(margins, safety, blocked=guard)=="APPROVE" and
                        (total==4 or not {"routing_competition","possible_duplicate"}.intersection(risks))
                        else "HOLD")
        elif total==4:
            decision = "HOLD" if "near_support" in risks else raw
        stages.append(dict(blocks=total, decision=decision, raw_verdict=raw,
                           margins=margins, risks=risks, confirmation_blocks=checks, stats=stats))
        if decision!="HOLD":
            break
    return dict(decision=decision, actions=previous*ROWS_PER_BLOCK*len(ROLES),
                stages=stages, seconds=perf_counter()-started)
