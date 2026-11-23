"""Independent truth-table validation. Imports no generator or generation rules."""
from itertools import combinations, permutations, product

from .common import check, digest

STATES = range(4)
BITS = list(product(range(2), repeat=2))


def rollout(world, start, actions):
    state = start
    observations = [world["observations"][state]]
    latent = [state]
    for step, action in enumerate(actions):
        switch = world["switch_at"]
        regime = int(switch is not None and step >= switch)
        state = world["tables"][regime][state][action]
        observations.append(world["observations"][state])
        latent.append(state)
    return observations, latent


def dependencies(table):
    rows = [BITS[table[state][action]] for state in STATES for action in range(2)]
    return [[int(any(row[out] != rows[i ^ bit][out] for i, row in enumerate(rows)))
             for bit in (4, 2, 1)] for out in range(2)]


def structure(world):
    graphs = [dependencies(table) for table in world["tables"]]
    return min(tuple(tuple(tuple(graph[i][j] for j in (*order, 2)) for i in order)
                     for graph in graphs) for order in permutations(range(2)))


def latent_relabels():
    for order in permutations(range(2)):
        for flips in BITS:
            yield [BITS.index(tuple(s[i] ^ flip for i, flip in zip(order, flips))) for s in BITS]


def latent_form(world, relabel):
    return tuple(relabel[table[relabel.index(s)][a]]
                 for table in world["tables"] for s in STATES for a in range(2))


def latent_signature(world):
    return world["switch_at"], min(latent_form(world, relabel) for relabel in latent_relabels())


def inspect(world):
    obs = world["observations"]
    tables = world["tables"]
    check(world["actions"] == [0, 1], "invalid action space")
    check(sorted(world["reset_order"]) == list(STATES), "invalid reset support")
    check(len(obs) == 4 and 0 < len(obs[0]) <= 2 and
          all(len(row) == len(obs[0]) and set(row) <= {0, 1} for row in obs), "invalid sensor rows")
    check(all(len(table) == 4 and all(len(row) == 2 and set(row) <= set(STATES)
                                    for row in table) for table in tables), "invalid transition")
    switch = world["switch_at"]
    check((switch is None and len(tables) == 1) or
          (type(switch) is int and 1 <= switch <= 6 and len(tables) == 2 and tables[0] != tables[1]),
          "invalid regime")
    horizon = (switch or 0) + 3
    paths = list(product(range(2), repeat=horizon))
    traces = {(s, path): rollout(world, s, path) for s in STATES for path in paths}
    alias = [[s, t] for s, t in combinations(STATES, 2) if obs[s] == obs[t]]
    distinguishable = [pair for pair in alias if any(traces[pair[0], path][0] !=
                                                    traces[pair[1], path][0] for path in paths)]
    reachable = [sorted({st for path in paths for st in traces[s, path][1]}) for s in STATES]
    witnesses = {}
    baseline = (0,) * horizon
    for a in world["actions"]:
        for t in range(horizon):
            intervention = baseline[:t] + (a,) + baseline[t+1:]
            for state in STATES:
                before = traces[state, baseline][0]
                after = traces[state, intervention][0]
                if before != after:
                    witnesses[str(a)] = {"initial_latent": state, "actions": intervention,
                                         "passive": before, "intervened": after}
                    break
            if str(a) in witnesses:
                break
    check("1" in witnesses, "no observable intervention witness")
    return {"dependencies": [dependencies(t) for t in tables], "switch_at": switch,
            "structural_sha256": digest(structure(world)),
            "latent_sha256": digest(latent_signature(world)),
            "reachable_from_resets": reachable, "horizon": horizon,
            "observation_space": sorted(set(map(tuple, obs))), "action_space": world["actions"],
            "alias_pairs": alias, "distinguishable_aliases": distinguishable,
            "partially_observed": bool(alias), "valid_interventions": witnesses,
            "learnable_signal": "repeatable observable intervention contrast",
            "evaluator_only": ["transition tables", "seed", "latent states",
                               "holdout trajectories", "control identity", "decision rule"]}


def compare(left, right):
    if left["tables"] == right["tables"] and left["observations"] == right["observations"] and left["switch_at"] == right["switch_at"]:
        return "DUPLICATE_DYNAMICS_AND_SENSOR"
    if latent_signature(left) == latent_signature(right):
        left_obs, right_obs = left["observations"], right["observations"]
        target = latent_form(right, list(STATES))
        for relabel in latent_relabels():
            if latent_form(left, relabel) == target:
                pairs = {(tuple(left_obs[s]), tuple(right_obs[relabel[s]])) for s in STATES}
                if len(pairs) == len({a for a, _ in pairs}) == len({b for _, b in pairs}):
                    return "LATENT_AND_SENSOR_EQUIVALENT_FOR_SUITE"
        return "SHARED_LATENT_DIFFERENT_INFORMATION"
    if structure(left) == structure(right):
        return "SAME_DEPENDENCY_STRUCTURE"
    return "DIFFERENT_DEPENDENCY_STRUCTURE"
