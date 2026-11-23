"""Evaluator-only E-A2 physics. Observers see six float32 sensors and actions."""
import numpy as np

from track_b_origin.representation import initial
from track_b_v101.generalized_driver_world import (
    GeneralizedDriverSpec,
    GeneralizedDriverWorld,
    _oracle_eval,
    build_generalized_abc_suite,
    build_generalized_g1_ghost_suite,
    build_generalized_old_suite,
)
from track_b_v101.ghost_benchmark import _rollout_all_sequences, truth_dormant_slots_ext

STRENGTHS = {"E0": 0.0, "E1": 0.08, "E2": 0.18, "E3": 0.30}


class CrossAxisDynamicsSpec(GeneralizedDriverSpec):
    """A signed acyclic coupling graph, held constant across strengths."""
    def __init__(self, seed, regime):
        super().__init__(seed, regime="E0")
        self.regime = regime
        self.strength = STRENGTHS[regime]
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1010]))
        order = rng.permutation(self.axes[1:]).tolist()
        signs = rng.choice((-1, 1), size=3)
        self.topology = tuple((order[i+1], order[i], int(signs[i])) for i in range(3))
        self.offdiag = np.zeros((6, 6), dtype=np.float32)
        for dest, source, sign in self.topology:
            self.offdiag[dest, source] = self.strength * sign

    def stability(self):
        keep = self.axes[1:]
        matrix = np.diag(self.gamma) + self.offdiag
        # The unchanged driver is marginally stable. The driven linear block
        # is triangular after topological permutation and strictly stable.
        sub = matrix[np.ix_(keep, keep)].astype(np.float64)
        return dict(driver_gain=float(matrix[self.axes[0], self.axes[0]]),
                    non_driver_radius=float(np.max(np.abs(np.linalg.eigvals(sub)))),
                    full_radius=float(np.max(np.abs(np.linalg.eigvals(matrix.astype(np.float64))))))


class CrossAxisDynamicsWorld(GeneralizedDriverWorld):
    """Add only A_offdiag @ x. At zero strength use the frozen path bit-for-bit."""
    def transition(self, obs, action, prev):
        out = super().transition(obs, action, prev)
        if self.spec.strength:
            out += np.einsum("...i,di->...d", obs, self.spec.offdiag, optimize=False)
        return out

    def base_transition_only(self, obs, action):
        out = super().base_transition_only(obs, action)
        if self.spec.strength:
            out += np.einsum("...i,di->...d", obs, self.spec.offdiag, optimize=False)
        return out


def abc_tasks(seed, spec, tolerance=0.12):
    """Keep original target templates and evaluator-only counterfactual eligibility."""
    if spec.regime == "E0" and tolerance == 0.12:
        return build_generalized_abc_suite(seed, spec)
    _, _, az1, _, _, az2 = spec.axes
    templates = (
        ("chain2_h4", 4, az1, spec.goal_chain2_h4, ("A", "B")),
        ("chain2_h5", 5, az1, spec.goal_chain2_h5, ("A", "B")),
        ("branch_h4", 4, az2, spec.goal_branch_h4, ("A", "B_branch")),
        ("chain3_h5", 5, az2, spec.goal_chain3_h5, ("A", "B_mid", "C")),
        ("converge_h5", 5, az1, spec.goal_converge_h5, ("A", "D_conv", "B")),
    )
    tasks = []
    for idx, (tag, horizon, axis, goal, required) in enumerate(templates):
        first_seed = int(seed + 100000 + idx * 317)
        base = dict(tag=tag, instance=idx, world_kind="ABC", regime=spec.regime,
                    horizon=horizon, axis=axis, goal=goal, tolerance=tolerance,
                    disabled=[], eligible=False, required=list(required))
        for attempt in range(64):
            reset_seed = first_seed + attempt * 101
            world = CrossAxisDynamicsWorld("ABC", reset_seed, spec)
            start = initial(world.reset())
            if attempt == 0:
                base.update(reset_seed=reset_seed, start=start)
            score = _oracle_eval(world, start, horizon, axis, goal)
            if score["best"] > tolerance or score["fraction"] > 0.5:
                continue
            excluded = {
                name: _oracle_eval(CrossAxisDynamicsWorld("ABC", reset_seed, spec, disable=(name,)),
                                   start, horizon, axis, goal)["best"]
                for name in required
            }
            if min(excluded.values()) >= 0.25:
                base.update(eligible=True, reset_seed=reset_seed, start=start,
                            oracle_best=score["best"], cf_best=excluded)
                break
        tasks.append(base)
    return tasks


def old_tasks(seed, spec, tolerance=0.12):
    if spec.regime == "E0" and tolerance == 0.12:
        return build_generalized_old_suite(seed, spec)
    axis = spec.axes[2]
    fallback = None
    for attempt in range(64):
        reset_seed = int(seed + 220000 + attempt * 97)
        world = CrossAxisDynamicsWorld("old", reset_seed, spec)
        start = initial(world.reset())
        suppressed = CrossAxisDynamicsWorld("old", reset_seed, spec, disable=("old",))
        row = dict(tag="old_revisit_h4", instance=0, world_kind="old", regime=spec.regime,
                   reset_seed=reset_seed, start=start, horizon=4, axis=axis,
                   goal=0.0, tolerance=tolerance, eligible=False, disabled=[])
        if fallback is None:
            fallback = row.copy()
        _, on = _rollout_all_sequences(world, start, 4)
        _, off = _rollout_all_sequences(suppressed, start, 4)
        on, off = on[:, axis], off[:, axis]
        goal = round(float(on[np.argmax(np.abs(on-off))]), 2)
        best, without = float(np.min(np.abs(on-goal))), float(np.min(np.abs(off-goal)))
        if best <= 0.08 and without >= 0.30:
            return [dict(row, goal=goal, eligible=True, oracle_best=best, cf_no_old_best=without)]
    return [fallback]


def ghost_tasks(seed, spec, count=4):
    """Retest frozen ghost target proposals against actual coupled physics."""
    diagonal = GeneralizedDriverSpec(seed, regime="E0")
    tasks = build_generalized_g1_ghost_suite(seed, diagonal, n_tasks=count)
    if spec.regime == "E0":
        return tasks
    for row in tasks:
        world = CrossAxisDynamicsWorld("old", row["reset_seed"], spec)
        union = CrossAxisDynamicsWorld("ABC", row["reset_seed"], spec)
        _, active = _rollout_all_sequences(world, row["start"], row["horizon"])
        _, all_relations = _rollout_all_sequences(union, row["start"], row["horizon"])
        d_context = np.abs(active[:, row["axis"]]-row["goal"])
        d_union = np.abs(all_relations[:, row["axis"]]-row["goal"])
        idx = np.argmin(d_union)
        best, union_best, actual = map(float, (d_context.min(), d_union[idx], d_context[idx]))
        row.update(regime=spec.regime, eligible=bool(row["eligible"] and best <= 0.09
                   and union_best+0.02 < best and actual >= 0.28),
                   oracle_ctx_best=best, oracle_union_real_err=actual)
    return tasks


def physical_audit(seed, spec, episodes=16, length=16):
    """Paired exogenous actions audit observation range and true relation activation."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 615]))
    sequences = rng.integers(5, size=(episodes, length))
    states = []
    fires = {name: 0 for name in spec.relations}
    visits = dict(fires)
    for idx, actions in enumerate(sequences):
        world = CrossAxisDynamicsWorld("ABC", int(seed + 70000 + idx*41), spec)
        obs = world.reset()
        for action in actions:
            states.append(obs)
            slot = 5+5*world.prev+int(action)
            for name, rel in spec.relations.items():
                if world.prev >= 0 and slot == rel["slot"]:
                    visits[name] += 1
                    fires[name] += int(abs(rel["c"]*max(rel["s_dir"]*float(obs[rel["k"]])-rel["th"], 0)) > .06)
            obs = world.step(int(action))
        states.append(obs)
    states = np.asarray(states)
    assert np.isfinite(states).all()
    return dict(stability=spec.stability(), topology=spec.topology, offdiag=spec.offdiag,
                min_by_sensor=states.min(axis=0), max_by_sensor=states.max(axis=0),
                rms_by_sensor=np.sqrt(np.mean(states**2, axis=0)), action_counts=np.bincount(sequences.ravel(), minlength=5),
                relation_fires=fires, relation_visits=visits, physical_transitions=episodes*length)


def null_tasks(seed, spec, count=4):
    """Reachable matched probes in the same Null physics, with no relation necessity."""
    tasks = []
    for idx in range(count):
        reset_seed = int(seed + 400000 + idx*163)
        world = CrossAxisDynamicsWorld("ABC", reset_seed, spec, null_world=True)
        start = initial(world.reset())
        seq, ends = _rollout_all_sequences(world, start, 4)
        axis = spec.axes[1+idx % 5]
        selected = (idx*149 + seed % 47) % len(seq)
        tasks.append(dict(tag=f"null_{idx}", instance=idx, reset_seed=reset_seed, start=start,
                          axis=axis, goal=float(ends[selected, axis]), horizon=4, tolerance=0.12,
                          eligible=True, world_kind="ABC", null_world=True, disabled=[]))
    return tasks
