"""Numeric-only, two-action relation probes within an existing interaction budget.

No environment labels, simulator handles or evaluator feedback enter this module.
Probes modify exploratory continuation, after the goal horizon has been scored.
"""
from collections import Counter
from copy import deepcopy
from itertools import product

import numpy as np

from track_b_origin.environment import ACTIONS
from track_b_origin.representation import advance
from track_b_v05.core import effect, support
from track_b_v06.controller import AdaptiveGraphController as BaseController
from track_b_v06.controller import model_sha256


class AdaptiveGraphController(BaseController):
    def load_state_dict(self, state):
        # Building predictors on restore must not add an artificial sync event.
        super().load_state_dict(state)
        self.sync_events = deepcopy(state["sync_events"])


class ActiveRelationProbe:
    def __init__(self, seed, mode="active", budget=4):
        if mode not in {"active", "random", "no_uncertainty", "off"}:
            raise ValueError("Invalid probe mode")
        if budget < 0 or budget % 2:
            raise ValueError("Probe budget must be a nonnegative even integer")
        self.mode, self.budget = mode, int(budget)
        self.rng = np.random.default_rng(seed)
        self.logs = []
        self.queue = []
        self.spent = 0
        self.hits = Counter()
        self.compute_rows = 0
        self.episode = -1
        self.priorities = {}

    def begin_episode(self, index, monitor):
        self.episode, self.spent, self.queue = int(index), 0, []
        self.priorities = {}
        for ident, rec in sorted(monitor.records.items()):
            stats = rec.confirmation_stats
            n = float(stats.get("episodes", 0))
            gain = abs(float(rec.predictive_gain or 0.))
            uncertainty = float(rec.uncertainty or 0.)
            uncertainty_weight = 1. + min(4., uncertainty / (gain + .001))
            state_weight = 1. if rec.status == "ACTIVE" else 3.
            self.priorities[ident] = (state_weight * uncertainty_weight / np.sqrt(1. + n)
                                     if self.mode != "no_uncertainty" else 1.)

    def select(self, history, step, remaining, default_action, controller):
        if self.mode == "off" or self.spent >= self.budget:
            return int(default_action), None
        if not self.queue:
            if remaining < 2 or self.spent + 2 > self.budget:
                return int(default_action), None
            sequences = np.array(list(product(range(ACTIONS), repeat=2)), dtype=np.int64)
            roll, nodes, _ = controller.node_predictor.rollout(history, sequences)
            self.compute_rows += 2 * len(sequences)
            # Route the first action, then evaluate competing relation hypotheses
            # on the model-predicted intermediate history. No actual outcome used.
            middle = advance(np.repeat(history[None], len(sequences), axis=0),
                             sequences[:, 0], roll[:, 0])
            contributions = []
            identifiers = []
            for ident, rec in sorted(controller.monitor.records.items()):
                match = (nodes[:, 0] == rec.source_cell[0]) & (nodes[:, 1] == rec.target_cell[0])
                hypotheses = [rec.original_edge, rec.active_edge]
                if rec.candidate_edge is not None:
                    hypotheses.append(rec.candidate_edge)
                disagreement = np.max([np.square(effect(middle, e)).mean(axis=1)
                                       for e in hypotheses], axis=0)
                available = np.logical_or.reduce([support(middle, e) for e in hypotheses])
                contributions.append(match * available * (disagreement + .0001)
                                     * self.priorities[ident])
                identifiers.append(ident)
            if not contributions:
                return int(default_action), None
            matrix = np.stack(contributions, axis=1)
            scores = matrix.sum(axis=1)
            if self.mode == "random":
                choice = int(self.rng.integers(len(sequences)))
            else:
                if float(scores.max()) <= 0.:
                    return int(default_action), None
                choice = int(np.argmax(scores))
            target = identifiers[int(np.argmax(matrix[choice]))] if scores[choice] > 0 else None
            self.queue = [(int(a), target, float(scores[choice])) for a in sequences[choice]]
        action, target, utility = self.queue.pop(0)
        self.spent += 1
        event = dict(episode=self.episode, step=int(step), action=action,
                     fallback_action=int(default_action), changed=action != default_action,
                     relation=target, predicted_utility=utility, mode=self.mode)
        self.logs.append(event)
        return action, event

    def observe(self, event, source, target, monitor):
        if event is None:
            return
        ident = event["relation"]
        rec = monitor.records.get(ident)
        hit = rec is not None and (int(source), int(target)) == rec.pair
        event["target_transition_observed"] = bool(hit)
        if hit:
            self.hits[ident] += 1

    def state_dict(self):
        return deepcopy(dict(mode=self.mode, budget=self.budget, rng=self.rng.bit_generator.state,
                             logs=self.logs, queue=self.queue, spent=self.spent, hits=dict(self.hits),
                             compute_rows=self.compute_rows, episode=self.episode,
                             priorities=self.priorities))

    def load_state_dict(self, state):
        if (state["mode"], state["budget"]) != (self.mode, self.budget):
            raise ValueError("Probe configuration mismatch")
        self.rng.bit_generator.state = deepcopy(state["rng"])
        for key in ("logs", "queue", "spent", "compute_rows", "episode", "priorities"):
            setattr(self, key, deepcopy(state[key]))
        self.hits = Counter(state["hits"])
