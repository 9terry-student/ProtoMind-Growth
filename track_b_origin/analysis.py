"""Read-only experiment analysis. Simulator clones and labels stay here."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .concepts import Intervention
from .environment import ACTIONS, EPISODE, OBS, World
from .representation import advance, initial


@dataclass
class Dataset:
    x: np.ndarray
    a: np.ndarray
    y: np.ndarray
    ids: list[str]
    categories: list[str]

    def arrays(self):
        return self.x, self.a, self.y

    def save(self, path):
        np.savez_compressed(path, history=self.x, action=self.a, next_observation=self.y,
                            id=self.ids, category=self.categories)


def dataset(kind, seed, variant, split, episodes=10):
    world = World(kind, seed, variant)
    rng = np.random.default_rng(seed+100_000)
    x, a, y, categories = [], [], [], []
    for _ in range(episodes):
        h = initial(world.reset())
        for _ in range(EPISODE):
            action = int(rng.integers(ACTIONS))
            categories.append(world.audit(action)[0])
            observed = world.step(action)
            x.append(h)
            a.append(action)
            y.append(observed)
            h = advance(h, action, observed)
    ids = [f"{kind}/{split}/{seed}/{i}" for i in range(len(a))]
    return Dataset(np.stack(x), np.array(a), np.stack(y), ids, categories)


def metrics(agent, data, *, no_cells=False, horizon=5):
    x, a, y = data.arrays()
    base, variance, _ = agent.model.predict(x, a)
    mean, chosen, _, _ = agent.bank.route(x, a, base, cells=[] if no_cells else None)
    error = ((mean-y)**2).mean(axis=1)
    cover = ((mean-y)**2 <= 1.96**2*variance).mean()
    indices = np.array([i for i in range(len(a)) if i % EPISODE <= EPISODE-horizon])
    roll = x[indices].copy()
    rollout = []
    for t in range(horizon):
        act = a[indices+t]
        b = agent.model.predict(roll, act)[0]
        pred = agent.bank.route(roll, act, b, cells=[] if no_cells else None)[0]
        rollout.append(float(((pred-y[indices+t])**2).mean()))
        roll = advance(roll, act, pred)
    x_without_past = x.copy()
    x_without_past[:, OBS:] = 0
    blind_base = agent.model.predict(x_without_past, a)[0]
    blind = agent.bank.route(x_without_past, a, blind_base, cells=[] if no_cells else None)[0]
    counts = Counter(data.categories)
    return dict(mse=float(error.mean()), category_mse={c: float(error[np.array(data.categories)==c].mean())
                                                      for c in counts},
                rows_by_category=dict(counts), rollout_mse=rollout, coverage_95=float(cover),
                gaussian_nll=float((0.5*(np.log(2*np.pi*variance)+(mean-y)**2/variance)).mean()),
                zero_history_mse=float(((blind-y)**2).mean()),
                routed=int((chosen >= 0).sum()), rows=len(a))


def causal(agent, data, kind, seed, variant, episodes=8):
    """Compare each operator on identical held-out rows and simulator snapshots."""
    x, a, y = data.arrays()
    base, _, _ = agent.model.predict(x, a)
    ordinary, chosen, _, _ = agent.bank.route(x, a, base)
    controls = {}
    for identity in agent.bank.live:
        support = chosen == identity
        by_kind = {}
        for operator in ("ablate", "replace", "force"):
            intervention = Intervention(operator, identity)
            altered, routes, _, _ = agent.bank.route(x, a, base, intervention=intervention)
            changed = np.max(np.abs(ordinary-altered), axis=1) > 1e-7
            result = dict(mse=float(((altered-y)**2).mean()), changed_rows=int(changed.sum()),
                          selection_changes=int((routes != chosen).sum()))
            if support.any():
                result.update(natural_support_mse=float(((ordinary[support]-y[support])**2).mean()),
                              intervened_support_mse=float(((altered[support]-y[support])**2).mean()))
            if operator == "replace":
                # The stated mechanism predicts removal of the additive correction on precisely these rows.
                expected = ordinary.copy()
                expected[support] = base[support]
                result["trace_faithfulness_max_abs"] = float(np.max(np.abs(expected-altered)))
            by_kind[operator] = result
        controls[str(identity)] = dict(natural_rows=int(support.sum()), interventions=by_kind,
                                       heldout_ids=[data.ids[i] for i in np.flatnonzero(support)])

    world = World(kind, seed, variant)
    rng = np.random.default_rng(seed+10_000)
    branches = []
    for _ in range(episodes):
        history = initial(world.reset())
        for _ in range(8):
            mean, _, _, _, selected, route_scores, candidates = agent.options(history)
            scores, _ = agent.policy.scores(history, mean)
            # Hold the policy's random draw constant. Compare its scored branch separately.
            greedy = int(scores.argmax()) if agent.policy.name != "random" else None
            results = np.stack([world.clone().step(a) for a in range(ACTIONS)])
            variants = []
            if greedy is not None:
                winners = set(selected.tolist()) - {-1}
                supported = {cell.identity for j, cell in enumerate(candidates) if np.any(route_scores[:, j] > 0.)}
                for cell in sorted(supported):
                    operators = ("ablate", "replace", "force") if cell in winners else ("force",)
                    for operator in operators:
                        new_mean = agent.options(history, Intervention(operator, cell))[0]
                        new_scores, _ = agent.policy.scores(history, new_mean)
                        action = int(new_scores.argmax())
                        variants.append(dict(cell_id=cell, operator=operator, action=action,
                                             scores=new_scores, effect_mse=float(((results[action]-results[greedy])**2).mean())))
            advance_action = int(rng.integers(ACTIONS))
            branches.append(dict(history=history, greedy_action=greedy, policy_scores=scores,
                                 predicted=mean, actual_counterfactuals=results, variants=variants,
                                 actual_history_action=advance_action))
            history = advance(history, advance_action, world.step(advance_action))
    return dict(ordinary_mse=float(((ordinary-y)**2).mean()), cells=controls, counterfactuals=branches,
                branch_seed=seed, branch_environment_steps=len(branches)*(ACTIONS+1))

