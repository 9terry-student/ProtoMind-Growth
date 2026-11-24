"""Multi-scope counterexample revision and productive failure reuse built on 015's complexity-aware backbone."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_010.core import Learner, feature_vec, logprob, predict
    from inquiry_014.policy import clamp, softmax_weights
    from inquiry_015.policy import PolicyState15
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prior
    import prior014
    import prior015
    Learner, feature_vec, logprob, predict = prior.Learner, prior.feature_vec, prior.logprob, prior.predict
    clamp, softmax_weights = prior014.clamp, prior014.softmax_weights
    PolicyState15 = prior015.PolicyState15


def beta_marginal_ll(n, o, a=0.5, b=0.5):
    return (
        math.lgamma(o + a)
        + math.lgamma(n - o + b)
        - math.lgamma(n + a + b)
        - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    )


def table_marginal_and_grid(obs, vecs):
    """Exact Beta(0.5, 0.5) marginal log-likelihood and 64-context predictive grid."""
    stats = {}
    for x, y in obs:
        key = tuple(v[x] for v in vecs)
        n, o = stats.get(key, (0, 0))
        stats[key] = (n + 1, o + y)
    mll = sum(beta_marginal_ll(n, o, 0.5, 0.5) for n, o in stats.values())
    grid = [clamp((stats.get(tuple(v[x] for v in vecs), (0, 0))[1] + 0.5) /
                  (stats.get(tuple(v[x] for v in vecs), (0, 0))[0] + 1.0))
            for x in range(64)]
    return mll, grid


def build_1bit_predicates():
    preds = []
    for s in range(6):
        for val in (1, 0):
            mask = tuple(1 if ((x >> s) & 1) == val else 0 for x in range(64))
            preds.append((f"b{s}=={val}", mask))
    return preds


def build_2bit_conj_predicates():
    preds = []
    for s1 in range(6):
        for s2 in range(s1 + 1, 6):
            for v1 in (0, 1):
                for v2 in (0, 1):
                    mask = tuple(1 if (((x >> s1) & 1) == v1 and ((x >> s2) & 1) == v2) else 0 for x in range(64))
                    preds.append((f"b{s1}=={v1}&b{s2}=={v2}", mask))
    return preds


PREDS_1BIT = build_1bit_predicates()
PREDS_2BIT = build_2bit_conj_predicates()


def fit_residual_scope(obs, predicates, frozen_bases, concept_vecs, allow_new_base):
    """Counterexample-driven scope partition preserving valid base scope + local exception rescue."""
    if len(obs) < 6:
        return [0.5] * 64, None

    # Precompute candidate local exception models lazily per split
    best = None
    for pname, pmask in predicates:
        obs_in = [(x, y) for x, y in obs if pmask[x] == 0]
        obs_exc = [(x, y) for x, y in obs if pmask[x] == 1]
        if len(obs_in) < 4 or len(obs_exc) < 2:
            continue

        # 1. Score best base explanation on valid scope (pmask == 0)
        base_candidates = []
        for bname, bgrid in frozen_bases.items():
            bll = sum(logprob(clamp(bgrid[x]), y) for x, y in obs_in)
            base_candidates.append((bll, bname, bgrid))
        if allow_new_base and concept_vecs:
            mll_new, g_new = table_marginal_and_grid(obs_in, concept_vecs)
            base_candidates.append((mll_new - math.log(2.0), "NEW_COMP_BASE", g_new))
        if not base_candidates:
            continue
        best_base_ll, best_bname, best_bgrid = max(base_candidates, key=lambda item: (item[0], item[1]))

        # 2. Score best local rescue explanation on counterexample scope (pmask == 1)
        exc_candidates = []
        # Local NULL (Beta(1,1))
        n_e = len(obs_exc)
        o_e = sum(y for _, y in obs_exc)
        mll_null = beta_marginal_ll(n_e, o_e, 1.0, 1.0)
        p_null = clamp((o_e + 1.0) / (n_e + 2.0))
        exc_candidates.append((mll_null, "NULL_LOCAL", [p_null] * 64))

        # Polarity flip of frozen base (zero extra parameters)
        if best_bname in frozen_bases:
            neg_g = [clamp(1.0 - v) for v in best_bgrid]
            neg_ll = sum(logprob(neg_g[x], y) for x, y in obs_exc) - math.log(2.0)
            exc_candidates.append((neg_ll, f"NEG_{best_bname}", neg_g))

        # Alternate frozen hypothesis (e.g., ARCHIVE <-> REMAP)
        for aname, agrid in frozen_bases.items():
            if aname != best_bname:
                all_exc = sum(logprob(clamp(agrid[x]), y) for x, y in obs_exc) - math.log(2.0)
                exc_candidates.append((all_exc, aname, agrid))

        # Single-subconcept and 2-concept local rescue tables fitted strictly on obs_exc
        for ci, cv in enumerate(concept_vecs):
            mll_c, g_c = table_marginal_and_grid(obs_exc, [cv])
            exc_candidates.append((mll_c - math.log(4.0), f"SUB_C{ci}", g_c))
        if len(concept_vecs) >= 2:
            mll_2c, g_2c = table_marginal_and_grid(obs_exc, concept_vecs)
            exc_candidates.append((mll_2c - math.log(4.0), "SUB_COMP_2C", g_2c))

        best_exc_ll, best_ename, best_egrid = max(exc_candidates, key=lambda item: (item[0], item[1]))
        total_score = best_base_ll + best_exc_ll
        key = (total_score, pname, best_bname, best_ename)
        if best is None or key > best[0]:
            best = (key, pname, pmask, best_bname, best_bgrid, best_ename, best_egrid)

    if best is None:
        return [0.5] * 64, None
    _, pname, pmask, bname, bgrid, ename, egrid = best
    grid = [clamp(bgrid[x] if pmask[x] == 0 else egrid[x]) for x in range(64)]
    info = {
        "predicate": pname,
        "valid_base": bname,
        "exception_rescue": ename,
        "reused_failed_base": bname in frozen_bases,
    }
    return grid, info


class PolicyState16(PolicyState15):
    """Extends 015's exact COMPLEXITY_ADAPTIVE backbone with multi-scope residual rescue."""

    def __init__(self, policy_name, old_state, new_registry, config):
        self.policy16_name = policy_name
        base_name = (
            "COMPLEXITY_ADAPTIVE"
            if policy_name in ("MULTI_SCOPE_FULL", "NO_2BIT_CONJ", "NO_NEW_BASE_SCOPE", "DISCARD_FAILED", "ADAPTIVE_015")
            else policy_name
        )
        super().__init__(base_name, old_state, new_registry, config)
        if policy_name in ("MULTI_SCOPE_FULL", "NO_2BIT_CONJ", "NO_NEW_BASE_SCOPE", "DISCARD_FAILED"):
            for action in (2, 3):
                n_bases = len([k for k in ("ARCHIVE", "REMAP") if k in self.base_frozen[action]]) + (
                    1 if policy_name != "NO_NEW_BASE_SCOPE" and self.concept_vecs else 0
                )
                n_bases = max(1, n_bases)
                # Replace 014's legacy SCOPE_RESCUE with 016's counterexample-driven residual scope experts
                self.log_ev[action].pop("SCOPE_RESCUE", None)
                self.log_ev[action]["RESIDUAL_SCOPE_1BIT"] = -math.log(12.0 * n_bases)
                if policy_name != "NO_2BIT_CONJ":
                    self.log_ev[action]["RESIDUAL_SCOPE_2BIT_CONJ"] = -math.log(60.0 * n_bases)

    def _active_frozen_bases(self, action):
        frozen = {k: self.base_frozen[action][k] for k in ("ARCHIVE", "REMAP") if k in self.base_frozen[action]}
        if self.policy16_name != "DISCARD_FAILED":
            return frozen
        # DISCARD_FAILED ablation: delete any phase-0 hypothesis whose post-shift LL is worse than NULL
        obs = self.obs[action]
        if len(obs) < 4:
            return frozen
        p_null = clamp((sum(y for _, y in obs) + 2.0) / (len(obs) + 4.0))
        null_ll = sum(logprob(p_null, y) for _, y in obs)
        kept = {}
        for k, g in frozen.items():
            h_ll = sum(logprob(clamp(g[x]), y) for x, y in obs)
            if h_ll >= null_ll:
                kept[k] = g
        return kept

    def _build_grids(self, action):
        grids = super()._build_grids(action)
        if self.policy16_name not in ("MULTI_SCOPE_FULL", "NO_2BIT_CONJ", "NO_NEW_BASE_SCOPE", "DISCARD_FAILED"):
            return grids
        grids.pop("SCOPE_RESCUE", None)
        self.last_meta[action].pop("SCOPE_RESCUE", None)

        obs = self.obs[action]
        frozen_bases = self._active_frozen_bases(action)
        allow_new = self.policy16_name != "NO_NEW_BASE_SCOPE"

        g1, info1 = fit_residual_scope(obs, PREDS_1BIT, frozen_bases, self.concept_vecs, allow_new)
        grids["RESIDUAL_SCOPE_1BIT"] = g1
        self.last_meta[action]["RESIDUAL_SCOPE_1BIT"] = info1

        if self.policy16_name != "NO_2BIT_CONJ":
            g2, info2 = fit_residual_scope(obs, PREDS_2BIT, frozen_bases, self.concept_vecs, allow_new)
            grids["RESIDUAL_SCOPE_2BIT_CONJ"] = g2
            self.last_meta[action]["RESIDUAL_SCOPE_2BIT_CONJ"] = info2

        self.last_grids[action] = grids
        return grids


class Session16:
    def __init__(self, live, config):
        self.fit = Learner("DAG-REUSE", live, config["source_gates"])
        self.c = config
        self.old = None
        self.policies = {}
        self.sealed = False

    def save(self):
        self.old = deepcopy((self.fit.registry, self.fit.models, self.fit.raw))
        return {"base_versions": {a: m["version"] for a, m in self.old[0].items()}}

    def start_adapt(self):
        for name in self.c["replay_policies"]:
            self.policies[name] = PolicyState16(name, self.old, deepcopy(self.fit.registry), self.c)
        acquired = {
            str(a): {"version": e["version"], "values": feature_vec(("c", a, e["version"]), self.fit.registry)}
            for a, e in sorted(self.fit.registry.items())
        }
        return {"policies": list(self.c["replay_policies"]), "acquired_concepts": acquired}

    def replay_lock(self, action, contexts):
        if any(x not in self.fit.live for x in contexts):
            raise ValueError("inaccessible context")
        return {p: self.policies[p].lock_batch_predictions(action, contexts) for p in self.c["replay_policies"]}

    def replay_observe(self, action, contexts, bits):
        if len(contexts) != len(bits) or not set(bits) <= {0, 1}:
            raise ValueError("invalid bits")
        return {p: self.policies[p].observe_batch(action, contexts, bits) for p in self.c["replay_policies"]}

    def final(self, contexts):
        self.sealed = True
        return {
            p: {str(a): self.policies[p].final_readout(a, contexts) for a in (2, 3)}
            for p in self.policies
        }


def worker():
    start = time.process_time()
    core = None
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - start}), flush=True)
            return
        if core is not None and core.sealed:
            raise ValueError("readout is sealed")
        if op == "init":
            core = Session16(**args)
            result = {"concepts": 0}
        elif op in ("save", "start_adapt", "replay_lock", "replay_observe", "final"):
            result = getattr(core, op)(**args)
        elif op in ("begin", "batch", "observe", "freeze", "close"):
            result = getattr(core.fit, op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
