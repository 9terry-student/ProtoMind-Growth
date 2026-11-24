"""Provisional representation learning, approximate growing-tree model averaging,
anytime-valid composite-null E-process verification gate, and adaptive tree ensemble baseline
for H-B-INQUIRY-009.

Does NOT modify world_discovery_b/core.py, inquiry_007/, or inquiry_008/.
"""
import itertools
import json
import math
from random import Random
import numpy as np

if __package__:
    from inquiry_008.representation import (
        AdaptiveTreeBaseline,
        TreeNode,
        _beta_marginal_ll,
        _fisher_unequal_two_sided,
        _pair_split_ll_gain,
        _split_ll_gain,
        eval_feature_vec,
        eval_tree_dict,
    )
else:
    from representation_008 import (
        AdaptiveTreeBaseline,
        TreeNode,
        _beta_marginal_ll,
        _fisher_unequal_two_sided,
        _pair_split_ll_gain,
        _split_ll_gain,
        eval_feature_vec,
        eval_tree_dict,
    )

EPS = 1e-6


def _log_binom_sup(s, n):
    """Exact log sup_{p in (0,1)} p^s (1-p)^(n-s)."""
    if n <= 0:
        return 0.0
    if s <= 0 or s >= n:
        return 0.0
    p_hat = s / float(n)
    return s * math.log(p_hat) + (n - s) * math.log(1.0 - p_hat)


class ProvisionalCandidate:
    """Explicit lifecycle candidate representation (PROVISIONAL -> CONSOLIDATED / REJECTED).

    Strict evidence separation:
      - Pre-creation data (D_pre): used ONLY to propose features, lock branch grouping
        (for depth-2 splits), and initialize starting predictive parameters.
      - Post-creation data (D_post): strictly post-creation locked prequential observations
        used for (a) approximate model-average weight (llr_post) and (b) verification gate
        (either legacy_008 or anytime-valid Universal Inference composite-null E-process).
    """

    def __init__(
        self,
        proposal_id,
        action,
        target_leaf_id,
        features,
        created_step,
        trigger_cause,
        pre_existing_preds,
        pre_candidate_preds,
        init_branch_stats,
        alpha=0.5,
    ):
        self.proposal_id = int(proposal_id)
        self.action = int(action)
        self.target_leaf_id = int(target_leaf_id)
        self.features = tuple(features)
        self.delta_leaves = 1 if len(self.features) == 1 else 3
        self.created_step = int(created_step)
        self.resolved_step = None
        self.state = "PROVISIONAL"
        self.trigger_cause = trigger_cause
        self.pre_existing_preds = pre_existing_preds
        self.pre_candidate_preds = pre_candidate_preds
        self.alpha = float(alpha)

        n_branches = 1 << len(self.features)
        self.init_n = [int(x[0]) for x in init_branch_stats]
        self.init_o = [int(x[1]) for x in init_branch_stats]
        self.run_n = list(self.init_n)
        self.run_o = list(self.init_o)

        # Pre-locked contrast grouping from D_pre ONLY (zero data-dependent post-creation sorting!)
        init_probs = [(self.init_o[b] + self.alpha) / (self.init_n[b] + 2.0 * self.alpha) for b in range(n_branches)]
        if n_branches == 2:
            self.locked_lo_group = (0,) if init_probs[0] <= init_probs[1] else (1,)
            self.locked_hi_group = (1,) if init_probs[0] <= init_probs[1] else (0,)
        else:
            order = sorted(range(n_branches), key=lambda b: init_probs[b])
            self.locked_lo_group = tuple(order[:2])
            self.locked_hi_group = tuple(order[2:])

        # Strictly independent post-creation statistics
        self.post_n = [0] * n_branches
        self.post_o = [0] * n_branches
        self.post_total = 0
        self.post_ones_total = 0
        self.log_lik_cand_post = 0.0   # sum log q_i(y_i | b_i) for E-process numerator
        self.llr_post = 0.0            # sum log(q_i(y_i|b_i) / p_existing_i(y_i)) for approximate BMA
        self.max_log_e_seen = 0.0

    def branch_index(self, ctx_idx, ctx_bits, concept_tables):
        b = 0
        for feat in self.features:
            bit = int(eval_feature_vec(feat, ctx_bits, concept_tables)[ctx_idx])
            b = (b << 1) | bit
        return b

    def predict_branch_prob(self, b):
        return (self.run_o[b] + self.alpha) / (self.run_n[b] + 2.0 * self.alpha)

    def predict_all_in_leaf(self, ctx_bits, concept_tables):
        n_ctx = ctx_bits.shape[0]
        code = np.zeros(n_ctx, dtype=np.int32)
        for feat in self.features:
            code = (code << 1) | eval_feature_vec(feat, ctx_bits, concept_tables)
        probs = np.array([self.predict_branch_prob(b) for b in range(1 << len(self.features))], dtype=np.float64)
        return probs[code]

    def observe_post(self, ctx_idx, y, p_existing, ctx_bits, concept_tables):
        b = self.branch_index(ctx_idx, ctx_bits, concept_tables)
        p_cand = min(max(self.predict_branch_prob(b), EPS), 1.0 - EPS)
        p_ex = min(max(float(p_existing), EPS), 1.0 - EPS)
        ll_c = math.log(p_cand) if y else math.log(1.0 - p_cand)
        ll_e = math.log(p_ex) if y else math.log(1.0 - p_ex)
        self.log_lik_cand_post += ll_c
        self.llr_post += ll_c - ll_e
        self.run_n[b] += 1
        self.run_o[b] += int(y)
        self.post_n[b] += 1
        self.post_o[b] += int(y)
        self.post_total += 1
        self.post_ones_total += int(y)
        le = self.log_e_value()
        if le > self.max_log_e_seen:
            self.max_log_e_seen = le

    def log_e_value(self):
        """Exact Universal Inference composite-null log E-process:
        log E_t = sum_{i=1}^t log q_i(y_i | b_i) - sup_{p in (0,1)} [S_t log p + (t - S_t) log(1-p)].
        Anytime-valid under H_0: Y_t | L i.i.d. Bernoulli(p_L) independent of b(X_t), even with adaptive sampling.
        """
        return self.log_lik_cand_post - _log_binom_sup(self.post_ones_total, self.post_total)

    def min_locked_group_post_obs(self):
        n_lo = sum(self.post_n[b] for b in self.locked_lo_group)
        n_hi = sum(self.post_n[b] for b in self.locked_hi_group)
        return min(n_lo, n_hi)

    def legacy_post_fisher_p(self):
        """Exact 008 legacy Fisher p-value (retained ONLY for legacy_008 ablation arms)."""
        n_b = len(self.post_n)
        if n_b == 2:
            if min(self.post_n[0], self.post_n[1]) < 2:
                return 1.0
            return _fisher_unequal_two_sided(self.post_o[0], self.post_n[0], self.post_o[1], self.post_n[1])
        probs = [self.predict_branch_prob(b) for b in range(n_b)]
        order = sorted(range(n_b), key=lambda i: probs[i])
        n0 = sum(self.post_n[i] for i in order[:2])
        o0 = sum(self.post_o[i] for i in order[:2])
        n1 = sum(self.post_n[i] for i in order[2:])
        o1 = sum(self.post_o[i] for i in order[2:])
        if min(n0, n1) < 2:
            return 1.0
        return _fisher_unequal_two_sided(o0, n0, o1, n1)

    def legacy_min_group_obs(self):
        if len(self.post_n) == 2:
            return min(self.post_n[0], self.post_n[1])
        probs = [self.predict_branch_prob(b) for b in range(len(self.post_n))]
        order = sorted(range(len(self.post_n)), key=lambda i: probs[i])
        return min(sum(self.post_n[i] for i in order[:2]), sum(self.post_n[i] for i in order[2:]))

    def to_export_dict(self):
        return {
            "proposal_id": self.proposal_id,
            "action": self.action,
            "target_leaf_id": self.target_leaf_id,
            "features": [list(f) for f in self.features],
            "delta_leaves": self.delta_leaves,
            "state": self.state,
            "created_step": self.created_step,
            "post_total": self.post_total,
            "llr_post": self.llr_post,
            "log_e_value": self.log_e_value(),
            "run_n": list(self.run_n),
            "run_o": list(self.run_o),
        }


class ProvisionalGrowthLearner:
    """Cold-start selective structural growth with explicit 4-state lifecycle
    (PROVISIONAL / CONSOLIDATED / REJECTED / RETIRED), approximate prequential model averaging,
    and switchable verification gate (legacy_008 vs anytime-valid E-process).
    """

    def __init__(
        self,
        n_sensors,
        n_actions=4,
        cfg=None,
        use_soft_pred=True,
        use_soft_act=True,
        gate_mode="e_process",
        random_proposals=False,
        seed=934099,
    ):
        cfg = cfg or {}
        self.k = int(n_sensors)
        self.n_actions = int(n_actions)
        self.n_ctx = 1 << self.k
        self.cfg = cfg
        self.alpha = float(cfg.get("beta_prior", 0.5))
        self.use_soft_pred = bool(use_soft_pred)
        self.use_soft_act = bool(use_soft_act)
        self.gate_mode = str(gate_mode)
        self.random_proposals = bool(random_proposals)
        self.rng = Random(seed)

        self.prior_base = float(cfg.get("provisional_prior_base", 0.25))
        self.comp_pen = float(cfg.get("provisional_complexity_penalty", 0.55))
        self.bma_temp = float(cfg.get("provisional_bma_temp", 0.75))

        self.ctx_bits = np.array(
            [[(c >> (self.k - 1 - j)) & 1 for j in range(self.k)] for c in range(self.n_ctx)],
            dtype=np.int32,
        )

        self._next_node_id = 0
        self.roots = [self._new_leaf(depth=0, parent_id=None) for _ in range(self.n_actions)]
        self.verified_concepts = {}
        self._concept_tables = {}
        self._next_concept_id = 0
        self._next_proposal_id = 0

        self.active_candidates = [[] for _ in range(self.n_actions)]
        self.proposals_count = [0] * self.n_actions
        self.genealogy = []
        self.retired_actions = set()  # tracks actions that had a RETIRED/PRUNED event (for stale concept audit!)
        self.all_obs_by_action = [[] for _ in range(self.n_actions)]  # full experience log for equal-experience retrain audit

        self.cell_visits = np.zeros((self.n_ctx, self.n_actions), dtype=np.int32)
        self.total_observations = 0
        self.candidate_evals = 0
        self.consolidated_proposals_count = 0
        self.rejected_proposals_count = 0
        self.retired_events_count = 0
        self.reused_proposals_consolidated = 0
        self.verification_delays = []
        self.candidate_lifetimes = []

    def _new_leaf(self, depth, parent_id):
        nid = self._next_node_id
        self._next_node_id += 1
        return TreeNode(nid, depth=depth, parent_id=parent_id, alpha=self.alpha)

    def _route_leaf(self, action, ctx_idx):
        node = self.roots[action]
        path_features = set()
        while not node.is_leaf:
            path_features.add(node.feature)
            bit = int(eval_feature_vec(node.feature, self.ctx_bits, self._concept_tables)[ctx_idx])
            node = node.right if bit else node.left
        return node, path_features

    def _leaf_context_mask(self, action, target_leaf_id):
        mask = np.zeros(self.n_ctx, dtype=bool)

        def _rec(node, idxs):
            if len(idxs) == 0:
                return
            if node.is_leaf:
                if node.node_id == target_leaf_id:
                    mask[idxs] = True
                return
            fvec = eval_feature_vec(node.feature, self.ctx_bits, self._concept_tables)
            vals = fvec[idxs]
            _rec(node.left, idxs[vals == 0])
            _rec(node.right, idxs[vals == 1])

        _rec(self.roots[action], np.arange(self.n_ctx, dtype=np.int32))
        return mask

    def _find_node_and_parent(self, action, node_id):
        def _rec(node, parent, side):
            if node.node_id == node_id:
                return node, parent, side
            if node.is_leaf:
                return None, None, None
            res = _rec(node.left, node, "left")
            if res[0] is not None:
                return res
            return _rec(node.right, node, "right")
        return _rec(self.roots[action], None, None)

    def _leaf_model_weights(self, action, leaf_id):
        """Approximate prequential model-average weights over {consolidated_base} U {PROVISIONAL in leaf_id}."""
        cands = [c for c in self.active_candidates[action] if c.target_leaf_id == leaf_id]
        if not cands:
            return 1.0, []
        log_ws = [0.0]
        for c in cands:
            log_pi = math.log(self.prior_base) - self.comp_pen * float(c.delta_leaves)
            log_ws.append(log_pi + self.bma_temp * float(c.llr_post))
        m = max(log_ws)
        ws = [math.exp(x - m) for x in log_ws]
        tot = sum(ws)
        ws = [x / tot for x in ws]
        return ws[0], list(zip(cands, ws[1:]))

    def predict_consolidated_action(self, action):
        """Predict using CONSOLIDATED tree ONLY (zero PROVISIONAL weight)."""
        out = np.empty(self.n_ctx, dtype=np.float64)

        def _rec(node, idxs):
            if len(idxs) == 0:
                return
            if node.is_leaf:
                out[idxs] = node.predict_prob()
                return
            fvec = eval_feature_vec(node.feature, self.ctx_bits, self._concept_tables)
            vals = fvec[idxs]
            _rec(node.left, idxs[vals == 0])
            _rec(node.right, idxs[vals == 1])

        _rec(self.roots[action], np.arange(self.n_ctx, dtype=np.int32))
        return out

    def predict_soft_action(self, action):
        """Approximate growing-tree model average combining consolidated tree + PROVISIONAL candidates."""
        base = self.predict_consolidated_action(action)
        if not self.active_candidates[action]:
            return base
        out = base.copy()
        leaf_ids = sorted(set(c.target_leaf_id for c in self.active_candidates[action]))
        for lid in leaf_ids:
            w_base, cand_ws = self._leaf_model_weights(action, lid)
            if not cand_ws:
                continue
            lm = self._leaf_context_mask(action, lid)
            if not np.any(lm):
                continue
            mix_p = w_base * base[lm]
            for cand, w_c in cand_ws:
                p_c = cand.predict_all_in_leaf(self.ctx_bits, self._concept_tables)
                mix_p = mix_p + w_c * p_c[lm]
            out[lm] = mix_p
        return out

    def predict_action(self, action):
        return self.predict_soft_action(action) if self.use_soft_pred else self.predict_consolidated_action(action)

    def predict_cell(self, ctx_idx, action):
        leaf, _ = self._route_leaf(action, ctx_idx)
        p_base = leaf.predict_prob()
        if not self.use_soft_pred:
            return p_base
        w_base, cand_ws = self._leaf_model_weights(action, leaf.node_id)
        if not cand_ws:
            return p_base
        p_mix = w_base * p_base
        for cand, w_c in cand_ws:
            b = cand.branch_index(ctx_idx, self.ctx_bits, self._concept_tables)
            p_mix += w_c * cand.predict_branch_prob(b)
        return p_mix

    def predict_grid(self):
        return np.stack([self.predict_action(a) for a in range(self.n_actions)], axis=1).tolist()

    def predict_consolidated_grid(self):
        return np.stack([self.predict_consolidated_action(a) for a in range(self.n_actions)], axis=1).tolist()

    def predict_soft_grid(self):
        return np.stack([self.predict_soft_action(a) for a in range(self.n_actions)], axis=1).tolist()

    def _available_features(self, action, exclude_features):
        feats = [("raw", s) for s in range(self.k) if ("raw", s) not in exclude_features]
        # Only CONSOLIDATED concepts from OTHER actions are eligible (PROVISIONAL never registered!)
        for cid, cmeta in self.verified_concepts.items():
            if cmeta["source_action"] != action and ("concept", cid) not in exclude_features:
                feats.append(("concept", cid))
        return feats

    def _register_concept_if_qualified(self, action, node_id, proposal_id, verified_step, evidence_margin):
        # Strictly computed from CONSOLIDATED tree only!
        preds = self.predict_consolidated_action(action)
        effect = float(np.max(preds) - np.min(preds))
        if effect < float(self.cfg.get("reuse_min_concept_effect", 0.25)):
            return
        if evidence_margin < float(self.cfg.get("reuse_min_verified_margin", 1.8)):
            return
        table = (preds >= 0.5).astype(np.int32)
        if int(np.sum(table)) in (0, self.n_ctx):
            return
        for existing in self.verified_concepts.values():
            if np.array_equal(existing["table"], table) or np.array_equal(existing["table"], 1 - table):
                return
        cid = self._next_concept_id
        self._next_concept_id += 1
        self._concept_tables[cid] = table
        self.verified_concepts[cid] = {
            "concept_id": cid,
            "source_action": int(action),
            "source_node_id": int(node_id),
            "source_proposal_id": int(proposal_id),
            "verified_step": int(verified_step),
            "effect_range": effect,
            "table": table,
            "stale_after_retirement": False,
        }
        self.genealogy.append({
            "event": "CONCEPT_REGISTERED",
            "step": int(verified_step),
            "concept_id": cid,
            "source_action": int(action),
            "source_node_id": int(node_id),
            "source_proposal_id": int(proposal_id),
            "effect_range": effect,
        })

    def _consolidate_candidate(self, action, cand, step, gate_stat):
        leaf, _, _ = self._find_node_and_parent(action, cand.target_leaf_id)
        if leaf is None or not leaf.is_leaf:
            return
        all_c = list(leaf.hist_ctx)
        all_y = list(leaf.hist_y)

        def _populate_leaf(node, idxs_c, idxs_y):
            node.n = len(idxs_y)
            node.ones = int(sum(idxs_y))
            node.hist_ctx = list(idxs_c)
            node.hist_y = list(idxs_y)
            node.recent_briers = []
            node.counterexamples = 0

        cand.state = "CONSOLIDATED"
        cand.resolved_step = int(step)
        delay = int(step) - int(cand.created_step)
        self.verification_delays.append(delay)
        self.candidate_lifetimes.append(delay)

        if len(cand.features) == 1:
            feat = cand.features[0]
            leaf.is_leaf = False
            leaf.feature = feat
            leaf.created_step = cand.created_step
            leaf.verified_step = step
            leaf.origin = "RANDOM_PROPOSAL_SPLIT" if self.random_proposals else (
                "COUNTEREXAMPLE_REUSE_SPLIT" if feat[0] == "concept" else "COUNTEREXAMPLE_SPLIT"
            )
            leaf.proposal_id = cand.proposal_id
            leaf.is_reused_feature = (feat[0] == "concept")
            leaf.verification_llr = cand.llr_post
            leaf.verification_fisher_p = gate_stat.get("fisher_p")
            leaf.cause_leaf_n = cand.trigger_cause["leaf_n"]
            leaf.cause_leaf_brier = cand.trigger_cause["leaf_brier"]
            leaf.cause_counterexamples = cand.trigger_cause["counterexamples"]
            leaf.left = self._new_leaf(leaf.depth + 1, leaf.node_id)
            leaf.right = self._new_leaf(leaf.depth + 1, leaf.node_id)
            fvec = eval_feature_vec(feat, self.ctx_bits, self._concept_tables)
            lc, ly, rc, ry = [], [], [], []
            for ci, yi in zip(all_c, all_y):
                if int(fvec[ci]) == 0:
                    lc.append(ci); ly.append(yi)
                else:
                    rc.append(ci); ry.append(yi)
            _populate_leaf(leaf.left, lc, ly)
            _populate_leaf(leaf.right, rc, ry)
            if leaf.is_reused_feature:
                self.reused_proposals_consolidated += 1
        else:
            f1, f2 = cand.features
            leaf.is_leaf = False
            leaf.feature = f1
            leaf.created_step = cand.created_step
            leaf.verified_step = step
            leaf.origin = "RANDOM_PROPOSAL_PAIR" if self.random_proposals else (
                "COUNTEREXAMPLE_PAIR_REUSE" if (f1[0] == "concept" or f2[0] == "concept") else "COUNTEREXAMPLE_PAIR_SPLIT"
            )
            leaf.proposal_id = cand.proposal_id
            leaf.is_reused_feature = (f1[0] == "concept")
            leaf.verification_llr = cand.llr_post
            leaf.verification_fisher_p = gate_stat.get("fisher_p")
            leaf.cause_leaf_n = cand.trigger_cause["leaf_n"]
            leaf.cause_leaf_brier = cand.trigger_cause["leaf_brier"]
            leaf.cause_counterexamples = cand.trigger_cause["counterexamples"]
            f1v = eval_feature_vec(f1, self.ctx_bits, self._concept_tables)
            f2v = eval_feature_vec(f2, self.ctx_bits, self._concept_tables)

            left_mid = self._new_leaf(leaf.depth + 1, leaf.node_id)
            right_mid = self._new_leaf(leaf.depth + 1, leaf.node_id)
            leaf.left, leaf.right = left_mid, right_mid

            for mid, b1 in ((left_mid, 0), (right_mid, 1)):
                mid.is_leaf = False
                mid.feature = f2
                mid.created_step = cand.created_step
                mid.verified_step = step
                mid.origin = leaf.origin
                mid.proposal_id = cand.proposal_id
                mid.is_reused_feature = (f2[0] == "concept")
                mid.verification_llr = cand.llr_post
                mid.verification_fisher_p = gate_stat.get("fisher_p")
                mid.cause_leaf_n = cand.trigger_cause["leaf_n"]
                mid.cause_leaf_brier = cand.trigger_cause["leaf_brier"]
                mid.cause_counterexamples = cand.trigger_cause["counterexamples"]
                mid.left = self._new_leaf(mid.depth + 1, mid.node_id)
                mid.right = self._new_leaf(mid.depth + 1, mid.node_id)
                l_c, l_y, r_c, r_y = [], [], [], []
                for ci, yi in zip(all_c, all_y):
                    if int(f1v[ci]) == b1:
                        if int(f2v[ci]) == 0:
                            l_c.append(ci); l_y.append(yi)
                        else:
                            r_c.append(ci); r_y.append(yi)
                _populate_leaf(mid.left, l_c, l_y)
                _populate_leaf(mid.right, r_c, r_y)
            if f1[0] == "concept" or f2[0] == "concept":
                self.reused_proposals_consolidated += 1

        self.consolidated_proposals_count += 1
        # Close any rival PROVISIONAL candidates on this same leaf
        for other in list(self.active_candidates[action]):
            if other.target_leaf_id == cand.target_leaf_id and other is not cand:
                other.state = "REJECTED"
                other.resolved_step = int(step)
                self.candidate_lifetimes.append(int(step) - int(other.created_step))
                self.rejected_proposals_count += 1
        self.active_candidates[action] = [
            c for c in self.active_candidates[action] if c.target_leaf_id != cand.target_leaf_id
        ]
        post_consolidated_preds = self.predict_consolidated_action(action).tolist()
        self.genealogy.append({
            "event": "CONSOLIDATED",
            "step": int(step),
            "action": int(action),
            "proposal_id": cand.proposal_id,
            "node_id": leaf.node_id,
            "features": [list(f) for f in cand.features],
            "delta_leaves": cand.delta_leaves,
            "is_reused": any(f[0] == "concept" for f in cand.features),
            "verification_delay": delay,
            "post_total": int(cand.post_total),
            "llr_post": float(cand.llr_post),
            "gate_mode": self.gate_mode,
            "gate_stat": gate_stat,
            "trigger_cause": cand.trigger_cause,
            "post_consolidated_preds": post_consolidated_preds,
        })
        margin_for_concept = gate_stat.get("log_e", cand.llr_post) if self.gate_mode == "e_process" else cand.llr_post
        self._register_concept_if_qualified(action, leaf.node_id, cand.proposal_id, step, margin_for_concept)

    def _maybe_retire_contradicted_parent(self, action, leaf, step):
        win = int(self.cfg.get("drift_window", 8))
        if leaf.parent_id is None or len(leaf.recent_briers) < win or leaf.n < win + 3:
            return False
        recent_mean = float(np.mean(leaf.recent_briers[-win:]))
        if recent_mean < float(self.cfg.get("drift_brier_threshold", 0.34)):
            return False
        parent, _, _ = self._find_node_and_parent(action, leaf.parent_id)
        if parent is None or parent.is_leaf:
            return False
        rec_c, rec_y = [], []
        for lf in parent.leaves():
            take = min(len(lf.hist_ctx), win)
            rec_c.extend(lf.hist_ctx[-take:])
            rec_y.extend(lf.hist_y[-take:])
        old_feat = list(parent.feature) if parent.feature is not None else None
        old_pid = parent.proposal_id
        parent.is_leaf = True
        parent.feature = None
        parent.left = None
        parent.right = None
        parent.n = len(rec_y)
        parent.ones = int(sum(rec_y))
        parent.hist_ctx = rec_c
        parent.hist_y = rec_y
        parent.recent_briers = []
        parent.counterexamples = max(2, int(parent.n * 0.4))
        parent.origin = "RETIRED_ON_CONTRADICTION"
        parent.is_reused_feature = False
        for c in self.active_candidates[action]:
            c.state = "REJECTED"
            c.resolved_step = int(step)
            self.candidate_lifetimes.append(int(step) - int(c.created_step))
            self.rejected_proposals_count += 1
        self.active_candidates[action] = []
        self.retired_events_count += 1
        self.retired_actions.add(int(action))
        # Per Section 9: do NOT alter concept registration/reuse behavior; explicitly flag stale concepts for audit!
        stale_flagged = []
        for cid, cmeta in self.verified_concepts.items():
            if cmeta["source_action"] == int(action):
                cmeta["stale_after_retirement"] = True
                stale_flagged.append(cid)
        self.genealogy.append({
            "event": "RETIRED",
            "step": int(step),
            "action": int(action),
            "node_id": parent.node_id,
            "old_proposal_id": old_pid,
            "old_feature": old_feat,
            "recent_brier": recent_mean,
            "retained_recent_obs": parent.n,
            "stale_concept_ids_left": stale_flagged,
        })
        return True

    def _maybe_propose_candidate(self, action, leaf, path_features, step):
        max_depth = int(self.cfg.get("max_depth", 4))
        max_leaves = int(self.cfg.get("max_leaves_per_action", 12))
        max_active = int(self.cfg.get("max_active_candidates_per_action", 2))
        max_props = int(self.cfg.get("max_proposals_per_action", 20))
        if (
            len(self.active_candidates[action]) >= max_active
            or self.proposals_count[action] >= max_props
            or len(self.roots[action].leaves()) >= max_leaves
        ):
            return None

        if self.random_proposals:
            elig_leaves = [lf for lf in self.roots[action].leaves() if lf.depth < max_depth and lf.n >= 4]
            if not elig_leaves:
                return None
            if leaf.n < int(self.cfg.get("min_leaf_obs_for_counterexample", 4)) or (self.total_observations % 2 != 0):
                return None
            target_leaf = elig_leaves[self.rng.randrange(len(elig_leaves))]
            excl = set()
            cur = target_leaf
            while cur.parent_id is not None:
                par, _, _ = self._find_node_and_parent(action, cur.parent_id)
                if par is None:
                    break
                if par.feature is not None:
                    excl.add(par.feature)
                cur = par
        else:
            if leaf.depth >= max_depth:
                return None
            if (
                leaf.n < int(self.cfg.get("min_leaf_obs_for_counterexample", 4))
                or leaf.empirical_brier() < float(self.cfg.get("min_leaf_residual_brier", 0.13))
                or leaf.counterexamples < int(self.cfg.get("min_counterexample_count", 2))
            ):
                return None
            target_leaf = leaf
            excl = path_features

        existing_feats = {c.features for c in self.active_candidates[action] if c.target_leaf_id == target_leaf.node_id}
        avail = self._available_features(action, excl)
        if not avail:
            return None

        ctxs = np.array(target_leaf.hist_ctx, dtype=np.int32)
        ys = np.array(target_leaf.hist_y, dtype=np.int32)

        chosen_feats = None
        best_gain = -1e9
        min_gain = float(self.cfg.get("min_proposal_ll_gain", 1.35))

        if self.random_proposals:
            self.candidate_evals += len(avail)
            if target_leaf.depth + 2 <= max_depth and len(avail) >= 2 and self.rng.random() < 0.35:
                f1, f2 = self.rng.sample(avail, 2)
                cand_f = (f1, f2)
            else:
                cand_f = (avail[self.rng.randrange(len(avail))],)
            if cand_f in existing_feats:
                return None
            chosen_feats = cand_f
            best_gain = 0.0
        else:
            for feat in avail:
                self.candidate_evals += 1
                if (feat,) in existing_feats:
                    continue
                vals = eval_feature_vec(feat, self.ctx_bits, self._concept_tables)[ctxs]
                gain = _split_ll_gain(vals, ys, alpha=self.alpha)
                if gain > best_gain:
                    best_gain = gain
                    chosen_feats = (feat,)

            if (
                best_gain < min_gain
                and target_leaf.n >= 8
                and target_leaf.depth + 2 <= max_depth
                and len(self.roots[action].leaves()) + 3 <= max_leaves
            ):
                pair_pool = avail[:10]
                for f1, f2 in itertools.combinations(pair_pool, 2):
                    self.candidate_evals += 1
                    if (f1, f2) in existing_feats:
                        continue
                    v1 = eval_feature_vec(f1, self.ctx_bits, self._concept_tables)[ctxs]
                    v2 = eval_feature_vec(f2, self.ctx_bits, self._concept_tables)[ctxs]
                    gain = _pair_split_ll_gain(v1, v2, ys, alpha=self.alpha) - 0.8
                    if gain > best_gain:
                        best_gain = gain
                        chosen_feats = (f1, f2)

            if chosen_feats is None or best_gain < min_gain:
                return None

        n_b = 1 << len(chosen_feats)
        code = np.zeros(len(ctxs), dtype=np.int32)
        for feat in chosen_feats:
            code = (code << 1) | eval_feature_vec(feat, self.ctx_bits, self._concept_tables)[ctxs]
        init_stats = []
        for b in range(n_b):
            m = code == b
            init_stats.append((int(np.sum(m)), int(np.sum(ys[m]))))

        pre_existing = self.predict_consolidated_action(action)
        leaf_mask = self._leaf_context_mask(action, target_leaf.node_id)

        self._next_proposal_id += 1
        pid = self._next_proposal_id
        self.proposals_count[action] += 1

        trigger_cause = {
            "leaf_id": target_leaf.node_id,
            "leaf_n": int(target_leaf.n),
            "leaf_brier": float(target_leaf.empirical_brier()),
            "counterexamples": int(target_leaf.counterexamples),
            "pre_proposal_ll_gain": float(best_gain),
            "mode": "RANDOM_UNDIRECTED" if self.random_proposals else "COUNTEREXAMPLE_DRIVEN",
        }
        cand = ProvisionalCandidate(
            proposal_id=pid,
            action=action,
            target_leaf_id=target_leaf.node_id,
            features=chosen_feats,
            created_step=step,
            trigger_cause=trigger_cause,
            pre_existing_preds=pre_existing.tolist(),
            pre_candidate_preds=[],
            init_branch_stats=init_stats,
            alpha=self.alpha,
        )
        cand_leaf_preds = cand.predict_all_in_leaf(self.ctx_bits, self._concept_tables)
        pre_cand_full = np.where(leaf_mask, cand_leaf_preds, pre_existing)
        cand.pre_candidate_preds = pre_cand_full.tolist()

        self.active_candidates[action].append(cand)
        self.genealogy.append({
            "event": "PROVISIONAL_CREATED",
            "step": int(step),
            "action": int(action),
            "proposal_id": pid,
            "target_leaf_id": target_leaf.node_id,
            "features": [list(f) for f in chosen_feats],
            "delta_leaves": cand.delta_leaves,
            "is_reused": any(f[0] == "concept" for f in chosen_feats),
            "locked_lo_group": list(cand.locked_lo_group),
            "locked_hi_group": list(cand.locked_hi_group),
            "trigger_cause": trigger_cause,
            "mean_competing_abs_gap": float(np.mean(np.abs(pre_cand_full[leaf_mask] - pre_existing[leaf_mask]))) if np.any(leaf_mask) else 0.0,
        })
        return cand

    def _evaluate_gate(self, cand):
        """Return (decision, gate_stat) where decision in ('CONSOLIDATE', 'REJECT', 'WAIT')."""
        if self.gate_mode == "legacy_008":
            lg = self.cfg["legacy_gate"]
            min_post = int(lg["verification_min_post_obs"])
            min_br = int(lg["verification_min_per_branch"])
            ll_app = float(lg["verification_ll_approve"])
            ll_rej = float(lg["verification_ll_reject"])
            max_post = int(lg["verification_max_obs"])
            f_alpha = float(lg["verification_fisher_alpha"])
            if cand.post_total >= min_post and cand.legacy_min_group_obs() >= min_br:
                fp = cand.legacy_post_fisher_p()
                stat = {"llr_post": float(cand.llr_post), "fisher_p": float(fp), "log_e": float(cand.log_e_value())}
                if cand.llr_post >= ll_app and fp <= f_alpha:
                    return "CONSOLIDATE", stat
                if cand.llr_post <= ll_rej or cand.post_total >= max_post:
                    return "REJECT", {**stat, "reason": "LEGACY_LOW_LLR" if cand.llr_post <= ll_rej else "LEGACY_TIMEOUT"}
            elif cand.post_total >= max_post:
                return "REJECT", {"llr_post": float(cand.llr_post), "fisher_p": 1.0, "log_e": float(cand.log_e_value()), "reason": "LEGACY_UNBALANCED_TIMEOUT"}
            return "WAIT", {}

        if self.gate_mode == "e_process":
            eg = self.cfg["e_process_gate"]
            min_post = int(eg["min_post_obs"])
            min_grp = int(eg["min_per_group"])
            le_app = float(eg["log_e_approve"])
            le_rej = float(eg["log_e_reject"])
            max_post = int(eg["max_post_obs"])
            le = float(cand.log_e_value())
            stat = {
                "log_e": le,
                "e_value": math.exp(min(le, 50.0)),
                "llr_post": float(cand.llr_post),
                "min_locked_group_obs": int(cand.min_locked_group_post_obs()),
            }
            if cand.post_total >= min_post and cand.min_locked_group_post_obs() >= min_grp:
                if le >= le_app:
                    return "CONSOLIDATE", stat
                if le <= le_rej or cand.post_total >= max_post:
                    return "REJECT", {**stat, "reason": "EPROC_LOW_E" if le <= le_rej else "EPROC_TIMEOUT"}
            elif cand.post_total >= max_post:
                return "REJECT", {**stat, "reason": "EPROC_UNBALANCED_TIMEOUT"}
            return "WAIT", {}

        raise ValueError(f"unknown gate_mode: {self.gate_mode}")

    def observe(self, ctx_idx, action, bit, step=None):
        step = self.total_observations if step is None else int(step)
        bit_i = int(bit)
        leaf, path_features = self._route_leaf(action, ctx_idx)
        p_base_before = leaf.predict_prob()
        p_pred_before = self.predict_cell(ctx_idx, action)
        brier_base = (bit_i - p_base_before) ** 2
        brier_pred = (bit_i - p_pred_before) ** 2

        # 1. Update independent post-creation evidence for PROVISIONAL candidates targeting this leaf
        to_consolidate = None
        to_reject = []
        for cand in list(self.active_candidates[action]):
            if cand.target_leaf_id != leaf.node_id:
                continue
            cand.observe_post(ctx_idx, bit_i, p_base_before, self.ctx_bits, self._concept_tables)
            dec, gstat = self._evaluate_gate(cand)
            if dec == "CONSOLIDATE":
                to_consolidate = (cand, gstat)
                break
            if dec == "REJECT":
                to_reject.append((cand, gstat))

        # 2. Update leaf stats & full experience log
        leaf.n += 1
        leaf.ones += bit_i
        leaf.hist_ctx.append(int(ctx_idx))
        leaf.hist_y.append(bit_i)
        leaf.recent_briers.append(brier_base)
        if brier_base >= 0.30:
            leaf.counterexamples += 1
        self.all_obs_by_action[action].append((int(ctx_idx), bit_i))
        self.cell_visits[ctx_idx, action] += 1
        self.total_observations += 1

        # 3. Apply candidate resolutions
        for cand, gstat in to_reject:
            if cand in self.active_candidates[action]:
                self.active_candidates[action].remove(cand)
                cand.state = "REJECTED"
                cand.resolved_step = int(step)
                self.candidate_lifetimes.append(int(step) - int(cand.created_step))
                self.rejected_proposals_count += 1
                self.genealogy.append({
                    "event": "REJECTED",
                    "step": int(step),
                    "action": int(action),
                    "proposal_id": cand.proposal_id,
                    "features": [list(f) for f in cand.features],
                    "post_total": int(cand.post_total),
                    "gate_mode": self.gate_mode,
                    "gate_stat": gstat,
                })

        consolidated_info = None
        if to_consolidate is not None:
            cand, gstat = to_consolidate
            self._consolidate_candidate(action, cand, step, gstat)
            consolidated_info = {"proposal_id": cand.proposal_id, **gstat}
        else:
            retired = self._maybe_retire_contradicted_parent(action, leaf, step)
            if not retired:
                self._maybe_propose_candidate(action, leaf, path_features, step)

        return {
            "p_base_before": p_base_before,
            "p_pred_before": p_pred_before,
            "brier_pred": brier_pred,
            "consolidated": consolidated_info,
        }

    def active_variance_grid(self):
        """Generic active acquisition score per (ctx, action).
        When use_soft_act=False (HARD-008, HARD-GATE, SOFT-PRED): identical to 008 GROW-A!
        When use_soft_act=True  (SOFT-ACT, SOFT-GATE, RAND-SOFT): uses exact approximate model-average
        total predictive variance (within-model variance + between-model disagreement across base + PROVISIONAL).
        """
        grid = np.zeros((self.n_ctx, self.n_actions), dtype=np.float64)
        for a in range(self.n_actions):
            if not self.use_soft_act:
                def _rec_hard(node, idxs):
                    if len(idxs) == 0:
                        return
                    if node.is_leaf:
                        base = node.leaf_variance() + 0.15 * node.empirical_brier() / (1.0 + 0.20 * node.n)
                        v_pen = (1.0 + self.cell_visits[idxs, a].astype(np.float64)) ** 2
                        grid[idxs, a] = base / v_pen
                        return
                    fvec = eval_feature_vec(node.feature, self.ctx_bits, self._concept_tables)
                    vals = fvec[idxs]
                    _rec_hard(node.left, idxs[vals == 0])
                    _rec_hard(node.right, idxs[vals == 1])
                _rec_hard(self.roots[a], np.arange(self.n_ctx, dtype=np.int32))
                if self.active_candidates[a]:
                    p_ex = self.predict_consolidated_action(a)
                    for cand in self.active_candidates[a]:
                        lm = self._leaf_context_mask(a, cand.target_leaf_id)
                        p_c = cand.predict_all_in_leaf(self.ctx_bits, self._concept_tables)
                        grid[lm, a] += 0.25 * ((p_c[lm] - p_ex[lm]) ** 2) / (1.0 + self.cell_visits[lm, a].astype(np.float64))
            else:
                # Model-averaged total epistemic variance: E_m[Var(p|m)] + Var_m(E[p|m])
                base_p = self.predict_consolidated_action(a)
                soft_p = self.predict_soft_action(a)
                within_v = np.zeros(self.n_ctx, dtype=np.float64)
                between_v = np.zeros(self.n_ctx, dtype=np.float64)

                def _rec_soft(node, idxs):
                    if len(idxs) == 0:
                        return
                    if node.is_leaf:
                        w_base, cand_ws = self._leaf_model_weights(a, node.node_id)
                        wv = w_base * (node.leaf_variance() + 0.12 * node.empirical_brier() / (1.0 + 0.20 * node.n))
                        bv = w_base * ((base_p[idxs] - soft_p[idxs]) ** 2)
                        for cand, w_c in cand_ws:
                            code = np.zeros(len(idxs), dtype=np.int32)
                            for feat in cand.features:
                                code = (code << 1) | eval_feature_vec(feat, self.ctx_bits, self._concept_tables)[idxs]
                            c_probs = np.array([cand.predict_branch_prob(b) for b in range(1 << len(cand.features))])
                            c_vars = np.array([
                                c_probs[b] * (1.0 - c_probs[b]) / (cand.run_n[b] + 2.0 * self.alpha + 1.0)
                                for b in range(len(c_probs))
                            ])
                            wv = wv + w_c * c_vars[code]
                            bv = bv + w_c * ((c_probs[code] - soft_p[idxs]) ** 2)
                        within_v[idxs] = wv
                        between_v[idxs] = bv
                        return
                    fvec = eval_feature_vec(node.feature, self.ctx_bits, self._concept_tables)
                    vals = fvec[idxs]
                    _rec_soft(node.left, idxs[vals == 0])
                    _rec_soft(node.right, idxs[vals == 1])

                _rec_soft(self.roots[a], np.arange(self.n_ctx, dtype=np.int32))
                v_pen = (1.0 + self.cell_visits[:, a].astype(np.float64)) ** 2
                # Weight between-model epistemic disagreement strongly (resolves active PROVISIONAL uncertainty)
                grid[:, a] = (within_v + 1.5 * between_v) / v_pen
        return grid

    def serialized_byte_footprint(self):
        """Exact total serialized byte footprint breakdown (Section 10)."""
        struct_bytes = len(json.dumps([r.to_dict() for r in self.roots], separators=(",", ":")).encode("utf-8"))
        concept_bytes = len(json.dumps({
            str(cid): {
                "source_action": m["source_action"],
                "table": m["table"].tolist(),
                "stale": m["stale_after_retirement"],
            }
            for cid, m in self.verified_concepts.items()
        }, separators=(",", ":")).encode("utf-8"))
        exp_buf_bytes = len(json.dumps(self.all_obs_by_action, separators=(",", ":")).encode("utf-8"))
        prov_bytes = len(json.dumps(
            [[c.to_export_dict() for c in act_c] for act_c in self.active_candidates],
            separators=(",", ":"),
        ).encode("utf-8"))
        return {
            "model_structure_bytes": struct_bytes,
            "concept_table_bytes": concept_bytes,
            "experience_buffer_bytes": exp_buf_bytes,
            "provisional_candidate_bytes": prov_bytes,
            "total_serialized_bytes": struct_bytes + concept_bytes + exp_buf_bytes + prov_bytes,
        }

    def export_state(self):
        stale_count = sum(1 for m in self.verified_concepts.values() if m["stale_after_retirement"])
        return {
            "trees": [r.to_dict() for r in self.roots],
            "concepts": {
                str(cid): {
                    "concept_id": cid,
                    "source_action": meta["source_action"],
                    "source_node_id": meta["source_node_id"],
                    "source_proposal_id": meta["source_proposal_id"],
                    "verified_step": meta["verified_step"],
                    "effect_range": meta["effect_range"],
                    "stale_after_retirement": meta["stale_after_retirement"],
                    "table": meta["table"].tolist(),
                }
                for cid, meta in self.verified_concepts.items()
            },
            "active_provisional": [
                [c.to_export_dict() for c in act_c] for act_c in self.active_candidates
            ],
            "all_obs_by_action": self.all_obs_by_action,
            "stale_concepts_after_source_retirement": stale_count,
            "verification_delays": list(self.verification_delays),
            "candidate_lifetimes": list(self.candidate_lifetimes),
            "genealogy": self.genealogy,
        }

    def storage(self):
        total_nodes = sum(r.count_nodes() for r in self.roots)
        total_leaves = sum(len(r.leaves()) for r in self.roots)
        total_internal = sum(len(r.internal_nodes()) for r in self.roots)
        max_d = max(r.max_tree_depth() for r in self.roots)
        active_prov = sum(len(x) for x in self.active_candidates)
        stale_c = sum(1 for m in self.verified_concepts.values() if m["stale_after_retirement"])
        return {
            "total_nodes": total_nodes,
            "total_leaves": total_leaves,
            "total_internal_splits": total_internal,
            "max_depth": max_d,
            "active_provisional_candidates": active_prov,
            "independent_proposals_total": sum(self.proposals_count),
            "independent_proposals_consolidated": self.consolidated_proposals_count,
            "independent_proposals_rejected": self.rejected_proposals_count,
            "retired_events_total": self.retired_events_count,
            "independent_verified_concepts": len(self.verified_concepts),
            "stale_concepts_after_source_retirement": stale_c,
            "reused_proposals_consolidated": self.reused_proposals_consolidated,
            "mean_verification_delay": (sum(self.verification_delays) / len(self.verification_delays)) if self.verification_delays else None,
            "mean_candidate_lifetime": (sum(self.candidate_lifetimes) / len(self.candidate_lifetimes)) if self.candidate_lifetimes else None,
            "candidate_evaluations": self.candidate_evals,
            **self.serialized_byte_footprint(),
        }


class AdaptiveTreeEnsemble:
    """Strong adaptive tree ensemble control (TREE-ENS): 5 subsampled adaptive trees over raw sensors only,
    NO concept reuse, NO verification gate. Averages predictive probabilities & uses ensemble variance for exploration.
    """

    def __init__(self, n_sensors, n_actions=4, cfg=None, seed=934091):
        cfg = cfg or {}
        self.k = int(n_sensors)
        self.n_actions = int(n_actions)
        self.n_ctx = 1 << self.k
        self.n_trees = int(cfg.get("n_trees", 5))
        self.sub_ratio = float(cfg.get("subsample_ratio", 0.8))
        self.rng = Random(seed)
        self.members = [AdaptiveTreeBaseline(self.k, self.n_actions, cfg) for _ in range(self.n_trees)]
        self.cell_visits = np.zeros((self.n_ctx, self.n_actions), dtype=np.int32)
        self.total_observations = 0

    def observe(self, ctx_idx, action, bit, step=None):
        self.cell_visits[ctx_idx, action] += 1
        self.total_observations += 1
        # Member 0 sees all observations; members 1..M-1 see deterministic subsamples for genuine diversity
        self.members[0].observe(ctx_idx, action, bit)
        for m in self.members[1:]:
            if self.rng.random() < self.sub_ratio:
                m.observe(ctx_idx, action, bit)

    def predict_cell(self, ctx_idx, action):
        return sum(m.predict_cell(ctx_idx, action) for m in self.members) / float(self.n_trees)

    def predict_grid(self):
        grids = [np.asarray(m.predict_grid(), dtype=np.float64) for m in self.members]
        return np.mean(grids, axis=0).tolist()

    def active_variance_grid(self):
        preds = np.stack([np.asarray(m.predict_grid(), dtype=np.float64) for m in self.members], axis=0)
        within = np.mean([m.active_variance_grid() for m in self.members], axis=0)
        between = np.var(preds, axis=0)
        v_pen = (1.0 + self.cell_visits.astype(np.float64)) ** 2
        return within + (1.5 * between) / v_pen

    def serialized_byte_footprint(self):
        struct_bytes = len(json.dumps([m.trees for m in self.members], separators=(",", ":")).encode("utf-8"))
        exp_bytes = len(json.dumps([(m.hist_ctx, m.hist_y) for m in self.members], separators=(",", ":")).encode("utf-8"))
        return {
            "model_structure_bytes": struct_bytes,
            "concept_table_bytes": 0,
            "experience_buffer_bytes": exp_bytes,
            "provisional_candidate_bytes": 0,
            "total_serialized_bytes": struct_bytes + exp_bytes,
        }

    def storage(self):
        st = [m.storage() for m in self.members]
        return {
            "total_nodes": sum(s["total_nodes"] for s in st),
            "total_internal_splits": sum(s["total_internal_splits"] for s in st),
            "candidate_evaluations": sum(s["candidate_evaluations"] for s in st),
            **self.serialized_byte_footprint(),
        }


def byte_footprint_for_any_learner(lrn):
    """Uniform total serialized byte footprint calculator across FIX-BIG-A, TREE-A, TREE-ENS, GROW."""
    if hasattr(lrn, "serialized_byte_footprint"):
        return lrn.serialized_byte_footprint()
    if isinstance(lrn, AdaptiveTreeBaseline):
        sb = len(json.dumps(lrn.trees, separators=(",", ":")).encode("utf-8"))
        eb = len(json.dumps((lrn.hist_ctx, lrn.hist_y), separators=(",", ":")).encode("utf-8"))
        return {
            "model_structure_bytes": sb,
            "concept_table_bytes": 0,
            "experience_buffer_bytes": eb,
            "provisional_candidate_bytes": 0,
            "total_serialized_bytes": sb + eb,
        }
    # StructuralSubsetLearner (FIX-BIG-A)
    tbl_ser = [[{str(k): v for k, v in t.items()} for t in act_t] for act_t in lrn.tables]
    sb = len(json.dumps({"tables": tbl_ser, "evidence": lrn.evidence.tolist()}, separators=(",", ":")).encode("utf-8"))
    return {
        "model_structure_bytes": sb,
        "concept_table_bytes": 0,
        "experience_buffer_bytes": 0,
        "provisional_candidate_bytes": 0,
        "total_serialized_bytes": sb,
    }
