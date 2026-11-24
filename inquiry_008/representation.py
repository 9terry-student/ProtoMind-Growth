"""Cold-start selective structural growth, standard adaptive tree control, and exact causal ablation
for H-B-INQUIRY-008.

Explicitly documented external design priors (generic operators only; zero world laws/MUX/XOR/AND):
  1. SPLIT(leaf, feature): binary partition on a raw sensor x_j or verified derived concept f_cid(x)
     (with optional depth-2 paired SPLIT fallback on high-residual leaves when 1-step gain is flat).
  2. REUSE_FEATURE(leaf, cid): promotes previously verified internal structures as binary predicates.
  3. PRUNE(node): collapses stale/contradicted subtrees upon sustained counterexample bursts.
  4. Independent post-creation prequential log-Bayes-factor + exact Fisher sequential verification gate.

Does NOT modify world_discovery_b/core.py or inquiry_007/.
"""
import copy
import itertools
import math
from random import Random
import numpy as np

EPS = 1e-6


def _beta_marginal_ll(n, ones, alpha=0.5):
    """Exact log marginal likelihood of Beta(alpha, alpha) - Binomial(n, ones)."""
    return (
        math.lgamma(2.0 * alpha)
        - 2.0 * math.lgamma(alpha)
        + math.lgamma(ones + alpha)
        + math.lgamma((n - ones) + alpha)
        - math.lgamma(n + 2.0 * alpha)
    )


def _split_ll_gain(xs_vals, ys, alpha=0.5):
    n = len(ys)
    if n < 4:
        return -1e9
    n1 = int(np.sum(xs_vals))
    n0 = n - n1
    if n0 < 2 or n1 < 2:
        return -1e9
    o_all = int(np.sum(ys))
    o1 = int(np.sum(ys[xs_vals == 1]))
    o0 = o_all - o1
    return (_beta_marginal_ll(n0, o0, alpha) + _beta_marginal_ll(n1, o1, alpha)) - _beta_marginal_ll(n, o_all, alpha)


def _pair_split_ll_gain(x1, x2, ys, alpha=0.5):
    """Exact log marginal likelihood gain of a 4-way depth-2 split on (f1, f2)."""
    n = len(ys)
    if n < 8:
        return -1e9
    code = (x1 << 1) | x2
    ll_parts = 0.0
    nonempty = 0
    for b in range(4):
        mask = code == b
        nb = int(np.sum(mask))
        if nb >= 1:
            nonempty += 1
            ob = int(np.sum(ys[mask]))
            ll_parts += _beta_marginal_ll(nb, ob, alpha)
    if nonempty < 3:
        return -1e9
    o_all = int(np.sum(ys))
    return ll_parts - _beta_marginal_ll(n, o_all, alpha)


class TreeNode:
    """Minimal auditable binary decision/partition tree node."""

    def __init__(self, node_id, depth=0, parent_id=None, alpha=0.5):
        self.node_id = int(node_id)
        self.depth = int(depth)
        self.parent_id = parent_id
        self.alpha = float(alpha)

        # Leaf statistics
        self.is_leaf = True
        self.n = 0
        self.ones = 0
        self.hist_ctx = []
        self.hist_y = []
        self.recent_briers = []
        self.counterexamples = 0

        # Internal split metadata (populated only when promoted from verified candidate)
        self.feature = None       # ("raw", sensor_idx) or ("concept", concept_id)
        self.left = None          # feature == 0
        self.right = None         # feature == 1
        self.created_step = 0
        self.verified_step = None
        self.origin = "COLD_START_CONST"
        self.proposal_id = None
        self.is_reused_feature = False
        self.verification_llr = None
        self.verification_fisher_p = None
        self.cause_leaf_n = None
        self.cause_leaf_brier = None
        self.cause_counterexamples = None

    def predict_prob(self):
        return (self.ones + self.alpha) / (self.n + 2.0 * self.alpha)

    def empirical_brier(self):
        if self.n <= 0:
            return 0.25
        p = self.ones / float(self.n)
        return p * (1.0 - p)

    def leaf_variance(self):
        p = self.predict_prob()
        return p * (1.0 - p) / (self.n + 2.0 * self.alpha + 1.0)

    def leaves(self):
        if self.is_leaf:
            return [self]
        return self.left.leaves() + self.right.leaves()

    def internal_nodes(self):
        if self.is_leaf:
            return []
        return [self] + self.left.internal_nodes() + self.right.internal_nodes()

    def count_nodes(self):
        if self.is_leaf:
            return 1
        return 1 + self.left.count_nodes() + self.right.count_nodes()

    def max_tree_depth(self):
        if self.is_leaf:
            return self.depth
        return max(self.left.max_tree_depth(), self.right.max_tree_depth())

    def to_dict(self):
        d = {
            "node_id": self.node_id,
            "depth": self.depth,
            "parent_id": self.parent_id,
            "is_leaf": self.is_leaf,
            "n": self.n,
            "ones": self.ones,
            "prob": self.predict_prob(),
            "origin": self.origin,
            "created_step": self.created_step,
            "verified_step": self.verified_step,
            "proposal_id": self.proposal_id,
            "is_reused_feature": self.is_reused_feature,
            "verification_llr": self.verification_llr,
            "verification_fisher_p": self.verification_fisher_p,
            "cause_leaf_n": self.cause_leaf_n,
            "cause_leaf_brier": self.cause_leaf_brier,
            "cause_counterexamples": self.cause_counterexamples,
        }
        if not self.is_leaf:
            d["feature"] = list(self.feature)
            d["left"] = self.left.to_dict()
            d["right"] = self.right.to_dict()
        return d


def eval_feature_vec(feature, ctx_bits, concept_tables):
    kind, idx = feature
    if kind == "raw":
        return ctx_bits[:, int(idx)]
    if kind == "concept":
        return concept_tables[int(idx)]
    raise ValueError(f"unknown feature kind: {kind}")


def eval_tree_dict(tree_dict, ctx_bits, concept_tables, ablate_node_id=None, ablate_reuse=False, ablate_all=False):
    """Evaluate a serialized tree dict across all 2^K contexts, with optional exact causal ablations."""
    n_ctx = ctx_bits.shape[0]
    out = np.empty(n_ctx, dtype=np.float64)

    def _rec(node, mask_idx):
        if len(mask_idx) == 0:
            return
        force_leaf = (
            node["is_leaf"]
            or ablate_all
            or (ablate_node_id is not None and node["node_id"] == ablate_node_id)
            or (ablate_reuse and node.get("is_reused_feature", False))
        )
        if force_leaf:
            out[mask_idx] = float(node["prob"])
            return
        fvec = eval_feature_vec(tuple(node["feature"]), ctx_bits, concept_tables)
        vals = fvec[mask_idx]
        _rec(node["left"], mask_idx[vals == 0])
        _rec(node["right"], mask_idx[vals == 1])

    _rec(tree_dict, np.arange(n_ctx, dtype=np.int32))
    return out


class CandidateProposal:
    """An unverified structural candidate (depth-1 split or depth-2 paired split) inside one leaf,
    accumulating strictly post-creation independent prequential verification evidence.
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
        self.features = tuple(features)  # length 1 (depth-1 split) or 2 (depth-2 paired split)
        self.created_step = int(created_step)
        self.trigger_cause = trigger_cause
        self.pre_existing_preds = pre_existing_preds  # list[float] len 64
        self.pre_candidate_preds = pre_candidate_preds  # list[float] len 64
        self.alpha = float(alpha)

        n_branches = 1 << len(self.features)
        # Running branch counts initialized from pre-creation leaf data (used for locked prequential predictions)
        self.run_n = [int(x[0]) for x in init_branch_stats]
        self.run_o = [int(x[1]) for x in init_branch_stats]
        # Strictly independent POST-CREATION counts for verification gate
        self.post_n = [0] * n_branches
        self.post_o = [0] * n_branches
        self.post_total = 0
        self.llr_post = 0.0
        self.post_hist = []  # (ctx_idx, y)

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
        # Exact prequential log-Bayes factor BEFORE updating branch counts!
        ll_c = math.log(p_cand) if y else math.log(1.0 - p_cand)
        ll_e = math.log(p_ex) if y else math.log(1.0 - p_ex)
        self.llr_post += ll_c - ll_e
        self.run_n[b] += 1
        self.run_o[b] += int(y)
        self.post_n[b] += 1
        self.post_o[b] += int(y)
        self.post_total += 1
        self.post_hist.append((int(ctx_idx), int(y)))

    def post_fisher_p(self):
        """Two-sided Fisher exact test comparing highest-rate vs lowest-rate post-creation branches."""
        # Pool into two contrasting groups based on locked running probabilities
        n_b = len(self.post_n)
        if n_b == 2:
            n0, o0 = self.post_n[0], self.post_o[0]
            n1, o1 = self.post_n[1], self.post_o[1]
            m = min(n0, n1)
            if m < 2:
                return 1.0
            # Exact Fisher test on unequal sample sizes (hypergeometric tail)
            return _fisher_unequal_two_sided(o0, n0, o1, n1)
        # For depth-2 (4 branches): partition into high-predicted vs low-predicted branches
        probs = [self.predict_branch_prob(b) for b in range(n_b)]
        order = sorted(range(n_b), key=lambda i: probs[i])
        lo_idx, hi_idx = order[:2], order[2:]
        n0 = sum(self.post_n[i] for i in lo_idx)
        o0 = sum(self.post_o[i] for i in lo_idx)
        n1 = sum(self.post_n[i] for i in hi_idx)
        o1 = sum(self.post_o[i] for i in hi_idx)
        if min(n0, n1) < 2:
            return 1.0
        return _fisher_unequal_two_sided(o0, n0, o1, n1)

    def min_group_post_obs(self):
        if len(self.post_n) == 2:
            return min(self.post_n[0], self.post_n[1])
        probs = [self.predict_branch_prob(b) for b in range(len(self.post_n))]
        order = sorted(range(len(self.post_n)), key=lambda i: probs[i])
        return min(
            sum(self.post_n[i] for i in order[:2]),
            sum(self.post_n[i] for i in order[2:]),
        )


def _fisher_unequal_two_sided(o0, n0, o1, n1):
    """Exact two-sided Fisher test for 2x2 table [[o0, n0-o0], [o1, n1-o1]]."""
    if n0 <= 0 or n1 <= 0:
        return 1.0
    total = n0 + n1
    k = o0 + o1
    lo = max(0, k - n1)
    hi = min(n0, k)
    denom = math.comb(total, k)
    if denom <= 0:
        return 1.0
    p_obs = (math.comb(n0, o0) * math.comb(n1, k - o0)) / denom
    p_val = 0.0
    for a in range(lo, hi + 1):
        pa = (math.comb(n0, a) * math.comb(n1, k - a)) / denom
        if pa <= p_obs + 1e-12:
            p_val += pa
    return min(1.0, p_val)


class CounterexampleGrowthLearner:
    """Cold-start selective structural growth engine (shared identically by GROW-A, GROW-Q, GROW-R,
    and in random-proposal mode by RAND-GROW).
    """

    def __init__(self, n_sensors, n_actions=4, cfg=None, random_proposals=False, seed=934088):
        cfg = cfg or {}
        self.k = int(n_sensors)
        self.n_actions = int(n_actions)
        self.n_ctx = 1 << self.k
        self.cfg = cfg
        self.alpha = float(cfg.get("beta_prior", 0.5))
        self.random_proposals = bool(random_proposals)
        self.rng = Random(seed)

        self.ctx_bits = np.array(
            [[(c >> (self.k - 1 - j)) & 1 for j in range(self.k)] for c in range(self.n_ctx)],
            dtype=np.int32,
        )

        # Cold-start: single constant leaf per action, ZERO concepts!
        self._next_node_id = 0
        self.roots = [self._new_leaf(depth=0, parent_id=None) for _ in range(self.n_actions)]
        self.verified_concepts = {}     # concept_id -> dict(meta + table ndarray[n_ctx])
        self._concept_tables = {}       # concept_id -> ndarray[n_ctx] int32
        self._next_concept_id = 0
        self._next_proposal_id = 0

        self.active_candidates = [[] for _ in range(self.n_actions)]
        self.proposals_count = [0] * self.n_actions
        self.genealogy = []
        self.cell_visits = np.zeros((self.n_ctx, self.n_actions), dtype=np.int32)
        self.total_observations = 0
        self.candidate_evals = 0
        self.retained_count = 0
        self.rejected_count = 0
        self.pruned_count = 0
        self.reused_splits_retained = 0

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
        """Return boolean mask (n_ctx,) of contexts currently routed to target_leaf_id."""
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

    def predict_action(self, action):
        """Predict probabilities for all 2^K contexts for one action."""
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

    def predict_cell(self, ctx_idx, action):
        leaf, _ = self._route_leaf(action, ctx_idx)
        return leaf.predict_prob()

    def predict_grid(self):
        return np.stack([self.predict_action(a) for a in range(self.n_actions)], axis=1).tolist()

    def _available_features(self, action, exclude_features):
        feats = [("raw", s) for s in range(self.k) if ("raw", s) not in exclude_features]
        # Reuse verified experience-derived concepts from OTHER actions (never pre-seeded!)
        for cid, cmeta in self.verified_concepts.items():
            if cmeta["source_action"] != action and ("concept", cid) not in exclude_features:
                feats.append(("concept", cid))
        return feats

    def _register_or_update_concept(self, action, node_id, verified_step, llr_margin):
        preds = self.predict_action(action)
        effect = float(np.max(preds) - np.min(preds))
        if effect < float(self.cfg.get("reuse_min_concept_effect", 0.25)):
            return
        if llr_margin < float(self.cfg.get("reuse_min_verified_margin", 2.4)):
            return
        table = (preds >= 0.5).astype(np.int32)
        # Skip trivial constant or duplicate binary function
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
            "verified_step": int(verified_step),
            "effect_range": effect,
            "table": table,
        }
        self.genealogy.append({
            "event": "CONCEPT_REGISTERED",
            "step": int(verified_step),
            "concept_id": cid,
            "source_action": int(action),
            "source_node_id": int(node_id),
            "effect_range": effect,
        })

    def _promote_candidate(self, action, cand, step, fisher_p):
        leaf, _, _ = self._find_node_and_parent(action, cand.target_leaf_id)
        if leaf is None or not leaf.is_leaf:
            return
        # Combine leaf's historical data with post-proposal observations
        all_c = list(leaf.hist_ctx)
        all_y = list(leaf.hist_y)

        def _populate_leaf(node, idxs_c, idxs_y):
            node.n = len(idxs_y)
            node.ones = int(sum(idxs_y))
            node.hist_ctx = list(idxs_c)
            node.hist_y = list(idxs_y)
            node.recent_briers = []
            node.counterexamples = 0

        if len(cand.features) == 1:
            feat = cand.features[0]
            leaf.is_leaf = False
            leaf.feature = feat
            leaf.created_step = cand.created_step
            leaf.verified_step = step
            leaf.origin = "COUNTEREXAMPLE_REUSE_SPLIT" if feat[0] == "concept" else "COUNTEREXAMPLE_SPLIT"
            if self.random_proposals:
                leaf.origin = "RANDOM_PROPOSAL_SPLIT"
            leaf.proposal_id = cand.proposal_id
            leaf.is_reused_feature = (feat[0] == "concept")
            leaf.verification_llr = cand.llr_post
            leaf.verification_fisher_p = fisher_p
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
                self.reused_splits_retained += 1
        else:
            # Depth-2 paired split: f1 at leaf, f2 at both children
            f1, f2 = cand.features
            leaf.is_leaf = False
            leaf.feature = f1
            leaf.created_step = cand.created_step
            leaf.verified_step = step
            leaf.origin = "COUNTEREXAMPLE_PAIR_REUSE" if (f1[0] == "concept" or f2[0] == "concept") else "COUNTEREXAMPLE_PAIR_SPLIT"
            if self.random_proposals:
                leaf.origin = "RANDOM_PROPOSAL_PAIR"
            leaf.proposal_id = cand.proposal_id
            leaf.is_reused_feature = (f1[0] == "concept")
            leaf.verification_llr = cand.llr_post
            leaf.verification_fisher_p = fisher_p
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
                mid.verification_fisher_p = fisher_p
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
                self.reused_splits_retained += 1

        self.retained_count += 1
        # Invalidate any other candidates targeting this same now-internal leaf
        self.active_candidates[action] = [
            c for c in self.active_candidates[action] if c.target_leaf_id != cand.target_leaf_id
        ]
        self.genealogy.append({
            "event": "STRUCTURE_RETAINED",
            "step": int(step),
            "action": int(action),
            "proposal_id": cand.proposal_id,
            "node_id": leaf.node_id,
            "features": [list(f) for f in cand.features],
            "is_reused": any(f[0] == "concept" for f in cand.features),
            "llr_post": float(cand.llr_post),
            "fisher_p": float(fisher_p),
            "post_total": int(cand.post_total),
            "trigger_cause": cand.trigger_cause,
        })
        self._register_or_update_concept(action, leaf.node_id, step, cand.llr_post)

    def _maybe_prune_contradicted_parent(self, action, leaf, step):
        """If a previously confident leaf experiences sustained high Brier (regime revision),
        prune its contradicted parent split and reset to recent post-shift observations.
        """
        win = int(self.cfg.get("drift_window", 8))
        if leaf.parent_id is None or len(leaf.recent_briers) < win or leaf.n < win + 3:
            return False
        recent_mean = float(np.mean(leaf.recent_briers[-win:]))
        if recent_mean < float(self.cfg.get("drift_brier_threshold", 0.34)):
            return False
        parent, _, _ = self._find_node_and_parent(action, leaf.parent_id)
        if parent is None or parent.is_leaf:
            return False
        # Gather ONLY the most recent observations across parent's subtree to recover from shift
        rec_c, rec_y = [], []
        for lf in parent.leaves():
            take = min(len(lf.hist_ctx), win)
            rec_c.extend(lf.hist_ctx[-take:])
            rec_y.extend(lf.hist_y[-take:])
        old_feat = list(parent.feature) if parent.feature is not None else None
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
        parent.origin = "PRUNED_ON_CONTRADICTION"
        parent.is_reused_feature = False
        self.active_candidates[action] = []
        self.pruned_count += 1
        self.genealogy.append({
            "event": "STRUCTURE_PRUNED_ON_CONTRADICTION",
            "step": int(step),
            "action": int(action),
            "node_id": parent.node_id,
            "old_feature": old_feat,
            "recent_brier": recent_mean,
            "retained_recent_obs": parent.n,
        })
        return True

    def _maybe_propose_candidate(self, action, leaf, path_features, step):
        max_depth = int(self.cfg.get("max_depth", 4))
        max_leaves = int(self.cfg.get("max_leaves_per_action", 12))
        max_active = int(self.cfg.get("max_active_candidates_per_action", 2))
        max_props = int(self.cfg.get("max_proposals_per_action", 16))
        if (
            len(self.active_candidates[action]) >= max_active
            or self.proposals_count[action] >= max_props
            or len(self.roots[action].leaves()) >= max_leaves
        ):
            return None

        # Choose target leaf: counterexample-targeted (GROW) vs random leaf (RAND-GROW)
        if self.random_proposals:
            elig_leaves = [lf for lf in self.roots[action].leaves() if lf.depth < max_depth and lf.n >= 4]
            if not elig_leaves:
                return None
            # Only propose when current leaf has reached trigger cadence (matches GROW cadence)
            if leaf.n < int(self.cfg.get("min_leaf_obs_for_counterexample", 5)) or (self.total_observations % 2 != 0):
                return None
            target_leaf = elig_leaves[self.rng.randrange(len(elig_leaves))]
            # Recompute path features for random leaf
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
                leaf.n < int(self.cfg.get("min_leaf_obs_for_counterexample", 5))
                or leaf.empirical_brier() < float(self.cfg.get("min_leaf_residual_brier", 0.14))
                or leaf.counterexamples < int(self.cfg.get("min_counterexample_count", 2))
            ):
                return None
            target_leaf = leaf
            excl = path_features

        # Avoid duplicate active candidate on same leaf
        existing_feats = {c.features for c in self.active_candidates[action] if c.target_leaf_id == target_leaf.node_id}
        avail = self._available_features(action, excl)
        if not avail:
            return None

        ctxs = np.array(target_leaf.hist_ctx, dtype=np.int32)
        ys = np.array(target_leaf.hist_y, dtype=np.int32)

        chosen_feats = None
        best_gain = -1e9
        min_gain = float(self.cfg.get("min_proposal_ll_gain", 1.6))

        if self.random_proposals:
            # Equal candidate evaluation accounting, random feature choice independent of residuals
            self.candidate_evals += len(avail)
            if target_leaf.depth + 2 <= max_depth and len(avail) >= 2 and self.rng.random() < 0.35:
                f1, f2 = self.rng.sample(avail, 2)
                cand_f = (f1, f2)
            else:
                cand_f = (avail[self.rng.randrange(len(avail))],)
            if cand_f not in existing_feats:
                chosen_feats = cand_f
                best_gain = 0.0
            else:
                return None
        else:
            # 1. Try depth-1 SPLIT / REUSE_FEATURE candidates
            for feat in avail:
                self.candidate_evals += 1
                if (feat,) in existing_feats:
                    continue
                vals = eval_feature_vec(feat, self.ctx_bits, self._concept_tables)[ctxs]
                gain = _split_ll_gain(vals, ys, alpha=self.alpha)
                # Slight parsimony preference for verified concept reuse when tied
                if gain > best_gain:
                    best_gain = gain
                    chosen_feats = (feat,)

            # 2. If no single split clears threshold and leaf has enough data, try depth-2 paired SPLIT
            if best_gain < min_gain and target_leaf.n >= 8 and target_leaf.depth + 2 <= max_depth and len(self.roots[action].leaves()) + 3 <= max_leaves:
                # Prioritize concept pairs + raw pairs (bounded to avoid combinatorial blowup)
                pair_pool = avail[:10]
                for f1, f2 in itertools.combinations(pair_pool, 2):
                    self.candidate_evals += 1
                    if (f1, f2) in existing_feats:
                        continue
                    v1 = eval_feature_vec(f1, self.ctx_bits, self._concept_tables)[ctxs]
                    v2 = eval_feature_vec(f2, self.ctx_bits, self._concept_tables)[ctxs]
                    # Extra complexity penalty for 4-way split (3 leaves added instead of 1)
                    gain = _pair_split_ll_gain(v1, v2, ys, alpha=self.alpha) - 0.8
                    if gain > best_gain:
                        best_gain = gain
                        chosen_feats = (f1, f2)

            if chosen_feats is None or best_gain < min_gain:
                return None

        # Compute initial branch stats from target_leaf's history & record competing predictions
        n_b = 1 << len(chosen_feats)
        code = np.zeros(len(ctxs), dtype=np.int32)
        for feat in chosen_feats:
            code = (code << 1) | eval_feature_vec(feat, self.ctx_bits, self._concept_tables)[ctxs]
        init_stats = []
        for b in range(n_b):
            m = code == b
            init_stats.append((int(np.sum(m)), int(np.sum(ys[m]))))

        pre_existing = self.predict_action(action)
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
        cand = CandidateProposal(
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
            "event": "CANDIDATE_PROPOSED",
            "step": int(step),
            "action": int(action),
            "proposal_id": pid,
            "target_leaf_id": target_leaf.node_id,
            "features": [list(f) for f in chosen_feats],
            "is_reused": any(f[0] == "concept" for f in chosen_feats),
            "trigger_cause": trigger_cause,
            "mean_competing_abs_gap": float(np.mean(np.abs(pre_cand_full[leaf_mask] - pre_existing[leaf_mask]))) if np.any(leaf_mask) else 0.0,
        })
        return cand

    def observe(self, ctx_idx, action, bit, step=None):
        step = self.total_observations if step is None else int(step)
        bit_i = int(bit)
        leaf, path_features = self._route_leaf(action, ctx_idx)
        p_before = leaf.predict_prob()
        brier_obs = (bit_i - p_before) ** 2

        # 1. Update independent post-creation verification for any active candidate targeting this leaf
        to_promote = None
        to_remove = []
        min_post = int(self.cfg.get("verification_min_post_obs", 6))
        min_branch = int(self.cfg.get("verification_min_per_branch", 2))
        ll_app = float(self.cfg.get("verification_ll_approve", 2.4))
        ll_rej = float(self.cfg.get("verification_ll_reject", -1.6))
        max_post = int(self.cfg.get("verification_max_obs", 24))
        f_alpha = float(self.cfg.get("verification_fisher_alpha", 0.01))

        for cand in list(self.active_candidates[action]):
            if cand.target_leaf_id != leaf.node_id:
                continue
            cand.observe_post(ctx_idx, bit_i, p_before, self.ctx_bits, self._concept_tables)
            if cand.post_total >= min_post and cand.min_group_post_obs() >= min_branch:
                fp = cand.post_fisher_p()
                if cand.llr_post >= ll_app and fp <= f_alpha:
                    to_promote = (cand, fp)
                    break
                if cand.llr_post <= ll_rej or cand.post_total >= max_post:
                    to_remove.append((cand, fp, "REJECTED_LOW_LLR" if cand.llr_post <= ll_rej else "REJECTED_TIMEOUT"))
            elif cand.post_total >= max_post:
                to_remove.append((cand, 1.0, "REJECTED_UNBALANCED_TIMEOUT"))

        # 2. Update leaf stats
        leaf.n += 1
        leaf.ones += bit_i
        leaf.hist_ctx.append(int(ctx_idx))
        leaf.hist_y.append(bit_i)
        leaf.recent_briers.append(brier_obs)
        if brier_obs >= 0.30:
            leaf.counterexamples += 1
        self.cell_visits[ctx_idx, action] += 1
        self.total_observations += 1

        # 3. Apply candidate decisions (remove rejected, promote verified)
        for cand, fp, reason in to_remove:
            if cand in self.active_candidates[action]:
                self.active_candidates[action].remove(cand)
                self.rejected_count += 1
                self.genealogy.append({
                    "event": "CANDIDATE_REJECTED",
                    "step": int(step),
                    "action": int(action),
                    "proposal_id": cand.proposal_id,
                    "features": [list(f) for f in cand.features],
                    "reason": reason,
                    "llr_post": float(cand.llr_post),
                    "fisher_p": float(fp),
                    "post_total": int(cand.post_total),
                })

        promoted_info = None
        if to_promote is not None:
            cand, fp = to_promote
            self._promote_candidate(action, cand, step, fp)
            promoted_info = {"proposal_id": cand.proposal_id, "llr_post": cand.llr_post, "fisher_p": fp}
        else:
            # 4. Check sustained contradiction -> prune stale parent (regime_revision)
            pruned = self._maybe_prune_contradicted_parent(action, leaf, step)
            if not pruned:
                # 5. Propose new candidate if repeated residual/counterexamples detected
                self._maybe_propose_candidate(action, leaf, path_features, step)

        return {
            "p_before": p_before,
            "brier_obs": brier_obs,
            "promoted": promoted_info,
        }

    def active_variance_grid(self):
        """Predictive epistemic variance per (ctx, action) with per-cell coverage diversity
        so active policies explore distinct contexts within high-uncertainty leaves.
        """
        grid = np.zeros((self.n_ctx, self.n_actions), dtype=np.float64)
        for a in range(self.n_actions):
            def _rec(node, idxs):
                if len(idxs) == 0:
                    return
                if node.is_leaf:
                    base = node.leaf_variance() + 0.15 * node.empirical_brier() / (1.0 + 0.20 * node.n)
                    v_pen = (1.0 + self.cell_visits[idxs, a].astype(np.float64)) ** 2
                    grid[idxs, a] = base / v_pen
                    return
                fvec = eval_feature_vec(node.feature, self.ctx_bits, self._concept_tables)
                vals = fvec[idxs]
                _rec(node.left, idxs[vals == 0])
                _rec(node.right, idxs[vals == 1])
            _rec(self.roots[a], np.arange(self.n_ctx, dtype=np.int32))
            if self.active_candidates[a]:
                p_ex = self.predict_action(a)
                for cand in self.active_candidates[a]:
                    lm = self._leaf_context_mask(a, cand.target_leaf_id)
                    p_c = cand.predict_all_in_leaf(self.ctx_bits, self._concept_tables)
                    grid[lm, a] += 0.25 * ((p_c[lm] - p_ex[lm]) ** 2) / (1.0 + self.cell_visits[lm, a].astype(np.float64))
        return grid

    def competing_question_choice(self, reach, costs, remaining_actions, min_reach=0.08):
        """GROW-Q: explicitly choose the highest-leverage distinguishing condition for an active
        unverified candidate structure, balancing post-creation verification branches AND context diversity.
        """
        affordable = (costs <= remaining_actions) & (reach >= min_reach)
        if not np.any(affordable):
            return None
        aff_idx = np.where(affordable)[0]
        r_aff = reach[aff_idx]
        c_aff = costs[aff_idx]

        best = None
        best_score = -1.0
        for a in range(self.n_actions):
            if not self.active_candidates[a]:
                continue
            p_ex = self.predict_action(a)
            visits_a = self.cell_visits[aff_idx, a].astype(np.float64)
            for cand in self.active_candidates[a]:
                lm = self._leaf_context_mask(a, cand.target_leaf_id)
                cand_aff = lm[aff_idx]
                if not np.any(cand_aff):
                    continue
                p_c = cand.predict_all_in_leaf(self.ctx_bits, self._concept_tables)
                code = np.zeros(self.n_ctx, dtype=np.int32)
                for feat in cand.features:
                    code = (code << 1) | eval_feature_vec(feat, self.ctx_bits, self._concept_tables)
                b_counts = np.array([cand.post_n[int(code[c])] for c in aff_idx], dtype=np.float64)
                gaps = np.abs(p_c[aff_idx] - p_ex[aff_idx])
                gain_w = math.sqrt(max(0.25, float(cand.trigger_cause.get("pre_proposal_ll_gain", 0.5))))
                # Prioritize high-gain competing candidates, under-sampled branches, and unvisited contexts
                scores = np.where(
                    cand_aff,
                    r_aff * gain_w * (gaps + 0.08) / (c_aff * (1.0 + b_counts) * ((1.0 + visits_a) ** 2)),
                    -1.0,
                )
                j_loc = int(np.argmax(scores))
                sc = float(scores[j_loc])
                if sc > best_score:
                    best_score = sc
                    c_target = int(aff_idx[j_loc])
                    best = {
                        "target_idx": c_target,
                        "action": a,
                        "proposal_id": cand.proposal_id,
                        "features": [list(f) for f in cand.features],
                        "p_existing": float(p_ex[c_target]),
                        "p_candidate": float(p_c[c_target]),
                        "gap": float(gaps[j_loc]),
                        "score": sc,
                    }
        return best

    def export_state(self):
        return {
            "trees": [r.to_dict() for r in self.roots],
            "concepts": {
                str(cid): {
                    "concept_id": cid,
                    "source_action": meta["source_action"],
                    "source_node_id": meta["source_node_id"],
                    "verified_step": meta["verified_step"],
                    "effect_range": meta["effect_range"],
                    "table": meta["table"].tolist(),
                }
                for cid, meta in self.verified_concepts.items()
            },
            "genealogy": self.genealogy,
        }

    def storage(self):
        total_nodes = sum(r.count_nodes() for r in self.roots)
        total_leaves = sum(len(r.leaves()) for r in self.roots)
        total_internal = sum(len(r.internal_nodes()) for r in self.roots)
        max_d = max(r.max_tree_depth() for r in self.roots)
        return {
            "total_nodes": total_nodes,
            "total_leaves": total_leaves,
            "total_internal_splits": total_internal,
            "max_depth": max_d,
            "verified_concepts": len(self.verified_concepts),
            "proposals_total": sum(self.proposals_count),
            "retained_total": self.retained_count,
            "rejected_total": self.rejected_count,
            "pruned_total": self.pruned_count,
            "reused_splits_retained": self.reused_splits_retained,
            "candidate_evaluations": self.candidate_evals,
        }


class AdaptiveTreeBaseline:
    """Strong standard adaptive decision-tree baseline (TREE-A):
    Greedy MDL/Bayes-LL tree over RAW sensors only (with depth-2 paired fallback on flat leaves
    so it is NOT artificially weakened on parity/XOR!), NO concept reuse, NO competing-question search.
    """

    def __init__(self, n_sensors, n_actions=4, cfg=None):
        cfg = cfg or {}
        self.k = int(n_sensors)
        self.n_actions = int(n_actions)
        self.n_ctx = 1 << self.k
        self.max_depth = int(cfg.get("max_depth", 4))
        self.min_leaf_obs = int(cfg.get("min_leaf_obs", 4))
        self.min_gain = float(cfg.get("min_split_gain_ll", 2.2))
        self.recency_window = int(cfg.get("recency_window", 120))
        self.alpha = float(cfg.get("beta_prior", 0.5))

        self.ctx_bits = np.array(
            [[(c >> (self.k - 1 - j)) & 1 for j in range(self.k)] for c in range(self.n_ctx)],
            dtype=np.int32,
        )
        self.hist_ctx = [[] for _ in range(self.n_actions)]
        self.hist_y = [[] for _ in range(self.n_actions)]
        self.trees = [{"is_leaf": True, "prob": 0.5, "n": 0, "ones": 0} for _ in range(self.n_actions)]
        self.cell_visits = np.zeros((self.n_ctx, self.n_actions), dtype=np.int32)
        self.total_observations = 0
        self.candidate_evals = 0

    def _fit_action(self, action):
        ctxs = np.array(self.hist_ctx[action][-self.recency_window:], dtype=np.int32)
        ys = np.array(self.hist_y[action][-self.recency_window:], dtype=np.int32)

        def _build(c_arr, y_arr, depth, used):
            n = len(y_arr)
            ones = int(np.sum(y_arr)) if n > 0 else 0
            prob = (ones + self.alpha) / (n + 2.0 * self.alpha)
            if depth >= self.max_depth or n < 2 * self.min_leaf_obs:
                return {"is_leaf": True, "prob": prob, "n": n, "ones": ones, "depth": depth}
            best_s = None
            best_g = -1e9
            avail = [s for s in range(self.k) if s not in used]
            for s in avail:
                self.candidate_evals += 1
                g = _split_ll_gain(self.ctx_bits[c_arr, s], y_arr, alpha=self.alpha)
                if g > best_g:
                    best_g = g
                    best_s = s
            if best_s is not None and best_g >= self.min_gain:
                v = self.ctx_bits[c_arr, best_s]
                m0 = v == 0
                m1 = v == 1
                if int(np.sum(m0)) >= self.min_leaf_obs and int(np.sum(m1)) >= self.min_leaf_obs:
                    return {
                        "is_leaf": False, "sensor": best_s, "prob": prob, "n": n, "ones": ones, "depth": depth,
                        "left": _build(c_arr[m0], y_arr[m0], depth + 1, used | {best_s}),
                        "right": _build(c_arr[m1], y_arr[m1], depth + 1, used | {best_s}),
                    }
            # Depth-2 paired fallback on raw sensors so TREE-A is genuinely strong!
            if depth + 2 <= self.max_depth and n >= 10 and len(avail) >= 2:
                best_pair = None
                best_pg = -1e9
                for s1, s2 in itertools.combinations(avail, 2):
                    self.candidate_evals += 1
                    g = _pair_split_ll_gain(self.ctx_bits[c_arr, s1], self.ctx_bits[c_arr, s2], y_arr, alpha=self.alpha) - 0.8
                    if g > best_pg:
                        best_pg = g
                        best_pair = (s1, s2)
                if best_pair is not None and best_pg >= self.min_gain:
                    s1, s2 = best_pair
                    v1 = self.ctx_bits[c_arr, s1]
                    m0, m1 = v1 == 0, v1 == 1
                    if int(np.sum(m0)) >= 2 and int(np.sum(m1)) >= 2:
                        def _sub(ca, ya):
                            v2 = self.ctx_bits[ca, s2]
                            return {
                                "is_leaf": False, "sensor": s2,
                                "prob": (int(np.sum(ya)) + self.alpha) / (len(ya) + 2.0 * self.alpha),
                                "n": len(ya), "ones": int(np.sum(ya)), "depth": depth + 1,
                                "left": _build(ca[v2 == 0], ya[v2 == 0], depth + 2, used | {s1, s2}),
                                "right": _build(ca[v2 == 1], ya[v2 == 1], depth + 2, used | {s1, s2}),
                            }
                        return {
                            "is_leaf": False, "sensor": s1, "prob": prob, "n": n, "ones": ones, "depth": depth,
                            "left": _sub(c_arr[m0], y_arr[m0]),
                            "right": _sub(c_arr[m1], y_arr[m1]),
                        }
            return {"is_leaf": True, "prob": prob, "n": n, "ones": ones, "depth": depth}

        self.trees[action] = _build(ctxs, ys, 0, set())

    def observe(self, ctx_idx, action, bit, step=None):
        self.hist_ctx[action].append(int(ctx_idx))
        self.hist_y[action].append(int(bit))
        self.cell_visits[ctx_idx, action] += 1
        self.total_observations += 1
        # Refit every 2 observations for this action (fast and responsive)
        if len(self.hist_y[action]) % 2 == 0 or len(self.hist_y[action]) <= 8:
            self._fit_action(action)

    def _eval_tree(self, tree):
        out = np.empty(self.n_ctx, dtype=np.float64)
        var = np.empty(self.n_ctx, dtype=np.float64)

        def _rec(node, idxs):
            if len(idxs) == 0:
                return
            if node["is_leaf"]:
                p = float(node["prob"])
                n = int(node["n"])
                out[idxs] = p
                var[idxs] = p * (1.0 - p) / (n + 2.0 * self.alpha + 1.0)
                return
            v = self.ctx_bits[idxs, node["sensor"]]
            _rec(node["left"], idxs[v == 0])
            _rec(node["right"], idxs[v == 1])

        _rec(tree, np.arange(self.n_ctx, dtype=np.int32))
        return out, var

    def predict_cell(self, ctx_idx, action):
        node = self.trees[action]
        while not node["is_leaf"]:
            bit = int(self.ctx_bits[ctx_idx, node["sensor"]])
            node = node["right"] if bit else node["left"]
        return float(node["prob"])

    def predict_grid(self):
        return np.stack([self._eval_tree(self.trees[a])[0] for a in range(self.n_actions)], axis=1).tolist()

    def active_variance_grid(self):
        v = np.stack([self._eval_tree(self.trees[a])[1] for a in range(self.n_actions)], axis=1)
        return v / ((1.0 + self.cell_visits.astype(np.float64)) ** 2)

    def storage(self):
        def _cnt(n):
            if n["is_leaf"]:
                return (1, 1, 0, n.get("depth", 0))
            a = _cnt(n["left"]); b = _cnt(n["right"])
            return (1 + a[0] + b[0], a[1] + b[1], 1 + a[2] + b[2], max(a[3], b[3]))
        stats = [_cnt(t) for t in self.trees]
        return {
            "total_nodes": sum(s[0] for s in stats),
            "total_leaves": sum(s[1] for s in stats),
            "total_internal_splits": sum(s[2] for s in stats),
            "max_depth": max(s[3] for s in stats),
            "verified_concepts": 0,
            "proposals_total": 0,
            "retained_total": sum(s[2] for s in stats),
            "rejected_total": 0,
            "pruned_total": 0,
            "reused_splits_retained": 0,
            "candidate_evaluations": self.candidate_evals,
        }
