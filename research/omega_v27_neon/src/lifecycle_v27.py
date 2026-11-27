"""Scoped fork of v2.6 lifecycle for HOLD scheduling, mixed validation, and frozen witness."""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from omega_v26_krc_core import compute_non_copy_novelty


def update_revisions(
    self,
    obs_train: torch.Tensor,
    act_train: torch.Tensor,
    obs_val: torch.Tensor,
    act_val: torch.Tensor,
) -> Dict[str, Any]:
    B, T, _ = act_train.shape
    target_tr = obs_train[:, 1:, :]
    target_val = obs_val[:, 1:, :]

    with torch.no_grad():
        out_tr = self.forward_sequence(obs_train, act_train)
        x_tr = out_tr['x_trace'].detach()
        mu_tr = out_tr['mu'].detach()
        lv_tr = out_tr['logvar'].detach()
        resid_tr = target_tr - mu_tr
        sq_err_tr = (resid_tr ** 2).mean(dim=-1, keepdim=True)
        pvar_tr = torch.exp(lv_tr).mean(dim=-1, keepdim=True)
        excess_tr = F.relu(sq_err_tr - 0.85 * pvar_tr)
        arch_tr = self.eval_archived_dag(x_tr)

    # 1. Train SHADOW_HOLD candidates (calling ACTUAL immutable parents via p_bus!)
    hold_idxs = [i for i, r in enumerate(self.revisions) if r.status == 'SHADOW_HOLD']
    self.hold_trace.append(len(hold_idxs))
    for position, i in enumerate(hold_idxs):
        rev = self.revisions[i]
        rev.hold_age += 1
        p_bus_tr = self._assemble_parent_bus(x_tr, rev.parent_revs, arch_tr) if self.cfg.enable_lifetime_composition else None
        opt_h = torch.optim.Adam(rev.parameters(), lr=self.cfg.lr_rev)
        q_thr = torch.quantile(excess_tr.reshape(-1), 0.65).item()
        y_ctx = (excess_tr >= max(q_thr, 0.010)).float()
        updates = 5
        if self.hold_cap is not None:
            shared, extra = divmod(self.hold_cap, len(hold_idxs))
            updates = shared + int((position - self.block_count) % len(hold_idxs) < extra)
        self.hold_updates += updates
        for _ in range(updates):
            opt_h.zero_grad()
            c_k, _, F_k = rev.forward_rev(x_tr, p_bus_tr)
            mu_candidate = mu_tr + c_k * F_k
            if self.mechanism in ('orthogonal', 'convex'):
                knowledge = sum(out_tr['rev_deltas'].values(), torch.zeros_like(mu_tr))
                mu_candidate = self.mean_with_knowledge(out_tr, knowledge + c_k * F_k, True)
            loss_p = self.gaussian_nll_per_step(mu_candidate, lv_tr, target_tr).mean()
            loss_c = F.binary_cross_entropy(c_k.clamp(1e-5, 1.0 - 1e-5), y_ctx) * 0.25
            (loss_p + loss_c).backward()
            torch.nn.utils.clip_grad_norm_(rev.parameters(), 3.0)
            opt_h.step()
            self.stats_train_flops += 2.0 * float(sum(p.numel() for p in rev.parameters())) * 3.0 * float(B * T)

    # 2. Spawn new SHADOW_HOLD with AUTONOMOUS residual-aligned parent selection!
    if len(hold_idxs) < self.hold_slots and self.block_count >= 2:
        mean_ex = float(excess_tr.mean().item())
        rel_rat = float((sq_err_tr / pvar_tr.clamp_min(1e-5)).mean().item())
        q75 = float(torch.quantile(sq_err_tr.reshape(-1), 0.75).item())
        q25 = float(torch.quantile(sq_err_tr.reshape(-1), 0.25).item())
        if mean_ex >= self.cfg.spawn_resid_thresh and rel_rat >= self.cfg.spawn_rel_ratio_thresh and (q75 / max(1e-6, q25)) >= 1.9:
            slot = self._select_slot_for_spawn()
            if slot is not None:
                pkeys, depth = self._select_parents_autonomously(x_tr, resid_tr)
                cid = self.next_concept_id
                self.next_concept_id += 1
                reason = 'FUNC_COMPOSITIONAL_CHILD' if pkeys else 'ROOT_DISCOVERY'
                self._spawn_revision(slot, cid, 1, pkeys, depth, reason)

    # 3. Validate all non-empty revisions on independent validation batch (obs_val, act_val)
    branched_ce: List[Tuple[int, int, List[Tuple[int, int]], int]] = []
    with torch.no_grad():
        out_val = self.forward_sequence(obs_val, act_val)
        x_val = out_val['x_trace']
        mu_val = out_val['mu']
        lv_val = out_val['logvar']
        nll_full = self.gaussian_nll_per_step(mu_val, lv_val, target_val)
        arch_val = self.eval_archived_dag(x_val)
        knowledge_val = sum(out_val['rev_deltas'].values(), torch.zeros_like(mu_val))

        def with_delta(delta, active):
            if self.mechanism in ('orthogonal', 'convex'):
                return self.mean_with_knowledge(out_val, knowledge_val + delta, active)
            return mu_val + delta

        for i, rev in enumerate(self.revisions):
            if rev.status == 'EMPTY':
                continue
            p_bus_v = self._assemble_parent_bus(x_val, rev.parent_revs, arch_val) if self.cfg.enable_lifetime_composition else None
            c_k, _, F_k = rev.forward_rev(x_val, p_bus_v)
            c_flat = c_k.squeeze(-1)
            ctx_cov = float(c_flat.mean().item())
            rev.last_ctx_cov = ctx_cov

            if rev.status == 'SHADOW_HOLD':
                nll_with = self.gaussian_nll_per_step(with_delta(c_k * F_k, True), lv_val, target_val)
                gain = nll_full - nll_with
                loc_gain = float((c_flat * gain).sum().item() / max(1e-6, float(c_flat.sum().item())))
                rev.last_local_gain = loc_gain
                se = float(gain.std().item() / math.sqrt(max(1, gain.numel())))
                # Non-Copy Novelty Check (Phase B5!)
                par_outs = [arch_val[pk][0] * arch_val[pk][2] for pk in rev.parent_revs if pk in arch_val]
                nov = compute_non_copy_novelty(par_outs, c_k * F_k)
                rev.novelty_score = nov
                if rev.hold_age >= self.cfg.hold_min_blocks:
                    nov_ok = (len(rev.parent_revs) == 0) or (nov >= self.cfg.non_copy_novelty_thresh)
                    if loc_gain >= self.cfg.prov_gain_thresh and loc_gain >= self.cfg.prov_se_mult * se and ctx_cov >= 0.05 and nov_ok:
                        rev.status = 'PROVISIONAL'
                        rev.e_cert = 0.0
                        rev.s_harm = 0.0
                        rev.active_blocks = 0
                        rev.pos_active_blocks = 0
                        self._log_event('PROMOTE_PROVISIONAL', slot=i, cid=rev.concept_id, rev=rev.rev_num, depth=rev.dag_depth, loc_gain=round(loc_gain, 4), novelty=round(nov, 4))
                    elif rev.hold_age >= 4:
                        rev.status = 'EMPTY'
                        self._log_event('RETIRE_SHADOW_HOLD', slot=i, cid=rev.concept_id, rev=rev.rev_num, novelty=round(nov, 4))

            elif rev.status in ('PROVISIONAL', 'CERTIFIED'):
                if ctx_cov < self.cfg.ctx_active_thresh:
                    rev.preserved_inactive_blocks += 1
                    rev.last_local_gain = 0.0
                    continue
                nll_wo = self.gaussian_nll_per_step(with_delta(-c_k * F_k, len(out_val['rev_deltas']) > 1), lv_val, target_val)
                gain = nll_wo - nll_full
                loc_gain = float((c_flat * gain).sum().item() / max(1e-6, float(c_flat.sum().item())))
                rev.last_local_gain = loc_gain
                rev.active_blocks += 1
                rev.cum_utility += loc_gain

                rev.s_harm = max(0.0, rev.s_harm + (-loc_gain - self.cfg.harm_delta))
                witness_harm = self.witness_scores.get((rev.concept_id, rev.rev_num), 0) >= 2
                if rev.s_harm >= self.cfg.harm_cusum_thresh or witness_harm:
                    prev_st = rev.status
                    rev.status = 'SUPERSEDED_DORMANT'
                    rev.dormant_pos_streak = 0
                    self._log_event('DEMOTE_SUPERSEDED', slot=i, cid=rev.concept_id, rev=rev.rev_num, from_status=prev_st, loc_gain=round(loc_gain, 4))
                    if prev_st == 'CERTIFIED':
                        branched_ce.append((rev.concept_id, rev.rev_num, list(rev.parent_revs), rev.dag_depth))
                    continue

                if rev.status == 'PROVISIONAL':
                    if loc_gain > self.cfg.cert_delta_null:
                        rev.pos_active_blocks += 1
                    bet = max(-0.45, min(0.45, 2.8 * (loc_gain - self.cfg.cert_delta_null)))
                    rev.e_cert += math.log(1.0 + bet)
                    if rev.e_cert >= self.cfg.cert_log_wealth_thresh and rev.pos_active_blocks >= self.cfg.cert_min_active_blocks:
                        rev.status = 'CERTIFIED'
                        rev.record_witness(x_val, p_bus_v)
                        # Save immutable snapshot copy into certified_archive (forever invariant for children!)
                        snap = copy.deepcopy(rev)
                        for p in snap.parameters():
                            p.requires_grad_(False)
                        self.certified_archive[(rev.concept_id, rev.rev_num)] = snap
                        self.record_witness_anchor((rev.concept_id, rev.rev_num))
                        self._log_event('PROMOTE_CERTIFIED_IMMUTABLE', slot=i, cid=rev.concept_id, rev=rev.rev_num, depth=rev.dag_depth, novelty=round(rev.novelty_score, 4))

            elif rev.status == 'SUPERSEDED_DORMANT':
                if ctx_cov >= self.cfg.ctx_active_thresh:
                    nll_with = self.gaussian_nll_per_step(with_delta(c_k * F_k, True), lv_val, target_val)
                    gain = nll_full - nll_with
                    loc_gain = float((c_flat * gain).sum().item() / max(1e-6, float(c_flat.sum().item())))
                    if loc_gain >= self.cfg.reactivate_gain_thresh:
                        rev.dormant_pos_streak += 1
                        if rev.dormant_pos_streak >= 2:
                            rev.status = 'CERTIFIED' if (rev.concept_id, rev.rev_num) in self.certified_archive else 'PROVISIONAL'
                            rev.s_harm = 0.0
                            self._log_event('REACTIVATE_REVISION', slot=i, cid=rev.concept_id, rev=rev.rev_num)
                    else:
                        rev.dormant_pos_streak = 0

    for cid, prev_r, prev_pars, prev_d in branched_ce:
        slot = self._select_slot_for_spawn()
        if slot is not None:
            self._spawn_revision(slot, cid, prev_r + 1, prev_pars, prev_d, 'COUNTEREXAMPLE_REVISION')

    return {'n_certified_archive': len(self.certified_archive)}

