"""v0.10.5 Study D Separated Controlled Knowledge-Preservation Experiment.

Tests online blind recent-fit slot gating (without modifying frozen track_b_v101/learner.py,
without checkpoint restoration, and without erasing relation weights) vs frozen always-on
slot_gate on the exact same experience streams across 8 fresh v0.10.5 dev seeds.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, SCHEDULE, ZERO_SHOT, POST, make, suite, execute, discovery, prediction
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorldSpec
from tools.v104_experiment import _collect_step_by_step
from tools.v105_study_cd_dev import V105_DEV_SEEDS, _eval_old_goal_task


def _update_blind_recent_fit_gate(learner, recent_n=4):
    """Strictly blind, fit-only online regime gating for non-planning prediction.

    Never touches learner.hold, never restores checkpoints, never erases net.blocks,
    and never disables relations during planning (learner.correction checks `not planning`).
    """
    if not getattr(learner, 'use_outcome_node', False) or not learner.discovered:
        return
    recent = learner.fit[-recent_n:]
    if len(recent) < 2:
        return
    gamma = learner.gamma
    for slot in sorted(learner.discovered):
        key = str(slot)
        if key not in learner.net.blocks:
            continue
        w = learner.net.blocks[key].detach().numpy()
        if float(np.linalg.norm(w)) < 1e-6:
            continue
        xs, res_list = [], []
        for e in recent:
            m = e[3][:, slot] > 0
            if not m.any() or e[4] not in learner.ep_base:
                continue
            x_e = e[0][m]
            a_e = e[1][m]
            y_actual = learner.ep_base[e[4]][m] + e[2][m]
            y_node = gamma[None, :] * x_e[:, :6] + learner._lut_lookup(x_e[:, :6], a_e)
            xs.append(x_e)
            res_list.append(y_actual - y_node)
        if not xs:
            continue
        x_cat = np.concatenate(xs, axis=0)
        r_cat = np.concatenate(res_list, axis=0)
        pred = learner._eval_block(x_cat, w)
        act_mask = np.max(np.abs(pred), axis=1) > 0.06
        if not act_mask.any():
            continue
        r_act = r_cat[act_mask]
        p_act = pred[act_mask]
        mse_before = float(np.mean(r_act ** 2))
        mse_after = float(np.mean((r_act - p_act) ** 2))
        if mse_after < 0.50 * mse_before:
            learner.slot_gate[slot] = 1.0
        elif mse_after > 1.20 * mse_before:
            learner.slot_gate[slot] = 0.0


def run_one_seed(idx, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    flat = [kind for kind, n in SCHEDULE for _ in range(n)]

    # Collect one identical mscep_nsp_no_chain stream using the frozen always-on learner
    l_base = make('growth', idx % 5, seed + 7)
    l_gated = make('growth', idx % 5, seed + 7)
    explorer = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)

    ev_base = {}
    ev_gated = {}
    for n, kind in enumerate(flat):
        ep, _, _ = _collect_step_by_step(kind, seed + 1000 + n * 53, n, sp, l_base, explorer, length=16)
        l_base.observe(ep)
        l_gated.observe(ep)
        if (n + 1) % 4 == 0:
            _update_blind_recent_fit_gate(l_gated, recent_n=4)
        if (n + 1) in (16, ZERO_SHOT, POST, len(flat)):
            for tag, obj, store in (('base', l_base, ev_base), ('gated', l_gated, ev_gated)):
                rec = dict(prediction=prediction(obj, seed), discovery=discovery(obj, seed))
                if (n + 1) in (ZERO_SHOT, POST):
                    rec['plans'] = [execute(obj, seed, t) for t in suite(seed)]
                store[n + 1] = rec

    def summarize_obj(obj, store):
        d112, d128, d144 = store[ZERO_SHOT]['discovery'], store[POST]['discovery'], store[len(flat)]['discovery']
        m128, m144 = set(d128['matched']), set(d144['matched'])
        ret = (len(m128 & m144) / len(m128)) if m128 else None
        old16 = next(p['mse'] for p in store[16]['prediction'] if p['kind'] == 'old')
        old144 = next(p['mse'] for p in store[len(flat)]['prediction'] if p['kind'] == 'old')
        abc128 = next(p['mse'] for p in store[POST]['prediction'] if p['kind'] == 'ABC')
        e112 = [p for p in store[ZERO_SHOT]['plans'] if p['eligible']]
        e128 = [p for p in store[POST]['plans'] if p['eligible']]
        old_goal = _eval_old_goal_task(obj, seed, sp)
        return dict(
            recall_112=d112['recall'],
            recall_128=d128['recall'],
            retention=ret,
            false_slot_144=d144['false_slot_approval_rate'],
            old_mse_16=old16,
            old_mse_144=old144,
            old_mse_delta=old144 - old16,
            abc_mse_128=abc128,
            zs_success=float(np.mean([int(p['success']) for p in e112])) if e112 else None,
            post_success=float(np.mean([int(p['success']) for p in e128])) if e128 else None,
            old_goal_eligible=old_goal['eligible'],
            old_goal_success=old_goal['full']['success'],
            old_goal_without_old=old_goal['without_old_slot']['success'],
            active_gates_at_144={str(k): float(v) for k, v in obj.slot_gate.items()},
        )

    return dict(seed=seed, always_on=summarize_obj(l_base, ev_base), blind_recent_fit_gate=summarize_obj(l_gated, ev_gated))


def main():
    rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_one_seed, i, s): s for i, s in enumerate(V105_DEV_SEEDS)}
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: r['seed'])

    def mval(key, sub):
        xs = [r[sub][key] for r in rows if r[sub][key] is not None]
        return float(np.mean(xs)) if xs else None

    print("\n=== Study D Separated Controlled Preservation Experiment (8 fresh v0.10.5 dev seeds, identical stream) ===")
    for sub in ('always_on', 'blind_recent_fit_gate'):
        og = [int(r[sub]['old_goal_success']) for r in rows if r[sub]['old_goal_eligible']]
        og_no = [int(r[sub]['old_goal_without_old']) for r in rows if r[sub]['old_goal_eligible']]
        print(
            f"  {sub:24s} | R112={mval('recall_112', sub):.3f} R128={mval('recall_128', sub):.3f} Ret={mval('retention', sub):.3f} | "
            f"oldMSE 16={mval('old_mse_16', sub):.5f} -> 144={mval('old_mse_144', sub):.5f} (delta={mval('old_mse_delta', sub):+.5f}) | "
            f"ABC_MSE@128={mval('abc_mse_128', sub):.5f} | ZS={mval('zs_success', sub):.3f} Post={mval('post_success', sub):.3f} | "
            f"OldGoal={np.mean(og):.2f} (no_old={np.mean(og_no):.2f})"
        )

    out_path = ROOT / 'results/v105_development/study_d_gating_experiment.json'
    write_json(out_path, dict(seeds=V105_DEV_SEEDS, rows=rows))
    print(f"Saved {out_path}")


if __name__ == '__main__':
    main()
