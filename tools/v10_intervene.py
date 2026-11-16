"""Causal relation removal interventions, shuffled-slot negative controls, and secondary action-pair (A2B2) verification.

Never retrain, select goals, or alter the canonical frozen policies.
Verifies that newly composed relations are actually used in planning and that
removing either constituent relation (A or B) or shuffling slots degrades compositional performance.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_v10.experiment import restore, assess, assess_compositions, make, execute_plan, OFFSETS
from track_b_v10.worlds import ALT_SCHEDULE, collect, tasks, oracle


def restore_snapshot(base, snap):
    learner = deepcopy(base)
    if not learner.neural:
        learner.net.blocks = torch.nn.ParameterDict({
            k: v for k, v in learner.net.blocks.items() if 'blocks.' + k in snap['weights']
        })
    learner.net.load_state_dict(snap['weights'])
    if 'slot_gate' in snap:
        learner.slot_gate = dict(snap['slot_gate'])
    if 'gamma' in snap:
        learner.gamma = snap['gamma'].copy()
    if 'use_outcome_node' in snap:
        learner.use_outcome_node = bool(snap['use_outcome_node'])
    if 'node_bank_x' in snap:
        learner.node_bank_x = {k: v.copy() for k, v in snap['node_bank_x'].items()}
        learner.node_bank_r = {k: v.copy() for k, v in snap['node_bank_r'].items()}
        learner.node_lut = learner._compile_node_lut(learner.node_bank_x, learner.node_bank_r)
    return learner


def eval_alt_compositions(learner, seed):
    rows = []
    for j, (env, start, h, axis, goal, tol, stratum) in enumerate(tasks('A2B2', seed)):
        truth = oracle(env, start, h, axis, goal)
        rows.append(execute_plan(learner, env, start, h, axis, goal, tol, truth, dict(task=j, stratum=stratum)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    comp_interventions = []
    discovery = []
    models_seen = []

    for path in sorted((out / 'checkpoints').glob('m?_growth.pt')):
        state = restore(path)
        base = state['learner']
        model = state['lock']['model']
        stage = state['lock']['stage']
        models_seen.append((model, stage))
        seed = OFFSETS[stage] + model * 10000 + 500000
        canonical = {(r['snapshot'], r['kind']): r for r in state['evaluations']}
        canonical_comp = {
            s_step: [p for p in state.get('compositional_probes', []) if p['snapshot'] == s_step]
            for s_step in (56, 72)
        }

        for snap in base.knowledge:
            step = snap['metadata']['step']
            kind = {24: 'shift', 40: 'A', 56: 'B', 72: 'AB', 88: 'reverse'}.get(step)
            if kind is None:
                continue
            for probe in [kind] + (['AB'] if step == 56 else []):
                learner = restore_snapshot(base, snap)
                masked = []
                with torch.no_grad():
                    for k, v in learner.net.blocks.items():
                        if int(k) not in learner.initial_slots:
                            v.zero_()
                            masked.append(int(k))
                changed = assess(learner, probe, seed, step, plans=True)
                original = canonical[(step, probe)]
                rows.append(dict(
                    model=model, snapshot=step, kind=probe, zeroed_slots=masked,
                    original=original, intervention=changed,
                ))

            if step in (56, 72):
                orig_probes = canonical_comp[step]
                orig_reach = [p for p in orig_probes if p['reachable']]
                orig_ab = canonical[(step, 'AB')]

                for mode in ('remove_A_only', 'remove_B_only', 'remove_all_grown', 'shuffled_relations'):
                    learner = restore_snapshot(base, snap)
                    altered_slots = []
                    with torch.no_grad():
                        if mode == 'remove_A_only':
                            if '13' in learner.net.blocks and 13 not in learner.initial_slots:
                                learner.net.blocks['13'].zero_()
                                altered_slots.append(13)
                        elif mode == 'remove_B_only':
                            if '24' in learner.net.blocks and 24 not in learner.initial_slots:
                                learner.net.blocks['24'].zero_()
                                altered_slots.append(24)
                        elif mode == 'remove_all_grown':
                            for k, v in learner.net.blocks.items():
                                if int(k) not in learner.initial_slots:
                                    v.zero_()
                                    altered_slots.append(int(k))
                        elif mode == 'shuffled_relations':
                            grown_weights = [
                                (int(k), v.detach().clone())
                                for k, v in learner.net.blocks.items()
                                if int(k) not in learner.initial_slots
                            ]
                            for k, v in learner.net.blocks.items():
                                if int(k) not in learner.initial_slots:
                                    v.zero_()
                            unused = [
                                s for s in range(5, 30)
                                if s not in learner.initial_slots and s not in (13, 24)
                            ]
                            for idx_g, (old_s, w_val) in enumerate(grown_weights):
                                dst_s = unused[idx_g % len(unused)]
                                learner.net.add(dst_s)
                                learner.net.blocks[str(dst_s)].copy_(w_val)
                                altered_slots.append(f'{old_s}->{dst_s}')

                    ab_eval = assess(learner, 'AB', seed, step, plans=True)
                    multi_eval = assess_compositions(learner, seed, step)
                    multi_reach = [p for p in multi_eval if p['reachable']]
                    h5_orig = [p['success'] for p in orig_ab['plans'] if p.get('stratum') == 'composition_h5']
                    h5_int = [p['success'] for p in ab_eval['plans'] if p.get('stratum') == 'composition_h5']
                    h4_orig = [p['success'] for p in orig_ab['plans'] if p.get('stratum') == 'composition_h4']
                    h4_int = [p['success'] for p in ab_eval['plans'] if p.get('stratum') == 'composition_h4']
                    comp_interventions.append(dict(
                        model=model,
                        snapshot=step,
                        mode=mode,
                        altered_slots=altered_slots,
                        original_AB_mse=float(orig_ab['prediction_mse']),
                        intervened_AB_mse=float(ab_eval['prediction_mse']),
                        original_chain_h4_success=float(np.mean(h4_orig)) if h4_orig else 0.0,
                        intervened_chain_h4_success=float(np.mean(h4_int)) if h4_int else 0.0,
                        original_chain_h5_success=float(np.mean(h5_orig)) if h5_orig else 0.0,
                        intervened_chain_h5_success=float(np.mean(h5_int)) if h5_int else 0.0,
                        original_multi_comp_success=float(np.mean([p['success'] for p in orig_reach])),
                        intervened_multi_comp_success=float(np.mean([p['success'] for p in multi_reach])),
                        original_multi_comp_regret=float(np.mean([p['regret'] for p in orig_reach])),
                        intervened_multi_comp_regret=float(np.mean([p['regret'] for p in multi_reach])),
                    ))

        # Individual relation coefficient accuracy vs ground truth
        snap56 = next(s for s in base.knowledge if s['metadata']['step'] == 56)
        for slot, true_axis, true_feat, true_slope in ((13, 3, 7, 1.3), (24, 2, 10, 1.6)):
            event = next((e for e in base.events if e['slot'] == slot and e['approved']), None)
            w_key = f'blocks.{slot}'
            if w_key in snap56['weights']:
                w_mat = snap56['weights'][w_key].numpy()
                learned_slope = float(w_mat[true_feat, true_axis])
                slope_abs_error = float(abs(learned_slope - true_slope))
                block_norm = float(np.linalg.norm(w_mat))
            else:
                learned_slope = 0.0
                slope_abs_error = float(true_slope)
                block_norm = 0.0
            discovery.append(dict(
                model=model,
                slot=slot,
                initially_available=slot in base.initial_slots,
                first_approved_episode=event['at'] if event else None,
                learned_slope_at_56=learned_slope,
                true_slope=true_slope,
                slope_abs_error=slope_abs_error,
                block_norm_at_56=block_norm,
            ))

    # Secondary unseen action-pair curriculum (A2: 4->1 slot 26, B2: 1->4 slot 14, A2B2 composition)
    alt_pair_rows = []
    for model, stage in models_seen:
        seed_base = OFFSETS[stage] + model * 10000 + 300000
        flat_alt = [(kind) for kind, count in ALT_SCHEDULE for _ in range(count)]
        eps_alt = [collect(k, seed_base + 1000 + n * 53, n) for n, k in enumerate(flat_alt)]
        for cond in ('fixed', 'v09_growth', 'growth', 'no_chain_rollout'):
            learner = make(cond, model, seed_base + 7)
            for idx_ep, ep in enumerate(eps_alt):
                learner.observe(ep)
                step_done = idx_ep + 1
                if step_done in (40, 56):
                    eval_rows = eval_alt_compositions(learner, seed_base + 500000)
                    h4 = [p for p in eval_rows if p['stratum'] == 'composition_h4']
                    h5 = [p for p in eval_rows if p['stratum'] == 'composition_h5']
                    rec = dict(
                        model=model,
                        condition=cond,
                        snapshot=step_done,
                        phase='zero_shot_A2B2' if step_done == 40 else 'learned_A2B2',
                        has_slot_26='26' in getattr(learner.net, 'blocks', {}),
                        has_slot_14='14' in getattr(learner.net, 'blocks', {}),
                        chain_h4_success=float(np.mean([p['success'] for p in h4])),
                        chain_h5_success=float(np.mean([p['success'] for p in h5])),
                        chain_h5_regret=float(np.mean([p['regret'] for p in h5])),
                    )
                    if cond == 'growth':
                        masked_l = deepcopy(learner)
                        with torch.no_grad():
                            for s_k in ('26', '14'):
                                if s_k in masked_l.net.blocks and int(s_k) not in masked_l.initial_slots:
                                    masked_l.net.blocks[s_k].zero_()
                        m_rows = eval_alt_compositions(masked_l, seed_base + 500000)
                        m_h5 = [p for p in m_rows if p['stratum'] == 'composition_h5']
                        rec['masked_A2B2_h5_success'] = float(np.mean([p['success'] for p in m_h5]))
                        rec['masked_A2B2_h5_regret'] = float(np.mean([p['regret'] for p in m_h5]))
                    alt_pair_rows.append(rec)

    primary = [r for r in rows if not (r['snapshot'] == 56 and r['kind'] == 'AB')]
    before = [p for r in primary for p in r['original']['plans']]
    after = [p for r in primary for p in r['intervention']['plans']]

    summary_by_mode = {}
    for step in (56, 72):
        summary_by_mode[str(step)] = {}
        for mode in ('remove_A_only', 'remove_B_only', 'remove_all_grown', 'shuffled_relations'):
            sub = [r for r in comp_interventions if r['snapshot'] == step and r['mode'] == mode]
            if sub:
                summary_by_mode[str(step)][mode] = dict(
                    original_chain_h5_success=float(np.mean([r['original_chain_h5_success'] for r in sub])),
                    intervened_chain_h5_success=float(np.mean([r['intervened_chain_h5_success'] for r in sub])),
                    original_multi_comp_success=float(np.mean([r['original_multi_comp_success'] for r in sub])),
                    intervened_multi_comp_success=float(np.mean([r['intervened_multi_comp_success'] for r in sub])),
                    original_multi_comp_regret=float(np.mean([r['original_multi_comp_regret'] for r in sub])),
                    intervened_multi_comp_regret=float(np.mean([r['intervened_multi_comp_regret'] for r in sub])),
                )

    write_json(out / 'added_relation_intervention.json', dict(
        interpretation='frozen all-other weights; causal removal of A (slot 13), B (slot 24), all grown slots, shuffled-slot negative control, and secondary A2B2 pair family',
        original_success=float(np.mean([p['success'] for p in before])),
        masked_success=float(np.mean([p['success'] for p in after])),
        original_regret=float(np.mean([p['regret'] for p in before])),
        masked_regret=float(np.mean([p['regret'] for p in after])),
        compositional_summary=summary_by_mode,
        compositional_interventions=comp_interventions,
        secondary_pair_A2B2=alt_pair_rows,
        discovery=discovery,
        rows=rows,
    ))
    print(f'{len(rows)} standard probes, {len(comp_interventions)} compositional interventions, and {len(alt_pair_rows)} secondary-pair (A2B2) runs complete')


if __name__ == '__main__':
    main()
