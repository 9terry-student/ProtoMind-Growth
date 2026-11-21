"""Step 1 & Step 6 Diagnostic: Decompose v0.10.1 blind discovery and compositional planning failures
across 5 fresh development seeds into:
  F1. Insufficient relation exploration & intermediate coordinate (u1, u2) excitation
  F2. Candidate identification failure (non-stationary regime pooling vs phase-local windowing & baseline contamination)
  F3. Approval gate conservatism (sample count thresholds nf/nh/na/ni/spread vs passive pair visit frequency)
  F4. Relation preservation across regime transitions (active episode bank & slot retention at ep 112/128/144)
  F5. Multi-step compositional planning / rollout error (given oracle vs learned relations)
"""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch

from track_b_v101.experiment import SCHEDULE, ZERO_SHOT, POST, make, suite, execute, discovery, prediction, is_match
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind
from track_b_v101.fitting import fit_hinge, fit_relation

DEV_SEEDS = [
    2026112100000101,
    2026112100000203,
    2026112100000307,
    2026112100000409,
    2026112100000521,
]


def diagnose_seed(seed, index):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    truth_by_name = sp.relations
    truth_by_slot = {r['slot']: (name, r) for name, r in sp.relations.items()}
    flat = [kind for kind, n in SCHEDULE for _ in range(n)]
    episodes = [collect_blind(flat[n], seed + 1000 + n * 53, n, sp, length=16) for n in range(len(flat))]

    # 1. Measure passive exploration statistics per phase for each true relation
    phase_ranges = {
        'old': (0, 16),
        'A': (16, 48),
        'B': (48, 80),
        'C': (80, 112),
        'ABC': (112, 128),
    }
    exploration_stats = {}
    for name, r in truth_by_name.items():
        slot = r['slot']
        k = r['k']
        d = r['d']
        s_dir = r['s_dir']
        th = r['th']
        phase = r['phase']
        start_ep, end_ep = phase_ranges[phase]
        phase_eps = episodes[start_ep:end_ep]
        fit_eps = [ep for idx, ep in enumerate(phase_eps, start=start_ep + 1) if idx % 4 != 0]
        hold_eps = [ep for idx, ep in enumerate(phase_eps, start=start_ep + 1) if idx % 4 == 0]

        def count_slot_stats(ep_list):
            u_vals = []
            ep_with_slot = 0
            for ep in ep_list:
                x = ep.histories()[:, :6]
                a = ep.actions
                prev = np.roll(a, 1)
                prev[0] = -1
                m = (prev >= 0) & ((5 + 5 * prev + a) == slot)
                if m.any():
                    ep_with_slot += 1
                    u_vals.append(s_dir * x[m, k])
            u_all = np.concatenate(u_vals) if u_vals else np.zeros(0, dtype=np.float32)
            na = int((u_all > th + 0.05).sum()) if len(u_all) else 0
            ni = int((u_all < th - 0.03).sum()) if len(u_all) else 0
            ptp_all = float(np.ptp(u_all)) if len(u_all) >= 2 else 0.0
            ptp_act = float(np.ptp(u_all[u_all > th + 0.05])) if na >= 2 else 0.0
            return dict(
                rows=int(len(u_all)),
                episodes_with_slot=int(ep_with_slot),
                active_rows=na,
                inactive_rows=ni,
                u_ptp=round(ptp_all, 4),
                active_spread=round(ptp_act, 4),
            )

        exploration_stats[name] = dict(
            slot=slot,
            phase=phase,
            k=k,
            d=d,
            is_driver_input=bool(k == sp.axes[0]),
            th=round(th, 4),
            c=round(r['c'], 4),
            s_dir=s_dir,
            fit_in_phase=count_slot_stats(fit_eps),
            hold_in_phase=count_slot_stats(hold_eps),
        )

    # 2. Run baseline v0.10.1 learner up to episode 112 (ZERO_SHOT) and track why each true relation failed
    learner = make('growth', index, seed + 7)
    phase_end_snapshots = {}
    for n in range(ZERO_SHOT):
        learner.observe(episodes[n])
        if n + 1 in (16, 48, 80, 112):
            disc = discovery(learner, seed)
            phase_end_snapshots[n + 1] = dict(
                discovered=disc['discovered'],
                matched=disc['matched'],
                gamma_mae=float(np.mean(np.abs(learner.gamma - sp.gamma))),
                driver_correct=bool(np.all(learner.driver_axis == sp.axes[0]) or learner.driver_axis[sp.axes[1]] == sp.axes[0]),
            )

    # 3. Inspect at each phase end (ep 48 for A, ep 80 for B*, ep 112 for C*) what happens under:
    #    (a) Pooled all-episodes fit (v0.10.1 baseline)
    #    (b) Phase-windowed fit (only episodes from that phase) with current fit_hinge & hold gate
    #    (c) Phase-windowed fit + relaxed/adaptive sample thresholds
    #    (d) Oracle relations injected into learner -> check if planner + rollout solves the eligible tasks!
    tasks = suite(seed)
    eligible_tasks = [t for t in tasks if t['eligible']]
    base_plans = [execute(learner, seed, t) for t in eligible_tasks]
    base_success = float(np.mean([int(p['success']) for p in base_plans])) if eligible_tasks else None

    # Counterfactual F5 test: inject ground-truth relations & gamma into learner at ep 112 and test planner
    oracle_rel_learner = deepcopy(learner)
    oracle_rel_learner.gamma = sp.gamma.copy()
    oracle_rel_learner.driver_axis = np.full(6, sp.axes[0], dtype=np.int32)
    # Rebuild node bank excluding all 7 true relation slots
    true_slots = {r['slot'] for r in truth_by_name.values()}
    bx, br = oracle_rel_learner._build_node_bank(oracle_rel_learner.fit, true_slots)
    oracle_rel_learner.node_bank_x, oracle_rel_learner.node_bank_r = bx, br
    oracle_rel_learner.node_lut = oracle_rel_learner._compile_node_lut(bx, br)
    for name, r in truth_by_name.items():
        s = r['slot']
        oracle_rel_learner.net.add(s)
        w = oracle_rel_learner._make_hinge_block(r['k'], r['d'], r['s_dir'], r['th'], r['c'])
        with torch.no_grad():
            oracle_rel_learner.net.blocks[str(s)].copy_(torch.as_tensor(w))
        oracle_rel_learner.slot_gate[s] = 1.0
        oracle_rel_learner.discovered[s] = 112
        oracle_rel_learner.discovered_specs[s] = dict(r)
    oracle_rel_plans = [execute(oracle_rel_learner, seed, t) for t in eligible_tasks]
    oracle_rel_success = float(np.mean([int(p['success']) for p in oracle_rel_plans])) if eligible_tasks else None

    return dict(
        seed=seed,
        eligible_count=len(eligible_tasks),
        eligible_tags=[f"{t['tag']}_{t['instance']}" for t in eligible_tasks],
        baseline_zero_shot_success=base_success,
        oracle_relations_with_learned_nodes_success=oracle_rel_success,
        oracle_relations_plan_errors=[round(p['error'], 4) for p in oracle_rel_plans],
        phase_end_snapshots=phase_end_snapshots,
        exploration_stats=exploration_stats,
    )


def main():
    results = [diagnose_seed(seed, idx) for idx, seed in enumerate(DEV_SEEDS)]
    out_path = Path('results/v102_dev_diagnosis.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print("Saved results/v102_dev_diagnosis.json")
    for r in results:
        print(f"\n=== Seed {r['seed']} (eligible={r['eligible_count']}/8: {r['eligible_tags']}) ===")
        print(f"  Baseline v0.10.1 Zero-Shot Success: {r['baseline_zero_shot_success']}")
        print(f"  Oracle-Relations + Learned-Nodes Zero-Shot Success: {r['oracle_relations_with_learned_nodes_success']} (errors: {r['oracle_relations_plan_errors']})")
        print(f"  Snapshots: {r['phase_end_snapshots']}")
        for name, st in r['exploration_stats'].items():
            f_st = st['fit_in_phase']
            h_st = st['hold_in_phase']
            print(
                f"    Rel {name:8s} (slot={st['slot']:2d}, k={st['k']}, d={st['d']}, drv={str(st['is_driver_input']):5s}, th={st['th']:+.2f}, c={st['c']:+.2f}): "
                f"FIT[rows={f_st['rows']:2d}, ep={f_st['episodes_with_slot']:2d}, na={f_st['active_rows']:2d}, ni={f_st['inactive_rows']:2d}, ptp={f_st['u_ptp']:.2f}, sp={f_st['active_spread']:.2f}] | "
                f"HOLD[rows={h_st['rows']:2d}, ep={h_st['episodes_with_slot']:2d}, na={h_st['active_rows']:2d}, ni={h_st['inactive_rows']:2d}, ptp={h_st['u_ptp']:.2f}, sp={h_st['active_spread']:.2f}]"
            )


if __name__ == '__main__':
    main()
