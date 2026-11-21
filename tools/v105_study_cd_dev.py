"""v0.10.5 Phase 2 Development Diagnostics:
- Study C: P1..P5 missed-relation decomposition with evaluator-only physical oracle reachability
- Study D: D1..D5 knowledge retention & old-MSE regression component decomposition
Run on 8 completely fresh v0.10.5 development seeds disjoint from all 85 prior seeds.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_origin.representation import advance, initial
from track_b_v101.experiment import ROOT, SCHEDULE, ZERO_SHOT, POST, make, discovery, prediction, is_match, terminal
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.fitting import fit_relation
from track_b_v101.planner import choose
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind, sequences
from tools.v104_experiment import _collect_step_by_step


V105_DEV_SEEDS = [
    2026112205000107,
    2026112205000211,
    2026112205000313,
    2026112205000419,
    2026112205000523,
    2026112205000631,
    2026112205000733,
    2026112205000857,
]

_SEQS_3_NONSELF = np.asarray(
    [[a, b, c] for a in range(5) for b in range(5) for c in range(5) if b != a and c != b],
    dtype=np.int64,
)


def _oracle_physical_reachability(sp, r, fit_ep_seeds):
    """Evaluator-only: check max positive (active) and min (inactive) u = s_dir * x_k
    achievable entering slot r['slot'] via up to 3-step rollout (both with and without self-transitions).
    """
    src, tgt = divmod(r['slot'] - 5, 5)
    k = r['k']
    s_dir = r['s_dir']
    kind = r['phase']
    seqs_all = sequences(2)  # (25, 2) -> (a0, a1, src) -> enter (src, tgt) at t=3
    act_eps_any, act_eps_nonself = 0, 0
    inact_eps_any = 0
    max_u_all, min_u_all = -9.0, 9.0
    max_u_ns, min_u_ns = -9.0, 9.0

    for ep_s in fit_ep_seeds:
        env = BlindWorld(kind, ep_s, spec=sp)
        x0 = env.reset()
        # t=0 -> src -> state at t=1
        x1 = env.transition(x0, np.asarray(src), np.asarray(-1))
        u_t1 = float(s_dir * x1[k])

        # t=0 -> a0 -> a1=src -> state at t=2
        x_a0 = env.transition(np.repeat(x0[None], 5, axis=0), np.arange(5), np.full(5, -1))
        x_t2 = env.transition(x_a0, np.full(5, src), np.arange(5))
        u_t2_all = s_dir * x_t2[:, k]
        u_t2_ns = s_dir * x_t2[np.arange(5) != src, k]

        # t=0 -> a0 -> a1 -> a2=src -> state at t=3
        obs = np.repeat(x0[None], len(seqs_all), axis=0)
        prev = np.full(len(seqs_all), -1)
        obs = env.transition(obs, seqs_all[:, 0], prev)
        obs = env.transition(obs, seqs_all[:, 1], seqs_all[:, 0])
        obs = env.transition(obs, np.full(len(seqs_all), src), seqs_all[:, 1])
        u_t3_all = s_dir * obs[:, k]
        ns_mask = (seqs_all[:, 1] != seqs_all[:, 0]) & (seqs_all[:, 1] != src)
        u_t3_ns = s_dir * obs[ns_mask, k]

        ep_max_all = max(u_t1, float(np.max(u_t2_all)), float(np.max(u_t3_all)))
        ep_min_all = min(u_t1, float(np.min(u_t2_all)), float(np.min(u_t3_all)))
        ep_max_ns = max(u_t1, float(np.max(u_t2_ns)), float(np.max(u_t3_ns)))
        ep_min_ns = min(u_t1, float(np.min(u_t2_ns)), float(np.min(u_t3_ns)))

        max_u_all = max(max_u_all, ep_max_all)
        min_u_all = min(min_u_all, ep_min_all)
        max_u_ns = max(max_u_ns, ep_max_ns)
        min_u_ns = min(min_u_ns, ep_min_ns)

        if ep_max_all > r['th'] + 0.03:
            act_eps_any += 1
        if ep_max_ns > r['th'] + 0.03:
            act_eps_nonself += 1
        if ep_min_all <= r['th'] + 0.005:
            inact_eps_any += 1

    max_y_possible = abs(r['c']) * max(max_u_all - r['th'], 0.0)
    physically_identifiable = (act_eps_any >= 2 and inact_eps_any >= 1 and max_y_possible >= 0.085)
    return dict(
        act_eps_any=act_eps_any,
        act_eps_nonself=act_eps_nonself,
        inact_eps_any=inact_eps_any,
        max_u_all=round(max_u_all, 3),
        min_u_all=round(min_u_all, 3),
        max_u_ns=round(max_u_ns, 3),
        max_y_possible=round(max_y_possible, 3),
        physically_identifiable=bool(physically_identifiable),
    )


def _eval_old_mse_custom(learner, ep_old, allowed_slots=None):
    """Evaluate 1-step prediction MSE on fixed ep_old, optionally zeroing all relation slots not in allowed_slots."""
    x, a = ep_old.histories(), ep_old.actions
    _, targets = learner.predict(x, a, np.full(len(a), -1))
    source = np.roll(targets, 1)
    source[0] = -1
    if allowed_slots is None:
        p, _ = learner.predict(x, a, source)
        return float(np.mean((p - ep_old.outcomes) ** 2))
    tmp = deepcopy(learner)
    for k in list(tmp.net.blocks.keys()):
        if int(k) >= 5 and int(k) not in allowed_slots:
            tmp.net.blocks[k].data.zero_()
    p, _ = tmp.predict(x, a, source)
    return float(np.mean((p - ep_old.outcomes) ** 2))


def _eval_old_goal_task(learner, seed, sp):
    """Construct a fixed counterfactual-eligible 'old'-only 3-step goal task and execute learner & slot_old-removed control."""
    drv, _, z1, _, _, _ = sp.axes
    env = BlindWorld('old', seed + 888111, spec=sp)
    start = initial(env.reset())
    start[drv] = 0.75 * sp.relations['old']['s_dir']
    seq = sequences(3)
    end = terminal(env, start, seq)[:, z1]
    cf = terminal(BlindWorld('old', seed + 888111, spec=sp, disable=('old',)), start, seq)[:, z1]
    cands = np.unique(np.quantile(end, np.linspace(0, 1, 65)))
    v_cf = np.sort(cf)
    ix = np.clip(np.searchsorted(v_cf, cands), 0, len(v_cf) - 1)
    sep = np.minimum(np.abs(v_cf[ix] - cands), np.abs(v_cf[np.maximum(ix - 1, 0)] - cands))
    goal = float(cands[int(np.argmax(sep))])
    best = float(np.min(np.abs(end - goal)))
    cf_best = float(np.min(np.abs(cf - goal)))
    eligible = bool(best <= 0.12 and cf_best > 0.16)

    def run_plan(l_obj):
        e = BlindWorld('old', seed + 888111, spec=sp)
        e.reset()
        e.obs = np.array(start[:6], copy=True)
        h = np.array(start, copy=True)
        src = -1
        for rem in range(3, 0, -1):
            act = choose(l_obj, h, rem, z1, goal, src)
            _, tgt = l_obj.predict(h[None], np.array([act]), np.array([src]), planning=True)
            actual = e.step(act)
            h = advance(h, act, actual)
            src = int(tgt[0])
        err = float(abs(actual[z1] - goal))
        return dict(success=bool(err <= 0.12), error=round(err, 4))

    res_full = run_plan(learner)
    l_no_old = deepcopy(learner)
    old_key = str(sp.slot_old)
    if old_key in l_no_old.net.blocks:
        l_no_old.net.blocks[old_key].data.zero_()
    res_no_old = run_plan(l_no_old)
    return dict(eligible=eligible, oracle_best=round(best, 4), cf_best=round(cf_best, 4),
                full=res_full, without_old_slot=res_no_old)


def run_diag_one(policy, idx, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    flat = [kind for kind, n in SCHEDULE for _ in range(n)]
    learner = make('growth', idx % 5, seed + 7)
    explorer = CausalExcitationExplorer(policy=policy, seed=seed)

    episodes = []
    snap_ep16 = None
    snap_ep112 = None
    ever_matched_at = {}  # slot -> first episode accurately matched
    ever_lost = {}

    for n, kind in enumerate(flat):
        ep, _, _ = _collect_step_by_step(kind, seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        episodes.append(ep)
        learner.observe(ep)
        if (n + 1) % 4 == 0:
            d_now = discovery(learner, seed)
            for s in d_now['matched']:
                if s not in ever_matched_at:
                    ever_matched_at[s] = n + 1
            for s in list(ever_matched_at):
                if s not in d_now['matched']:
                    ever_lost[s] = n + 1
        if n + 1 == 16:
            snap_ep16 = deepcopy(learner)
        elif n + 1 == ZERO_SHOT:
            snap_ep112 = deepcopy(learner)

    # ---------- Study C: P1..P5 Missed Relation Decomposition at ep 112 ----------
    phase_ranges = {'old': (0, 16), 'A': (16, 48), 'B': (48, 80), 'C': (80, 112)}
    d112 = discovery(snap_ep112, seed)
    d144 = discovery(learner, seed)
    study_c_misses = []

    for name, r in sp.relations.items():
        s = r['slot']
        if s in d112['matched']:
            continue
        p0, p1 = phase_ranges[r['phase']]
        fit_eps = [episodes[i] for i in range(p0, p1) if (i + 1) % 4 != 0]
        fit_seeds = [seed + 1000 + i * 53 for i in range(p0, p1) if (i + 1) % 4 != 0]

        oracle = _oracle_physical_reachability(sp, r, fit_seeds)

        # Measure actual explorer collected support in fit_eps
        us = []
        ep_act, ep_inact = 0, 0
        for ep in fit_eps:
            x = ep.histories()[:, :6]
            a = ep.actions
            prev = np.roll(a, 1)
            prev[0] = -1
            m = (prev >= 0) & ((5 + 5 * prev + a) == s)
            if m.any():
                u = r['s_dir'] * x[m, r['k']]
                us.append(u)
                if np.any(u > r['th'] + 0.02):
                    ep_act += 1
                if np.any(u <= r['th'] + 0.005):
                    ep_inact += 1
        u_all = np.concatenate(us) if us else np.zeros(0)
        na = int((u_all > r['th'] + 0.02).sum()) if len(u_all) else 0
        ni = int((u_all <= r['th'] + 0.005).sum()) if len(u_all) else 0
        max_u = float(np.max(u_all)) if len(u_all) else -9.0
        min_u = float(np.min(u_all)) if len(u_all) else 9.0
        max_y = abs(r['c']) * max(max_u - r['th'], 0.0) if len(u_all) else 0.0

        # Check learner events up to ep 112 for this slot
        slot_events = [e for e in snap_ep112.events if e['slot'] == s]
        any_matching_fit = any(is_match(e.get('spec'), r) for e in slot_events)
        any_approved = any(e.get('approved') for e in slot_events)

        if s in ever_matched_at and ever_matched_at[s] <= 112:
            cause = 'P5_approved_then_lost_or_mismatch'
        elif not oracle['physically_identifiable']:
            cause = 'P1_physically_unreachable'
        elif na < 2 or ep_act < 2 or ni < 1 or max_y < 0.085:
            cause = 'P2_reachable_but_exploration_failed'
        elif any_matching_fit and not any_approved:
            cause = 'P4_fit_matched_but_gate_rejected'
        elif any_approved and s not in d112['matched']:
            cause = 'P5_approved_then_lost_or_mismatch'
        else:
            cause = 'P3_samples_present_but_fit_failed'

        study_c_misses.append(dict(
            seed=seed, policy=policy, name=name, slot=s, phase=r['phase'],
            is_drv=bool(r['k'] == sp.axes[0]),
            gamma_k=round(float(sp.gamma[r['k']]), 3),
            th=round(r['th'], 3), c=round(r['c'], 3),
            cause=cause,
            oracle=oracle,
            collected=dict(rows=int(len(u_all)), na=na, ni=ni, ep_act=ep_act, ep_inact=ep_inact,
                           max_u=round(max_u, 3), min_u=round(min_u, 3), max_y=round(max_y, 3)),
            any_matching_fit=bool(any_matching_fit),
            any_approved=bool(any_approved),
        ))

    # ---------- Study D: D1..D5 Old-MSE Component Decomposition ----------
    ep_old_16 = collect_blind('old', seed + 600000, 'eval/old', sp, length=48)
    ep_old_144 = collect_blind('old', seed + 600000, 'eval/old', sp, length=48)
    eval_dist_identical = bool(
        np.array_equal(ep_old_16.history, ep_old_144.history)
        and np.array_equal(ep_old_16.actions, ep_old_144.actions)
        and np.array_equal(ep_old_16.outcomes, ep_old_144.outcomes)
    )

    old_slot = sp.slot_old
    mse_ep16_full = _eval_old_mse_custom(snap_ep16, ep_old_16, allowed_slots=None)
    mse_ep16_old_only = _eval_old_mse_custom(snap_ep16, ep_old_16, allowed_slots={old_slot})
    mse_ep144_full = _eval_old_mse_custom(learner, ep_old_16, allowed_slots=None)
    mse_ep144_old_only = _eval_old_mse_custom(learner, ep_old_16, allowed_slots={old_slot})

    # Hybrid 1 (D1 baseline drift): ep144 node (gamma/node_lut) + ep16 slot_old block
    hyb_node144_old16 = deepcopy(learner)
    for k in list(hyb_node144_old16.net.blocks.keys()):
        if int(k) >= 5:
            hyb_node144_old16.net.blocks[k].data.zero_()
    if str(old_slot) in snap_ep16.net.blocks:
        hyb_node144_old16.net.add(old_slot)
        hyb_node144_old16.net.blocks[str(old_slot)].data.copy_(snap_ep16.net.blocks[str(old_slot)])
    mse_hyb_node144_old16 = _eval_old_mse_custom(hyb_node144_old16, ep_old_16, allowed_slots={old_slot})

    # Hybrid 2 (D5 slot_old drift): ep16 node (gamma/node_lut) + ep144 slot_old block
    hyb_node16_old144 = deepcopy(snap_ep16)
    for k in list(hyb_node16_old144.net.blocks.keys()):
        if int(k) >= 5:
            hyb_node16_old144.net.blocks[k].data.zero_()
    if str(old_slot) in learner.net.blocks:
        hyb_node16_old144.net.add(old_slot)
        hyb_node16_old144.net.blocks[str(old_slot)].data.copy_(learner.net.blocks[str(old_slot)])
    mse_hyb_node16_old144 = _eval_old_mse_custom(hyb_node16_old144, ep_old_16, allowed_slots={old_slot})

    sp16 = snap_ep16.discovered_specs.get(old_slot)
    sp144 = learner.discovered_specs.get(old_slot)
    old_truth = sp.relations['old']
    old_plan_ep16 = _eval_old_goal_task(snap_ep16, seed, sp)
    old_plan_ep144 = _eval_old_goal_task(learner, seed, sp)

    study_d = dict(
        seed=seed,
        policy=policy,
        eval_dist_identical=eval_dist_identical,
        old_matched_ep16=bool(is_match(sp16, old_truth)),
        old_matched_ep144=bool(is_match(sp144, old_truth)),
        old_th_err_16=None if sp16 is None else round(abs(sp16['th'] - old_truth['th']), 5),
        old_th_err_144=None if sp144 is None else round(abs(sp144['th'] - old_truth['th']), 5),
        old_c_rel_16=None if sp16 is None else round(abs(sp16['c'] - old_truth['c']) / abs(old_truth['c']), 5),
        old_c_rel_144=None if sp144 is None else round(abs(sp144['c'] - old_truth['c']) / abs(old_truth['c']), 5),
        gamma_l2_diff_16_144=round(float(np.linalg.norm(learner.gamma - snap_ep16.gamma)), 5),
        mse_ep16_full=mse_ep16_full,
        mse_ep16_old_only=mse_ep16_old_only,
        mse_ep144_full=mse_ep144_full,
        mse_ep144_old_only=mse_ep144_old_only,
        mse_hyb_node144_old16=mse_hyb_node144_old16,
        mse_hyb_node16_old144=mse_hyb_node16_old144,
        delta_total=mse_ep144_full - mse_ep16_full,
        delta_D2_spurious_non_old_slots=mse_ep144_full - mse_ep144_old_only,
        delta_D1_node_baseline_drift=mse_hyb_node144_old16 - mse_ep16_old_only,
        delta_D5_old_slot_drift=mse_hyb_node16_old144 - mse_ep16_old_only,
        old_plan_ep16=old_plan_ep16,
        old_plan_ep144=old_plan_ep144,
    )

    return dict(policy=policy, seed=seed, study_c=study_c_misses, study_d=study_d,
                r112=d112['recall'], r144=d144['recall'])


def main():
    policies = ('passive_random', 'mscep_no_self_pump', 'mscep_nsp_no_chain')
    jobs = [(p, i % 5, s) for i, s in enumerate(V105_DEV_SEEDS) for p in policies]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_diag_one, *j): j for j in jobs}
        for fut in as_completed(futs):
            rows.append(fut.result())

    print("\n=== STUDY C: Missed Relation Cause Breakdown (P1..P5) on 8 Fresh v0.10.5 Dev Seeds (56 rels/policy) ===")
    for p in policies:
        sub = [r for r in rows if r['policy'] == p]
        misses = [m for r in sub for m in r['study_c']]
        counts = {}
        low_g = 0
        for m in misses:
            counts[m['cause']] = counts.get(m['cause'], 0) + 1
            if m['gamma_k'] <= 0.25:
                low_g += 1
        print(f"  {p:22s} | R@112={np.mean([r['r112'] for r in sub]):.3f} | Missed={len(misses):2d}/56 (gamma<=0.25: {low_g}) | {counts}")
        if p == 'mscep_nsp_no_chain':
            for m in sorted(misses, key=lambda x: (x['cause'], x['seed'])):
                c = m['collected']
                o = m['oracle']
                print(
                    f"    [{m['cause']:34s}] s={str(m['seed'])[-4:]} {m['name']:8s} (gk={m['gamma_k']:.2f}, th={m['th']:+.2f}, c={m['c']:+.2f}) "
                    f"COL(r={c['rows']:2d},na={c['na']:2d},ni={c['ni']:2d},epA={c['ep_act']},u=[{c['min_u']:+.2f},{c['max_u']:+.2f}],my={c['max_y']:.2f}) "
                    f"ORA(epA={o['act_eps_any']},epA_ns={o['act_eps_nonself']},epI={o['inact_eps_any']},u=[{o['min_u_all']:+.2f},{o['max_u_all']:+.2f}],my={o['max_y_possible']:.2f})"
                )

    print("\n=== STUDY D: Old-MSE Knowledge Retention Decomposition (D1..D5) on 8 Fresh v0.10.5 Dev Seeds ===")
    for p in policies:
        ds = [r['study_d'] for r in rows if r['policy'] == p]
        ident = all(x['eval_dist_identical'] for x in ds)
        m16 = np.mean([x['mse_ep16_full'] for x in ds])
        m144 = np.mean([x['mse_ep144_full'] for x in ds])
        m144_old = np.mean([x['mse_ep144_old_only'] for x in ds])
        d_tot = np.mean([x['delta_total'] for x in ds])
        d_d2 = np.mean([x['delta_D2_spurious_non_old_slots'] for x in ds])
        d_d1 = np.mean([x['delta_D1_node_baseline_drift'] for x in ds])
        d_d5 = np.mean([x['delta_D5_old_slot_drift'] for x in ds])
        plan16 = [x['old_plan_ep16']['full']['success'] for x in ds if x['old_plan_ep16']['eligible']]
        plan144 = [x['old_plan_ep144']['full']['success'] for x in ds if x['old_plan_ep144']['eligible']]
        plan144_no = [x['old_plan_ep144']['without_old_slot']['success'] for x in ds if x['old_plan_ep144']['eligible']]
        print(
            f"  {p:22s} | D3_identical={ident} | oldMSE 16={m16:.5f} -> 144={m144:.5f} (old_slot_only={m144_old:.5f}) | "
            f"dTot={d_tot:+.5f} [D2_spurious_slots={d_d2:+.5f} ({100*d_d2/max(abs(d_tot),1e-9):.1f}%), D1_node_drift={d_d1:+.5f}, D5_old_slot_drift={d_d5:+.5f}] | "
            f"OldGoal(elig={len(plan16)}): ep16={np.mean(plan16):.2f} ep144={np.mean(plan144):.2f} no_old={np.mean(plan144_no):.2f}"
        )

    out_path = ROOT / 'results/v105_development/study_cd_diagnostics.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, dict(seeds=V105_DEV_SEEDS, rows=rows))
    print(f"\nSaved {out_path}")


if __name__ == '__main__':
    main()
