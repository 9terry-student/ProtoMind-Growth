"""Phase 2-3 Development Regression & Fresh-Seed Calibration Suite for ProtoMind Track B v0.10.7.

Strictly separated into:
1. Regression Check on the 5 canonical v0.10.6 failure seeds (Section 3 A4 — dev/regression ONLY,
   never included in v0.10.7 confirmation).
2. Fresh Development Calibration on 10 brand-new v0.10.7 dev seeds (V107_DEV_SEEDS), strictly
   disjoint from all 183 prior seeds (v0.10.1..v0.10.6).

Tests:
- Study A/B: A0_always_on, A1_recent_fit, A2_broad_probe, A3_targeted_verifier, A4_matched_budget_random
  over a 208-ep schedule: old(16)->A(32)->B(32)->C(32)->ABC(16)->old(16)->ABC(16)->old(16)->AB(10)->BC(12)->old(10).
- Study C: C0_open_loop_zs, C0_always_on, C1_apply_nonplan_gate, C2_reachability_fallback,
  C3_exec_feedback, C3_exec_feedback_from_fallback.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.contextual_gate import BlindContextualGate, ContextProbeExplorer
from track_b_v101.exec_feedback_planner import execute_with_feedback_planner
from track_b_v101.experiment import ROOT, SCHEDULE, ZERO_SHOT, POST, make, suite, discovery, prediction
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.targeted_verifier import TargetedContextVerifier, TargetedVerifierExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec
from tools.v106_dev_studies import (
    PartialSwitchBlindWorld,
    truth_active_slots,
    eval_regime_prediction,
    build_old_revisit_suite,
    compute_gate_audit,
)
from tools.v106_freeze import _all_excluded_135_seeds


V106_FAILURE_REGRESSION_SEEDS = [
    4188064515569939731,
    8368502055356304993,
    1818367108195584911,
    1830031288165575976,
    8728456440250400733,
]

V107_DEV_SEEDS = [
    2026112207000103,
    2026112207000227,
    2026112207000337,
    2026112207000449,
    2026112207000563,
    2026112207000677,
    2026112207000787,
    2026112207000881,
    2026112207000991,
    2026112207001093,
]

EXTENDED_SCHEDULE_208 = (
    ('old', 16), ('A', 32), ('B', 32), ('C', 32), ('ABC', 16),
    ('old', 16), ('ABC', 16), ('old', 16),
    ('AB', 10), ('BC', 12), ('old', 10),
)
EXTENDED_TOTAL = 208


def assert_v107_dev_disjoint():
    s135 = set(_all_excluded_135_seeds())
    s48 = set(json.loads((ROOT / 'docs/v106_confirmation_seeds.json').read_text())['seeds'])
    prior_183 = s135 | s48
    assert len(prior_183) == 183
    assert set(V107_DEV_SEEDS).isdisjoint(prior_183), 'V107_DEV_SEEDS overlaps prior 183 seeds!'


def collect_step_by_step_ext(kind, ep_seed, ep_idx, sp, learner, explorer, length=16):
    cls = PartialSwitchBlindWorld if kind in ('AB', 'BC') else BlindWorld
    env = cls(kind, ep_seed, spec=sp)
    obs0 = env.reset()
    start = initial(obs0)
    t0 = perf_counter()
    c0 = process_time()
    explorer.begin_episode(learner, obs0, ep_idx, length=length)
    actions = np.empty(length, dtype=np.int64)
    outs = np.empty((length, 6), dtype=np.float32)
    cur_obs = obs0.copy()
    prev_a = -1
    for t in range(length):
        a = explorer.choose_action(learner, cur_obs, prev_a, t, length=length)
        actions[t] = a
        explorer.record_transition(prev_a, a, cur_obs)
        nxt = env.step(int(a))
        outs[t] = nxt
        cur_obs = nxt
        prev_a = a
    return Episode(f'e/{ep_idx}', start, actions, outs), perf_counter() - t0, process_time() - c0


def _run_suite_mode(learner, sp, tasks, world_kind, mode):
    out = []
    for t in tasks:
        env = BlindWorld(world_kind, t['reset_seed'], sp, disable=t.get('disabled', ()))
        env.reset()
        env.obs = np.array(t['start'][:6], dtype=np.float32, copy=True)
        res = execute_with_feedback_planner(
            learner, env, t['start'], t['horizon'], t['axis'], t['goal'],
            tolerance=t['tolerance'], mode=mode,
        )
        res['eligible'] = bool(t['eligible'])
        res['tag'] = t['tag']
        out.append(res)
    return out


def _elig_rate(plist):
    el = [p for p in plist if p['eligible']]
    return float(np.mean([int(p['success']) for p in el])) if el else None


def run_one_seed_all_conds(idx, seed, total_eps=EXTENDED_TOTAL):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    flat = [k for k, cnt in EXTENDED_SCHEDULE_208 for _ in range(cnt)][:total_eps]
    abc_suite = suite(seed)
    old_suite = build_old_revisit_suite(seed, sp)

    conds = (
        'A0_always_on',
        'A1_recent_fit',
        'A2_broad_probe',
        'A3_targeted',
        'A4_matched_random',
    )
    res_by_cond = {}
    t_wall0 = perf_counter()

    for cond in conds:
        learner = make('growth', idx % 5, seed + 7)
        if cond == 'A0_always_on':
            gate = BlindContextualGate(mode='always_on', seed=seed)
            verifier = None
            explorer = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
        elif cond == 'A1_recent_fit':
            gate = BlindContextualGate(
                mode='blind_recent_fit', recent_n=4, decay=0.40,
                act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed,
            )
            verifier = None
            explorer = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
        elif cond == 'A2_broad_probe':
            gate = BlindContextualGate(
                mode='blind_recent_fit', recent_n=4, decay=0.40,
                act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed,
            )
            verifier = None
            explorer = ContextProbeExplorer(gate=gate, seed=seed, probe_boost=0.90, probe_horizon=6)
        elif cond == 'A3_targeted':
            gate = BlindContextualGate(
                mode='blind_recent_fit', recent_n=4, decay=0.40,
                act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed,
            )
            verifier = TargetedContextVerifier(
                gate=gate, stale_fit_eps_off=7, stale_fit_eps_on=9, act_thresh=0.05,
                min_active_margin=0.06, max_ep_targets=2, window_eps=16, max_probes_per_window=5,
                shift_cooldown_eps=4, seed=seed,
            )
            explorer = TargetedVerifierExplorer(
                verifier=verifier, mode='targeted', seed=seed,
                target_bonus=18.0, max_steered_steps_per_ep=4,
            )
        else:
            gate = BlindContextualGate(
                mode='blind_recent_fit', recent_n=4, decay=0.40,
                act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed,
            )
            verifier = TargetedContextVerifier(
                gate=gate, stale_fit_eps_off=7, stale_fit_eps_on=9, act_thresh=0.05,
                min_active_margin=0.06, max_ep_targets=2, window_eps=16, max_probes_per_window=5,
                shift_cooldown_eps=4, seed=seed,
            )
            explorer = TargetedVerifierExplorer(
                verifier=verifier, mode='matched_budget_random', seed=seed,
                target_bonus=18.0, max_steered_steps_per_ep=4,
            )

        c0 = process_time()
        self_cnt = 0
        milestones = {}
        study_c = {}

        for n, kind in enumerate(flat):
            ep, _, _ = collect_step_by_step_ext(kind, seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
            self_cnt += int(np.sum(ep.actions[1:] == ep.actions[:-1]))
            learner.observe(ep)
            gate.update(learner, ep_num=n + 1)
            if verifier is not None:
                verifier.observe_after_update(learner, ep_num=n + 1)
            ep_num = n + 1

            if ep_num in (112, 128, 144, 160, 176, 186, 198, 208):
                disc = discovery(learner, seed)
                milestones[ep_num] = dict(
                    recall=disc['recall'],
                    precision=disc['precision'],
                    false_slot=disc['false_slot_approval_rate'],
                    matched=list(disc['matched']),
                    old_mse=eval_regime_prediction(learner, seed, sp, 'old'),
                    abc_mse=eval_regime_prediction(learner, seed, sp, 'ABC'),
                    ab_mse=eval_regime_prediction(learner, seed, sp, 'AB') if ep_num == 186 else None,
                    bc_mse=eval_regime_prediction(learner, seed, sp, 'BC') if ep_num == 198 else None,
                    gates={str(k): float(v) for k, v in learner.slot_gate.items()},
                )
                if cond == 'A3_targeted' and ep_num in (112, 128, 144):
                    modes = ('C0_open_loop_zs', 'C0_always_on', 'C1_apply_nonplan_gate',
                             'C2_reachability_fallback', 'C3_exec_feedback', 'C3_exec_feedback_from_fallback')
                    if ep_num in (112, 128):
                        study_c[f'abc_{ep_num}'] = {
                            m: dict(
                                rate=_elig_rate(_run_suite_mode(learner, sp, abc_suite, 'ABC', m)),
                                refutations=sum(x['slot_refutations'] for x in _run_suite_mode(learner, sp, abc_suite, 'ABC', m) if x['eligible']),
                            )
                            for m in modes
                        }
                    if ep_num == 144:
                        study_c['old_144'] = {}
                        for m in modes:
                            pl = _run_suite_mode(learner, sp, old_suite, 'old', m)
                            study_c['old_144'][m] = dict(
                                rate=_elig_rate(pl),
                                refutations=sum(x['slot_refutations'] for x in pl if x['eligible']),
                            )

        cpu_sec = process_time() - c0
        assert self_cnt == 0, f'{cond} emitted {self_cnt} self-transitions!'
        audit144 = compute_gate_audit(gate.history[:144], flat[:144], sp)
        m128 = set(milestones[128]['matched'])
        m176 = set(milestones[176]['matched']) if 176 in milestones else m128
        m_end = set(milestones[total_eps]['matched'])
        probe_eps = verifier.probe_episodes if verifier is not None else int(getattr(explorer, 'probe_episodes', 0))
        res_by_cond[cond] = dict(
            r112=milestones[112]['recall'],
            r128=milestones[128]['recall'],
            prec112=milestones[112]['precision'],
            ret_128_176=(len(m128 & m176) / len(m128)) if m128 else None,
            ret_128_end=(len(m128 & m_end) / len(m128)) if m128 else None,
            abc128=milestones[128]['abc_mse'],
            old144=milestones[144]['old_mse'],
            abc160=milestones[160]['abc_mse'] if 160 in milestones else None,
            old176=milestones[176]['old_mse'] if 176 in milestones else None,
            ab186=milestones[186]['ab_mse'] if 186 in milestones else None,
            bc198=milestones[198]['bc_mse'] if 198 in milestones else None,
            old208=milestones[208]['old_mse'] if 208 in milestones else None,
            fa_old=audit144['old_revisit_false_activation_rate'],
            fd_abc=audit144['abc_false_deactivation_rate'],
            flips=audit144['flips_per_slot'],
            lag_old=audit144['old_switch_half_off_lag_transitions'],
            lag_abc=audit144['abc_switch_80pct_on_lag_transitions'],
            probe_eps=int(probe_eps),
            probe_frac=round(probe_eps / total_eps, 4),
            probe_actions_steered=int(verifier.probe_actions_steered) if verifier is not None else None,
            probe_verified_hits=int(verifier.probe_verified_hits) if verifier is not None else None,
            shift_triggers=int(verifier.shift_triggers) if verifier is not None else None,
            stale_triggers=int(verifier.stale_triggers) if verifier is not None else None,
            cpu_sec=round(cpu_sec, 3),
            study_c=study_c if cond == 'A3_targeted' else None,
        )

    return dict(seed=seed, wall_sec=round(perf_counter() - t_wall0, 2), conds=res_by_cond)


def _summarize(tag, rows):
    def m(xs):
        v = [x for x in xs if x is not None]
        return float(np.mean(v)) if v else float('nan')

    print(f"\n=== {tag} ({len(rows)} seeds) ===")
    print(f"{'Cond':18s} | {'R112':>5s} {'R128':>5s} {'Ret':>5s} | {'ABC128(max)':>17s} | {'old144':>7s} {'old176':>7s} | {'AB186':>7s} {'BC198':>7s} {'old208':>7s} | {'FAold':>5s} {'FDabc':>5s} {'PrEp':>4s} {'StAct':>5s} {'CPU':>5s}")
    for c in ('A0_always_on', 'A1_recent_fit', 'A2_broad_probe', 'A3_targeted', 'A4_matched_random'):
        a128 = [r['conds'][c]['abc128'] for r in rows]
        st = [r['conds'][c]['probe_actions_steered'] for r in rows if r['conds'][c]['probe_actions_steered'] is not None]
        st_str = f"{np.mean(st):5.1f}" if st else "  n/a"
        print(
            f"{c:18s} | {m([r['conds'][c]['r112'] for r in rows]):5.3f} "
            f"{m([r['conds'][c]['r128'] for r in rows]):5.3f} "
            f"{m([r['conds'][c]['ret_128_end'] for r in rows]):5.3f} | "
            f"{np.mean(a128):7.5f} ({np.max(a128):7.5f}) | "
            f"{m([r['conds'][c]['old144'] for r in rows]):7.5f} "
            f"{m([r['conds'][c]['old176'] for r in rows]):7.5f} | "
            f"{m([r['conds'][c]['ab186'] for r in rows]):7.5f} "
            f"{m([r['conds'][c]['bc198'] for r in rows]):7.5f} "
            f"{m([r['conds'][c]['old208'] for r in rows]):7.5f} | "
            f"{m([r['conds'][c]['fa_old'] for r in rows]):5.3f} "
            f"{m([r['conds'][c]['fd_abc'] for r in rows]):5.3f} "
            f"{m([r['conds'][c]['probe_eps'] for r in rows]):4.1f} {st_str} "
            f"{m([r['conds'][c]['cpu_sec'] for r in rows]):5.1f}"
        )
    print(f"--- Study C Planning on A3_targeted ({tag}) ---")
    for key in ('abc_112', 'abc_128', 'old_144'):
        parts = []
        for mode in ('C0_open_loop_zs', 'C0_always_on', 'C1_apply_nonplan_gate', 'C2_reachability_fallback', 'C3_exec_feedback', 'C3_exec_feedback_from_fallback'):
            val = m([r['conds']['A3_targeted']['study_c'][key][mode]['rate'] for r in rows])
            ref = sum(r['conds']['A3_targeted']['study_c'][key][mode]['refutations'] for r in rows)
            parts.append(f"{mode}={val:.3f}(ref={ref})")
        print(f"  {key:8s}: " + " | ".join(parts))


def main():
    assert_v107_dev_disjoint()
    out_dir = ROOT / 'results/v107_development'
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Regression on 5 canonical v0.10.6 failure seeds (176 eps)
    reg_rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_one_seed_all_conds, i, s, 176): s for i, s in enumerate(V106_FAILURE_REGRESSION_SEEDS)}
        for fut in as_completed(futs):
            r = fut.result()
            reg_rows.append(r)
            print(f"Reg seed {r['seed']} done in {r['wall_sec']}s", flush=True)
    reg_rows.sort(key=lambda r: r['seed'])
    _summarize("v0.10.6 Failure-Seed Regression (5 seeds, DEV ONLY)", reg_rows)
    write_json(out_dir / 'v106_failure_regression.json', dict(seeds=V106_FAILURE_REGRESSION_SEEDS, rows=reg_rows))

    # 2. Fresh 10 v0.10.7 development seeds (208 eps incl. AB/BC/old)
    dev_rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_one_seed_all_conds, i, s, EXTENDED_TOTAL): s for i, s in enumerate(V107_DEV_SEEDS)}
        for fut in as_completed(futs):
            r = fut.result()
            dev_rows.append(r)
            print(f"Dev seed {r['seed']} done in {r['wall_sec']}s", flush=True)
    dev_rows.sort(key=lambda r: r['seed'])
    _summarize("Fresh v0.10.7 Dev Benchmark (10 fresh seeds, 208 eps)", dev_rows)
    write_json(out_dir / 'v107_dev_benchmark.json', dict(seeds=V107_DEV_SEEDS, rows=dev_rows))
    print(f"\nSaved {out_dir}")


if __name__ == '__main__':
    main()
