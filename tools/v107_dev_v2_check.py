"""Phase 3b Dev Calibration: Rolling-window TargetedContextVerifier v2 on 10 fresh v0.10.7 dev seeds."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v101.contextual_gate import BlindContextualGate
from track_b_v101.experiment import ROOT, make, discovery
from track_b_v101.targeted_verifier import TargetedContextVerifier, TargetedVerifierExplorer
from track_b_v101.worlds import BlindWorldSpec
from tools.v106_dev_studies import eval_regime_prediction, compute_gate_audit
from tools.v107_dev_suite import V107_DEV_SEEDS, EXTENDED_SCHEDULE_208, collect_step_by_step_ext

FLAT = [k for k, cnt in EXTENDED_SCHEDULE_208 for _ in range(cnt)]


def run_one(idx, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    out = {}
    for cond, mode in (('A3_targeted_v2', 'targeted'), ('A4_matched_v2', 'matched_budget_random')):
        l = make('growth', idx % 5, seed + 7)
        g = BlindContextualGate(mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed)
        v = TargetedContextVerifier(
            gate=g, stale_fit_eps_off=7, stale_fit_eps_on=9, act_thresh=0.05,
            min_active_margin=0.06, max_ep_targets=2, window_eps=16, max_probes_per_window=5,
            shift_cooldown_eps=4, seed=seed,
        )
        exp = TargetedVerifierExplorer(verifier=v, mode=mode, seed=seed, target_bonus=18.0, max_steered_steps_per_ep=4)
        c0 = process_time()
        ms = {}
        for n, kind in enumerate(FLAT):
            ep, _, _ = collect_step_by_step_ext(kind, seed + 1000 + n * 53, n, sp, l, exp, length=16)
            l.observe(ep)
            g.update(l, ep_num=n + 1)
            v.observe_after_update(l, ep_num=n + 1)
            if (n + 1) in (112, 128, 144, 160, 176, 186, 198, 208):
                d = discovery(l, seed)
                ms[n + 1] = dict(
                    r=d['recall'],
                    m=list(d['matched']),
                    old=eval_regime_prediction(l, seed, sp, 'old'),
                    abc=eval_regime_prediction(l, seed, sp, 'ABC'),
                    ab=eval_regime_prediction(l, seed, sp, 'AB') if n + 1 == 186 else None,
                    bc=eval_regime_prediction(l, seed, sp, 'BC') if n + 1 == 198 else None,
                )
        cpu = process_time() - c0
        aud = compute_gate_audit(g.history[:144], FLAT[:144], sp)
        m128, m208 = set(ms[128]['m']), set(ms[208]['m'])
        out[cond] = dict(
            r112=ms[112]['r'], r128=ms[128]['r'], ret=len(m128 & m208) / len(m128) if m128 else None,
            abc128=ms[128]['abc'], old144=ms[144]['old'], abc160=ms[160]['abc'], old176=ms[176]['old'],
            ab186=ms[186]['ab'], bc198=ms[198]['bc'], old208=ms[208]['old'],
            fa_old=aud['old_revisit_false_activation_rate'], fd_abc=aud['abc_false_deactivation_rate'],
            flips=aud['flips_per_slot'],
            lag_old=aud['old_switch_half_off_lag_transitions'],
            lag_abc=aud['abc_switch_80pct_on_lag_transitions'],
            probe_eps=v.probe_episodes, steered=v.probe_actions_steered, hits=v.probe_verified_hits,
            shifts=v.shift_triggers, stales=v.stale_triggers, cpu=round(cpu, 2),
        )
    return dict(seed=seed, res=out)


def main():
    rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for fut in as_completed([ex.submit(run_one, i, s) for i, s in enumerate(V107_DEV_SEEDS)]):
            rows.append(fut.result())
    rows.sort(key=lambda r: r['seed'])
    prev = json.loads((ROOT / 'results/v107_development/v107_dev_benchmark.json').read_text())['rows']
    for c in ('A3_targeted_v2', 'A4_matched_v2'):
        xs = [r['res'][c] for r in rows]
        a128 = [x['abc128'] for x in xs]
        print(
            f"{c:16s} | R112={np.mean([x['r112'] for x in xs]):.3f} R128={np.mean([x['r128'] for x in xs]):.3f} Ret={np.mean([x['ret'] for x in xs]):.3f} | "
            f"ABC128={np.mean(a128):.5f} (max={np.max(a128):.5f}) | old144={np.mean([x['old144'] for x in xs]):.5f} old176={np.mean([x['old176'] for x in xs]):.5f} | "
            f"AB186={np.mean([x['ab186'] for x in xs]):.5f} BC198={np.mean([x['bc198'] for x in xs]):.5f} old208={np.mean([x['old208'] for x in xs]):.5f} | "
            f"FAold={np.mean([x['fa_old'] for x in xs]):.3f} FDabc={np.mean([x['fd_abc'] for x in xs]):.3f} | "
            f"PrEp={np.mean([x['probe_eps'] for x in xs]):.1f} Steer={np.mean([x['steered'] for x in xs]):.1f} CPU={np.mean([x['cpu'] for x in xs]):.1f}s"
        )
    for r, p in zip(rows, prev):
        a0 = p['conds']['A0_always_on']['abc128']
        a3 = r['res']['A3_targeted_v2']['abc128']
        if abs(a3 - a0) > 0.0002:
            print(f"  diff seed {r['seed']}: A0={a0:.5f} vs A3_v2={a3:.5f} (PrEp={r['res']['A3_targeted_v2']['probe_eps']})")
    write_json(ROOT / 'results/v107_development/v107_dev_rolling_budget_v2.json', dict(seeds=V107_DEV_SEEDS, rows=rows))


if __name__ == '__main__':
    main()
