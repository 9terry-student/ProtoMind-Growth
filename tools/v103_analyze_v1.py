"""Analyze why mscep_full v1 still missed 10 relations at ep 112 and why ZS was 0.333 on dev seeds."""
import json
from pathlib import Path
import numpy as np
import torch

from track_b_v101.experiment import SCHEDULE, ZERO_SHOT, make, suite, execute, discovery
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorldSpec
from tools.v103_dev_bench import V103_DEV_SEEDS, collect_with_explorer


def main():
    data = json.loads(Path('results/v103_dev_bench_v1.json').read_text())
    print("=== Eligible Tasks & Zero-Shot Outcome on V103_DEV_SEEDS ===")
    for r in data['mscep_full']:
        seed = r['seed']
        if r['eligible_tasks'] > 0:
            tasks = [t for t in suite(seed) if t['eligible']]
            print(f"  seed={seed}: eligible={r['eligible_tasks']}, zs={r['zs_success']}, post={r['post_success']}, missed_112={[m['name'] for m in r['missed_112']]}, missed_128={r['missed_128']}")
            for t in tasks:
                print(f"    task tag={t['tag']} inst={t['instance']} req={t['required']} goal={t['goal']:.2f} oracle={t['oracle_best']:.3f}")

    print("\n=== Detailed Excitation Diagnosis for Remaining Missed Relations of mscep_full v1 ===")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    phase_ranges = {'old': (0, 16), 'A': (16, 48), 'B': (48, 80), 'C': (80, 112)}

    for idx, seed in enumerate(V103_DEV_SEEDS):
        row = next(r for r in data['mscep_full'] if r['seed'] == seed)
        if not row['missed_112']:
            continue
        sp = BlindWorldSpec(seed)
        flat = [kind for kind, n in SCHEDULE for _ in range(n)]
        learner = make('growth', idx % 5, seed + 7)
        explorer = CausalExcitationExplorer(policy='mscep_full', seed=seed)
        episodes = []
        for n in range(ZERO_SHOT):
            ep, _ = collect_with_explorer(flat[n], seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
            episodes.append(ep)
            learner.observe(ep)

        for m in row['missed_112']:
            name = m['name']
            r = sp.relations[name]
            s = r['slot']
            p_start, p_end = phase_ranges[r['phase']]
            fit_eps = [episodes[i] for i in range(p_start, p_end) if (i + 1) % 4 != 0]
            hold_eps = [episodes[i] for i in range(p_start, p_end) if (i + 1) % 4 == 0]

            def stats(ep_list):
                us = []
                act_eps, inact_eps = 0, 0
                for ep in ep_list:
                    x = ep.histories()[:, :6]
                    a = ep.actions
                    prev = np.roll(a, 1)
                    prev[0] = -1
                    mk = (prev >= 0) & ((5 + 5 * prev + a) == s)
                    if mk.any():
                        u = r['s_dir'] * x[mk, r['k']]
                        us.append(u)
                        if np.any(u > r['th'] + 0.02):
                            act_eps += 1
                        if np.any(u <= r['th'] + 0.005):
                            inact_eps += 1
                u_all = np.concatenate(us) if us else np.zeros(0)
                na = int((u_all > r['th'] + 0.02).sum()) if len(u_all) else 0
                ni = int((u_all <= r['th'] + 0.005).sum()) if len(u_all) else 0
                max_u = float(np.max(u_all)) if len(u_all) else -9.0
                min_u = float(np.min(u_all)) if len(u_all) else 9.0
                y_true = abs(r['c']) * np.maximum(u_all - r['th'], 0.0) if len(u_all) else np.zeros(0)
                bef = float(np.mean(y_true ** 2)) if len(u_all) else 0.0
                return dict(rows=len(u_all), na=na, ni=ni, epA=act_eps, epI=inact_eps,
                            min_u=round(min_u, 2), max_u=round(max_u, 2), bef=round(bef, 4))

            fs = stats(fit_eps)
            hs = stats(hold_eps)
            print(
                f"  s={str(seed)[-4:]} {name:8s} (th={r['th']:+.2f}, c={r['c']:+.2f}, gk={sp.gamma[r['k']]:.2f}): "
                f"FIT(rows={fs['rows']:2d}, na={fs['na']:2d}, ni={fs['ni']:2d}, epA={fs['epA']:2d}, epI={fs['epI']:2d}, u=[{fs['min_u']:+.2f},{fs['max_u']:+.2f}], bef={fs['bef']:.4f}) | "
                f"HOLD(rows={hs['rows']:2d}, na={hs['na']:2d}, ni={hs['ni']:2d}, u=[{hs['min_u']:+.2f},{hs['max_u']:+.2f}])"
            )


if __name__ == '__main__':
    main()
