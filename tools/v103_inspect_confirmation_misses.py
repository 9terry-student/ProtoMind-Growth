"""Read-only inspection of confirmation misses and ep112->ep128 transitions."""
import json
from pathlib import Path
from track_b_v101.worlds import BlindWorldSpec

seeds = json.loads(Path('docs/v103_confirmation_seeds.json').read_text())['seeds']
for cond in ('passive_random', 'balanced_pair_explore', 'mscep_full', 'mscep_no_self_pump'):
    print(f"\n=== Missed relations on 10 confirmation seeds: {cond} ===")
    for s in sorted(seeds):
        r = json.loads(Path(f'results/v103_confirmation/runs/s{s}_{cond}.json').read_text())
        sp = BlindWorldSpec(s)
        ev112 = next(e for e in r['evaluations'] if e['at'] == 112)
        ev128 = next(e for e in r['evaluations'] if e['at'] == 128)
        m112 = set(ev112['discovery']['matched'])
        m128 = set(ev128['discovery']['matched'])
        d112 = set(ev112['discovery']['discovered'])
        miss112 = []
        for name, rel in sp.relations.items():
            if rel['slot'] not in m112:
                tag = 'SPEC_MISMATCH' if rel['slot'] in d112 else 'UNDISC'
                miss112.append(f"{name}(th={rel['th']:+.2f},c={rel['c']:+.2f},gk={sp.gamma[rel['k']]:.2f},{tag})")
        miss128 = [name for name, rel in sp.relations.items() if rel['slot'] not in m128]
        if miss112 or miss128:
            print(f"  s={s}: m112={miss112} | m128={miss128}")
