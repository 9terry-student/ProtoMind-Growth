import json
from pathlib import Path

d = json.loads(Path('results/v103_dev_bench_v2.json').read_text())
for p in ('passive_random', 'balanced_pair_explore', 'mscep_no_self_pump', 'mscep_no_chain', 'mscep_full'):
    print(f'=== {p} ===')
    for r in d[p]:
        m112 = [m['name'] for m in r['missed_112']]
        m128 = r['missed_128']
        if m112 or m128 or r['eligible_tasks'] > 0:
            print(f"  s={str(r['seed'])[-4:]} elig={r['eligible_tasks']} zs={r['zs_success']} post={r['post_success']} m112={m112} -> m128={m128}")
