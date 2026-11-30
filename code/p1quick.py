import sys, time, json, importlib
sys.path.insert(0, 'scripts_r008')
exp, jid = sys.argv[1], sys.argv[2]
m = importlib.import_module('exp_' + exp)
J = [j for j in (m.p1_jobs() + m.jobs()) if j['id'] == jid][0]
if len(sys.argv) > 3:
    J = dict(J, root=int(sys.argv[3]))
t = time.process_time(); r = m.run(J)
print(jid, 'cpu', round(time.process_time() - t))
def short(d, k=0):
    if isinstance(d, dict):
        return {a: short(b, k + 1) for a, b in list(d.items())[:12] if a not in ('lineage', 'prequential', 'log', 'episodes', 'propensity_first', 'state', 'laws', 'used', 'checkpoints', 'lives', 'runs', 'gkc_final', 'gkc_snapshots', 'cal_log', 'mode_log', 'agent')}
    if isinstance(d, float):
        return round(d, 4)
    if isinstance(d, list):
        return d[:6]
    return d
print(json.dumps(short(r), default=str)[:2500])
