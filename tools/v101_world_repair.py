"""One-time extension of the recovered BlindWorld; original equations remain in Git."""
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'track_b_v101/worlds.py'
s=p.read_text()
assert 'self.relations =' not in s, 'already applied'
s=s.replace('rng.integers(1, 6)', 'rng.integers(0, 6)', 1)
start=s.index('        self.gamma = np.zeros')
end=s.index('        u1_typ =', start)
s=s[:start]+'''        self.gamma = rng.uniform(.05, .75, 6).astype(np.float32)
        self.gamma[drv] = 1.0
        self.offsets = rng.uniform(-.8, .8, 5).astype(np.float32)
        self.dir_A = float(rng.choice([-1., 1.]))
        self.th_A = float(rng.uniform(-.5, .5))
        self.th_B = float(rng.uniform(-.5, .5))
        self.th_B_mid = float(rng.uniform(-.5, .5))
        self.th_C = float(rng.uniform(-.5, .5))
        self.th_B_branch = float(rng.uniform(-.5, .5))
        for name in ('A','B','B_mid','C','B_branch','D_conv','old'):
            setattr(self, 'c_'+name, float(rng.uniform(.55, 2.1)*rng.choice([-1.,1.])))
        # Evaluator-only truth; never serialized into the learner's input.
        self.relations = {}
        definitions = (
            ('old', self.slot_old, drv, rem[1], 'old'),
            ('A', self.slot_A, drv, rem[2], 'A'),
            ('B', self.slot_B, rem[2], rem[1], 'B'),
            ('B_mid', self.slot_B_mid, rem[2], rem[3], 'B'),
            ('C', self.slot_C, rem[3], rem[4], 'C'),
            ('B_branch', self.slot_B_branch, rem[2], rem[4], 'B'),
            ('D_conv', self.slot_D_conv, drv, rem[2], 'C'),
        )
        for name, slot, k, d, phase in definitions:
            th = getattr(self, 'th_'+name, float(rng.uniform(-.5,.5)))
            direction = self.dir_A if name == 'A' else float(rng.choice([-1.,1.]))
            self.relations[name] = dict(slot=int(slot), k=int(k), d=int(d), s_dir=direction,
                                        th=th, c=getattr(self, 'c_'+name), phase=phase)

''' + s[end:]
start=s.index('    def transition', s.index('class BlindWorld:'))
end=s.index('\n\nKINDS =', start)
s=s[:start]+'''    def transition(self, obs, action, prev):
        sp = self.spec
        drv, ay, az1, au1, au2, az2 = sp.axes
        _, _, a2, _, a4 = sp.act_perm
        obs, action, prev = np.asarray(obs), np.asarray(action), np.asarray(prev)
        x = obs[..., drv]
        out = (sp.gamma * obs).astype(np.float32)
        out[..., ay] += sp.offsets[action] + .20*np.sin(7*x)
        out[..., az1] += np.where(action == a2, .10, -.25)
        out[..., au1] += .28*np.sin(7*x+action)
        out[..., au2] += .28*np.cos(5*x-action)
        out[..., az2] += np.where(action == a4, .08, -.22)
        slot = 5 + 5*prev + action
        for name, r in sp.relations.items():
            active = r['phase'] == 'old' or self.kind in (r['phase'], 'ABC', 'reverse')
            if not active or name in self.disable:
                continue
            gain = (-1. if self.kind == 'reverse' else .55 if self.kind == 'shift' else 1.) if name == 'old' else 1.
            out[..., r['d']] += (slot == r['slot']) * (prev >= 0) * r['c'] * gain * np.maximum(r['s_dir']*obs[..., r['k']]-r['th'], 0.)
        return out.astype(np.float32)
''' + s[end:]
p.write_text(s, encoding='utf-8')
