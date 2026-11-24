
"""Independent paired-intervention environments. This module is evaluator only."""
import numpy as np

NULLS = ("iid", "correlated", "outlier", "sensor_only")


class World:
    def __init__(self, seed, kind, family):
        self.rng = np.random.default_rng(seed)
        self.kind, self.family = kind, family
        self.polarity = int(self.rng.choice([-1, 1]))
        self.parameters = self.rng.uniform(.08, .24, (3, 3))
        self.ar = np.zeros(2)

    def sample(self, stage, n, attempt=0, flipped=False):
        result = []
        actual_domain = 0 if attempt == 1 and self.kind == "recurrence" else 1
        if attempt == 1 and self.kind in ("separable", "active"):
            actual_domain = 2
        if stage == "anchor":
            keys = [0]*n
        elif stage == "test":
            keys = [0]*(n//2)+[actual_domain]*(n//2)
        elif self.kind == "rare":
            count = 5 if stage == "proposal" else 10
            keys = [1]*count+[0]*(n-count)
        else:
            keys = [actual_domain]*n
        self.rng.shuffle(keys)
        self.ar = np.zeros(2)  # each phase has independent innovations and starting state
        for i,k in enumerate(keys):
            u,v = self.rng.uniform(-.9,.9,2)
            mu = -1.0 if k == 0 else 1.0
            sdev = .08
            if self.kind == "overlap":
                mu *= .28
                sdev = .35
            if self.kind == "alias":
                mu = 0.
            z = self.polarity*mu+self.rng.normal(0,sdev)
            passive = self.rng.normal(0., .25) if self.kind in ("active","alias") else z+self.rng.normal(0,.15)
            if flipped:
                z, passive = -z, -passive
            physics = 0 if self.kind in ("sensor_only", "outlier") else k
            scale = 1.0 if physics==0 or physics==2 else -1.0
            w = self.parameters[physics]
            shape = w[0]*u+w[1]*v+w[2]*(u*v if self.family=="interaction" else np.sin(1.7*u+v))
            mu_y = scale*np.array([.55+shape, -.55+shape])
            if self.kind in ("iid","correlated"):
                mu_y[:] = 0.
            if self.kind == "iid":
                noise = self.rng.normal(0,.48,2)
            elif self.kind == "correlated":
                self.ar = .92*self.ar+self.rng.normal(0,.21,2)
                noise = self.ar
            else:
                noise = self.rng.normal(0,.055,2)
            if self.kind=="outlier" and stage=="proposal" and i<8:
                noise += np.array([-1.65,1.65])
            result.append({"obs":[float(u),float(v),float(passive),float(z)],"context":k,
                           "y":np.clip(mu_y+noise,-1.5,1.5).tolist(),"mean":mu_y.tolist()})
        return result
