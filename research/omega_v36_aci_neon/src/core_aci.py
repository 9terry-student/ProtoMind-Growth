"""Frozen predictors, adaptive direct heads and conditional context evidence."""
from dataclasses import dataclass
from common_aci import np
from core_csi import reg

WINDOWS = (24, 56, 128, 384)
MAX_MEMORY = 8


def ridge(x, y, penalty=.65):
    return reg(x, y, penalty) if len(y) else np.zeros(x.shape[-1])


def fit_slots(x, y):
    weights = np.stack([ridge(x[-w:], y[-w:]) for w in WINDOWS])
    return weights


def normal_weights(logw):
    value = np.exp(logw - max(logw))
    return value / value.sum()


@dataclass(frozen=True)
class Frozen:
    identity: int
    first: int
    stop: int
    beta: np.ndarray
    variance: np.ndarray


class ContextCore:
    def __init__(self, arm):
        self.arm = arm
        self.memory = arm in {"Hard", "HardBoundaryOracle", "HardIdentityOracle",
                              "BothOracle", "AwareHard", "MemoryOnly", "SoftMemory"}
        self.soft = arm.startswith("Soft")
        self.detect = self.memory or self.soft
        self.aware = arm in {"AwareHard", "SoftMemory", "SoftNoMemory"}
        self.cut = 0
        self.archive = []
        self.library = []
        self.events = []
        self.x, self.y, self.action = [], [], []
        self.direct_scores = np.zeros(len(WINDOWS))
        self.direct_variance = .12
        self.expert_scores = {}
        self.reference = None
        self.ref_checked = 0
        self.weights = None
        self.selected = None
        self.last_detection_check = -100
        self.opportunities = 0

    def freeze(self, first, stop, x, y, actions):
        beta = ridge(x[first:stop], y[first:stop])
        beta.setflags(write=False)
        resid = (y[first:stop] - np.clip(x[first:stop] @ beta, -1, 1))**2
        pooled = (resid.sum() + .32)/(len(resid) + 8)
        variance = np.array([(resid[actions[first:stop] == i].sum()+8*pooled) /
                             (sum(actions[first:stop] == i)+8) for i in range(5)])
        variance.setflags(write=False)
        return Frozen(len(self.archive), first, stop, beta, np.maximum(.016, variance))

    def split(self, point, t, source):
        distance = point - self.cut
        if distance >= 24 and self.memory:
            xn, yn, an = np.asarray(self.x), np.asarray(self.y), np.asarray(self.action)
            item = self.freeze(self.cut, point, xn, yn, an)
            self.archive.append(item)
            self.library = [*self.library[-(MAX_MEMORY-1):], item]
        self.cut = point
        self.reference = None
        self.expert_scores.clear()
        self.events.append({"detected_at": t, "split_at": point, "source": source,
                            "frozen": self.archive[-1].identity if distance >= 24 and self.memory else None})

    def detector(self, x, y, actions):
        t = len(y)
        if t-self.cut < 56:
            return
        if self.reference is None:
            first = self.cut
            stop = t-24
            weight = ridge(x[first:stop], y[first:stop])
            residual = (y[stop:stop+16]-np.clip(x[stop:stop+16]@weight,-1,1))**2
            present = actions[stop:stop+16]
            baseline = max(.012, float(np.mean(residual)))
            if self.aware:
                scales = [(residual[present==i].sum()+5*baseline)/(sum(present==i)+5) for i in range(5)]
                supported = np.isin(np.arange(5), actions[first:stop])
            else:
                ordinary = (present > 0) & (present < 4)
                if sum(ordinary) >= 4:
                    baseline = max(.012, float(np.mean(residual[ordinary])))
                scales, supported = [baseline]*5, np.array([False,True,True,True,False])
            self.reference = weight, np.maximum(scales, .012), supported
        weight, scales, supported = self.reference
        ai = actions[-16:]
        use = supported[ai]
        if sum(use[-8:]) < 4:
            return
        self.opportunities += 1
        observed = (y[-16:]-np.clip(x[-16:]@weight,-1,1))**2
        standardized = observed / scales[ai]
        if t-self.last_detection_check >= 48 and np.mean(standardized[use]) > 3.8:
            self.last_detection_check = t
            self.split(t-16, t, "conditional" if self.aware else "ordinary")

    def refresh(self, boundary=None, suppress_detector=False):
        x, y, actions = np.asarray(self.x), np.asarray(self.y), np.asarray(self.action)
        t = len(y)
        if boundary is not None:
            self.split(boundary, t, "oracle")
        elif self.detect and not suppress_detector:
            self.detector(x, y, actions)
        if self.arm == "Long":
            self.beta = ridge(x[-384:], y[-384:])
        elif self.arm.startswith("Hard") or self.arm in {"BothOracle", "AwareHard"}:
            self.beta = ridge(x[max(self.cut, t-40):], y[max(self.cut, t-40):])
        else:
            self.slots = fit_slots(x, y)
            typical = max(.016, self.direct_variance)
            self.beta = normal_weights(-self.direct_scores/(2*typical)) @ self.slots
        if self.soft:
            first = max(self.cut, t-24)
            self.novel = ridge(x[first:], y[first:], 1.1)
        if self.detect and self.library:
            past = min(t-self.cut, 24)
            if self.arm == "MemoryOnly":
                past = min(t, 24)
            if past >= 8:
                a, ys, xs = actions[-past:], y[-past:], x[-past:]
                ds = max(.016, self.direct_variance)
                active = np.stack([item.beta for item in self.library])
                err = (ys[:, None] - np.clip(xs@active.T,-1,1))**2
                # Re-evaluate on a fixed latest evidence window, excluding the training rows of each candidate.
                for j, item in enumerate(self.library):
                    if item.stop > t-past:
                        continue
                    var = np.maximum(item.variance[a], .024)
                    self.expert_scores[item.identity] = float(-.5*np.mean(err[:,j]/var+np.log(var))*min(10,past))
                self.current_score = float(-.5*(1+np.log(ds))*min(10,past))
        self.weights = None

    def prepare(self, example, choice=None):
        if not self.x:
            self.beta = np.zeros(len(example))
            self.novel = self.beta.copy()
        self.mixture = [(None, self.beta, max(.016, self.direct_variance))]
        if self.soft and self.x:
            self.mixture.append((None, self.novel, max(.025, self.direct_variance)*1.2))
        eligible = [item for item in self.library if item.identity in self.expert_scores]
        self.selected = None
        if choice is not None:
            eligible = [item for item in self.library if item.identity == choice]
        if self.soft:
            logs = [0., -.9] if len(self.mixture)==2 else [0.]
            for item in eligible:
                self.mixture.append((item.identity, item.beta, float(np.mean(item.variance))))
                logs.append(float(np.clip(self.expert_scores[item.identity]-self.current_score,-12,12)) - 1.7 - np.log(len(eligible)))
            weights = normal_weights(np.array(logs))
            self.selected = self.mixture[int(np.argmax(weights))][0]
        elif eligible:
            best = max(eligible, key=lambda m: self.expert_scores.get(m.identity, 0))
            if choice is not None or self.expert_scores[best.identity] > self.current_score+.9:
                self.mixture = [(best.identity, best.beta, float(np.mean(best.variance)))]
                self.selected = best.identity
            weights = np.ones(1)
        else:
            weights = np.ones(1)
        self.weights = weights

    def predict(self, x):
        p = np.clip(np.asarray(x) @ np.stack([v[1] for v in self.mixture]).T, -1, 1)
        return p @ self.weights

    def nll(self, x, y):
        p = np.clip(np.asarray(x) @ np.stack([v[1] for v in self.mixture]).T, -1, 1)
        v = np.array([r[2] for r in self.mixture])
        density = np.exp(-((y[..., None]-p)**2)/(2*v))/np.sqrt(2*np.pi*v)
        return -np.log(np.maximum(density@self.weights, 1e-20))

    def observe(self, x, y, actions):
        if hasattr(self, "slots"):
            err = (y[:,None]-np.clip(x@self.slots.T,-1,1))**2
            self.direct_scores = .74*self.direct_scores+.26*np.mean(err, axis=0)
        err = (y-np.clip(x@self.beta,-1,1))**2
        self.direct_variance = .82*self.direct_variance+.18*float(np.mean(err))
        self.x.extend(x)
        self.y.extend(y)
        self.action.extend(actions)
