"""Observed-data mechanism contrasts and causal response candidates."""
from collections import deque
from dataclasses import dataclass
from time import process_time_ns

from scipy.special import ndtr

from common_mdi import DEV, np
from core_aci import ContextCore, WINDOWS, normal_weights, ridge

PACKET = DEV["packet"]
HORIZON = DEV["recent"]
FLOOR = .0025
N_ACTIONS = 5
LOCAL_DIM = 3


def features(rows):
    a = rows[:, 0].astype(int)
    z = np.column_stack((np.ones(len(rows)), rows[:, 1:]))
    return ((a[:, None] == np.arange(N_ACTIONS))[:, :, None] * z[:, None, :]).reshape(len(a), -1)


def coefficients(x, y, prior=None, penalty=.65):
    if prior is None:
        return ridge(x, y, penalty)
    return prior + ridge(x, y - x @ prior, penalty)


def pred(x, beta):
    return np.clip(x @ beta, -1, 1)


def frozen(beta):
    copy = np.array(beta, copy=True)
    copy.flags.writeable = False
    return copy


def by_cell(rows):
    return (4*rows[:, 0] + 2*(rows[:, 1] > 0) + (rows[:, 2] > 0)).astype(int)


def moment(rows, y):
    index = by_cell(rows)
    n = np.bincount(index, minlength=20)
    first = np.bincount(index, y, minlength=20)/np.maximum(n, 1)
    ss = np.bincount(index, y*y, minlength=20) - n*first**2
    return n, first, np.maximum(ss, 0)/np.maximum(n-1, 1)


@dataclass(frozen=True)
class Contrast:
    mean: float
    variance: float
    input: float
    missing: float
    comparable: int

    def decision(self):
        cfg = DEV["detection"]
        unresolved = self.missing > cfg["unsupported_mass"] or self.comparable < 6
        return {
            "M": None if unresolved else self.mean > cfg["mean"],
            "V": None if unresolved else abs(self.variance) > cfg["variance"],
            "X": self.input > cfg["input_tv"],
            "unsupported": unresolved,
        }


class Mechanism:
    def __init__(self, reference_rows, reference_y):
        self.reference = tuple(moment(reference_rows[j::2], reference_y[j::2]) for j in (0, 1))

    def measure(self, rows, y):
        current = tuple(moment(rows[j::2], y[j::2]) for j in (0, 1))
        n0, n1 = (sum(p[0] for p in q) for q in (self.reference, current))
        supported = np.logical_and.reduce([p[0] > 0 for q in (self.reference, current) for p in q])
        diffs = [b[1]-a[1] for a,b in zip(self.reference, current)]
        md = float(np.mean((diffs[0]*diffs[1])[supported])) if supported.any() else 0.
        differences = [b[2]-a[2] for a,b in zip(self.reference, current)]
        mask = [(a[0] >= 2) & (b[0] >= 2) for a,b in zip(self.reference, current)]
        vd = np.concatenate([v[m] for v,m in zip(differences, mask)])
        tv = .5*np.sum(abs(n0/n0.sum()-n1/n1.sum()))
        missing = max(n0[n1 == 0].sum()/n0.sum(), n1[n0 == 0].sum()/n1.sum())
        # Marginal action support helps when sparse cells hide an unreachable action.
        a0, a1 = n0.reshape(5, 4).sum(axis=1), n1.reshape(5, 4).sum(axis=1)
        if np.any((a0 >= 8) & (a1 == 0)):
            missing = 1.
        return Contrast(md, float(vd.mean()) if len(vd) else 0., float(tv), float(missing), int(supported.sum()))


class WindowDirect:
    def __init__(self, dimension):
        self.slots = np.zeros((len(WINDOWS), dimension))
        self.scores = np.zeros(len(WINDOWS))
        self.scale = .04

    def predict(self, x):
        w = normal_weights(-self.scores/(2*max(self.scale, FLOOR)))
        return pred(x, self.slots.T) @ w

    def observe(self, x, y, past_x, past_y):
        errors = (y[:, None] - pred(x, self.slots.T))**2
        self.scale = .82*self.scale + .18*float(np.min(errors.mean(axis=0)))
        self.scores = .74*self.scores + .26*errors.mean(axis=0)
        self.slots = np.array([ridge(past_x[-w:], past_y[-w:]) for w in WINDOWS])

    def beta(self):
        return normal_weights(-self.scores/(2*max(self.scale, FLOOR))) @ self.slots


def choose_patch(x, y, parent, actions, context=None, mode="residual"):
    """Choose an action subspace with fit data only. Keep other coordinates exact."""
    residual = y - pred(x, parent)
    probe = residual if mode != "scramble" else context.permutation(residual)
    scores = np.full(N_ACTIONS, -np.inf)
    blocks = [slice(a*LOCAL_DIM, (a+1)*LOCAL_DIM) for a in range(N_ACTIONS)]
    penalty = .65
    for action, block in enumerate(blocks):
        keep = actions == action
        if keep.sum() >= DEV["detection"]["min_action_rows"]:
            z = x[keep, block]
            co = ridge(z, probe[keep], penalty)
            scores[action] = np.dot(probe[keep], z @ co)
    eligible = np.flatnonzero(np.isfinite(scores))
    if not len(eligible):
        return parent.copy(), None
    action = int(context.choice(eligible)) if mode == "random" else int(np.argmax(scores))
    take, block = actions == action, blocks[action]
    result = parent.copy()
    result[block] += ridge(x[take, block], residual[take], penalty)
    return result, action


def action_variance(errors, actions, initial, inertia=12.):
    """Shrink recent squared errors using a finite prior weight."""
    n = np.bincount(actions, minlength=N_ACTIONS)
    energy = np.bincount(actions, errors, minlength=N_ACTIONS)
    pooled = (errors.sum()+inertia*float(np.mean(initial)))/(len(errors)+inertia)
    return np.maximum((energy+inertia*pooled)/(n+inertia), FLOOR)


def gaussian_crps(y, mu, var):
    sig = np.sqrt(var)
    z = (y-mu)/sig
    return sig*(z*(2*ndtr(z)-1)+np.sqrt(2/np.pi)*np.exp(-.5*z*z)-1/np.sqrt(np.pi))


def gaussian_loss(y, mu, var):
    return .5*((y-mu)**2/var+np.log(2*np.pi*var))


class Comparator:
    """Exact ACI update order. The caller supplies no world or evaluator labels."""
    def __init__(self, arm):
        self.core = ContextCore(arm)
        self.cpu_ns = 0

    def step(self, x, y, a, panel):
        clock = process_time_ns()
        if self.core.x:
            self.core.refresh()
        self.core.prepare(x[0])
        output = self.core.predict(x)
        logloss = self.core.nll(x, y)
        self.core.observe(x, y, a)
        self.cpu_ns += process_time_ns()-clock
        return output, self.core.predict(panel), logloss


class ScoreHistory:
    def __init__(self, n):
        self.losses = {name: deque(maxlen=n) for name in ("hold", "memory", "fresh", "anchor", "direct", "trial")}

    def select(self, eligible, margin):
        scores = {key: float(np.mean(self.losses[key])) for key in eligible if len(self.losses[key]) == self.losses[key].maxlen}
        if "direct" not in scores:
            return "direct", scores
        choice = min(scores, key=scores.get)
        if scores["direct"] - scores[choice] < margin:
            choice = "direct"
        return choice, scores

    def update(self, y, predictions):
        for key, value in predictions.items():
            self.losses[key].extend(((y-value)**2).tolist())


class Response:
    def __init__(self, parent, bank, x, y, actions):
        self.parent = parent
        self.bank = bank
        self.at = len(y)
        self.trial, self.action = choose_patch(x[-24:], y[-24:], parent, actions[-24:])
        self.trial = frozen(self.trial)
        self.history = ScoreHistory(DEV["selection"]["future_window"])
        self.event = []
        self.status = "pending" if self.action is not None else "unsupported"
        self.memory = 0
        self.memory_losses = np.zeros(len(bank))
        self.approvals = 0

    def forecasts(self, x, y, query, direct, decision):
        cfg = DEV["selection"]
        start = max(self.at-DEV["fit_revision"], len(y)-96)
        fresh = coefficients(x[start:], y[start:])
        anchored = coefficients(x[start:], y[start:], self.parent, 2.)
        ready = len(y) >= self.at+cfg["future_window"]
        basis = {"hold": self.parent, "memory": self.bank[self.memory], "fresh": fresh,
                 "anchor": anchored, "direct": direct, "trial": self.trial}
        preds = {key: pred(query, beta) for key,beta in basis.items()}
        history = self.history.losses
        if ready and self.action is not None:
            ref, new, direct_loss = (float(np.mean(history[k])) for k in ("hold", "trial", "direct"))
            if self.status == "pending":
                allow = (decision["M"] is True and not decision["unsupported"] and
                         new+cfg["revision_margin"] < min(ref, direct_loss))
                self.status = "active" if allow else "rejected"
                self.approvals += int(allow)
                self.event.append({"at": len(y), "event": self.status, "scores": [ref,new,direct_loss]})
            elif self.status == "active" and (new > min(ref,direct_loss)+cfg["minimum_gain"] or decision["unsupported"]):
                self.status = "withdrawn"
                self.event.append({"at": len(y), "event": "withdraw", "scores": [ref,new,direct_loss],
                                   "fallback": "hold" if ref <= direct_loss else "direct"})
        options = ["hold", "memory", "fresh", "anchor", "direct"]
        if decision["unsupported"]:
            options = ["direct"]
        no_revision, _ = self.history.select(options, cfg["minimum_gain"])
        if self.status == "active" and "hold" in options:
            options.append("trial")
        selected, scores = self.history.select(options, cfg["minimum_gain"])
        no_memory, _ = self.history.select([key for key in options if key != "memory"], cfg["minimum_gain"])
        return basis, preds, selected, no_revision, no_memory, scores

    def observe(self, query, y, forecasts):
        self.history.update(y, forecasts)
        p = pred(query, np.column_stack(self.bank))
        self.memory_losses = .85*self.memory_losses + .15*np.mean((y[:,None]-p)**2, axis=0)
        self.memory = int(np.argmin(self.memory_losses))
