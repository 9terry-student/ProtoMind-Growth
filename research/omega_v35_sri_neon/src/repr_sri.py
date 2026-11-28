"""Phase C: does a nonlinear representation learned from the Core's own inferred segments help novel
learning beyond the fixed v3.4 dictionary and same-width random features? 2x2 decomposition
(representation x direction), removal/restoration, unrelated representation, unseen combinations,
and a competing-cause factorial for the dynamic world.
Usage: python repr_sri.py <stage> <run_id> [families] [roots]"""
from concurrent.futures import ProcessPoolExecutor
import sys
import time

from common_sri import CSI, STUDY, array_hash, check_root, dump, roots, run_path, seed, sha
import numpy as np

from core_csi import Core, Frame, flat, mse, reg
from world_csi import design, dims, KINDS
from world_sri import make, SRIWorld, u_features
import bank_sri as B

FAMILIES = ("latent", "combo", "nonlinear", "partial", "dynamic")
NOVEL = (13, 14, 15, 16, 17)
SHOTS = (4, 8, 16)
WIDTH = 36          # + constant = 37 = width of the fixed nonlinear dictionary
STATIC = [0, 1, 2, 3, 4]
HISTORY = list(range(11))


class Keep(Core):
    """v3.4 Direct core that additionally keeps every inferred segment (the v3.4 core keeps 14)."""
    def __init__(self, arm="Direct"):
        super().__init__(arm)
        self.all_segments = []

    def end_segment(self, point):
        n = self.segment_count
        super().end_segment(point)
        if self.segment_count > n:
            self.all_segments.append(self.segments[-1])


class Rep:
    def __init__(self, W, b, cols):
        self.W, self.b, self.cols = W.copy(), b.copy(), list(cols)
        self.W.flags.writeable = False
        self.b.flags.writeable = False

    def hidden(self, x):
        return np.tanh(np.asarray(x)[..., self.cols] @ self.W.T + self.b)

    def __call__(self, x):
        h = self.hidden(x)
        return np.concatenate((np.ones(h.shape[:-1] + (1,)), h), axis=-1)

    @property
    def width(self):
        return self.W.shape[0] + 1


def random_rep(rng, cols, m=WIDTH):
    return Rep(rng.normal(0, 1.4 / np.sqrt(len(cols)), (m, len(cols))), rng.uniform(-1, 1, m), cols)


def train_rep(segments, init, steps=300, lr=.01, lam_h=.25, lam_w=1e-3):
    """Multitask variable projection: per-segment heads solved in closed form (ridge) given the
    current features; the feature weights follow the envelope gradient of the summed per-segment
    ridge objectives. Uses only the Core's own segment data (no task IDs: segments are inferred)."""
    W, b = init.W.copy(), init.b.copy()
    cols = init.cols
    data = [(s["x"][:, cols], s["y"]) for s in segments]
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
    trace = []
    for t in range(1, steps + 1):
        gW, gb, loss = lam_w * 2 * W, np.zeros_like(b), lam_w * float(np.sum(W ** 2))
        for x, y in data:
            h = np.tanh(x @ W.T + b)
            Phi = np.concatenate((np.ones((len(y), 1)), h), axis=1)
            head = np.linalg.solve(Phi.T @ Phi + lam_h * np.eye(Phi.shape[1]), Phi.T @ y)
            r = Phi @ head - y
            n = len(y)
            loss += float(r @ r + lam_h * head @ head) / n / len(data)
            dPhi = 2 * np.outer(r, head) / n / len(data)
            dpre = dPhi[:, 1:] * (1 - h ** 2)
            gW += dpre.T @ x
            gb += dpre.sum(0)
        for p, g, m_, v_ in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m_ *= .9; m_ += .1 * g
            v_ *= .999; v_ += .001 * g * g
            p -= lr * (m_ / (1 - .9 ** t)) / (np.sqrt(v_ / (1 - .999 ** t)) + 1e-8)
        if t % 50 == 0 or t == 1:
            trace.append(loss)
    return Rep(W, b, cols), trace


def feature_fits(segments, feat, lam=.25):
    return np.stack([reg(feat(s["x"]), s["y"], lam) for s in segments])


def frame_for(segments, feat, label, rmax=(1, 2, 4)):
    """Single learned direction in a given representation; rank by leave-one-segment-out."""
    F = feature_fits(segments, feat)
    best = None
    for r in rmax:
        if r >= len(segments):
            continue
        err = []
        for i, s in enumerate(segments):
            Fi = np.delete(F, i, axis=0)
            Bm = np.linalg.svd(Fi, full_matrices=False)[2][:r].T
            c = B.Cand(label, label, B.frame_precision(Bm), None, None, feat)
            x, y = s["x"], s["y"]
            err.append(mse(c.Z(x[-16:]) @ B.fit(c, c.Z(x[:8]), y[:8]), y[-16:]))
        e = float(np.mean(err)) + .0002 * r
        if best is None or e < best[0]:
            best = (e, r)
    r = best[1] if best else 1
    basis = np.linalg.svd(F, full_matrices=False)[2][:r].T
    basis.flags.writeable = False
    return Frame(label, basis, -1, None)


def predictor(feat, frame=None, lam=.25):
    def f(x, y, q):
        Z = feat(x)
        P = np.eye(Z.shape[1]) * lam if frame is None else B.frame_precision(frame.basis)
        return feat(q) @ reg(Z, y, P)
    return f


def predictor_iso(feat, frame):
    """Orientation-free twin: scalar ridge with the same design effective df as the direction prior."""
    def f(x, y, q):
        Z = feat(x)
        lam = B.iso_lambda(frame, Z)
        return feat(q) @ reg(Z, y, np.eye(Z.shape[1]) * lam)
    return f


def krr(x, y, q, gamma=1.0, lam=.05, cols=STATIC):
    a, b = x[:, cols], q[:, cols]
    K = np.exp(-gamma * ((a[:, None] - a[None]) ** 2).sum(-1))
    Kq = np.exp(-gamma * ((b[:, None] - a[None]) ** 2).sum(-1))
    alpha = np.linalg.solve(K + lam * np.eye(len(y)), y - y.mean())
    return Kq @ alpha + y.mean()


def pooled_rep(segments, init, steps=300):
    """Non-modular continual learner: one representation trained to predict all source data with a
    single shared head (no segment heads), then a fresh ridge head per novel task."""
    merged = [{"x": np.concatenate([s["x"] for s in segments]), "y": np.concatenate([s["y"] for s in segments])}]
    return train_rep(merged, init, steps)[0]


def stream_panel(world, k, count, seed_key, intervention=False):
    """Evaluator-only: contexts drawn from the life's own sensorimotor process under regime k
    (realistic history and previous outcome) instead of the v3.4 uniform panel."""
    rng = np.random.default_rng(seed("sri-stream-panel", world.root, world.family, seed_key))
    sensor = rng.uniform(-1, 1, 4); prev_y = prev_a = 0.
    raws, ys = [], []
    for i in range(count + 20):
        nxt = np.clip(.58 * sensor + rng.normal(0, .47, 4), -1, 1)
        action = float(rng.choice(np.array([-1., 1.]) if intervention and i >= 20 else np.array([-.5, 0., .5])))
        raw = np.r_[nxt, action, sensor, prev_a, prev_y]
        y = float(np.clip(world.mechanism(raw, k) + rng.normal(0, .045), -1, 1))
        if i >= 20:
            raws.append(raw); ys.append(y)
        sensor, prev_y, prev_a = nxt, y, action
    return np.stack(raws), np.array(ys)


def oracle_feat(world):
    """Evaluator-only upper bound for the dynamic diagnosis: the true hidden features as a design."""
    def f(x):
        x = np.asarray(x)
        a, h = x[..., 4], x[..., 5:9]
        u = np.stack((np.tanh(1.5 * h[..., 1] + .6 * a), h[..., 2] * a, x[..., 10] * (.45 + a)), axis=-1)
        return np.concatenate((np.ones(u.shape[:-1] + (1,)), u), axis=-1)
    return f


def job(stage, family, root, out):
    check_root(stage, root)
    t_all = time.process_time()
    world = make(family, root)
    stream = list(world.packet())
    x = np.stack([a for a, _ in stream]); y = np.array([b for _, b in stream])
    core = Keep("Direct")
    oracle = Keep("OracleBoundary")
    last = 0
    for i in range(0, len(y), 8):
        edge = max(int(t) for t in world.edges if t <= i)
        core.observe(x[i:i + 8], y[i:i + 8])
        oracle.observe(x[i:i + 8], y[i:i + 8], edge if edge > last else None)
        last = edge
    segs = core.all_segments
    cols = HISTORY if family == "dynamic" else STATIC
    rng = np.random.default_rng(seed("sri-repr-init", root, family))
    init = random_rep(rng, cols)
    cpu = {}
    t = time.process_time(); learned, trace = train_rep(segs, init); cpu["learn_representation"] = time.process_time() - t
    t = time.process_time(); pooled = pooled_rep(segs, init); cpu["pooled_representation"] = time.process_time() - t
    # unrelated: same procedure on the anonymous life of an unrelated (independent-law) world
    uw = make("independent", root)
    us = list(uw.packet()); ux = np.stack([a for a, _ in us]); uy = np.array([b for _, b in us])
    uc = Keep("Direct")
    for i in range(0, len(uy), 8):
        uc.observe(ux[i:i + 8], uy[i:i + 8])
    unrelated, _ = train_rep(uc.all_segments, init)
    fixed_kind = "dynamic" if family == "dynamic" else "nonlinear"
    fixed = lambda z: design(z, fixed_kind)
    t = time.process_time()
    frames = {"fixed": frame_for(segs, fixed, "fixed"), "random": frame_for(segs, init, "random"),
              "learned": frame_for(segs, learned, "learned"), "unrelated": frame_for(segs, unrelated, "unrelated"),
              "pooled": frame_for(segs, pooled, "pooled")}
    cpu["directions"] = time.process_time() - t
    reps = {"fixed": fixed, "random": init, "learned": learned, "unrelated": unrelated, "pooled": pooled}
    arms = {}
    for name, f in reps.items():
        arms[name + "_full"] = predictor(f)
        arms[name + "_dir"] = predictor(f, frames[name])
        arms[name + "_iso"] = predictor_iso(f, frames[name])
    arms["direct_ev"] = lambda a, b, q: B.scoped(B.direct_cands(), a, b, q, "bma")[0]
    arms["krr"] = lambda a, b, q: krr(a, b, q, cols=cols)
    # scoped learned bank (Phase B machinery on the learned representation, K<=2, with direct fallback)
    Fl = feature_fits(segs, learned)
    lb, _ = B.k_subspaces(Fl, 2, frames["learned"].rank)
    lframes = [Frame("learned", b_, -1, None) for b_ in lb]
    lc = [B.direct_cand("learned", learned, learned.width)] + B.direct_cands() + [B.frame_cand(f, f"L{j}", learned) for j, f in enumerate(lframes)]
    arms["learned_bank"] = lambda a, b, q: B.scoped(lc, a, b, q, "bma")[0]
    rows = []
    for p in NOVEL:
        tr, ty = world.panel(881 + p, p, 16)
        q, tq = world.panel(919 + p, p, 128, True)
        o, to = world.panel(1019 + p, p, 128)
        sq, st = stream_panel(world, p, 128, ("int", p), True)
        so, sto = stream_panel(world, p, 128, ("ord", p))
        sx, sy = stream_panel(world, p, 16, ("fit", p))
        task = {"task": p, "group": world.group(p), "shots": {}}
        for n in SHOTS:
            cell = {}
            for name, fn in arms.items():
                cell[name] = {"intervention": mse(fn(tr[:n], ty[:n], q), tq), "ordinary": mse(fn(tr[:n], ty[:n], o), to)}
                if family == "dynamic":
                    cell[name]["stream_intervention"] = mse(fn(sx[:n], sy[:n], sq), st)
                    cell[name]["stream_ordinary"] = mse(fn(sx[:n], sy[:n], so), sto)
            # removal/restoration: learned features removed (random) for the first 4 shots, then restored exactly
            if n > 4:
                restored = predictor(Rep(learned.W, learned.b, learned.cols), frames["learned"])(tr[:n], ty[:n], q)
                assert np.array_equal(restored, arms["learned_dir"](tr[:n], ty[:n], q))
            task["shots"][n] = cell
        rows.append(task)
    dyn = None
    if family == "dynamic":
        # competing causes: segmentation (oracle boundaries), state distribution (stream panels),
        # representation (dictionary vs learned with history vs evaluator-only true features)
        osegs = oracle.all_segments
        of = frame_for(osegs, fixed, "fixed")
        tf = oracle_feat(world)
        tframe = frame_for(segs, tf, "true")
        dyn = {"inferred_segments": len(segs), "oracle_segments": len(osegs)}
        for p in NOVEL:
            tr, ty = world.panel(881 + p, p, 16); q, tq = world.panel(919 + p, p, 128, True)
            sx, sy = stream_panel(world, p, 16, ("fit", p)); sq, st = stream_panel(world, p, 128, ("int", p), True)
            for lab, (a, b_, qq, tt) in (("v34_panel", (tr, ty, q, tq)), ("stream_panel", (sx, sy, sq, st))):
                d = dyn.setdefault(lab, {})
                for nm, fn in (("direct_dyn", predictor(fixed)), ("dir_inferred", predictor(fixed, frames["fixed"])),
                               ("iso_inferred", predictor_iso(fixed, frames["fixed"])),
                               ("dir_oracle_seg", predictor(fixed, of)), ("iso_oracle_seg", predictor_iso(fixed, of)), ("learned_hist_full", predictor(learned)),
                               ("learned_hist_dir", predictor(learned, frames["learned"])),
                               ("true_feat_full", predictor(tf, lam=.25)), ("true_feat_dir", predictor(tf, tframe))):
                    d.setdefault(nm, []).append(mse(fn(a[:8], b_[:8], qq), tt))
        for lab in ("v34_panel", "stream_panel"):
            dyn[lab] = {k: float(np.mean(v)) for k, v in dyn[lab].items()}
    arrays = {"stream_x": x, "stream_y": y, "learned_W": learned.W, "learned_b": learned.b, "init_W": init.W, "init_b": init.b}
    for k, f in frames.items():
        arrays[f"frame_{k}"] = f.basis
    ck = out / f"{family}__{root}.npz"
    np.savez_compressed(ck, **arrays)
    res = {"family": family, "root": root, "stage": stage, "train_sha": array_hash([x, y]), "segments": len(segs),
           "ranks": {k: f.rank for k, f in frames.items()}, "train_trace": trace, "cpu": cpu,
           "cpu_total": time.process_time() - t_all, "assay": rows, "dynamic_diagnosis": dyn,
           "params": {"fixed": dims(fixed_kind), "random": init.width, "learned": learned.width,
                      "learned_trainable": int(learned.W.size + learned.b.size)},
           "checkpoint": {"file": ck.name, "sha256": sha(ck.read_bytes())}}
    dump(out / f"{family}__{root}.json", res)
    return family, root


if __name__ == "__main__":
    stage, run = sys.argv[1], sys.argv[2]
    fams = sys.argv[3].split(",") if len(sys.argv) > 3 else FAMILIES
    rr = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(roots(stage))
    extra = [STUDY / "contracts/REPRESENTATION_CONTRACT.json"] if (STUDY / "contracts/REPRESENTATION_CONTRACT.json").exists() else []
    out = run_path(run, f"Phase C learned representation ({stage})", ["common_sri.py", "world_sri.py", "bank_sri.py", "repr_sri.py"], extra)
    jobs = [(stage, f, r, out) for r in rr for f in fams]
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        for res in ex.map(job, *zip(*jobs)):
            print(*res, flush=True)
    dump(out / "completion.json", {"jobs": len(jobs), "failed": 0, "elapsed": time.perf_counter() - t})
