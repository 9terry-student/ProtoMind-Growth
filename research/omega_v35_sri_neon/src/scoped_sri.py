"""Phase B: scoped structure bank in an anonymous operational life versus the single-frame v3.4 Guard.
Usage: python scoped_sri.py <stage> <run_id>"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import sys
import time

from common_sri import CSI, STUDY, array_hash, check_root, dump, roots, run_path, seed, sha
import numpy as np

from core_csi import Core, Frame, flat, mse, reg
from guard_csi import Guard, matched_iso
from world_csi import KINDS, design, dims
from world_sri import make
import bank_sri as B

FAMILIES = ("linear", "nonlinear", "partial", "independent", "null", "multi", "overlap", "drift")
NOVEL = (13, 14, 15, 16, 17)
SHOTS = (4, 8, 16)


class ScopedCore(Core):
    """v3.4 anonymous segmentation and history, with a bank of several structures (or one when
    kmax=1), leave-one-segment-out proposal, orientation-free twin check and the Guard's six-packet
    prospective activation rule. Prediction uses evidence over {Direct, structures}."""

    FRESH = 3

    def __init__(self, kmax=3, mode="bma", source="fits"):
        super().__init__("Recursive")
        self.kmax, self.mode, self.source = kmax, mode, source
        self.attempts = 0
        self.bank = []
        self.pending_bank = None
        self.bank_meta = []
        self.weights_log = []

    def cands(self):
        return B.direct_cands() + [B.frame_cand(f, f"S{j}") for j, f in enumerate(self.bank)]

    def predict(self, query):
        x, y = self.local()
        if not self.bank:
            return self.direct(query)
        return B.scoped(self.cands(), x, y, query, self.mode)[0]

    def context_weights(self):
        x, y = self.local()
        if not self.bank or not len(y):
            return [1.]
        return B.scoped(self.cands(), x, y, x[-1:], self.mode)[2].tolist()

    def try_structure(self):
        if self.pending_bank is not None or len(self.segments) < 5 or self.segment_count - self.last_attempt < 3:
            return
        self.last_attempt = self.segment_count
        tick = time.process_time()
        scores = []
        for k in KINDS:
            for K in range(1, self.kmax + 1):
                for r in (1, 2, 4):
                    s = B.loso_bank_score(self.segments, k, K, r, self.source)
                    if s is None:
                        continue
                    pen = s["gain_direct"] - .0002 * K * r - .00002 * dims(k)
                    scores.append({"kind": k, "K": K, "r": r, "score": pen, "gain_direct": s["gain_direct"],
                                   "gain_orient": s["gain_orient"], "structure_weight": s["structure_weight"]})
        ok = [s for s in scores if s["gain_orient"] > 0 and s["score"] > .0008]
        best = max(ok, key=lambda s: s["score"]) if ok else None
        event = {"event": "proposal", "seen": self.seen, "candidates": len(scores), "admitted": best is not None,
                 "best": best, "top": sorted(scores, key=lambda s: -s["score"])[:3]}
        if best is not None:
            F = np.stack([s[self.source][best["kind"]] for s in self.segments])
            old = self.bank

            def parent(Bf):
                if not old:
                    return None
                ov = [(float(np.trace(Bf.T @ f.basis @ f.basis.T @ Bf)) / Bf.shape[1], f.key) for f in old if f.kind == best["kind"]]
                ov = [o for o in ov if o[0] > .5]
                return max(ov)[1] if ov else None
            frames, labels = B.bank_frames(F, best["kind"], best["K"], best["r"], self.seen, parent)
            if not frames:  # amendment A (mechanical): an empty rebuild is no proposal
                event["admitted"] = False
                event["empty_rebuild"] = True
                self.events.append(event)
                self.cpu["structure"] += time.process_time() - tick
                return
            learned_actions = sorted({float(a) for s in self.segments for a in s["x"][:, 4]})
            self.attempts += 1
            self.pending_bank = (frames, [], labels.tolist(), learned_actions)
            event["frames"] = [f.key for f in frames]
            event["labels"] = labels.tolist()
        self.events.append(event)
        self.cpu["structure"] += time.process_time() - tick

    def fresh_gain(self, frames, seg):
        """Few-shot learning of a segment completed after the proposal (never used to build or select
        the bank): structures-only versus their df-matched isotropic twins, 8 and 16 shots."""
        x, y = seg["x"], seg["y"]
        out = []
        for n in (8, 16):
            if len(y) < n + 16:
                continue
            tx, ty, qx, qy = x[:n], y[:n], x[-16:], y[-16:]
            fc = [B.frame_cand(f, f"S{j}") for j, f in enumerate(frames)]
            ps = B.scoped(fc, tx, ty, qx, self.mode)[0]
            pi = B.scoped(B.iso_cands(fc, tx), tx, ty, qx, self.mode)[0]
            pb = B.scoped(B.direct_cands() + fc, tx, ty, qx, self.mode)[0]
            pd = B.scoped(B.direct_cands(), tx, ty, qx, self.mode)[0]
            out.append((mse(pi, qy) - mse(ps, qy), mse(pd, qy) - mse(pb, qy)))
        return out

    def end_segment(self, point):
        before = self.segment_count
        super().end_segment(point)
        if self.pending_bank is None or self.segment_count == before:
            return
        tick = time.process_time()
        frames, gains, labels, learned = self.pending_bank
        g = self.fresh_gain(frames, self.segments[-1])
        if g:
            gains.append((float(np.mean([a for a, _ in g])), float(np.mean([b for _, b in g]))))
        if len(gains) == self.FRESH:
            orient = [a for a, _ in gains]
            need = self.FRESH - 1 if self.attempts == 1 else self.FRESH
            ok = (sum(a > 0 for a in orient) >= need and float(np.mean(orient)) > .001
                  and float(np.mean([b for _, b in gains])) > 0)
            self.events.append({"event": "commit" if ok else "reject", "seen": self.seen, "fresh_gains": gains[:],
                                "frames": [f.key for f in frames], "K": len(frames), "attempt": self.attempts,
                                "required_positive": need})
            if ok:
                self.bank = frames
                self.archive.extend(frames)
                for f in frames:
                    self.scope.append(tuple(sorted(self.current_support)))
                self.bank_meta.append({"seen": self.seen, "frames": [f.key for f in frames], "kind": frames[0].kind,
                                       "ranks": [f.rank for f in frames], "parents": [f.parent for f in frames],
                                       "segment_labels": labels, "learned_actions": learned,
                                       "validated_actions": sorted({float(a) for s in self.segments[-self.FRESH:] for a in s["x"][:, 4]}),
                                       "experienced_actions": sorted(self.current_support)})
            self.pending_bank = None
        self.cpu["prospective"] += time.process_time() - tick


# ------------------------------------------------------------------ strong comparators fitted on the same inferred segments
def cov_prior(segments, kind, floor=.012, scale=.010):
    Z = np.stack([s["fits"][kind] for s in segments])
    mu = Z.mean(0)
    C = (Z - mu).T @ (Z - mu) / max(1, len(Z) - 1)
    return mu, scale * np.linalg.inv(C + floor * np.eye(len(mu)))


def kmeans(Z, K, iters=30):
    c = Z[np.linspace(0, len(Z) - 1, K).astype(int)].copy()
    lab = np.zeros(len(Z), int)
    for _ in range(iters):
        d = ((Z[:, None, :] - c[None]) ** 2).sum(-1)
        new = d.argmin(1)
        for j in range(K):
            if np.any(new == j):
                c[j] = Z[new == j].mean(0)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


def covmix_cands(segments, kind, K):
    Z = np.stack([s["fits"][kind] for s in segments])
    lab = kmeans(Z, K)
    out = B.direct_cands()
    for j in range(K):
        rows = Z[lab == j]
        if len(rows) < 2:
            continue
        mu = rows.mean(0)
        C = (rows - mu).T @ (rows - mu) / (len(rows) - 1)
        out.append(B.Cand(f"G{j}", kind, .010 * np.linalg.inv(C + .012 * np.eye(len(mu))), mu))
    return out


def mtl_basis(segments, kind, r, n=7):
    raw = [(design(s["x"], kind), s["y"]) for s in segments]
    D = raw[0][0].shape[1]
    fits = np.stack([reg(z, y, .25) for z, y in raw])
    b = np.linalg.svd(fits, full_matrices=False)[2][:r].T
    r = b.shape[1]
    for _ in range(n):
        a = [reg(z @ b, y, .2) for z, y in raw]
        xx = np.concatenate([np.einsum("ni,j->nij", z, f).reshape(len(z), -1) for (z, y), f in zip(raw, a)])
        yy = np.concatenate([y for z, y in raw])
        b = np.linalg.qr(reg(xx, yy, .2).reshape(D, r))[0][:, :r]
    return b


def loso_select(segments, builder, options, nfit=8, ntest=16):
    """Generic leave-one-segment-out choice among comparator options (same protocol as the bank)."""
    best = None
    for opt in options:
        err = []
        for i, s in enumerate(segments):
            rest = segments[:i] + segments[i + 1:]
            pred = builder(rest, opt)
            x, y = s["x"], s["y"]
            err.append(mse(pred(x[:nfit], y[:nfit], x[-ntest:]), y[-ntest:]))
        e = float(np.mean(err))
        if best is None or e < best[0]:
            best = (e, opt)
    return best[1]


def cov_builder(segs, kind):
    mu, P = cov_prior(segs, kind)
    c = B.Cand("cov", kind, P, mu)
    return lambda x, y, q: c.Z(q) @ B.fit(c, c.Z(x), y)


def covmix_builder(segs, opt):
    kind, K = opt
    cands = covmix_cands(segs, kind, K)
    return lambda x, y, q: B.scoped(cands, x, y, q, "bma")[0]


def mtl_builder(segs, opt):
    kind, r = opt
    b = mtl_basis(segs, kind, r, n=4)
    return lambda x, y, q: design(q, kind) @ b @ reg(design(x, kind) @ b, y, .2)


def direct_ev(x, y, q):
    return B.scoped(B.direct_cands(), x, y, q, "bma")[0]


def random_bank(frames, rng):
    out = []
    for f in frames:
        b = np.linalg.qr(rng.normal(size=(len(f.basis), f.rank)))[0]
        out.append(Frame(f.kind, b, -1, None))
    return out


def assay(world, cores, segments):
    """Fixed-shot novel-task learning (tasks 13-17 never appear in the life). Evaluator-only panels."""
    rng = np.random.default_rng(seed("sri-assay-random", world.root, world.family))
    t0 = time.process_time()
    if len(segments) < 3:  # too few inferred segments: comparators fall back to evidence-chosen direct learning
        cov = mix = mt = lambda x, y, q: direct_ev(x, y, q)
        cov_k = mix_o = mtl_o = None
    else:
        cov_k = loso_select(segments, cov_builder, KINDS)
        mix_o = loso_select(segments, covmix_builder, [(k, K) for k in KINDS for K in (2, 3)])
        mtl_o = loso_select(segments, mtl_builder, [(k, r) for k in KINDS for r in (1, 2, 4)])
        cov = cov_builder(segments, cov_k)
        mix = covmix_builder(segments, mix_o)
        mt = mtl_builder(segments, mtl_o)
    comp_cpu = time.process_time() - t0
    S1, SK = cores["SRI1"], cores["SRIK"]
    g, rcore = cores["Guard"], cores["Recursive"]

    def bank_pred(bank, kind_direct, mode, x, y, q, direct=True):
        if not bank:
            return direct_ev(x, y, q), [1.]
        c = (B.direct_cands() if direct else []) + [B.frame_cand(f, f"S{j}") for j, f in enumerate(bank)]
        p, _, w = B.scoped(c, x, y, q, mode)
        return p, w.tolist()

    rb = random_bank(SK.bank, rng)
    rows = []
    for p in NOVEL:
        tr, ty = world.panel(881 + p, p, 16)
        q, t = world.panel(919 + p, p, 128, True)
        o, to = world.panel(1019 + p, p, 128)
        task = {"task": p, "group": world.group(p), "shots": {}}
        for n in SHOTS:
            x, y = tr[:n], ty[:n]
            preds, weights = {}, {}

            def put(name, fn):
                a = fn(q)
                b = fn(o)
                preds[name] = (mse(a, t), mse(b, to))
            put("Direct_ev", lambda Q: direct_ev(x, y, Q))
            for k in KINDS:
                put("Direct_" + k, lambda Q, k=k: flat(x, y, Q, k))
            for name, c in (("Guard", g), ("Recursive", rcore)):
                f = c.live
                put(name, (lambda Q, f=f: direct_ev(x, y, Q)) if f is None else (lambda Q, f=f: f.predict(x, y, Q)))
                if f is not None:
                    put(name + "_iso", lambda Q, f=f: matched_iso(f, x, y, Q))
            put("CovFull", lambda Q: cov(x, y, Q))
            put("CovMix", lambda Q: mix(x, y, Q))
            put("MTL", lambda Q: mt(x, y, Q))
            kd = SK.bank[0].kind if SK.bank else "nonlinear"
            for mode in ("bma", "hard", "loo"):
                put("SRIK_" + mode, lambda Q, mode=mode: bank_pred(SK.bank, kd, mode, x, y, Q)[0])
            weights["SRIK_bma"] = bank_pred(SK.bank, kd, "bma", x, y, q)[1]
            put("SRIK_nodirect", lambda Q: bank_pred(SK.bank, kd, "bma", x, y, Q, direct=bool(not SK.bank))[0])
            put("SRIK_iso", lambda Q: (direct_ev(x, y, Q) if not SK.bank else
                B.scoped(B.iso_cands(B.direct_cands() + [B.frame_cand(f) for f in SK.bank], x), x, y, Q, "bma")[0]))
            put("RandomBank", lambda Q: bank_pred(rb, kd, "bma", x, y, Q)[0])
            k1 = S1.bank[0].kind if S1.bank else "nonlinear"
            put("SRI1", lambda Q: bank_pred(S1.bank, k1, "bma", x, y, Q)[0])
            if SK.bank:  # evaluator-only hindsight upper bound for selection
                cands = B.direct_cands() + [B.frame_cand(f) for f in SK.bank]
                best = min((mse(c.Z(q) @ B.fit(c, c.Z(x), y), t), j) for j, c in enumerate(cands))
                preds["OracleSelect"] = (best[0], None)
                weights["oracle_choice"] = best[1]
            task["shots"][n] = {"mse": preds, "weights": weights}
        rows.append(task)
    return rows, {"cov_kind": cov_k, "covmix": mix_o, "mtl": mtl_o, "comparator_selection_cpu": comp_cpu}


def job(stage, family, root, out):
    check_root(stage, root)
    world = make(family, root)
    stream = list(world.packet())
    x = np.stack([a for a, _ in stream]); y = np.array([b for _, b in stream])
    cores = {"Guard": Guard(), "Recursive": Core("Recursive"), "CovReplay": Core("CovReplay"), "Direct": Core("Direct"),
             "SRI1": ScopedCore(kmax=1), "SRIK": ScopedCore(kmax=3)}
    held = {k: [] for k in cores}
    ctx = []
    for i in range(0, len(y), 8):
        if i % 32 == 0:
            k = world.schedule[sum(i >= b for b in world.edges[1:])][1]
            q, tq = world.panel(1600 + i, k, 64, True)
            u, tu = world.panel(2600 + i, k, 64)
            for name, c in cores.items():
                held[name].append({"seen": i, "mse": mse(c.predict(q), tq), "ordinary": mse(c.predict(u), tu)})
            ctx.append({"seen": i, "regime": int(k), "group": world.group(k), "weights": cores["SRIK"].context_weights()})
        for c in cores.values():
            c.observe(x[i:i + 8], y[i:i + 8])
    segs = cores["SRIK"].segments
    assert all(np.array_equal(s["x"], t["x"]) for s, t in zip(segs, cores["Guard"].segments))
    rows, comp = assay(world, cores, segs)
    arrays = {"stream_x": x, "stream_y": y}
    arms = {}
    for name, c in cores.items():
        frames = list(c.archive)
        for j, f in enumerate(frames):
            arrays[f"{name}/frame{j}/basis"] = f.basis
        arms[name] = {"held": held[name], "events": [e for e in c.events if e["event"] != "boundary"],
                      "boundaries": len(c.boundaries), "frames": [{"key": f.key, "kind": f.kind, "rank": f.rank, "parent": f.parent}
                                                                 for f in frames],
                      "cpu": dict(c.cpu), "bytes": c.peak_bytes,
                      "bank_meta": getattr(c, "bank_meta", None),
                      "final": None if not getattr(c, "bank", None) else [f.key for f in c.bank]}
    ck = out / f"{family}__{root}.npz"
    np.savez_compressed(ck, **arrays)
    result = {"family": family, "root": root, "stage": stage, "train_sha": array_hash([x, y]), "observations": len(y),
              "arms": arms, "context": ctx, "assay": rows, "comparators": comp,
              "checkpoint": {"file": ck.name, "sha256": sha(ck.read_bytes())}}
    dump(out / f"{family}__{root}.json", result)
    return family, root


if __name__ == "__main__":
    stage, run = sys.argv[1], sys.argv[2]
    fams = sys.argv[3].split(",") if len(sys.argv) > 3 else FAMILIES
    extra = [STUDY / "contracts/SCOPED_CONTRACT.json"] if (STUDY / "contracts/SCOPED_CONTRACT.json").exists() else []
    out = run_path(run, f"Phase B scoped structure bank ({stage})", ["common_sri.py", "world_sri.py", "bank_sri.py", "scoped_sri.py"],
                   [CSI / "src/guard_csi.py", *extra])
    rr = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(roots(stage))
    jobs = [(stage, f, r, out) for r in rr for f in fams]
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        for res in ex.map(job, *zip(*jobs)):
            print(*res, flush=True)
    dump(out / "completion.json", {"jobs": len(jobs), "failed": 0, "elapsed": time.perf_counter() - t})
