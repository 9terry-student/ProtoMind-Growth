"""verbatim copy of R012 exp_k.twin_library (RANDOM_CONTROL / CORRUPTED_CONTROL twins), so R013 controls follow R012."""
import numpy as np


def twin_library(lib, rng, mode):
    """RANDOM_CONTROL (reach-matched twins) or CORRUPTED_CONTROL copies of a library (experimenter intervention)."""
    L2 = lib.carried(1.0)
    dl = [max(Mm["b"]) for Mm in L2.mods.values() if Mm["kind"] == "lti" and Mm["b"] and Mm["level"] != "approx"]
    reach = max(dl + [2])
    for k, Mm in L2.mods.items():
        Mm["provenance"] = "RANDOM_CONTROL" if mode == "rand" else "CORRUPTED_CONTROL"
        if Mm["kind"] == "sel":
            po, pn, w = Mm["sel"]
            if mode == "rand":
                from rkl1.expr1 import SEL_COLS
                opts = [c for c in SEL_COLS if c[2] == w and (abs(c[0] - po) + abs(c[1] - pn)) > 1e-6]; c = opts[int(rng.integers(len(opts)))]
                Mm["sel"] = (float(c[0]), float(c[1]), int(w))
            else:
                Mm["sel"] = (0.9 if po > 0.5 else 0.1, pn, w)
            continue
        if Mm["kind"] == "lats":                       # selective latent: random mixture over the same SEL columns
            Mm["W"] = rng.permutation(Mm["W"]) if mode == "rand" else Mm["W"] * (1 + 0.25 * rng.choice([-1, 1], size=len(Mm["W"])))
            continue
        if Mm["level"] == "approx":
            taps = np.array([Mm["b"].get(i, 0.0) for i in range(lib.L)])
            sh = int(rng.integers(3, max(reach, 4) + 1)) if mode == "rand" else int(rng.choice([-2, 2]))
            taps = np.roll(taps, sh); Mm["b"] = {i: float(v) for i, v in enumerate(taps) if v != 0}
            continue
        if len(Mm["b"]) == 1 and not Mm["a"]:
            d = min(Mm["b"]); c = Mm["b"][d]
            if mode == "rand":
                d2 = int(rng.choice([x for x in range(1, reach + 1) if x != d]))
            else:
                d2 = max(1, d + int(rng.choice([-2, 2])))
            Mm["b"] = {d2: c}; continue
        a = list(Mm["a"])
        if len(a) == 1:
            p = a[0]
            a = [float(rng.uniform(0.5, 0.95))] if mode == "rand" else [float(np.clip(p + rng.choice([-0.08, 0.08]), 0.05, 0.97))]
            while mode == "rand" and abs(a[0] - p) < 0.1:
                a = [float(rng.uniform(0.5, 0.95))]
        elif len(a) == 2:
            r = np.sqrt(max(-a[1], 1e-6)); th = np.arccos(np.clip(a[0] / (2 * r), -1, 1))
            th2 = float(rng.uniform(0.2, 1.2)) if mode == "rand" else th * (1 + rng.choice([-0.25, 0.25]))
            while mode == "rand" and abs(th2 - th) < 0.15:
                th2 = float(rng.uniform(0.2, 1.2))
            a = [2 * r * np.cos(th2), -r * r]
        if mode == "rand":
            Mm["b"] = {int(rng.integers(0, max(reach - len(Mm["b"]), 1))) + i: v for i, v in enumerate(Mm["b"].values())}
        Mm["a"] = tuple(float(x) for x in a)
    return L2
