"""Research 006 Stage 0a — shared constants. Frozen with Addendum A2 before any execution."""
import hashlib, io, json, os
import numpy as np

RAW_SHA256 = "0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e"
RAW_BYTES = 1051736820
SOURCE_MANIFEST_SHA256 = "daadbf95f41461db572c0342a0a3fcaa9e4f2827c46430e8b9935d350542a873"
PARTS = [("PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip.part01", 471859200, "a8f1ddf09b64e4ab72df3bdd5f5af65ba02154de017fd638db3206eed8ef4454"),
         ("PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip.part02", 471859200, "7f305cc6d63cad5d3121b6eeacfd4829b7e82edbcf29b91d16f994f98e00835f"),
         ("PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip.part03", 108018420, "09bda62639f34a13411cbdc2f4efb9c326e2835e851b65ca3ec754db1f39bef5")]
ROOTS = tuple(range(276001, 276009))          # observed DEV roots only
FAMILIES = ("W1", "W2")
U = "Rev4_LCEBOF"
K2ONLY = U + "_K2Only"
STEPS = (4, 8, 12, 16, 24)
W_AUC = np.array([2, 4, 4, 6, 4]) / 20        # frozen trapezoid weights
SPLITS = {"All": slice(None), "In-Support": slice(None, None, 2), "OOD": slice(1, None, 2)}
IN_LO, IN_HI = -0.85, 0.85                    # worlds.action, ood=False : U(-.85,.85)
OOD_LO, OOD_HI = 0.85, 1.0                    # worlds.action, ood=True  : sign * U(.85,1)
K_NODES = 32                                  # primary quadrature (Gauss-Legendre); K_CHECK for accuracy check
K_CHECK = 48
BOOT_SEED = 20261127                          # root bootstrap (contract)
BOOT_N = 100_000
FORBIDDEN_IN_SCORE = ("Y", "PF", "signs", "alt", "target", "tar", "fork", "po", "al", "law", "delta", "Delta", "truth", "w2_")


def nodes(kind, K=K_NODES):
    """Gauss-Legendre nodes/weights (weights sum to 1) for the split's own action law nu."""
    x, w = np.polynomial.legendre.leggauss(K if kind == "in" else K // 2)
    if kind == "in":
        a = IN_LO + (x + 1) * (IN_HI - IN_LO) / 2
        return a, w / w.sum()
    half = OOD_LO + (x + 1) * (OOD_HI - OOD_LO) / 2
    a = np.concatenate([-half[::-1], half]); ww = np.concatenate([w[::-1], w])
    return a, ww / ww.sum()


def probe_node_grid(P, K=K_NODES):
    """(P,K) alternate actions and weights: even probes In-Support law, odd probes OOD law."""
    ai, wi = nodes("in", K); ao, wo = nodes("ood", K)
    A = np.stack([ai if p % 2 == 0 else ao for p in range(P)]); Wt = np.stack([wi if p % 2 == 0 else wo for p in range(P)])
    return A, Wt


def sha_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def jdump(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def auc(x):
    """x[..., T] -> AUC with frozen weights."""
    return np.einsum("t,...t->...", W_AUC, x)
