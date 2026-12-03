import collections, hashlib, importlib.util, json, math, pathlib, statistics
import numpy as np

P = pathlib.Path(r"C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo\mixdog_phase1_single_tool_004\experiments\kill_probes")
spec = importlib.util.spec_from_file_location("bwd", P / "blind_tool_worlds_d.py")
bwd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bwd)
g = np.linspace(0.0, 1.0, 31)
EVAL = np.column_stack([np.repeat(g, 31), np.tile(g, 31)])
G, B, L, D, I = "G-GEN@48", "G@16", "L-REC", "CTRL-DIFF", "CTRL-IND"


def seed(i):
    return int.from_bytes(hashlib.sha256(b"P1ST004-D-lifetime|" + str(i).encode()).digest()[:8], "big") >> 1


def life(i):
    return bwd.make_lifetime(seed(i))


def resid(target, preds):
    A = np.column_stack([np.ones(len(target))] + preds)
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    return float(np.sqrt(np.mean((A @ coef - target) ** 2)) / np.std(target))


def lg(e, z):
    return math.log2(min(2.0, max(1e-3, e / z)))


tuples = collections.defaultdict(list)
null_tuples = []
for fname, base in (("kill_rec_main_2406000_raw.json", 2406000), ("kill_rec_main_raw.json", 2407000)):
    x = json.loads((P / fname).read_bytes())
    st, nu = x["records"][:24], x["records"][24:]
    fam_ok = std_ok0 = std_ok1 = ntask = 0
    span = collections.defaultdict(list)
    span_diff = collections.defaultdict(list)
    span_ind = collections.defaultdict(list)
    for j, r in enumerate(st):
        lf = life(base + j)
        fam_ok += lf["family"] == r["family"]
        assert life(r["diff"][0])["family"] == r["diff"][1] and life(r["same"][0])["family"] == r["same"][1]
        assert [life(base + 408 + 6 * j + i)["family"] for i in range(6)] == r["ind_families"]
        vals = [np.asarray(f(EVAL), dtype=np.float64) for f in lf["ops"]]
        prep = vals[:6]
        dprep = [np.asarray(f(EVAL)) for f in life(r["diff"][0])["ops"][:6]]
        iprep = [np.asarray(life(base + 408 + 6 * j + i)["ops"][0](EVAL)) for i in range(6)]
        for t, v in zip(r["tasks"], vals[6:]):
            ntask += 1
            std_ok0 += abs(np.std(v) - t["std"]) <= 1e-12 * max(1.0, t["std"])
            std_ok1 += abs(np.std(v, ddof=1) - t["std"]) <= 1e-12 * max(1.0, t["std"])
            span[r["family"]].append(resid(v, prep))
            span_diff[r["family"]].append(resid(v, dprep))
            span_ind[r["family"]].append(resid(v, iprep))
        per = lambda a, b: [lg(t["err"][b], t["std"]) - lg(t["err"][a], t["std"]) for t in r["tasks"]]
        ni = per(L, G)
        tuples[r["family"]].append((sum(ni) / 16, sum(per(B, G)) / 16, sum(per(L, D)) / 16, sum(per(L, I)) / 16,
                                    sum(d <= -2 for d in ni)))
    for m, r in enumerate(nu):
        ids = [base + 552 + 22 * m + i for i in range(22)]
        assert [life(i)["family"] for i in ids] == r["source_families"]
        nh = [lg(t["err"][B], t["std"]) - lg(t["err"][L], t["std"]) for t in r["tasks"]]
        null_tuples.append((sum(nh) / 16, sum(d <= -0.5 for d in nh)))
    print(fname, "family match", fam_ok, "/24; std match ddof0", std_ok0, "ddof1", std_ok1, "/", ntask,
          "; donor/IND/NULL families match")
    for fam in sorted(span):
        for lab, dd in (("own-prep", span), ("diff-prep", span_diff), ("ind-prep", span_ind)):
            v = np.array(dd[fam])
            print(f"  span {lab:9s} {fam:11s} n={len(v):3d} med={np.median(v):.2e} max={v.max():.2e} frac<1e-3={np.mean(v < 1e-3):.2f}")

rng = np.random.default_rng(20261203)
fams = sorted(tuples)


def kq(n):
    return max(k for k in range(1, n // 2 + 1) if 2 * sum(math.comb(n, j) for j in range(k)) / 2 ** n <= 0.05)


def ci(v):
    v = sorted(v)
    k = kq(len(v))
    return statistics.median(v), v[k - 1], v[len(v) - k]


def verdict():
    rows = [tuples[fams[rng.integers(4)]] for _ in range(24)]
    rows = [rr[rng.integers(len(rr))] for rr in rows]
    nrows = [null_tuples[rng.integers(len(null_tuples))] for _ in range(16)]
    ni, tr, dd, ii = (ci([r[c] for r in rows]) for c in range(4))
    nh = ci([r[0] for r in nrows])
    hs, hn = sum(r[4] for r in rows), sum(r[1] for r in nrows)
    if tr[1] > -0.5:
        return "NOT_IDENTIFIED"
    if ni[1] > -0.5 and tr[2] < -0.5 and dd[0] >= 0.5 and dd[1] > 0 and ii[0] >= 0.5 and ii[1] > 0 and nh[0] >= -0.1 and nh[1] >= -0.25 and hs <= 57 and hn <= 38:
        return "PASS"
    if ni[2] < -0.5 or dd[2] <= 0.1 or ii[2] <= 0.1 or nh[2] <= -0.25:
        return "KILL"
    return "INCONCLUSIVE"


N = 20000
c = collections.Counter(verdict() for _ in range(N))
p = c["PASS"] / N
print("family-resampled verdict distribution per run (pooled observed lifetimes by family, uniform family draw):",
      {k: round(v / N, 3) for k, v in c.items()})
print("two-stage procedure P(PASS) ~", round(p + c["INCONCLUSIVE"] / N * p, 3))
print("observed lifetimes per family", {f: len(v) for f, v in tuples.items()}, "null", len(null_tuples))
