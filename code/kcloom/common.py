"""Shared utilities for R005 (run dirs, RUN_META, JSON, statistics).
Provenance: EXTERNAL_RESEARCH_AGENT (NOUS-JEPA-FOUNDATION-005)."""
import datetime, hashlib, json, os, platform, secrets, sys, time
import numpy as np

CODE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS_ROOT = os.environ.get("R005_RUNS", os.path.abspath(os.path.join(CODE_ROOT, "..", "runs_r005")))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _conv(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    try:
        import torch
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().numpy().tolist()
    except Exception:
        pass
    raise TypeError(type(o))


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_conv)
    os.replace(tmp, path)


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def code_hash():
    """Hash of every .py file of the R005 package + inherited R003/R004 modules it imports."""
    h = hashlib.sha256()
    for sub in ("kcloom", "loom0", "nous_h"):
        d = os.path.join(CODE_ROOT, sub)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py"):
                h.update(fn.encode()); h.update(open(os.path.join(d, fn), "rb").read())
    return h.hexdigest()


_HASH_AT_IMPORT = None


def run_meta(extra=None):
    import torch
    m = dict(utc=utc(), code_sha256=code_hash(), code_sha256_at_import=_HASH_AT_IMPORT, python=sys.version.split()[0], numpy=np.__version__,
             torch=torch.__version__, platform=platform.platform(), machine=platform.machine(),
             threads=dict(torch=torch.get_num_threads(), omp=os.environ.get("OMP_NUM_THREADS")))
    if extra:
        m.update(extra)
    return m


def new_run_dir(tag):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rid = f"{tag}__{stamp}__{secrets.token_hex(3)}"
    p = os.path.join(RUNS_ROOT, rid)
    os.makedirs(p, exist_ok=False)
    return rid, p


class CPU:
    def __init__(self):
        self.t = 0.0

    def __enter__(self):
        self._t0 = time.process_time(); return self

    def __exit__(self, *a):
        self.t += time.process_time() - self._t0


def paired_log_ratio(x, c):
    """Per-unit log(x/c) summary: mean, t95 CI, geometric ratio, wins."""
    x, c = np.asarray(x, float), np.asarray(c, float)
    ok = np.isfinite(x) & np.isfinite(c) & (x > 0) & (c > 0)
    d = np.log(x[ok] / c[ok])
    n = len(d)
    if n == 0:
        return dict(n=0)
    from scipy import stats
    m = d.mean(); s = d.std(ddof=1) if n > 1 else np.inf
    t = stats.t.ppf(0.975, max(n - 1, 1))
    lo, hi = m - t * s / np.sqrt(n), m + t * s / np.sqrt(n)
    r = dict(n=int(n), ratio=float(np.exp(m)), lo=float(np.exp(lo)), hi=float(np.exp(hi)),
             wins=int((d < 0).sum()))
    r["verdict"] = verdict(r)
    return r


def verdict(r):
    if r.get("n", 0) < 2:
        return "UNRESOLVED"
    if r["ratio"] <= 0.8 and r["hi"] < 1:
        return "SUPPORT"
    if r["lo"] > 1:
        return "INFERIOR"
    if r["hi"] < 1:
        return "SUPERIOR_SMALL"   # better, but effect < 20%
    if r["hi"] < 1.10:
        return "NONINFERIOR"
    return "UNRESOLVED"


def gmean(x):
    x = np.asarray(x, float); x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


_HASH_AT_IMPORT = code_hash()
