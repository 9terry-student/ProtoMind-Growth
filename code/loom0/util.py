"""Shared utilities: run directories that are never overwritten, JSON dumps, hashing, timing.
Provenance: EXTERNAL_RESEARCH_AGENT (NOUS-JEPA-FOUNDATION-003)."""
import hashlib, json, os, time, datetime, secrets
import numpy as np

RUNS_ROOT = os.environ.get("LOOM0_RUNS", os.path.join(os.path.dirname(__file__), "..", "..", "runs"))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_dir(tag):
    """Every execution gets its own run id; existing directories are never reused (exist_ok=False)."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rid = f"{tag}__{stamp}__{secrets.token_hex(3)}"
    path = os.path.abspath(os.path.join(RUNS_ROOT, rid))
    os.makedirs(path, exist_ok=False)
    return rid, path


def _conv(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_conv)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CPU:
    """Measured process CPU seconds (not an estimate)."""
    def __init__(self):
        self.t = 0.0
    def __enter__(self):
        self._t0 = time.process_time(); return self
    def __exit__(self, *a):
        self.t += time.process_time() - self._t0


def boot_ci(x, n_boot=4000, seed=0, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bs, alpha / 2)), hi=float(np.quantile(bs, 1 - alpha / 2)), n=int(len(x)))
