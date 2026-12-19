"""F1-C: archived Stage3 v2 VF test only, no model or vector bank."""
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "../exp2_training_free_latent/results_raw/stage3_v1_v2_97b0c62.zip"
PREFIX = "stage3_v2/results/stage3_confirm/VF__test."
HASHES = {
    "diag.npz": "698b2b560eb54219df11ba259fed14ca4bdbfb2a216fc483e00d53701f4dbd1f",
    "summary.json": "6eb5e61f572577d3dc256fcfe08d1c2f3720c4b85735fb1066fbf48917c2da00",
}


def load():
    with zipfile.ZipFile(ROOT / ARCHIVE) as z:
        raw = {k: z.read(PREFIX + k) for k in HASHES}
    if {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()} != HASHES:
        raise ValueError("VF source member hash mismatch")
    s = json.loads(raw["summary.json"])
    assert (s["id"], s["split"], s["n"], s["batch_size"]) == ("VF", "test", 1000, 64)
    assert s["cond"]["policy"] == dict(type="inject", source=8, layer=8, scale="raw")
    cross = s["cross_by_step"]
    assert len(cross) == 64 and all(-1 <= b["pair_cos"] <= 1 and
                                   1 <= b["eff_rank"] <= 63 and b["total_var"] >= 0 for b in cross)
    with np.load(io.BytesIO(raw["diag.npz"]), allow_pickle=False) as d:
        a = dict(d)
    assert all(v.shape == (64, 1000) and v.dtype == np.float32 for v in a.values())
    assert (a["active"] == 1).all() and (a["discrete"] == 0).all()
    assert np.isfinite(a["e_norm"]).all() and (a["e_norm"] > 0).all()
    c = a["cos_prev"]
    assert np.isnan(c[0]).all() and (np.abs(c[1:]) <= 1).all()
    ids = a["nn_id"]
    assert np.isfinite(ids).all() and (ids == ids.astype(int)).all()
    return cross, a["e_norm"].astype(float), c.astype(float), ids


def update(a, b, c):
    radial = np.abs(a - b)

    def distance(cos):
        return np.sqrt(radial**2 + 2 * a * b * (1 - cos))

    delta = distance(c)
    eps = float(np.finfo(np.float32).eps)
    assert (delta >= radial).all() and (delta <= a + b).all()
    return dict(cos_prev_mean=c.mean(), cos_prev_max=c.max(),
                mean=delta.mean(), median=np.median(delta), rms=np.sqrt(np.mean(delta**2)),
                mean_relative_to_previous=np.mean(delta / a), mean_abs_norm_change=radial.mean(),
                mean_cos_plus_eps=distance(np.minimum(1, c + eps)).mean(),
                mean_cos_minus_eps=distance(c - eps).mean())


def main():
    start, cpu = time.perf_counter(), time.process_time()
    cross, norms, cos, ids = load()
    steps = []
    for t, b in enumerate(cross):
        _, counts = np.unique(ids[:t + 1].T, axis=0, return_counts=True)
        specific = b["total_var"] / np.mean(norms[t]**2)
        assert 0 <= specific <= 1 and counts.sum() == 1000
        steps.append(dict(
            step=t + 1, e_norm_mean=norms[t].mean(), centered_eff_rank=b["eff_rank"],
            pair_cos_before=b["pair_cos"], centered_energy_fraction=specific,
            raw_top1_energy_lower_bound=1 - specific,
            centered_top1_energy_lower_bound=1 / b["eff_rank"],
            update=None if not t else update(norms[t-1], norms[t], cos[t]),
            distinct_nearest_ids=int(np.unique(ids[t]).size),
            distinct_nearest_prefixes=len(counts), singleton_rows=int((counts == 1).sum()),
            largest_prefix_group=int(counts.max()),
        ))
    result = dict(
        source=dict(archive=ARCHIVE, member_prefix=PREFIX, sha256=HASHES,
                    shape=[64, 1000], dtype="float32", all_active=True, layer=8),
        scope="One-based injected states. Recorder (run.py:34-74,259-282) kept bank in memory only.",
        recorded="Centered rank exp(H(s/sum(s))) and pre-removal off-diagonal cosine: "
                 "row-count weighted batch means (15x64 + 40), not global or pair-count weighted.",
        energy="Batch-centered sum of squares / raw sum of squares (pooled across batches). "
               "Complement is batch-mean energy, a lower bound on pooled raw top singular "
               "energy fraction (sum of per-batch s1^2 / total energy) by rank-one projection.",
        centered_bound="Row-weighted mean of per-batch centered s1^2/sum(s^2) >= 1/mean(rank) "
                       "since max(q)^2/sum(q^2) >= sum(q^2) >= exp(-H(q)), then Jensen. "
                       "Both bounds use recorded precision; neither measures the spectrum.",
        unmeasured=["global centered effective rank", "unit-row normalized effective rank",
                    "exact top singular energy", "cross-item cosine after common direction removal",
                    "state-space item decoding or semantic distinguishability"],
        update_method="Approximate L2 between consecutive injected states, not layer output minus input. "
                      "Float64 sqrt((a-b)^2+2ab(1-cos_prev)) per row, then aggregate; no predecessor at 1. "
                      "Cosine +/- float32 eps (2^-23, capped at 1) is sensitivity only, not an error "
                      "bound on upstream float32 reductions. Unperturbed cosine never clipped.",
        proxy="Exact counts of recorded nearest embedding IDs and cumulative ID sequences across "
              "1000 rows; collisions need not imply equal states. Prefix uniqueness cannot decrease.",
        numpy=np.__version__, steps=steps,
    )
    (ROOT / "analysis/f1c.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    print(f"Read through write: wall={time.perf_counter()-start:.4f}s CPU={time.process_time()-cpu:.4f}s")


if __name__ == "__main__":
    main()
