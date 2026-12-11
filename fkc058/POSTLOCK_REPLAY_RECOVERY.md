# FKC-058 post-lock independent replay recovery

A managed executor connection restarted while the last independent verifier (54133) was in progress. The other five full verification reports and all six raw acquisitions survived. The specific lost command could not be reattached. Every raw 54133 checkpoint and trace was already sealed and verified byte-for-byte against the owner-private archive, so no acquisition, seed, treatment, source, constructor policy, reported criteria or threshold was rerun or changed.

`recover_replay.py` uses the exact original per-review mathematical verifier, unchanged. It can check the three original arms concurrently and checkpoint each passed proof replay against exact archive, atomic-pair, prior state, tape and preregistration fingerprints. Final assembly calls the frozen full assessor, including the same exposure comparisons, phase semantics and chain-scoring code, substituting only this checked memoization of successful native per-review calls. Every original acquisition identity, queue and proof must pass the same verifier. No unknown or failed computation is cached as successful. Time receipts for this seed are the sum of successful replay blocks plus their final assessor CPU and do not include irrecoverable interrupted CPU.

```bash
export PYTHONHASHSEED=0
# From the exact finalized research checkout, after all native raw pairs are restored.
# Run at most three arms in parallel and wait for all to finish.
python3.13 -B -m fkc058.recover_replay native RAW PACK CACHE
python3.13 -B -m fkc058.recover_replay donor RAW PACK CACHE
python3.13 -B -m fkc058.recover_replay self RAW PACK CACHE
python3.13 -B -m fkc058.recover_replay assemble RAW PACK CACHE OUT_54133_JSON
```

The ordinary unmodified verify command can also replay 54133 from the same frozen evidence without memoization.
