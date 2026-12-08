# FKC-038 Execution State & Cost Ledger

* **Phase:** FKC-038 — Endogenous Knowledge Development (`protomind_core` v1.2.0)
* **Status:** **COMPLETE** (final commit, push, Drive mirror, and API checksum upload recorded immediately after writing docs)
* **Branch:** `research/protomind-fkc-038-endogenous-knowledge`
* **Compute mode:** `CPU_ONLY_ZERO_GRADIENT` (zero GPU usage, zero gradient updates)
* **Python / OS:** Python `3.13.2` on `Windows-11-10.0.26300-SP0`

## Commit Lineage

| Milestone | Commit SHA | Notes |
|---|---|---|
| Parent FKC-036 final | `a6c08666b40d57b974149c9fc6357300bc20cb90` | Frozen & preserved (`run.zip` SHA-256 `e4c76e6b…a54d`) |
| Parent FKC-037 final | `16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78` | Frozen & preserved (`run.zip` SHA-256 `aef5fcd4…ae2c`) |
| FKC-038 prospective registration | `0bcc14b071cefc05edacc0dac7366e0d9de3dc37` | Locked `E1..E4*.json` + `REGISTRATION_SHA256SUMS` + `AGENTS.md` + `.gitattributes` |
| FKC-038 frozen code | `b41fd4da44f59702ff5630636f0c367e3087b98b` | `protomind_core` v1.2.0 + `fkc038/{__init__,run,verify}.py` (7 files, `+3,450 / -111`) |
| FKC-038 final preservation | *(head commit adding results + docs)* | `fkc038/results/*` + 4 official markdown records |

## Stage Status & Measured Wall-Clock Ledger

| Stage | Status | Wall Time | Outcome / Notes |
|---|---|---:|---|
| Excluded pilots (`seed 38003`, `pilot_*.py`) | COMPLETED (1 cancelled) | ~180 s | Informed E2–E4 design; `NO_REUSE_H17` stalled `>115 s` and was cancelled (`exit 137`), leading to `NO_REUSE_H21` (`24.88 s/seed`). Seed `38003` strictly excluded. |
| Prospective registration lock (`0bcc14b`) | COMPLETED | — | 4 study JSONs + `REGISTRATION_SHA256SUMS` locked prior to code edits |
| Smoke test 1 (`--scale 0.05 --replay`) | FAILED (exit 1) | 123 s | Caught `m7` `arity3_inner2` naive `_bracket_abs` blowup & E4b `run_external_solver` return key mismatch (`discovered_keys` → `all_keys`/`newly_composed_keys`, `unique_eval_calls` → `unique_evals`) |
| Smoke test 2 (`--scale 0.05 --replay`) | FAILED (exit 1) | 112 s | Fixed `m7` (`0/14` fail) & E4b keys; `e1`/`e2` byte-exact; caught `e3.json` `ckpt_kb` clock-field length jitter at P8/P16/P24 |
| Spot checks (`check_v12_spot.py`, CLI) | COMPLETED | 3.7 s | Head-index vs linear-scan: `3,000/3,000` exact (`0` mismatches, `sk_allocs = 0`); CLI `--law-source endogenous` OK (`1.52 s`) |
| Smoke test 3 (`--scale 0.05 --replay`) | **COMPLETED (exit 0)** | 132 s | **`e1.json..e4.json` clock-stripped byte-identical**; `H1a 10/10`, `H1b 11/11` |
| Smoke verify (`fkc038.verify --allow-scaled`) | **COMPLETED (exit 0)** | 7.90 s | **`PASS (0 errors)`** (`3,811` DAG nodes, `492` universal laws, `3/3` parity) |
| **Official confirmatory run (`--scale 1.0`)** | **COMPLETED (exit 0)** | **1,221.11 s** | `dirty=False`, `head=b41fd4d`; `E1 12.42 s`, `E2 82.46 s`, `E3 973.13 s`, `E4 151.63 s`; **`7 SUPPORTED / 3 NOT_SUPPORTED`** |
| **Strict `fkc038.verify` (`scale = 1.0`)** | **COMPLETED (exit 0)** | **68.97 s** | **`PASS (0 errors)`** (`9,742` DAG nodes, `8,642` laws, `4,713` traces, `1,120` ground-sub replays, `3/3` parity) |
| Prior-phase regressions (`run_regressions_038.py`) | COMPLETED | ~110 s | `fkc037@16fb0ac` `PASS` (`26.62 s`); `fkc036@a6c0866` `PASS` (`~30 s`); `fkc034..028` 7/7 `PASS`; `pytest fkc002` `18 passed`; live `fkc037` expected v1.2.0 hash/battery diff; `fkc035` pre-existing `E3c=2` |
| Independent blind review (`fkc038-blind-review`) | **COMPLETED** | ~25 min | **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 0 MAJ / 3 MIN / 9 DISC`), `10/10` verdicts match |

## Confirmatory Allocation & Verifier-Op Accounting

* **E2:** `2 arms × 7 seeds × ~1.2M exec_allocs` ≈ `16.8M` exec allocs + batch `discover_laws` (`P8 + P16`) ≈ `1.11M` `theory_allocs` + endogenous verifier ≈ `7.6M` `db_ops` (`sk_eval_allocs = 0`).
* **E3:** `5 arms × 7 seeds × ~2.4M exec_allocs` (`84.0M`) + `3` uninterrupted parity reruns (`7.2M`) ≈ `91.2M` exec allocs + P8/P16/P24/P32 endogenous verifier trajectory snapshots ≈ `25.2M` `db_ops` (`sk_eval_allocs = 0`).
* **E4a:** `3 arms × 7 seeds × ~1.2M total_allocs` ≈ `25.2M` total allocs (incl. ~`0.57M` `BATCH` `theory_allocs`; `ENDO` `theory_allocs = 0`, ~`2.88M` `endo_verifier_db_ops`).
* **E4b:** `6 conditions × 7 seeds × ~200k exec_allocs` ≈ `8.4M` exec allocs.
* **Total confirmatory SK engine allocations:** ~`142.7M` (CPU-only, zero GPU, zero gradients).

## Authoritative File SHA-256 Registry

* `fkc038/registry/E1_VERIFIER_V1_2_AND_REAUDIT.json`: `15a80cbfae4bf81753c3ace78e0522576f6eff764b5d0a6e9b5d523199502364`
* `fkc038/registry/E2_ENDOGENOUS_COLLISION_KNOWLEDGE.json`: `b82c216718b5751fdd14f49efb39c1a7d97d761960598387a83ec86b6def0e29`
* `fkc038/registry/E3_EXTENDED_32P_SATURATION.json`: `c147366e34981cc0acaa3f755fa682cc5f920c34b12b05b29bdcc091e74c167d`
* `fkc038/registry/E4_ONLINE_ENDOGENOUS_AND_TRANSFER.json`: `6599abedd2b13742c416f2013947b462ba731b7d92361e587e1fe658f09bed56`
* `protomind_core/__init__.py`: `a0250f85addd25f020dd73c6cfba160a7d1a712a0c4c5049210cb8b2f243e071`
* `protomind_core/__main__.py`: `02557b0d5f5c4504eff78b48fcce1551500259cf93513d82ec03c5a6aa1e4595`
* `protomind_core/sk_engine.py`: `4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0`
* `protomind_core/verifier.py`: `b6342872f2545d9bc8c6040e2c04e4b655d8c461afb526d670401521c2b6d150`
* `protomind_core/core.py`: `7331bc9a05920114a696a31a13db44ca73d4ab435805c2cc284189f5f9ae50c6`
* `fkc038/__init__.py`: `c3dc955710862dc1b1da5464a6ae0e01fb03ec2fc10c8d01c7d8da5f515f5ad7`
* `fkc038/run.py`: `8758c724c50fead65bb00801abfe14db39f6bd2ca3bea6e51e9401b4b0e714e9`
* `fkc038/verify.py`: `8246d3386a9456782567b0c28c292f67ef94c8966b36136ef270b4753d406c8f`
* `fkc038/results/run.zip` (`7,069,597 B`): `980e58bf43f37f60717a3a1e0b1752a2bf75b62c280001ea058770bcf634efd8`
* `fkc038/results/summary.json` (`6,508 B`): `6e1570f14af67eb63eeaa4df5840920a763c02ed26c445abfd8142387a08bb34`
* Parent `fkc037/results/run.zip` (read-only): `aef5fcd4fa7fc2ad95e2e583de836379b4a440bc23df09bf4eb0cad6ce53ae2c`
* Parent `fkc036/results/run.zip` (read-only): `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d`
