# FKC-037 Execution State & Cost Ledger

* **Phase:** FKC-037 — ProtoMindCore v1.1.0 & Autonomous Knowledge Expansion
* **Status:** **COMPLETE** (pending final commit/push/Drive mirror recorded immediately after this file)
* **Branch:** `research/protomind-fkc-037-core-v1-1-expansion`
* **Compute mode:** `CPU_ONLY_ZERO_GRADIENT` (zero GPU usage, zero gradient updates)
* **Python / OS:** Python `3.13.2` on `Windows-11-10.0.26300-SP0`

## Commit Lineage

| Milestone | Commit SHA | Notes |
|---|---|---|
| Parent FKC-036 final | `a6c08666b40d57b974149c9fc6357300bc20cb90` | Frozen & preserved (`run.zip` SHA-256 `e4c76e6b...a54d`) |
| FKC-037 prospective registration | `45019c4135a045ae20cedec99a34e5f19195d5a9` | Locked `E1..E4*.json` + `REGISTRATION_SHA256SUMS` + `AGENTS.md` |
| FKC-037 frozen code | `0bd9399ed7a2ad1c5cdaec1d7d6d1c99013063fa` | `protomind_core` v1.1.0 + `fkc037/{__init__,run,verify}.py` |
| FKC-037 final preservation | *(head commit adding results + docs)* | `fkc037/results/*` + 4 official markdown docs |

## Stage Status & Measured Wall-Clock Ledger

| Stage | Status | Wall Time | Outcome / Notes |
|---|---|---:|---|
| Excluded pilot (`seed 37003`, `pilot_37003.py`) | COMPLETED | ~20 s | Informed E2–E4 design; seed `37003` strictly excluded from confirmatory suite |
| Prospective registration lock (`45019c4`) | COMPLETED | — | `REGISTRATION_SHA256SUMS`: `2abb3e9d2f300308b3d0e7a3d2bf565a0bbaccfee0a04619d90d5a15fecba9f8` |
| Unit probe (`test_core_v1_1.py`) | COMPLETED | ~12 s | Lazy import OK; 17/17 controls exact; 4/4 checkpoint modes exact |
| Smoke test 1 (`--scale 0.05`, pre-`max_ops`) | CANCELLED | 144 s | Caught unbounded AST blowup in `db_normalize` during `_indep_ground_sub_audit` |
| Diagnostic probe (`diag_e3.py`) | COMPLETED | 30 s (timeout) → 3.2 s | Confirmed root cause; `max_ops` resolved hang |
| Smoke test 1b (`--scale 0.05`, `max_ops=500k`) | COMPLETED | 70.43 s | Caught 4 valid FKC-036 laws hitting `500k` ops (`0.11–0.51 s` each); raised default to `8M` |
| Smoke test 2 (`--scale 0.05`, `max_ops=8M`) | COMPLETED | 52.98 s | `H1a=SUPPORTED`, `H1b=SUPPORTED` |
| Smoke verify + `--replay` (`--scale 0.05`) | COMPLETED | 63.95 s | Fixed `['L', k, body]` in `verify.py`; `e1..e4.json` 100% clock-stripped bit-exact |
| **Official confirmatory run (`--scale 1.0`)** | **COMPLETED** | **785.70 s** | `dirty=False`, `head=0bd9399`; `panels 0.56s`, `E1 6.09s`, `E2 188.54s`, `E3 502.52s`, `E4 86.83s`, `audit 0.44s` |
| **Strict `fkc037.verify` (`scale=1.0`)** | **COMPLETED** | **25.78 s** | **`PASS`**, 0 errors, `5 SUPPORTED / 3 NOT_SUPPORTED` |
| Prior-phase regressions (`run_regressions.py`) | COMPLETED | 45.6 s | `fkc036` (`a6c0866` snap) `PASS` (`29.82s`); live `fkc036` expected `ValueError`; `fkc035` pre-existing `E3c=2`; `fkc034..028` 7/7 `PASS`; `pytest fkc002` `18 passed` |
| Independent blind review (`fkc037-blind-review`) | COMPLETED | ~29 min | **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 0 MAJ / 8 MIN / 8 DISC`) |

## Confirmatory Allocation Accounting

* **E2:** `7 arms × 7 seeds × ~600,000 exec_allocs` ≈ `29.4M` allocs (max per-seed spread `1,135 <= 2,400`).
* **E3:** `4 arms × 7 seeds × ~1,200,000 exec_allocs` + `3` uninterrupted parity reruns (`seed 37061`) ≈ `37.2M` exec allocs + P8/P16 law discovery theory allocs (~`3.8M`).
* **E4a:** `3 arms × 7 seeds × ~600,000–647,000 total_allocs` ≈ `12.9M` total allocs (incl. ~`0.69M` `theory_allocs`).
* **E4b:** `6 conditions × 7 seeds × ~200,000 exec_allocs` ≈ `8.4M` exec allocs.

## Authoritative File SHA-256 Registry (Frozen Code & Results)

* `fkc037/registry/REGISTRATION_SHA256SUMS`: `2abb3e9d2f300308b3d0e7a3d2bf565a0bbaccfee0a04619d90d5a15fecba9f8`
* `fkc037/registry/E1_VERIFIER_V1_1_AND_REAUDIT.json`: `fb40f71f774acd51b54da13b8cffab727172e5bf6b4ba51ad44993d480e88498`
* `fkc037/registry/E2_LEARNING_PRINCIPLE_DECOMPOSITION.json`: `a3f8895ac44f2174a3736b5bb163b0f90d864c62210dcdb83e182f12975da4d5`
* `fkc037/registry/E3_EXTENDED_STANDALONE_EXPANSION.json`: `a508f70f70227d5068672ea71bb5d9e45ddad2f294dbc0809f8daccd230c7fd7`
* `fkc037/registry/E4_LAW_FEEDBACK_AND_SECONDARY_TRANSFER.json`: `f3780fb53490e49b9d9c1e8cf90f8277e9562de33c50fef3e79be3b8f01016e1`
* `protomind_core/__init__.py`: `8e68b22e8502ea0d94af25fc9b20d8845a61a18bd7c8b32f66659726f7fbd130`
* `protomind_core/__main__.py`: `e5162a965af3e526916754949038b3c929493f30e75e4fe6845cc7554cf08c88`
* `protomind_core/sk_engine.py`: `4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0`
* `protomind_core/verifier.py`: `4f97a0b0e6250995eab4f92fe16f1e65a05667a68162a85d6a618458b63cfb4d`
* `protomind_core/core.py`: `1b30f319a1faf0cdeaf2442423e32f31d1b39a4b3b2f8fd30e5fc286d7898f97`
* `fkc037/__init__.py`: `ec6f013f2979e7a0a99e84da6618b5fcee636047acd83dfbfc9327125b10b761`
* `fkc037/run.py`: `cce3cad8642fe0adb2c6d8761fd6d197360712af15e96c62b59e058404581958`
* `fkc037/verify.py`: `26360e68937b65adcebda05e0a78ae21608cec4d19d08bc3504cf012d9930bc4`
* `fkc037/results/run.zip` (`4,506,296 B`): `aef5fcd4fa7fc2ad95e2e583de836379b4a440bc23df09bf4eb0cad6ce53ae2c`
* `fkc037/results/summary.json`: `7d94bb0f2973a4aa03d8981e1f9dd96a3b4a30eed3176662320e583daacb4032`
* `fkc036/results/run.zip` (read-only parent): `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d`
