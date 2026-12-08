# FKC-031 reproduction and handoff

Read [AGENTS.md](AGENTS.md), [registry/](registry/), [RESULTS.md](RESULTS.md), [REVIEW_RECORD.md](REVIEW_RECORD.md), and [EXECUTION_STATE.md](EXECUTION_STATE.md). All earlier phases (`FKC-001` through `FKC-030`) are preserved unmodified.

## Authoritative files, commits, and checksums

- Parent commit (`FKC-030` pushed): `6a5749618cb8ecfd3dc8dca50659f804f84a9aa3` on `research/protomind-fkc-030-cumulative-construction`.
- Active research branch (`FKC-031`, local): `research/protomind-fkc-031-developmental-value`.
- Prospective registration commit (`FKC-031`, before code): `d9f2fdc155300846da597dfab3d9bbd43eb8db27`.
- Frozen implementation commit (`FKC-031`, before confirmatory run): `b971213f41505532e39fbf607283b77ee262d4ff` (`code_or_registry_dirty: false`).
- Registration checksums (`fkc031/registry/REGISTRATION_SHA256SUMS`):
  - `0584a9e0907e21ff42f6a1dafc79014405cb445c93ede847ffc528dc62d26f60  E1_CAUSAL_DEVELOPMENTAL_VALUE.json`
  - `c2cc4b135c06b0f5bdbeeb8cb0f42a6a1ae6961667aee1ad4b4fdb26d8c216ec  E2_ORGANIZATION_AND_OVERHEAD.json`
  - `eabd2f95e06e8a58a963de67309be40731249bb727bc211b7efd9115691c4aa6  E3_PREDICTORS_AND_RECURSIVE_DEPTH.json`
- Frozen code checksums (at `b971213`, recorded inside `results/summary.json` and `e1.json`):
  - `f6bfdfc5e545f1873a7005c952b85aafb53c9a3e743cdd0d0ebb1a08ddf146f0  sk_core.py`
  - `b1547731ca1c823cb4d064542910913f4f1573437fe30a9f5eefe6557d7a5ae6  sk_learner.py`
  - `848a560e877982cf01293a1059b71d7ca75dcec85c22bde7d36259abd06962d2  run.py`
  - `7cd553804cebc91efcaa88c38b75dc8669fe4972ac0b9cfff53a4f60c18cce0c  verify.py`
- Frozen results archive (`fkc031/results/SHA256SUMS`, untracked pending confirmation):
  - `e50e96a3dc5b8cab52e6a15ee74ab08d6a7a1a13a67db7a0e4f64bf848294bd7  run.zip` (`76,249` bytes; `e1.json` `345,938` B, `e2.json` `181,143` B, `e3.json` `170,101` B)
  - `51a4d6153ddcca7cc61627b1f3c3f3730dd8b969f8b3f6b967b4e435ad021c30  summary.json` (`9,015` bytes)

Recorded environment: Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.13.2`, NumPy `2.5.3` (CPU only, zero gradient, `scale = 1.0`).

## Verify frozen records

From `repo/`:

```text
python -m fkc031.verify
python -m fkc030.verify
python -m fkc029.verify
python -m fkc028.verify
python -m pytest fkc002 -q
```

## Full scratch reproduction and exact replay check

Run a deterministic non-wall reproduction into a fresh scratch folder and verify exact bit-for-bit non-timing equivalence against `fkc031/results/run.zip` (omit `--skip-wall` to also re-measure non-deterministic `2.0 s` `E2b` wall-clock matching):

```text
python -m fkc031.run <scratch_out> --skip-wall --package <scratch_pkg>
python -m fkc031.verify --replay <scratch_pkg>/run.zip
```

Full confirmatory runtime (including `E2b`): `579.83 s` (`~9.7 min`) on single-process CPU.

## Current state & concrete open directions for FKC-032+

- **Pending preservation:** `fkc031/results/` and `fkc031/{RESULTS,EXECUTION_STATE,RESUME_HANDOFF,REVIEW_RECORD}.md` are complete, verified, and untracked locally on `research/protomind-fkc-031-developmental-value`, awaiting explicit user authorization for final commit, GitHub `push`, and Google Drive archival.
- **What FKC-031 established:**
  1. **Class-level vs individual necessity (`H1a`, `H1c`, `H1d`):** Derived variable-dropping (irrelevant) knowledge is causally indispensable for discovering relevant `U_hard` combinators (`−86.2%` / `−87.9%` drop even with primitive `K` kept), whereas individual Window-1 ancestry hubs are highly redundant (`79/86 = 0.919` pooled recovery; `6/13 = 0.462` strictly direct W2–W6 recovery after P2-2 accounting; group `hard_ban` even improved `U_hard` on `2/5` seeds).
  2. **Focus vs reach trade-off (`H1b`):** Capping bank admission at `dl <= 10` shrinks the bank by `~90%` and doubles syntactic reach (`max_prim_leaves = 20`), letting `EXEC_DL_CAP10` *beat* `EXEC_PRIMSIZE` on compact `U_hard` (`37` vs `33`), while collapsing large relevant combinator discovery (`rel_ge6` `−90.6%`, `rel_ge8` `−98.3%`).
  3. **Storage-inclusive & lazy compilation (`H2a`–`H2d`):** Dropping redundant `canon_rules` recovers a storage-charged win over literal reuse (`31` vs `29`, med `+2`, `H2a` **SUPPORTED**), and lazy reuse-triggered compilation (`R = 2`) cuts storage by **`71.1%`** with zero median `U_hard` loss (`33`, and `32` when storage-charged). However, pure-Python wall-clock throughput still favors `LITERAL_PRIMSIZE` (`884k` vs `575k` allocs in `2.0 s`; `H2c`/`H2d` **NOT_SUPPORTED**).
  4. **Novelty-Expansion / Goodhart Trap (`H3a`, `H3b`):** Early novelty yield strongly predicts late novelty rate (`rho = +0.913`), yet closing the feedback loop on `p_nov` (`EXEC_NOVELTY_VALUE`) produced the *most* distinct combinators (`19,288`, `dup = 24.9%`) and **collapsed** `U_hard` to `14` — worse than its own shuffled-yield control (`24`, which also found `15/20` classic combinators incl. `C`, `B1`, `L`) and worse than fixed `EXEC_PRIMSIZE` (`33`).
  5. **Frontier masking of Stage-2 transfer (`H3c`, P2-1):** Fixed `prim_leaves` FIFO-within-bucket scheduling exhausted `300k` frozen allocations before touching a single `W4–W6` entry (`0/425` late parents).
- **Concrete open directions for future preregistered work:**
  - *Unmasked Stage-2 transfer test:* fix `H3c`'s frontier masking by pairing probes that force matched exposure to `W4–W6` entries (e.g., stratified-by-window pairing or depth-balanced sampling) against size-matched `W1–W3` controls.
  - *Transitive / descendant-inclusive knockouts:* test banning both a Window-1 hub and its Window-1 descendants (or `W0` immediate post-admission knockouts) with non-outcome-matched productivity controls to separate genuine path redundancy from already-cached intermediate derivations.
  - *Anti-Goodhart developmental value signals:* raw novelty rewards bloat (`canon_allocs = 1.22M`). Investigate domain-free criteria that balance novelty with *behavioral contraction / reuse / left-operator yield* (recall `early_left_yield` stayed positive across all four arms in `D2`, up to `+0.331` on `EXEC_OUT_DL`), or *controlled stochastic frontier perturbation* (motivated by `EXEC_NOVELTY_SHUFFLED` discovering `C`, `B1`, `L` at `max_pl = 13`).
  - *Verifier tightening:* have `verify.py` verify `code_or_registry_dirty == false` and `code_sha256` directly against HEAD on frozen runs.
