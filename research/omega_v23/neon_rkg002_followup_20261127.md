# ProtoMind-OMEGA v2.3 RKG-002 Follow-Up — Neon Ledger (2026-11-27 KST)

## 1. Handover & Provenance
- **Handover archive verified**: `OMEGA_V23_RKG001_CONTINUATION.zip` (`1zrh1o5mNInEsAvE4lWAG2stnjn7MJzvs`), SHA-256 `9de57c5b74a3a3a8a4a2451f60a63fa03a280a59891d12d5f371c57d6070f4f8` (exact match).
- **Runtime separation preserved**: Original Neon Run 1 (`81/88` in `PyTorch 2.12.1+cpu`, Drive `1XBh8aXOhI617Y4gmpba_e82WE3q0IxQG`) and ChatGPT recovery checkpoints (`PyTorch 2.10.0+cpu`, Drive `1sJ93UXQ2bOdYjKWReVWQYXx2z_kqRnEw`) remain strictly unmixed and unmodified.
- **Follow-up Drive archive**: https://drive.google.com/drive/folders/165HzqWzx3zSdpKewgPn4UIQKIV7qjawB (`SHA256_MANIFEST_FOLLOWUP.json`, 142 files).
- **Locked confirmation set**: Confirmation roots `62001..62012` and `novel_coupled_probe_B_confirm` remain **100% untouched (`NOT_EXECUTED`)**.

## 2. Independent Handover Audit (Run 1) & Deeper Root Causes
- Independently **`VERIFIED`** all ChatGPT handover findings (`H1–H6`): zero-parent Blocked update side-effect (`0.0003035` 1-step / `0.0037139` multi-step), `s_aug` leak under Blocked (`Δphi=0.2492, Δdz=0.0273`), fixed orthogonal rotation Sham preserving 100% linear information (`test R^2 = 1.0000`), B2/B4 identical configs, C0 lacking replay (`0.8317`), Stage-1 eval bias, incomplete P17 digest, and unequal-resume/stage-probe runner gaps.
- **3 additional root causes identified**:
  1. **HOLD amputation hole (`C2 +0.2423` vs `C3 +0.3393`)**: C3 kept a 25-block co-adapted HOLD slot inside `L_obs`; retiring HOLD at probe onset left a `+4.84` NLL hole (`C3 b0=4.840` vs `C2 b0=0.111`).
  2. **C3 0/4 LIVE**: Cumulative `birth_rank` alpha exhaustion (`m=4..7` → `log_thresh=5.99..7.02`), low block-level e-power (`+0.15..0.18 nats/blk`), nonstationary stage shifts, and co-adaptation distortion.
  3. **B3 1,337s/lifetime runtime**: Depth-2 recursive Lie-diff call explosion (~50× with 6 slots).

## 3. OMEGA v2.3-RPC Architecture & Phase A Causal Fixes
- Designed and implemented **OMEGA v2.3-RPC** (`ENGINE_ID = omega_v23_rpc_batched_v2`, `research/omega_v23/followup_rkg002_neon/src/`):
  - **Shadow HOLD** (`w_infer = 0.0`): eliminates HOLD amputation shock (`0.0` exact).
  - **3-Tier Reversible Lifecycle**: `HOLD → PROVISIONAL → CERTIFIED` with sample-split post-provisional undiscounted predictable linear betting e-process (zero post-selection bias), trust-prior rapid demotion to `DORMANT`, downstream child auto-zeroing, and reactivation.
  - **Isolated Self vs Prior Knowledge Bus**: `33D s_raw` self-path strictly separated from `48D` prior bus (polynomial-free centered bilinear ridge bridge + SVD-seeded `f_comp` + Depth-1 Lie-diff + reversible `P_B` + parent-only `alpha_prior`).
  - **Corrected P17-RKG Causal Interventions**: Exact zero-parent no-op (`0.0`), zero parent leakage under `Knowledge_Blocked` (`0.0`), step-indexed isotropic matched-norm `InfoDestroyed_Sham` (`norm_diff=0.0`, linear `test R^2: 1.0 → -0.026`), exact `Restored vs Blocked` `b0..b4` parity (`0.0`), full Phase A+B raw trajectory SHA-256 digest, and active `Corrupted_Knowledge` harm verification.
- **Mechanical & Phase A Verification (`reports/v23_rpc_mech_verification_cpu.json`)**: **`MECHANICAL_PASS` (15/15)** in `31.84s` CPU, plus 4-job Canary `4/4 COMPLETE`.

## 4. RKG-002 CPU DEV Results (100/100 Completed Lifetimes, 0 Errors, N=4 DEV Roots `51001..51004`)
- **ExpA (`rkg_3stage_curriculum` → `novel_coupled_probe_A` AUC_learn, lower is better)**:
  - `C0_Replay_Monolithic`: **`-0.464536`** (Balanced end `-0.2684`, `18,452` params, `42.5s`) — beat every modular arm on 4/4 roots by `-0.162..-0.187` NLL once replay parity was restored.
  - `L_Legacy_B3_RKOA`: `-0.302156` (Blocked `-0.291337`, Sham `-0.284857`, `23` active, `39` links, **0/4** C6 demoted, `692.8s`)
  - `L_Legacy_C3_CKP_EBRD`: `-0.286183` (Blocked `-0.289784`, Sham `-0.291815`, `1` cert, `3/4` C6 demoted)
  - `M_Unified_RPC`: `-0.277117` (beat `C2_Replay_Only -0.248961` and `M_Unified_NoKML -0.263428` on 3/3 non-zero roots; `6` Prov formed, `10` demotions / `5` reactivations across stage shifts → `1` active at b64, `0` cert; ITT `vs Blocked = +0.000612`, `vs Sham = +0.000556`; **`3/4` C6 demoted ≤3 blks**, `141.9s`)
  - `A_Provisional_Only`: `-0.275326` (`6` active, `100%` positive joint KO `+0.0476`, `vs Blocked = +0.0081`, `vs Sham = +0.000765`, **0/4** C6 demoted)
  - `M_Unified_NoKML`: `-0.263428` (`7` Prov, `3` active, `4/4` C6 demoted)
  - `B_CertDemote_Only`: `-0.251804` (`0` active, `4/4` C6 demoted)
  - `C2_Replay_Only`: `-0.248961` (`8,980` params, `55.8s`)
- **ExpC (`coupled_e3` 64 blks & `root 51002` B48→B64)**:
  - `C0_Replay_Monolithic`: b64 `-0.8396`, `r51002` Δ=`+0.1570`
  - `M_Unified_RPC`: b64 `-0.8075` (beats `C2 -0.7701`, `NoKML -0.7650`, `L_Legacy_B3 -0.5972`), **`r51002` Δ=`+0.0840 ≤ 0.10` (best retention across all 5 arms)**, natural `1 CERTIFIED` (`joint_ko = +0.5451`) with reversible `CERTIFIED → DORMANT → REACTIVATE` (caveat: supercritical `nu_dom = 0.8682`, `0%` abstain).
- **ExpD (Negative Controls)**:
  - `null`: `0` spawns / `0` Prov / `0` Cert across all arms.
  - `episode_random`: `L_Legacy_B3 = 24 Cert (0 dem)` vs `M_Unified_RPC = 0 Cert (6 Prov, 8 dem)`.
  - `nuisance_coupled`: `L_Legacy_B3 = 16 Cert (3 nuisance-dom)` vs `M_Unified_RPC = 1 Cert (0 nuisance-dom)`.

## 5. Independent 3-Level Scientific Verdicts (RKG-002 DEV)
- **Mechanical & Phase A Causal Invariants**: **`MECHANICAL_PASS` (15/15)**
- **Level 1 (Natural Useful Knowledge + False-Knowledge Rejection + Retention)**: **`DEV_PARTIALLY_SUPPORTED`**
- **Level 2 (Causal Knowledge-Mediated New Learning)**: **`DEV_FALSIFIED`** (causal deltas `<0.018` NLL even without demotion; decisively outperformed by `C0_Replay_Monolithic -0.4645`)
- **Level 3 (Cumulative Multi-Stage Recursive Acceleration)**: **`DEV_FALSIFIED`** (non-monotone `b20→b40→b64`; `Normal` does not beat `Blocked/Sham` at `b20/b40`)
- **CUDA Verification / GPU DEV / Independent Confirmation (`62001..62012`)**: **`NOT_EXECUTED`**

## 6. Deliverables & Key SHA-256 Checksums
- Google Drive Folder: https://drive.google.com/drive/folders/165HzqWzx3zSdpKewgPn4UIQKIV7qjawB
- Independent Handover Audit Report (`b621c8e853cbc8ffbea3d98de13ffd2da02a8560d1c8c1f30a61e46c317263ed`): https://drive.google.com/file/d/14EZ0WKKcXn4TDeUwsOBcMXnTxqQ0ApmG/view
- OMEGA v2.3-RPC Math Spec (`a162cd8f391ec15c930a858388567110b818b0e9bd3a67e437f8b450f14e799e`): https://drive.google.com/file/d/1LMAmRkGwi8c7LfWK59osqa5XWG0CWyHf/view
- Pre-Registered RKG-002 Contract (`564eebb0ed7f0514d7adaef84da7013ddc519ea29892c6d9f18f6c7c21d0f6ee`): https://drive.google.com/file/d/13uQJZoCb9HxnCQa7NLcdAtTBKTTmOqcK/view
- DEV Results Analysis (`6d6a19d6c5a9769fbb5dbb3218e0af273d25e2b030efa9e112c34a99a0fe6516`): https://drive.google.com/file/d/1gjWWHi7Hvs2JANXjnMAo9fq0NS0zSMOt/view
- Failures & Open Problems (`65db9c467c1e85179de067b2e7ace747dacbda65507f214d3fb58ce88a3e0164`): https://drive.google.com/file/d/160gI1NbuRHGysaKQKMZk73ybegk7X-Fj/view
- Kaggle T4×2 GPU Notebook (`8e2a19e0bbc80199d34427c7c0632620a58ce663022062a4152ab39c16a16fbc`, static audit + CPU `VERIFY_ONLY` dry-run PASS, **CUDA NOT_EXECUTED**): https://drive.google.com/file/d/1L1GRo0g1rfDicoU6JA8n7Esh04wdU3L6/view
- Complete 142-File SHA-256 Manifest: https://drive.google.com/file/d/1h4mh8z4h5RpNTWRTeim9RH6tahXNRzSM/view
- Full 100-Job Raw CPU DEV Results Folder: https://drive.google.com/drive/folders/1XHM5kDwVrAIh3DeGPlnlIBaBBjuIuEeL
