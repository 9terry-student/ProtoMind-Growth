# FKC-056: frozen failure and safe resume

Exact parent `c21a503ee998142d904fd18631e91e26ba86ab43`, preregistration `dac17e1917f80b676dce5b5f4df1645037a88135`. All six scheduled paths and all raw objects are sealed. The registered evaluator must still reject 54121/P96. Do not edit the gate, rerun acquisition, label the cohort verified, or start from that rejected checkpoint.

After extracting the archived ZIPs, `PYTHONHASHSEED=0 python3.13 -B -m fkc056.diagnose_locked_failure <root> <new-output.json>` reproduces the discrepancy and independently checks the valid P88 seam. Recovery per known lineage: 54121 takes shared P88; 54101, 54113, 54133, 54139 and 54151 take shared P96. Exact valid state digests are in the integrity and diagnosis files. Public pushes remain paused. Future phases may transparently fix the isolated-root lookup only in a new adapter, while preserving experiment integrity and focusing on knowledge development.
