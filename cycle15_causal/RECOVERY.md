# Recovery ZIP

The indexed archive contains the audit, study source, regression receipts, checkout-format copies of the formative inputs, and the previous authenticated recovery ZIP with original bytes. Verify the archive with `python -m cycle15_causal.package <zip>` and restore into a new empty destination with `python -m cycle15_causal.package <zip> --restore <new-directory>`. Run the commands below from the restored directory with CPython and pytest installed.

```powershell
python -m cycle15_causal.decompose DECOMPOSITION_RESTORED.json
python -m cycle15_causal.replay CONTROL_DEBUG_RESTORED.json
python -m pytest -q cycle15_residual_a cycle15_followup_b cycle15_causal/test_infrastructure.py
```

The restored decomposition must be byte-identical to `evidence/c15_causal/DECOMPOSITION.json`. Remove only the three timing fields identified in `NUMERICAL_AND_TEST_RECEIPT.json` and sort keys before comparing control replays. Exact process-accounting tests require Windows and the signing fixture uses OpenSSH. The 160-second limit test rechecks archived results when supplied with the historical CPU/wall receipts under `C15_JOB_LIMIT_RECEIPTS`. The official read-only checks require access to the live and Drive paths. The ZIP preserves their evidence and does not configure or launch either live system.
