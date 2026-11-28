# omega_v35_sri_neon — ProtoMind-OMEGA v3.5 SRI (CPU DEV)

H-OMEGA-SRI-001 · Neon · 2026-11-28 KST. CPU NumPy float64 only; DEV only. No sealed confirmation set and none of the v3.5 reserved roots 110901–110916 were executed.

| Path | Content |
| --- | --- |
| `OMEGA_V35_SRI_DEV_CONTRACT.json` | Top-level contract: 7 hypotheses, root registry, information boundary |
| `contracts/` | Phase contracts (SCOPED, REPRESENTATION, RECURSIVE, INQUIRY, RESOURCE) and amendments |
| `src/` | `common_sri`, `world_sri`, `bank_sri` (scoped structure bank), `scoped_sri` (B), `repr_sri` (C), `recursive_sri` (D), `active_sri` (E/F), `resource_sri` (G), `audit_sri`/`parity_sri` (A), analysis, verify, plot, package |
| `reports/` | Root-level summaries per run, `verification.json`, `SRI_RESOURCE_CURVES.png` |
| `runs/` | Raw JSON per unit and `FREEZE_*.sha256` receipts (packed in `SRI_CPU_DEV.zip`). Checkpoints (`.npz`) are packed in `SRI_CHECKPOINTS.zip` |
| `RESULTS_KO.md`, `MATH_KO.md`, `V34_AUDIT_KO.md`, `RESEARCH_LEDGER_KO.md` | Results, specification, v3.4 audit, ledger |

## Reproduce

The frozen v3.4 sources (`research/omega_v34_csi_neon/src`) and v3.3/v3.2 helpers must be present and unchanged in the repository. Then run:

```
cd research/omega_v35_sri_neon/src
python parity_sri.py <v34 runs dir> <v34 checkpoint runs dir>
python audit_sri.py a14 && python audit_sri.py a2 && python audit_sri.py a3
python scoped_sri.py exploration sriScopedExp002 && python scoped_sri.py replication sriScopedRep002
python scoped_sri.py audit_guard sriScopedAudit001 null,independent
python repr_sri.py exploration sriReprExp001 && python repr_sri.py replication sriReprRep001
python recursive_sri.py exploration sriRecExp001 && python recursive_sri.py replication sriRecRep001
python active_sri.py inquiry_exploration sriActiveExp001 activeClean,activeNoisy,activeBothWrong,activeNoInfo 110401,110402,110403,110404,110405,110406
python active_sri.py inquiry_replication sriActiveRep001
python resource_sri.py sriScopedRep002 sriResource001
python verify_sri.py
```
