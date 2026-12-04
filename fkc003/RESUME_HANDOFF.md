# FKC-003 handoff

- Branch `research/protomind-fkc-003-knowledge-reuse`, based on FKC-002 `069cc93`. Leave both completed phase branches and their verdicts intact.
- Start with the [takeover audit](TAKEOVER_AUDIT.md), [archival verification](ARCHIVE_VERIFICATION.md), and [results](RESULTS.md).
- E1 protocol began at `efd7a89`. The timing and workload amendments were recorded at `d0444d0` and `bd163b2`. E2 was locked before live outcomes at `9dcfd6a`.
- Active policy decision. Keep the discovery mechanism fixed while improving diagnostic reach. Preserve acquired decision coverage when testing changes to theory organization or memory. Post hoc mathematical evidence can inform a future study and must remain distinct from the registered endpoint.

## Reproduction

Run from the Git repository root with Python 3.13 and NumPy 2.5.3. The historical raw input is the `runs_fkc002` directory containing both `e1/` and `r1/`. The original machine has it at `C:/Users/Home1/PROTOMIND_FKC_002/repo/runs_fkc002`. Elsewhere, reconstruct it from the verified FKC-002 and R1 Drive archives using their internal paths. Every historical snapshot used by the runners is verified against `fkc002/SHA256SUMS`.

```powershell
$fkc2Raw = 'C:/Users/Home1/PROTOMIND_FKC_002/repo/runs_fkc002'
python -X utf8 -m fkc003.replay $fkc2Raw replay_out
python -m fkc003.summary replay_out replay_summary.json
python -X utf8 -m fkc003.live $fkc2Raw replay_out live_out
python -m fkc003.live_summary live_out live_summary.json
python -m fkc003.anchors $fkc2Raw replay_out live_out anchor_diagnostics.json
python -m pytest fkc002/tests -q
```

For deterministic summaries of the recorded runs, extract [E1 raw](results/e1_raw.zip) and [E2 raw](results/e2_raw.zip) and substitute their inner folders `e1-final/` and `e2-live/` for the new output paths. Rerunning the CPU-limited live probes can yield different work counts. Coverage for a frozen replay snapshot and a fixed workload is deterministic. The summary JSON includes the measured timings from the archived run. Both summaries and the non-timing fields of the anchor diagnostics were regenerated from the packaged records and matched. [Result checksums](results/SHA256SUMS)

## Next decision

The current evidence separates three questions. R3_11 shows large decision reuse plus acquisition overhead and loss from aggressive pruning. R3_12 is a narrow cost-saving candidate with measurable old-coverage loss. SQUAG shows that a novelty witness at the right scale can expose real autonomous theory growth in an experiment where small models report zero. Build an evaluator with coverage controls and test the cost and preservation of reuse before expanding architecture or domain. Keep any larger-model world or known basis confined to independent evaluation.
