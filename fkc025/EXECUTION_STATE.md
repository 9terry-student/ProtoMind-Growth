# FKC-025 execution state

Completed on 2026-12-05 KST on `research/protomind-fkc-025-unified-refinement`, descended from FKC-024 `05908d6`.

| Study | Registration | Outcome |
| --- | --- | --- |
| E1. Uniform refinement | `7ce0b45` | Exact models for both evidence sources and independently verified universal-default certificates. The primitive-only control reconstructed the generative prerequisites. |
| E2. Knowledge continuation | `7ce0b45` | Fixed continuation constructed 103 child models. It decided 546 of 576 frozen requests and saved paid child oracle calls relative to matched rebuilding. Direct closure completed all requests and was cheaper. |
| D1. Child acquisition cost | `70b07e8` | Standalone matched replay confirmed lower elapsed child-acquisition time with retention. CPU timings were too coarse for a speedup claim. |

The [registry](registry/) is authoritative. No experiments are pending. The original launch halted at a tuple/list serialization comparison before creating native output. Commit `51d11a2` normalized the representation without changing any experiment or criterion. D1 was registered after the E1/E2 outputs were frozen and before collecting standalone child timings. Full deterministic replay and independent primitive assessment passed.

[Audit](TAKEOVER_AUDIT.md) · [Results](RESULTS.md) · [Checksums](results/SHA256SUMS) · [Handoff](RESUME_HANDOFF.md)
