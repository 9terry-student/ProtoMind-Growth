# Archival verification

Both historical GitHub heads were checked independently on 2026-12-04 KST. FKC-001 is `7c50416c136555b780ea5b08b72322e1c973070b` and FKC-002, including exploratory R1, is `069cc93fc4d59ed3e2adc645221d0db637022f09`. The verified branches are separate from the FKC-003 continuation.

| Evidence | Checked | Result |
|---|---:|---|
| FKC-001 synced manifest | 19 paths | All SHA-256 hashes and sizes matched. Code and raw ZIPs contained 41 and 293 files and passed CRC. |
| FKC-002 confirmatory synced manifest | 23 paths | All SHA-256 hashes and sizes matched. Code and raw ZIPs contained 50 and 472 files and passed CRC. |
| R1 synced manifest | 1 ZIP | SHA-256 and size matched. All 44 ZIP members passed CRC. |
| FKC-002 raw and source manifest | 505 raw paths and 54 source paths | All SHA-256 hashes and sizes matched. Twelve source files matched after reconstructing archival Windows CRLF. |
| R1 preregistration input lock | 6 paths | Each SHA-256 matched the original run checkout. |
| Google Drive server metadata | 5 ZIPs | Every cloud SHA-256 and byte count matched the local verified manifest. |

The preserved analyses were regenerated from their raw data. Every object in FKC-001 `analysis.json`, FKC-002 `verdicts_all.json` and R1 `followup_r1.json` matched the committed result by JSON value. This reran the analysis, using the archived execution measurements and outputs as inputs. The legacy FKC-002 pytest suite passed 18 tests at the takeover tip.

This closes the cloud-upload verification item for the ZIP packages. The per-file cloud metadata and exact resource IDs are recorded separately. [Archive checks](results/cloud_archive_checks.json) · [FKC-001 Drive](https://drive.google.com/drive/folders/1-eXFnKXqyujQ4Yv3BktZE96h0L9K186I) · [FKC-002 Drive](https://drive.google.com/drive/folders/1g4NAU5YaebJ2p0QDIBC0Rbm46ej6mKx5) · [R1 Drive](https://drive.google.com/drive/folders/1CFCZEA0gCG_8xcwBhSbCREoKGzM8pmBY)
