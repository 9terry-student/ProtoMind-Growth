# FKC-055 exact resume

Prerequisite Git commit `6bbd8a9deb79d6a454a4fcb8226a5506fdf17c32`. Preregistration `77200ddfd7e31dd0a2ca39c0d289e7e5708e4c5d`. Isolated branch `research/protomind-fkc-055-exact-coverage-continuation`. Verify and recover the incremental bundle over that exact prerequisite if this checkout is unavailable. Restore older operational states from the committed FKC-054 ZIPs; do not rerun their acquisition. Stable Core and all predecessor files are unchanged.

```sh
export PYTHONHASHSEED=0
python3.13 -B -m fkc055.run pilot ../fkc055-pilot
python3.13 -B -m fkc055.controls ../fkc055-pilot ../controls.json
python3.13 -B -m fkc055.run confirmatory ../fkc055-confirm
python3.13 -B -m fkc055.verify confirmatory ../fkc055-confirm ../verify.json
```

P48 is a sealed preceding operational state, not a staged genesis replay. P56 has two exact matched states; P68/P80 are the shared-only continuation. The FKC-055 scientific archive contains 24 sealed paired block records (operational + trace objects). To verify results without repeating acquisition, unpack the six confirmatory ZIPs into a single scratch directory and run the assessor on it. If resuming a partial interrupted acquisition, use its matching destination; sealed blocks are reused. The frozen package input digest and prior frame adoption remain intact.

Public publication of this and subsequent phases is on hold per the owner's latest request. Continue research from exact committed P80 shared states; keep private phase bundles and records. Neither the published FKC-054 branch nor any older branch should be moved.
