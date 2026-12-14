# Pre-calibration synthetic checks only

The two independent single-module tests used mock dependencies, /usr/bin/python3 -BS,
one thread, PYTHONHASHSEED=0, nice 19, 120 MiB AS and three CPU seconds each.
Neither test loaded a scientific observation, an actor, a Core instance or the other module.
Each was executed once.

* operational/domain.py (6,714 B, f3744aee7bc97b128e8109dd6caf9ae81fce4c18380a6d8c604fd5ca8a40c788):
  82 to 80 panel bound, votes and ties, two-input selectors, qualification including
  non-panel cells with both sample bounds (8, 1024), missing outputs, rotation,
  all bucket levels and fallback, test signatures, charges and immutability. PASS, 14,336 KiB RSS.
* domain_log.py (21,620 B, c8f8f7dcae0ed4f3e85147b68c397b0bcc5e5581e58d0dd975f5a780966ff65c):
  independent cell and signature audit including donor ties, role direction,
  chronological qualification with repeated operands, absent offers, STOP and self
  contacts, invalid inputs rejected 24/24, JSON and immutability. PASS, 16,256 KiB RSS.
* The integrated artificial fixture used the actual compiler with made-up inputs at
  nice 19, AS 240 MiB and CPU 10 s. It checked held-out cells, selective acceptance
  with no spurious strict gain, fresh and repeat logic, the five old + two new frame
  path and seven mutations. PASS. Log SHA256
  ec4ca12632b8a1ca10d8718e1c72bfdc9d1eb44ee1cfcf2a988510a98573ffe5.

No result in this note is a scientific observation or an independent experiment replay.
