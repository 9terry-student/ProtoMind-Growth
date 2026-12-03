# KILL-REC follow-up review findings (incremental)

## Integrity (git)
- 496a434 parent = f496ecf; f496ecf parent = 0261765; 0261765 parent a48332b.
- Harness diff a48332b..f496ecf: single line `RUN_BASE = MAIN_BASE` -> `RUN_BASE = FOLLOW_BASE`. Harness not changed in 496a434 (stat lists no .py). Working tree: harness clean.
- Seal blobs identical a48332b and 496a434: blind_tool_worlds_d.py 5a92221f, rationale ffdad5ff.
- Main-run artifacts renamed in f496ecf with 0 content change (git stat 0 lines).

## Recompute (scratch recompute_rec.py, no harness import) — matches harness to 4.4e-16
- All 8 SHA-256 match records (harness e854ef26, v4 dep 2a1abdf8, seal 180daa06/e6928138, follow-up raw eecc11dd/output 1d0c0874, main raw 48996ebd/output a00c2a5a).
- Follow-up 2407000: complete, 40 lifetimes x16, ids/pools/ledgers/aux ok; physical 46080, aux 27648 (1152 x24, 0 x16), 3456 errors finite.
- NI 0 [0, .417]; TRIV -1.966 [-2.380,-1.634]; D 1.924 [1.078,2.124]; I .667 [.027,1.610]; NH .798 [.457,1.137]; S .076 [0,.565]; harm 3/384, 10/256.
- P1-P7 all true; K none; NOT_IDENTIFIED false -> PASS. Specificity subclaim false.
- Family counts follow-up: hinge 5, maximum 8, quadratic 5, exponential 6. Main: exponential 9, hinge 6, quadratic 7, maximum 2.
- quadratic lifetimes: every arm at floor on every task (G@16 at floor 80/80 follow-up, 112/112 main) -> exact-zero contrasts.
- Verdict flip main->follow-up mechanically: TRIV.ci_hi = rank 18, D.ci_lo = rank 7; zero iff >=7 quadratic lifetimes. Main 7 -> fails P2/P3; follow-up 5 -> passes. P(>=7 | Bin(24,1/4)) = 0.393.
- I.ci_lo .027 from 6 exact zeros (5 quadratic + 1 exponential); one more zero fails P4.
- Per family (follow-up): exponential NI 0 all, S 0 all; hinge NI -0.884..-0.293; maximum NI +0.203..+0.622.

## Sealed generator (opened after both runs; characterize_d.py)
- 4 families uniform; lifetime center c~U[.35,.65]; 22 params p~U[c-.1,c+.1]; every op = 0.1+0.45x+0.35 g_p. ONE scalar parameter per lifetime, narrow window.
- quadratic g=p x^2+(1-p)y^2: affine in p -> all ops on one affine line; exactly degree-2 polynomial -> G-GEN cheb_2 exact at 16 queries (G@16 floor 192/192 tasks over both runs).
- Generator reproduces all families (focal, DIFF/SAME, IND, NULL) for both panels; task std == np.std(ddof=0) on all 768 tasks.
- Span residual (const + 6 own prep ops, EVAL): quadratic ~1e-15; exponential median 1e-12..4e-13, max 2.4e-9 (100% below 1e-3 floor); hinge 61-65% below floor (max 2.3e-2); maximum 53-73% below floor (max 1.2e-2). Diff-family prep 0.06-0.35, never below floor.
- Bootstrap over family draw (48 observed lifetimes pooled by family, 32 NULL): per-run PASS 0.156, INCONCLUSIVE 0.844, KILL 0, NOT_IDENTIFIED 0; two-stage P(PASS) ~0.29.
- Timeline: f496ecf 09:12:49Z < follow-up raw mtime 09:14:19Z < 496a434 09:15:32Z; working tree == 496a434 for harness, v4 dep, seal, follow-up artifacts.
- Shell spawn failed twice at the end (per-lifetime I vs same-family IND count not executed); IND-prep span residuals cover the mechanism.

## Verdict
- Follow-up PASS: VALID (exact rule outcome). P4 margin: 6 exact-zero I lifetimes, 7th = +0.027.
- Interpretation: KILL/NOT_IDENTIFIED structurally unreachable under this generator; PASS vs INCONCLUSIVE set by family composition (quadratic count, same-family IND donors).
