**본 실험 @20 에피소드 — 지평 1–10 평균 NMSE의 root 기하평균 (n = 6)**

| 세계 | LOOM_full | LOOM_R | ESN_L | GRU | J | H0 | H0/model | H0/sel | H1 | H1/model | H1/sel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hidden | 0.004613 | 0.004064 | 0.005034 | 0.002161 | 0.002958 | 0.003291 | 0.003685 | 0.003007 | 0.003359 | 0.002463 | 0.002352 |
| mode | 0.8014 | 0.6099 | 0.6299 | 0.9147 | 0.6134 | 0.6275 | 0.5826 | 0.5885 | 0.6686 | 0.6093 | 0.6389 |
| pend | 0.8871 | 0.1349 | 0.02745 | 0.08165 | 0.05168 | 0.3633 | 0.04876 | 0.3011 | 0.4138 | 0.4683 | 0.5043 |
| poly | 0.00228 | 0.002187 | 0.01594 | 0.01775 | 0.01681 | 0.00228 | 0.02027 | 0.00228 | 0.00228 | 0.003288 | 0.002735 |

**본 실험 @40 에피소드 — 지평 1–10 평균 NMSE의 root 기하평균 (n = 6)**

| 세계 | LOOM_full | LOOM_R | ESN_L | GRU | J | H0 | H0/model | H0/sel | H1 | H1/model | H1/sel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hidden | 0.003474 | 0.003455 | 0.002427 | 0.001857 | 0.002105 | 0.002603 | 0.002406 | 0.002116 | 0.002497 | 0.002105 | 0.002007 |
| mode | 0.8015 | 0.5028 | 0.54 | 0.7572 | 0.5524 | 0.5608 | 0.5189 | 0.5259 | 0.6436 | 0.588 | 0.5902 |
| pend | 0.5911 | 0.4498 | 0.02956 | 0.04787 | 0.03163 | 0.6463 | 0.04507 | 0.2749 | 1.826 | 0.4098 | 1.76 |
| poly | 0.002108 | 0.002124 | 0.01207 | 0.009962 | 0.008973 | 0.002108 | 0.01258 | 0.002108 | 0.002108 | 0.002846 | 0.002534 |

**본 실험 @80 에피소드 — 지평 1–10 평균 NMSE의 root 기하평균 (n = 6)**

| 세계 | LOOM_full | LOOM_R | ESN_L | GRU | J | H0 | H0/model | H0/sel | H1 | H1/model | H1/sel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hidden | 0.001934 | 0.00284 | 0.001555 | 0.00132 | 0.001733 | 0.002391 | 0.001877 | 0.002023 | 0.002088 | 0.001637 | 0.001931 |
| mode | 0.79 | 0.4431 | 0.4666 | 0.5445 | 0.4249 | 0.5027 | 0.4352 | 0.4365 | 0.5887 | 0.4923 | 0.4942 |
| pend | 0.5459 | 0.5812 | 0.03258 | 0.02672 | 0.02642 | 2.158 | 0.03499 | 2.158 | 0.3178 | 0.3139 | 0.3178 |
| poly | 0.001825 | 0.001853 | 0.01269 | 0.006628 | 0.008288 | 0.001876 | 0.01213 | 0.001876 | 0.001825 | 0.002551 | 0.00235 |

**B1_J_vs_LOOMfull@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_uniform vs LOOM_full:auto_uniform | 0.641 | [0.37, 1.41] | 5/6 | 미결 |
| mode | J:auto_uniform vs LOOM_full:auto_uniform | 0.765 | [0.67, 0.98] | 5/6 | 지지 |
| pend | J:auto_uniform vs LOOM_full:auto_uniform | 0.058 | [0.00, 0.55] | 6/6 | 지지 |
| poly | J:auto_uniform vs LOOM_full:auto_uniform | 7.375 | [5.01, 10.04] | 0/6 | 열세 |

**B1_H0model_vs_LOOMfull@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0:model_uniform vs LOOM_full:auto_uniform | 0.799 | [0.37, 1.75] | 4/6 | 미결 |
| mode | H0:model_uniform vs LOOM_full:auto_uniform | 0.727 | [0.61, 0.83] | 6/6 | 지지 |
| pend | H0:model_uniform vs LOOM_full:auto_uniform | 0.055 | [0.00, 0.63] | 6/6 | 지지 |
| poly | H0:model_uniform vs LOOM_full:auto_uniform | 8.890 | [6.00, 12.29] | 0/6 | 열세 |

**B1_H0_vs_LOOMfull@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0:auto_uniform vs LOOM_full:auto_uniform | 0.713 | [0.43, 1.00] | 4/6 | 지지 |
| mode | H0:auto_uniform vs LOOM_full:auto_uniform | 0.783 | [0.63, 0.96] | 4/6 | 지지 |
| pend | H0:auto_uniform vs LOOM_full:auto_uniform | 0.409 | [0.09, 1.65] | 3/6 | 미결 |
| poly | H0:auto_uniform vs LOOM_full:auto_uniform | 1.000 | [1.00, 1.00] | 0/6 | 개발 반증(우위 주장) |

**B1_H0_vs_LOOMR@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0:auto_uniform vs LOOM_R:auto_uniform | 0.810 | [0.35, 1.82] | 3/6 | 미결 |
| mode | H0:auto_uniform vs LOOM_R:auto_uniform | 1.029 | [0.88, 1.33] | 3/6 | 개발 반증(우위 주장) |
| pend | H0:auto_uniform vs LOOM_R:auto_uniform | 2.693 | [0.13, 405.88] | 3/6 | 미결 |
| poly | H0:auto_uniform vs LOOM_R:auto_uniform | 1.042 | [0.97, 1.20] | 2/6 | 개발 반증(우위 주장) |

**B3_J_vs_best(ESN,GRU)@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_uniform vs GRU:auto_uniform | 1.369 | [0.83, 2.03] | 1/6 | 개발 반증(우위 주장) |
| mode | J:auto_uniform vs ESN_L:auto_uniform | 0.974 | [0.82, 1.17] | 3/6 | 개발 반증(우위 주장) |
| pend | J:auto_uniform vs ESN_L:auto_uniform | 1.882 | [1.18, 2.96] | 1/6 | 열세 |
| poly | J:auto_uniform vs GRU:auto_uniform | 0.947 | [0.55, 1.82] | 4/6 | 미결 |

**B3_J_vs_GRU@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_uniform vs GRU:auto_uniform | 1.369 | [0.83, 2.03] | 1/6 | 개발 반증(우위 주장) |
| mode | J:auto_uniform vs GRU:auto_uniform | 0.671 | [0.57, 0.83] | 6/6 | 지지 |
| pend | J:auto_uniform vs GRU:auto_uniform | 0.633 | [0.45, 0.85] | 6/6 | 지지 |
| poly | J:auto_uniform vs GRU:auto_uniform | 0.947 | [0.55, 1.82] | 4/6 | 미결 |

**B3_H1sel_vs_best(ESN,GRU)@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:sel_uniform vs GRU:auto_uniform | 1.089 | [0.60, 1.83] | 2/6 | 미결 |
| mode | H1:sel_uniform vs ESN_L:auto_uniform | 1.014 | [0.81, 1.29] | 3/6 | 개발 반증(우위 주장) |
| pend | H1:sel_uniform vs ESN_L:auto_uniform | 18.368 | [1.61, 1919.81] | 1/6 | 열세 |
| poly | H1:sel_uniform vs GRU:auto_uniform | 0.154 | [0.08, 0.26] | 6/6 | 지지 |

**B3_LOOMfull_vs_best(ESN,GRU)@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | LOOM_full:auto_uniform vs GRU:auto_uniform | 2.135 | [0.95, 4.30] | 1/6 | 개발 반증(우위 주장) |
| mode | LOOM_full:auto_uniform vs ESN_L:auto_uniform | 1.272 | [1.11, 1.56] | 0/6 | 열세 |
| pend | LOOM_full:auto_uniform vs ESN_L:auto_uniform | 32.312 | [3.10, 2316.40] | 0/6 | 열세 |
| poly | LOOM_full:auto_uniform vs GRU:auto_uniform | 0.128 | [0.06, 0.22] | 6/6 | 지지 |

**B2_H1model_vs_H0model@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:model_uniform vs H0:model_uniform | 0.668 | [0.48, 0.87] | 6/6 | 지지 |
| mode | H1:model_uniform vs H0:model_uniform | 1.046 | [0.90, 1.22] | 2/6 | 개발 반증(우위 주장) |
| pend | H1:model_uniform vs H0:model_uniform | 9.604 | [0.94, 1800.83] | 1/6 | 개발 반증(우위 주장) |
| poly | H1:model_uniform vs H0:model_uniform | 0.162 | [0.12, 0.30] | 6/6 | 지지 |

**B2_H1model_vs_J@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:model_uniform vs J:auto_uniform | 0.833 | [0.71, 1.09] | 5/6 | 미결 |
| mode | H1:model_uniform vs J:auto_uniform | 0.993 | [0.77, 1.26] | 2/6 | 미결 |
| pend | H1:model_uniform vs J:auto_uniform | 9.062 | [0.79, 1357.67] | 2/6 | 미결 |
| poly | H1:model_uniform vs J:auto_uniform | 0.196 | [0.14, 0.33] | 6/6 | 지지 |

**B2_H1sel_vs_LOOMfull@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:sel_uniform vs LOOM_full:auto_uniform | 0.510 | [0.31, 0.82] | 5/6 | 지지 |
| mode | H1:sel_uniform vs LOOM_full:auto_uniform | 0.797 | [0.69, 0.95] | 5/6 | 지지 |
| pend | H1:sel_uniform vs LOOM_full:auto_uniform | 0.568 | [0.26, 1.27] | 3/6 | 미결 |
| poly | H1:sel_uniform vs LOOM_full:auto_uniform | 1.200 | [1.02, 1.42] | 0/6 | 열세 |

**B2_H1sel_vs_J@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:sel_uniform vs J:auto_uniform | 0.795 | [0.54, 1.12] | 5/6 | 미결 |
| mode | H1:sel_uniform vs J:auto_uniform | 1.042 | [0.77, 1.33] | 2/6 | 미결 |
| pend | H1:sel_uniform vs J:auto_uniform | 9.758 | [0.88, 1532.91] | 2/6 | 개발 반증(우위 주장) |
| poly | H1:sel_uniform vs J:auto_uniform | 0.163 | [0.12, 0.22] | 6/6 | 지지 |

**B1_J_vs_LOOMfull@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_uniform vs LOOM_full:auto_uniform | 0.896 | [0.43, 1.82] | 3/6 | 미결 |
| mode | J:auto_uniform vs LOOM_full:auto_uniform | 0.538 | [0.48, 0.63] | 6/6 | 지지 |
| pend | J:auto_uniform vs LOOM_full:auto_uniform | 0.048 | [0.00, 0.61] | 6/6 | 지지 |
| poly | J:auto_uniform vs LOOM_full:auto_uniform | 4.542 | [2.33, 11.10] | 0/6 | 열세 |

**B1_H0model_vs_LOOMfull@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0:model_uniform vs LOOM_full:auto_uniform | 0.970 | [0.50, 1.74] | 3/6 | 미결 |
| mode | H0:model_uniform vs LOOM_full:auto_uniform | 0.551 | [0.51, 0.61] | 6/6 | 지지 |
| pend | H0:model_uniform vs LOOM_full:auto_uniform | 0.064 | [0.00, 0.63] | 6/6 | 지지 |
| poly | H0:model_uniform vs LOOM_full:auto_uniform | 6.648 | [3.38, 14.15] | 0/6 | 열세 |

**B1_H0_vs_LOOMfull@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0:auto_uniform vs LOOM_full:auto_uniform | 1.236 | [0.67, 2.15] | 2/6 | 미결 |
| mode | H0:auto_uniform vs LOOM_full:auto_uniform | 0.636 | [0.52, 0.83] | 5/6 | 지지 |
| pend | H0:auto_uniform vs LOOM_full:auto_uniform | 3.952 | [0.63, 366.53] | 3/6 | 미결 |
| poly | H0:auto_uniform vs LOOM_full:auto_uniform | 1.028 | [1.00, 1.12] | 0/6 | 개발 반증(우위 주장) |

**B1_H0_vs_LOOMR@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0:auto_uniform vs LOOM_R:auto_uniform | 0.842 | [0.67, 1.09] | 4/6 | 미결 |
| mode | H0:auto_uniform vs LOOM_R:auto_uniform | 1.134 | [0.90, 1.39] | 2/6 | 개발 반증(우위 주장) |
| pend | H0:auto_uniform vs LOOM_R:auto_uniform | 3.712 | [0.01, 983.36] | 2/6 | 미결 |
| poly | H0:auto_uniform vs LOOM_R:auto_uniform | 1.012 | [0.95, 1.13] | 3/6 | 개발 반증(우위 주장) |

**B3_J_vs_best(ESN,GRU)@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_uniform vs ESN_L:auto_uniform | 1.114 | [0.67, 1.54] | 1/6 | 미결 |
| mode | J:auto_uniform vs ESN_L:auto_uniform | 0.910 | [0.71, 1.35] | 5/6 | 미결 |
| pend | J:auto_uniform vs GRU:auto_uniform | 0.989 | [0.52, 1.75] | 2/6 | 미결 |
| poly | J:auto_uniform vs GRU:auto_uniform | 1.250 | [0.80, 2.41] | 4/6 | 개발 반증(우위 주장) |

**B3_J_vs_GRU@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_uniform vs GRU:auto_uniform | 1.312 | [0.77, 2.02] | 2/6 | 미결 |
| mode | J:auto_uniform vs GRU:auto_uniform | 0.780 | [0.71, 0.84] | 6/6 | 지지 |
| pend | J:auto_uniform vs GRU:auto_uniform | 0.989 | [0.52, 1.75] | 2/6 | 미결 |
| poly | J:auto_uniform vs GRU:auto_uniform | 1.250 | [0.80, 2.41] | 4/6 | 개발 반증(우위 주장) |

**B3_H1sel_vs_best(ESN,GRU)@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:sel_uniform vs ESN_L:auto_uniform | 1.242 | [0.84, 1.75] | 2/6 | 개발 반증(우위 주장) |
| mode | H1:sel_uniform vs ESN_L:auto_uniform | 1.059 | [0.72, 1.75] | 3/6 | 미결 |
| pend | H1:sel_uniform vs GRU:auto_uniform | 11.894 | [0.60, 3151.96] | 1/6 | 미결 |
| poly | H1:sel_uniform vs GRU:auto_uniform | 0.355 | [0.24, 0.52] | 6/6 | 지지 |

**B3_LOOMfull_vs_best(ESN,GRU)@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | LOOM_full:auto_uniform vs ESN_L:auto_uniform | 1.244 | [0.79, 2.27] | 2/6 | 미결 |
| mode | LOOM_full:auto_uniform vs ESN_L:auto_uniform | 1.693 | [1.40, 2.17] | 0/6 | 열세 |
| pend | LOOM_full:auto_uniform vs GRU:auto_uniform | 20.431 | [1.58, 3708.05] | 1/6 | 열세 |
| poly | LOOM_full:auto_uniform vs GRU:auto_uniform | 0.275 | [0.19, 0.41] | 6/6 | 지지 |

**B2_H1model_vs_H0model@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:model_uniform vs H0:model_uniform | 0.872 | [0.57, 1.23] | 2/6 | 미결 |
| mode | H1:model_uniform vs H0:model_uniform | 1.131 | [0.92, 1.60] | 3/6 | 개발 반증(우위 주장) |
| pend | H1:model_uniform vs H0:model_uniform | 8.973 | [0.78, 1936.90] | 2/6 | 미결 |
| poly | H1:model_uniform vs H0:model_uniform | 0.210 | [0.10, 0.41] | 6/6 | 지지 |

**B2_H1model_vs_J@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:model_uniform vs J:auto_uniform | 0.945 | [0.65, 1.32] | 4/6 | 미결 |
| mode | H1:model_uniform vs J:auto_uniform | 1.159 | [0.96, 1.43] | 2/6 | 개발 반증(우위 주장) |
| pend | H1:model_uniform vs J:auto_uniform | 11.884 | [0.97, 2601.51] | 2/6 | 개발 반증(우위 주장) |
| poly | H1:model_uniform vs J:auto_uniform | 0.308 | [0.14, 0.58] | 6/6 | 지지 |

**B2_H1sel_vs_LOOMfull@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:sel_uniform vs LOOM_full:auto_uniform | 0.998 | [0.62, 1.49] | 2/6 | 미결 |
| mode | H1:sel_uniform vs LOOM_full:auto_uniform | 0.626 | [0.51, 0.83] | 6/6 | 지지 |
| pend | H1:sel_uniform vs LOOM_full:auto_uniform | 0.582 | [0.30, 1.09] | 3/6 | 미결 |
| poly | H1:sel_uniform vs LOOM_full:auto_uniform | 1.288 | [1.05, 1.57] | 0/6 | 열세 |

**B2_H1sel_vs_J@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:sel_uniform vs J:auto_uniform | 1.114 | [0.68, 1.68] | 3/6 | 미결 |
| mode | H1:sel_uniform vs J:auto_uniform | 1.163 | [0.97, 1.44] | 2/6 | 개발 반증(우위 주장) |
| pend | H1:sel_uniform vs J:auto_uniform | 12.032 | [0.78, 2780.88] | 2/6 | 미결 |
| poly | H1:sel_uniform vs J:auto_uniform | 0.284 | [0.13, 0.55] | 6/6 | 지지 |

**H-L4 편향 경험(지속 0.9) → 교대 행동열 @20 — 평균 NMSE 기하평균 (n = 6)**

| 세계 | LOOM_full | LOOM_R | ESN_L | GRU | J | H0 | H0/sel | H1 | H1/model | H1/sel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hidden | 0.004563 | 0.03027 | 0.02986 | 0.002502 | 0.006115 | 0.005672 | 0.005522 | 0.005327 | 0.00559 | 0.005594 |
| pend | 0.1329 | 0.09754 | 0.2129 | 0.1657 | 0.1292 | 0.1219 | 0.1503 | 0.1249 | 0.1015 | 0.09907 |
| poly | 0.007251 | 0.009192 | 0.3328 | 0.1658 | 0.1028 | 0.007251 | 0.01536 | 0.007251 | 0.01395 | 0.007226 |

**H-L4 편향 경험(지속 0.9) → 교대 행동열 @40 — 평균 NMSE 기하평균 (n = 6)**

| 세계 | LOOM_full | LOOM_R | ESN_L | GRU | J | H0 | H0/sel | H1 | H1/model | H1/sel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hidden | 0.002258 | 0.1765 | 0.006937 | 0.002129 | 0.004719 | 0.003824 | 0.002566 | 0.006037 | 0.004422 | 0.008915 |
| pend | 0.08797 | 0.09282 | 0.3411 | 0.1027 | 0.06309 | 0.08109 | 0.08082 | 0.1603 | 0.08824 | 0.09177 |
| poly | 0.0056 | 0.004724 | 0.1194 | 0.125 | 0.04778 | 0.0056 | 0.008887 | 0.005045 | 0.0113 | 0.009049 |

**HL4_J:auto_alternating_vs_best(ESN,GRU)@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_alternating vs GRU:auto_alternating | 2.444 | [1.53, 4.00] | 0/6 | 열세 |
| pend | J:auto_alternating vs GRU:auto_alternating | 0.780 | [0.39, 1.52] | 3/6 | 미결 |
| poly | J:auto_alternating vs GRU:auto_alternating | 0.620 | [0.19, 1.72] | 3/6 | 미결 |

**HL4_LOOM_full:auto_alternating_vs_best(ESN,GRU)@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | LOOM_full:auto_alternating vs GRU:auto_alternating | 1.824 | [0.84, 3.43] | 1/6 | 개발 반증(우위 주장) |
| pend | LOOM_full:auto_alternating vs GRU:auto_alternating | 0.802 | [0.54, 1.17] | 3/6 | 미결 |
| poly | LOOM_full:auto_alternating vs GRU:auto_alternating | 0.044 | [0.01, 0.15] | 6/6 | 지지 |

**HL4_H1:sel_alternating_vs_best(ESN,GRU)@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:sel_alternating vs GRU:auto_alternating | 2.236 | [0.96, 4.03] | 1/6 | 개발 반증(우위 주장) |
| pend | H1:sel_alternating vs GRU:auto_alternating | 0.598 | [0.29, 1.09] | 5/6 | 미결 |
| poly | H1:sel_alternating vs GRU:auto_alternating | 0.044 | [0.01, 0.15] | 6/6 | 지지 |

**HL4_H0:sel_alternating_vs_best(ESN,GRU)@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0:sel_alternating vs GRU:auto_alternating | 2.207 | [1.69, 2.93] | 0/6 | 열세 |
| pend | H0:sel_alternating vs GRU:auto_alternating | 0.907 | [0.44, 2.22] | 3/6 | 미결 |
| poly | H0:sel_alternating vs GRU:auto_alternating | 0.093 | [0.01, 0.88] | 5/6 | 지지 |

**HL4_J_vs_GRU@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_alternating vs GRU:auto_alternating | 2.444 | [1.53, 4.00] | 0/6 | 열세 |
| pend | J:auto_alternating vs GRU:auto_alternating | 0.780 | [0.39, 1.52] | 3/6 | 미결 |
| poly | J:auto_alternating vs GRU:auto_alternating | 0.620 | [0.19, 1.72] | 3/6 | 미결 |

**HL4_J:auto_alternating_vs_best(ESN,GRU)@40**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_alternating vs GRU:auto_alternating | 2.217 | [0.97, 5.46] | 1/6 | 개발 반증(우위 주장) |
| pend | J:auto_alternating vs GRU:auto_alternating | 0.614 | [0.30, 1.25] | 4/6 | 미결 |
| poly | J:auto_alternating vs ESN_L:auto_alternating | 0.400 | [0.11, 1.84] | 5/6 | 미결 |

**HL4_LOOM_full:auto_alternating_vs_best(ESN,GRU)@40**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | LOOM_full:auto_alternating vs GRU:auto_alternating | 1.060 | [0.52, 2.17] | 3/6 | 미결 |
| pend | LOOM_full:auto_alternating vs GRU:auto_alternating | 0.857 | [0.20, 3.08] | 3/6 | 미결 |
| poly | LOOM_full:auto_alternating vs ESN_L:auto_alternating | 0.047 | [0.02, 0.12] | 6/6 | 지지 |

**HL4_H1:sel_alternating_vs_best(ESN,GRU)@40**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:sel_alternating vs GRU:auto_alternating | 4.187 | [1.21, 15.88] | 2/6 | 열세 |
| pend | H1:sel_alternating vs GRU:auto_alternating | 0.894 | [0.44, 1.59] | 2/6 | 미결 |
| poly | H1:sel_alternating vs ESN_L:auto_alternating | 0.076 | [0.02, 0.26] | 6/6 | 지지 |

**HL4_H0:sel_alternating_vs_best(ESN,GRU)@40**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0:sel_alternating vs GRU:auto_alternating | 1.205 | [0.55, 2.42] | 2/6 | 미결 |
| pend | H0:sel_alternating vs GRU:auto_alternating | 0.787 | [0.27, 2.02] | 4/6 | 미결 |
| poly | H0:sel_alternating vs ESN_L:auto_alternating | 0.074 | [0.02, 0.20] | 6/6 | 지지 |

**HL4_J_vs_GRU@40**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | J:auto_alternating vs GRU:auto_alternating | 2.217 | [0.97, 5.46] | 1/6 | 개발 반증(우위 주장) |
| pend | J:auto_alternating vs GRU:auto_alternating | 0.614 | [0.30, 1.25] | 4/6 | 미결 |
| poly | J:auto_alternating vs GRU:auto_alternating | 0.382 | [0.14, 0.75] | 6/6 | 지지 |

**B-2 추가 경로 @20 (n = 3, 본 실험과 같은 root)**

| 세계 | H0x2 | H0x2/model | H0x2/sel | H5 | H5/model | H2 | H2/model | H2/sel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hidden | 0.002436 | 0.002353 | 0.002353 | 0.002259 | 0.002142 | 0.002111 | 0.001612 | 0.001511 |
| pend | 6.951 | 0.09286 | 2.719 | 3.302 | 0.03415 | 2.78 | 4.779 | 3.758 |
| poly | 0.001899 | 0.01269 | 0.002791 | 0.001899 | 0.006026 | 0.001899 | 0.003298 | 0.00256 |

**B-2 추가 경로 @80 (n = 3, 본 실험과 같은 root)**

| 세계 | H0x2 | H0x2/model | H0x2/sel | H5 | H5/model | H2 | H2/model | H2/sel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hidden | 0.001871 | 0.001298 | 0.001298 | 0.001288 | 0.001256 | 0.001356 | 0.001115 | 0.001268 |
| pend | 4.798 | 0.03077 | 4.798 | 2.083 | 0.02657 | 1.912 | 2.829 | 2.342 |
| poly | 0.001587 | 0.01239 | 0.001587 | 0.001587 | 0.007943 | 0.001587 | 0.002262 | 0.002053 |

**H0x2model_vs_H0model@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0x2:model_uniform vs H0:model_uniform | 0.945 | [0.64, 1.38] | 2/3 | 미결 |
| pend | H0x2:model_uniform vs H0:model_uniform | 1.918 | [1.16, 4.67] | 0/3 | 열세 |
| poly | H0x2:model_uniform vs H0:model_uniform | 0.807 | [0.49, 1.59] | 2/3 | 미결 |

**H1model_vs_H0x2model@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:model_uniform vs H0x2:model_uniform | 0.751 | [0.50, 0.98] | 3/3 | 지지 |
| pend | H1:model_uniform vs H0x2:model_uniform | 50.665 | [2.39, 16146.35] | 0/3 | 열세 |
| poly | H1:model_uniform vs H0x2:model_uniform | 0.245 | [0.09, 0.72] | 3/3 | 지지 |

**H5model_vs_H0model@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H5:model_uniform vs H0:model_uniform | 0.860 | [0.73, 1.04] | 2/3 | 미결 |
| pend | H5:model_uniform vs H0:model_uniform | 0.705 | [0.18, 2.22] | 2/3 | 미결 |
| poly | H5:model_uniform vs H0:model_uniform | 0.383 | [0.24, 0.50] | 3/3 | 지지 |

**H2model_vs_H1model@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H2:model_uniform vs H1:model_uniform | 0.912 | [0.72, 1.09] | 2/3 | 미결 |
| pend | H2:model_uniform vs H1:model_uniform | 1.016 | [0.57, 1.85] | 2/3 | 미결 |
| poly | H2:model_uniform vs H1:model_uniform | 1.062 | [0.94, 1.14] | 1/3 | 개발 반증(우위 주장) |

**H2sel_vs_H1sel@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H2:sel_uniform vs H1:sel_uniform | 1.017 | [0.96, 1.09] | 1/3 | 개발 반증(우위 주장) |
| pend | H2:sel_uniform vs H1:sel_uniform | 0.797 | [0.26, 1.97] | 1/3 | 미결 |
| poly | H2:sel_uniform vs H1:sel_uniform | 1.192 | [1.00, 1.51] | 0/3 | 개발 반증(우위 주장) |

**H0x2model_vs_H0model@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H0x2:model_uniform vs H0:model_uniform | 1.258 | [0.89, 1.62] | 1/3 | 개발 반증(우위 주장) |
| pend | H0x2:model_uniform vs H0:model_uniform | 0.785 | [0.14, 3.01] | 1/3 | 미결 |
| poly | H0x2:model_uniform vs H0:model_uniform | 0.868 | [0.55, 1.48] | 2/3 | 미결 |

**H1model_vs_H0x2model@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H1:model_uniform vs H0x2:model_uniform | 0.711 | [0.55, 0.86] | 3/3 | 지지 |
| pend | H1:model_uniform vs H0x2:model_uniform | 93.020 | [1.13, 80610.76] | 0/3 | 열세 |
| poly | H1:model_uniform vs H0x2:model_uniform | 0.180 | [0.05, 0.65] | 3/3 | 지지 |

**H5model_vs_H0model@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H5:model_uniform vs H0:model_uniform | 1.217 | [0.89, 1.74] | 1/3 | 개발 반증(우위 주장) |
| pend | H5:model_uniform vs H0:model_uniform | 0.678 | [0.05, 2.75] | 1/3 | 미결 |
| poly | H5:model_uniform vs H0:model_uniform | 0.556 | [0.40, 0.67] | 3/3 | 지지 |

**H2model_vs_H1model@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H2:model_uniform vs H1:model_uniform | 1.208 | [1.04, 1.34] | 0/3 | 열세 |
| pend | H2:model_uniform vs H1:model_uniform | 0.988 | [0.63, 1.56] | 2/3 | 미결 |
| poly | H2:model_uniform vs H1:model_uniform | 1.015 | [0.90, 1.10] | 1/3 | 개발 반증(우위 주장) |

**H2sel_vs_H1sel@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| hidden | H2:sel_uniform vs H1:sel_uniform | 1.274 | [0.94, 2.20] | 1/3 | 개발 반증(우위 주장) |
| pend | H2:sel_uniform vs H1:sel_uniform | 0.610 | [0.26, 1.00] | 2/3 | 미결 |
| poly | H2:sel_uniform vs H1:sel_uniform | 0.983 | [0.90, 1.05] | 1/3 | 개발 반증(우위 주장) |

**지지 가드 @20 (n = 4, 본 실험과 같은 root)**

| 세계 | LOOM_guard | H1g | H1g/model | H1g/sel |
|---|---:|---:|---:|---:|
| pend | 0.1665 | 0.07116 | 1.103 | 0.1018 |
| poly | 0.001875 | 0.001875 | 0.003004 | 0.002353 |

**지지 가드 @80 (n = 4, 본 실험과 같은 root)**

| 세계 | LOOM_guard | H1g | H1g/model | H1g/sel |
|---|---:|---:|---:|---:|
| pend | 0.1594 | 0.1658 | 0.826 | 0.1658 |
| poly | 0.001615 | 0.001615 | 0.002174 | 0.001928 |

**LOOMguard_vs_LOOMfull@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | LOOM_guard:auto_uniform vs LOOM_full:auto_uniform | 0.064 | [0.00, 0.82] | 4/4 | 지지 |
| poly | LOOM_guard:auto_uniform vs LOOM_full:auto_uniform | 1.000 | [1.00, 1.00] | 0/4 | 개발 반증(우위 주장) |

**H1gmodel_vs_H1model@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | H1g:model_uniform vs H1:model_uniform | 0.694 | [0.33, 1.43] | 3/4 | 미결 |
| poly | H1g:model_uniform vs H1:model_uniform | 1.008 | [0.87, 1.17] | 2/4 | 개발 반증(우위 주장) |

**H1gsel_vs_H1sel@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | H1g:sel_uniform vs H1:sel_uniform | 0.063 | [0.00, 1.74] | 3/4 | 미결 |
| poly | H1g:sel_uniform vs H1:sel_uniform | 1.040 | [0.98, 1.15] | 1/4 | 개발 반증(우위 주장) |

**H1gmodel_vs_J@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | H1g:model_uniform vs J:auto_uniform | 20.906 | [1.00, 3991.62] | 1/4 | 개발 반증(우위 주장) |
| poly | H1g:model_uniform vs J:auto_uniform | 0.206 | [0.16, 0.32] | 4/4 | 지지 |

**H1gsel_vs_best(ESN,GRU)@20**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | H1g:sel_uniform vs ESN_L:auto_uniform | 3.121 | [0.74, 10.63] | 1/4 | 미결 |
| poly | H1g:sel_uniform vs GRU:auto_uniform | 0.126 | [0.07, 0.20] | 4/4 | 지지 |

**LOOMguard_vs_LOOMfull@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | LOOM_guard:auto_uniform vs LOOM_full:auto_uniform | 0.076 | [0.00, 1.00] | 3/4 | 미결 |
| poly | LOOM_guard:auto_uniform vs LOOM_full:auto_uniform | 1.000 | [1.00, 1.00] | 1/4 | 개발 반증(우위 주장) |

**H1gmodel_vs_H1model@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | H1g:model_uniform vs H1:model_uniform | 0.588 | [0.13, 1.80] | 3/4 | 미결 |
| poly | H1g:model_uniform vs H1:model_uniform | 0.969 | [0.94, 1.03] | 3/4 | 개발 반증(우위 주장) |

**H1gsel_vs_H1sel@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | H1g:sel_uniform vs H1:sel_uniform | 0.106 | [0.00, 5.12] | 2/4 | 미결 |
| poly | H1g:sel_uniform vs H1:sel_uniform | 0.972 | [0.94, 1.00] | 3/4 | 개발 반증(우위 주장) |

**H1gmodel_vs_J@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | H1g:model_uniform vs J:auto_uniform | 27.876 | [0.45, 9431.51] | 1/4 | 미결 |
| poly | H1g:model_uniform vs J:auto_uniform | 0.277 | [0.09, 0.66] | 4/4 | 지지 |

**H1gsel_vs_best(ESN,GRU)@80**

| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |
|---|---|---:|---|---:|---|
| pend | H1g:sel_uniform vs GRU:auto_uniform | 5.770 | [0.74, 25.93] | 1/4 | 미결 |
| poly | H1g:sel_uniform vs GRU:auto_uniform | 0.302 | [0.20, 0.48] | 4/4 | 지지 |

**B-4 법칙 승인 수 (전향 비율 < 0.05) / root**

| 세계 | LIVE_inv | LAW_LIFT | TLX | SFA_deg2 | SFA_pred | SFA_joint | SEEKER | 참 불변량 비율 (평가자) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| conserve | 0/6 (27.2) | 6/6 (0.000977) | 6/6 (0.000973) | 6/6 (0.000976) | 0/6 (0.783) | 5/6 (0.00794) | 6/6 (0.00555) | 0.000977 |
| energy | 0/6 (1.36) | 6/6 (0.0166) | 1/6 (0.613) | 6/6 (0.0176) | 4/6 (0.0306) | 3/6 (0.036) | 5/6 (0.00228) | 0.000872 |
| energy_nc | 0/6 (3.22) | 1/6 (0.103) | 0/6 (2.45) | 2/6 (0.108) | 3/6 (0.0514) | 3/6 (0.0646) | 4/6 (0.0353) | — |
| energy_wide | 0/6 (1.95) | 6/6 (0.0188) | 0/6 (1.34) | 6/6 (0.0147) | 3/6 (0.353) | 6/6 (0.0153) | 5/6 (0.00233) | 0.000778 |
| energy_wide_nc | 0/6 (2.44) | 1/6 (0.272) | 0/6 (2.24) | 1/6 (0.358) | 1/6 (0.376) | 3/6 (0.0611) | 3/6 (0.0557) | — |
| nonconserve | 0/6 (20.8) | 0/6 (0.257) | 0/6 (0.254) | 0/6 (0.257) | 0/6 (0.757) | 0/6 (0.147) | 0/6 (0.16) | — |
| pend | 0/6 (4.38) | 0/6 (12.4) | 0/6 (7.65) | 0/6 (1.76) | 0/6 (8.34) | 0/6 (8.77) | 0/6 (2.85) | — |

**B-6 재사용 (생애 2–4 통합, 탐침 = 생애 5 poly)**

| 비교 | 체크포인트 | 생애 | 비 | 구간 | 승/전체 | 판정 |
|---|---:|---|---:|---|---:|---|
| H_lib_vs_H_none | 5 | lives2-4 | 0.601 | [0.44, 0.81] | 8/18 | 지지 |
| H_lib_vs_H_none | 5 | probe | 1.266 | [1.00, 1.93] | 0/6 | 개발 반증(우위 주장) |
| H_lib_vs_H_none | 10 | lives2-4 | 1.085 | [0.44, 3.41] | 11/18 | 미결 |
| H_lib_vs_H_none | 10 | probe | 1.561 | [1.15, 2.31] | 0/6 | 열세 |
| H_lib_vs_H_none | 20 | lives2-4 | 1.209 | [0.61, 3.35] | 10/18 | 미결 |
| H_lib_vs_H_none | 20 | probe | 1.184 | [1.05, 1.33] | 0/6 | 열세 |
| J_warm_vs_J_none | 5 | lives2-4 | 0.768 | [0.66, 0.88] | 14/18 | 지지 |
| J_warm_vs_J_none | 5 | probe | 1.319 | [1.02, 1.80] | 2/6 | 열세 |
| J_warm_vs_J_none | 10 | lives2-4 | 0.804 | [0.75, 0.87] | 14/18 | 부분 지지 |
| J_warm_vs_J_none | 10 | probe | 1.332 | [1.04, 1.77] | 2/6 | 열세 |
| J_warm_vs_J_none | 20 | lives2-4 | 0.876 | [0.77, 0.99] | 12/18 | 부분 지지 |
| J_warm_vs_J_none | 20 | probe | 1.419 | [1.26, 1.61] | 0/6 | 열세 |
| LOOM_tmpl_vs_LOOM_none | 5 | lives2-4 | 0.749 | [0.60, 0.92] | 7/18 | 지지 |
| LOOM_tmpl_vs_LOOM_none | 5 | probe | 0.999 | [0.19, 6.14] | 2/6 | 미결 |
| LOOM_tmpl_vs_LOOM_none | 10 | lives2-4 | 1.798 | [0.59, 10.52] | 7/18 | 미결 |
| LOOM_tmpl_vs_LOOM_none | 10 | probe | 1.106 | [1.01, 1.22] | 1/6 | 열세 |
| LOOM_tmpl_vs_LOOM_none | 20 | lives2-4 | 4.399 | [0.86, 77.19] | 7/18 | 개발 반증(우위 주장) |
| LOOM_tmpl_vs_LOOM_none | 20 | probe | 1.019 | [0.94, 1.10] | 2/6 | 개발 반증(우위 주장) |
| H_none_vs_LOOM_none | 5 | lives2-4 | 1.120 | [0.94, 1.50] | 5/18 | 개발 반증(우위 주장) |
| H_none_vs_LOOM_none | 5 | probe | 0.717 | [0.15, 4.98] | 3/6 | 미결 |
| H_none_vs_LOOM_none | 10 | lives2-4 | 0.639 | [0.43, 0.93] | 10/18 | 지지 |
| H_none_vs_LOOM_none | 10 | probe | 1.072 | [0.93, 1.31] | 3/6 | 개발 반증(우위 주장) |
| H_none_vs_LOOM_none | 20 | lives2-4 | 0.983 | [0.51, 2.24] | 12/18 | 미결 |
| H_none_vs_LOOM_none | 20 | probe | 1.025 | [0.95, 1.11] | 3/6 | 개발 반증(우위 주장) |
| H_lib_vs_LOOM_tmpl | 5 | lives2-4 | 0.899 | [0.52, 1.56] | 6/18 | 미결 |
| H_lib_vs_LOOM_tmpl | 5 | probe | 0.908 | [0.36, 1.98] | 2/6 | 미결 |
| H_lib_vs_LOOM_tmpl | 10 | lives2-4 | 0.385 | [0.05, 2.49] | 13/18 | 미결 |
| H_lib_vs_LOOM_tmpl | 10 | probe | 1.513 | [1.02, 2.33] | 2/6 | 열세 |
| H_lib_vs_LOOM_tmpl | 20 | lives2-4 | 0.270 | [0.01, 3.01] | 12/18 | 미결 |
| H_lib_vs_LOOM_tmpl | 20 | probe | 1.190 | [1.03, 1.34] | 1/6 | 열세 |

**B-5 후보 구조 (80 에피소드, 3,000 단계, root 3개) — 평균 NMSE 기하평균**

| 세계 | LOOM_full | ESN_L | GRU32 | Acf | Apar | Cpar | Dres | Acf_lin01 | Acf_jepa | Bcf | Bres |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hidden | 0.001125 | 0.001237 | 0.0009796 | 0.164 | 0.09761 | 0.09446 | 0.09869 | 0.1638 | 0.164 | — | — |
| mode | 0.8073 | 0.5626 | 0.5779 | 0.8078 | 0.8141 | 0.818 | 0.8139 | 0.8027 | 0.8031 | 0.392 | 0.5064 |
| pend | 0.7156 | 0.02929 | 0.03591 | 0.07926 | 0.09302 | 0.0566 | 0.04548 | 0.08153 | 0.06871 | — | — |
