## E1 — 전향 전문가 학습 (평가자 NMSE, root 기하평균)

**E1_gate** (n = 8)

| 평가 | kc:mpp | kc:pa | kc:K | kc:Mfull | all:mpp | R005_sel | R005_bma | GRU | ESN_L | LOOM_full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| u | 0.03777 | 0.04506 | 0.09244 | 0.03773 | 0.03593 | 0.03816 | 0.03834 | 0.04453 | 0.04925 | 0.08454 |
| shift | 0.1509 | 0.164 | 0.2617 | 0.1503 | 0.1493 | 0.1509 | 0.1517 | 0.1344 | 0.1786 | 0.24 |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq kc:mpp vs kc:R005_sel | 0.99 | [0.971, 1.01] | 4/8 | NONINFERIOR |
| pq kc:mpp vs kc:R005_bma | 0.99 | [0.972, 1.01] | 4/8 | NONINFERIOR |
| pq kc:mpp vs kc:best_expert_hindsight | 0.998 | [0.991, 1.01] | 6/8 | NONINFERIOR |
| pq kc:pa vs kc:mpp | 1.04 | [1.01, 1.08] | 1/8 | INFERIOR |
| pq all:mpp vs all:e:GRU | 0.842 | [0.781, 0.907] | 8/8 | SUPERIOR_SMALL |
| ev@80 u: kc:mpp vs R005_sel | 0.99 | [0.968, 1.01] | 3/8 | NONINFERIOR |
| ev@80 u: kc:mpp vs R005_bma | 0.985 | [0.959, 1.01] | 4/8 | NONINFERIOR |
| ev@80 u: kc:mpp vs GRU | 0.848 | [0.724, 0.993] | 7/8 | SUPERIOR_SMALL |
| ev@80 u: kc:mpp vs LOOM_full | 0.447 | [0.381, 0.524] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs minLOOMGRU | 0.848 | [0.724, 0.993] | 7/8 | SUPERIOR_SMALL |
| ev@80 u: kc:mpp vs minESNGRU | 0.883 | [0.749, 1.04] | 5/8 | NONINFERIOR |
| ev@80 u: all:mpp vs GRU | 0.807 | [0.721, 0.903] | 8/8 | SUPERIOR_SMALL |
| ev@80 u: all:mpp vs minLOOMGRU | 0.807 | [0.721, 0.903] | 8/8 | SUPERIOR_SMALL |
| ev@80 u: kc:pa vs kc:mpp | 1.19 | [1, 1.42] | 0/8 | INFERIOR |
| ev@80 shift: kc:mpp vs R005_sel | 1 | [0.948, 1.05] | 4/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs R005_bma | 0.994 | [0.947, 1.04] | 4/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs GRU | 1.12 | [0.944, 1.34] | 3/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs LOOM_full | 0.629 | [0.507, 0.779] | 8/8 | SUPPORT |
| ev@80 shift: kc:mpp vs minLOOMGRU | 1.12 | [0.944, 1.34] | 3/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs minESNGRU | 1.14 | [0.982, 1.33] | 3/8 | UNRESOLVED |
| ev@80 shift: all:mpp vs GRU | 1.11 | [0.966, 1.28] | 3/8 | UNRESOLVED |
| ev@80 shift: all:mpp vs minLOOMGRU | 1.11 | [0.966, 1.28] | 3/8 | UNRESOLVED |
| ev@80 shift: kc:pa vs kc:mpp | 1.09 | [1.01, 1.16] | 1/8 | INFERIOR |

**E1_hidden** (n = 8)

| 평가 | kc:mpp | kc:pa | kc:K | kc:Mfull | all:mpp | R005_sel | R005_bma | GRU | ESN_L | LOOM_full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| u | 0.00087 | 0.00088 | 0.00149 | 0.00132 | 0.00087 | 0.0014 | 0.00147 | 0.00124 | 0.00127 | 0.00153 |
| shift | 0.00019 | 0.00019 | 0.0007 | 0.0013 | 0.00018 | 0.0017 | 0.00191 | 0.00114 | 0.00209 | 0.00058 |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq kc:mpp vs kc:R005_sel | 0.841 | [0.782, 0.905] | 8/8 | SUPERIOR_SMALL |
| pq kc:mpp vs kc:R005_bma | 0.83 | [0.758, 0.91] | 8/8 | SUPERIOR_SMALL |
| pq kc:mpp vs kc:best_expert_hindsight | 1 | [0.998, 1] | 7/8 | NONINFERIOR |
| pq kc:pa vs kc:mpp | 1 | [0.994, 1.01] | 1/8 | NONINFERIOR |
| pq all:mpp vs all:e:GRU | 0.857 | [0.779, 0.942] | 8/8 | SUPERIOR_SMALL |
| ev@80 u: kc:mpp vs R005_sel | 0.624 | [0.506, 0.768] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs R005_bma | 0.596 | [0.483, 0.735] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs GRU | 0.705 | [0.615, 0.808] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs LOOM_full | 0.57 | [0.33, 0.987] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs minLOOMGRU | 0.773 | [0.666, 0.898] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs minESNGRU | 0.807 | [0.761, 0.857] | 8/8 | SUPERIOR_SMALL |
| ev@80 u: all:mpp vs GRU | 0.701 | [0.613, 0.801] | 8/8 | SUPPORT |
| ev@80 u: all:mpp vs minLOOMGRU | 0.769 | [0.662, 0.894] | 8/8 | SUPPORT |
| ev@80 u: kc:pa vs kc:mpp | 1.01 | [0.985, 1.04] | 1/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs R005_sel | 0.111 | [0.0435, 0.281] | 8/8 | SUPPORT |
| ev@80 shift: kc:mpp vs R005_bma | 0.0984 | [0.0414, 0.234] | 8/8 | SUPPORT |
| ev@80 shift: kc:mpp vs GRU | 0.164 | [0.0778, 0.346] | 8/8 | SUPPORT |
| ev@80 shift: kc:mpp vs LOOM_full | 0.322 | [0.145, 0.715] | 7/8 | SUPPORT |
| ev@80 shift: kc:mpp vs minLOOMGRU | 0.381 | [0.212, 0.686] | 7/8 | SUPPORT |
| ev@80 shift: kc:mpp vs minESNGRU | 0.184 | [0.0897, 0.378] | 8/8 | SUPPORT |
| ev@80 shift: all:mpp vs GRU | 0.159 | [0.0745, 0.34] | 8/8 | SUPPORT |
| ev@80 shift: all:mpp vs minLOOMGRU | 0.37 | [0.204, 0.67] | 7/8 | SUPPORT |
| ev@80 shift: kc:pa vs kc:mpp | 0.991 | [0.964, 1.02] | 2/8 | NONINFERIOR |

**E1_mode** (n = 8)

| 평가 | kc:mpp | kc:pa | kc:K | kc:Mfull | all:mpp | R005_sel | R005_bma | GRU | ESN_L | LOOM_full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| u | 0.4059 | 0.4017 | 0.7691 | 0.4017 | 0.4056 | 0.414 | 0.4139 | 0.648 | 0.388 | 0.7706 |
| shift | 0.538 | 0.5438 | 0.591 | 0.5435 | 0.5373 | 0.5579 | 0.5581 | 0.5446 | 0.4947 | 0.6292 |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq kc:mpp vs kc:R005_sel | 1.02 | [0.988, 1.05] | 2/8 | NONINFERIOR |
| pq kc:mpp vs kc:R005_bma | 1.02 | [0.999, 1.05] | 2/8 | NONINFERIOR |
| pq kc:mpp vs kc:best_expert_hindsight | 1.03 | [1.02, 1.04] | 1/8 | INFERIOR |
| pq kc:pa vs kc:mpp | 0.977 | [0.964, 0.99] | 7/8 | SUPERIOR_SMALL |
| pq all:mpp vs all:e:GRU | 0.782 | [0.727, 0.842] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs R005_sel | 0.981 | [0.953, 1.01] | 6/8 | NONINFERIOR |
| ev@80 u: kc:mpp vs R005_bma | 0.981 | [0.953, 1.01] | 6/8 | NONINFERIOR |
| ev@80 u: kc:mpp vs GRU | 0.626 | [0.57, 0.689] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs LOOM_full | 0.527 | [0.494, 0.562] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs minLOOMGRU | 0.63 | [0.577, 0.689] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs minESNGRU | 1.05 | [0.809, 1.35] | 4/8 | UNRESOLVED |
| ev@80 u: all:mpp vs GRU | 0.626 | [0.57, 0.688] | 8/8 | SUPPORT |
| ev@80 u: all:mpp vs minLOOMGRU | 0.63 | [0.577, 0.688] | 8/8 | SUPPORT |
| ev@80 u: kc:pa vs kc:mpp | 0.99 | [0.974, 1.01] | 7/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs R005_sel | 0.964 | [0.938, 0.992] | 7/8 | SUPERIOR_SMALL |
| ev@80 shift: kc:mpp vs R005_bma | 0.964 | [0.937, 0.992] | 7/8 | SUPERIOR_SMALL |
| ev@80 shift: kc:mpp vs GRU | 0.988 | [0.77, 1.27] | 5/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs LOOM_full | 0.855 | [0.68, 1.08] | 6/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs minLOOMGRU | 1.02 | [0.819, 1.28] | 5/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs minESNGRU | 1.16 | [0.922, 1.47] | 3/8 | UNRESOLVED |
| ev@80 shift: all:mpp vs GRU | 0.987 | [0.769, 1.26] | 5/8 | UNRESOLVED |
| ev@80 shift: all:mpp vs minLOOMGRU | 1.02 | [0.819, 1.28] | 5/8 | UNRESOLVED |
| ev@80 shift: kc:pa vs kc:mpp | 1.01 | [0.996, 1.03] | 1/8 | NONINFERIOR |

**E1_pend** (n = 8)

| 평가 | kc:mpp | kc:pa | kc:K | kc:Mfull | all:mpp | R005_sel | R005_bma | GRU | ESN_L | LOOM_full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| u | 0.04091 | 0.04357 | 0.05985 | 0.04018 | 0.04187 | 0.03366 | 0.03126 | 0.02853 | 0.02822 | 0.123 |
| shift | 0.2575 | 0.3392 | 0.2421 | 0.2927 | 0.2639 | 0.2233 | 0.2434 | 0.1706 | 0.2386 | 0.6313 |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq kc:mpp vs kc:R005_sel | 1.01 | [0.944, 1.09] | 5/8 | NONINFERIOR |
| pq kc:mpp vs kc:R005_bma | 1.02 | [0.948, 1.09] | 5/8 | NONINFERIOR |
| pq kc:mpp vs kc:best_expert_hindsight | 0.998 | [0.994, 1] | 6/8 | NONINFERIOR |
| pq kc:pa vs kc:mpp | 1.04 | [0.996, 1.08] | 1/8 | NONINFERIOR |
| pq all:mpp vs all:e:GRU | 0.945 | [0.89, 1] | 6/8 | NONINFERIOR |
| ev@80 u: kc:mpp vs R005_sel | 1.22 | [0.858, 1.72] | 3/8 | UNRESOLVED |
| ev@80 u: kc:mpp vs R005_bma | 1.31 | [1.02, 1.67] | 1/8 | INFERIOR |
| ev@80 u: kc:mpp vs GRU | 1.43 | [0.684, 3.01] | 1/8 | UNRESOLVED |
| ev@80 u: kc:mpp vs LOOM_full | 0.333 | [0.136, 0.817] | 7/8 | SUPPORT |
| ev@80 u: kc:mpp vs minLOOMGRU | 1.43 | [0.684, 3.01] | 1/8 | UNRESOLVED |
| ev@80 u: kc:mpp vs minESNGRU | 2.68 | [1.49, 4.81] | 0/8 | INFERIOR |
| ev@80 u: all:mpp vs GRU | 1.47 | [0.792, 2.72] | 3/8 | UNRESOLVED |
| ev@80 u: all:mpp vs minLOOMGRU | 1.47 | [0.792, 2.72] | 3/8 | UNRESOLVED |
| ev@80 u: kc:pa vs kc:mpp | 1.06 | [0.752, 1.51] | 1/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs R005_sel | 1.15 | [0.782, 1.7] | 4/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs R005_bma | 1.06 | [0.736, 1.52] | 3/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs GRU | 1.51 | [0.54, 4.22] | 3/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs LOOM_full | 0.408 | [0.0933, 1.78] | 5/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs minLOOMGRU | 1.87 | [0.705, 4.94] | 2/8 | UNRESOLVED |
| ev@80 shift: kc:mpp vs minESNGRU | 2.03 | [0.516, 7.98] | 2/8 | UNRESOLVED |
| ev@80 shift: all:mpp vs GRU | 1.55 | [0.579, 4.14] | 5/8 | UNRESOLVED |
| ev@80 shift: all:mpp vs minLOOMGRU | 1.91 | [0.748, 4.89] | 3/8 | UNRESOLVED |
| ev@80 shift: kc:pa vs kc:mpp | 1.32 | [0.823, 2.11] | 4/8 | UNRESOLVED |

**E1_poly** (n = 8)

| 평가 | kc:mpp | kc:pa | kc:K | kc:Mfull | all:mpp | R005_sel | R005_bma | GRU | ESN_L | LOOM_full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| u | 0.00151 | 0.00153 | 0.00153 | 0.002 | 0.00151 | 0.00227 | 0.00171 | 0.00817 | 0.00948 | 0.0016 |
| shift | 0.00088 | 0.00089 | 0.00089 | 0.00207 | 0.00088 | 0.00246 | 0.00109 | 0.02754 | 0.03042 | 0.00106 |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq kc:mpp vs kc:R005_sel | 0.971 | [0.956, 0.987] | 7/8 | SUPERIOR_SMALL |
| pq kc:mpp vs kc:R005_bma | 0.995 | [0.989, 1] | 6/8 | NONINFERIOR |
| pq kc:mpp vs kc:best_expert_hindsight | 1 | [0.998, 1] | 3/8 | NONINFERIOR |
| pq kc:pa vs kc:mpp | 1 | [0.999, 1] | 4/8 | NONINFERIOR |
| pq all:mpp vs all:e:GRU | 0.773 | [0.682, 0.876] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs R005_sel | 0.667 | [0.55, 0.808] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs R005_bma | 0.881 | [0.738, 1.05] | 8/8 | NONINFERIOR |
| ev@80 u: kc:mpp vs GRU | 0.185 | [0.105, 0.324] | 8/8 | SUPPORT |
| ev@80 u: kc:mpp vs LOOM_full | 0.943 | [0.887, 1] | 7/8 | NONINFERIOR |
| ev@80 u: kc:mpp vs minLOOMGRU | 0.943 | [0.887, 1] | 7/8 | NONINFERIOR |
| ev@80 u: kc:mpp vs minESNGRU | 0.21 | [0.127, 0.346] | 8/8 | SUPPORT |
| ev@80 u: all:mpp vs GRU | 0.185 | [0.105, 0.324] | 8/8 | SUPPORT |
| ev@80 u: all:mpp vs minLOOMGRU | 0.942 | [0.886, 1] | 7/8 | NONINFERIOR |
| ev@80 u: kc:pa vs kc:mpp | 1.01 | [0.995, 1.03] | 0/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs R005_sel | 0.357 | [0.225, 0.567] | 7/8 | SUPPORT |
| ev@80 shift: kc:mpp vs R005_bma | 0.805 | [0.613, 1.06] | 6/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs GRU | 0.0319 | [0.0111, 0.0918] | 8/8 | SUPPORT |
| ev@80 shift: kc:mpp vs LOOM_full | 0.827 | [0.666, 1.03] | 6/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs minLOOMGRU | 0.827 | [0.666, 1.03] | 6/8 | NONINFERIOR |
| ev@80 shift: kc:mpp vs minESNGRU | 0.0487 | [0.0195, 0.121] | 8/8 | SUPPORT |
| ev@80 shift: all:mpp vs GRU | 0.0319 | [0.0111, 0.0918] | 8/8 | SUPPORT |
| ev@80 shift: all:mpp vs minLOOMGRU | 0.826 | [0.665, 1.03] | 6/8 | NONINFERIOR |
| ev@80 shift: kc:pa vs kc:mpp | 1.01 | [0.986, 1.03] | 3/8 | NONINFERIOR |

**E1b_noncomm** (n = 8)

| 평가 | kc:mpp | kc:pa | kc:K | kc:Mfull | all:mpp | R005_sel | R005_bma | GRU | ESN_L | LOOM_full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alt | 0.00154 | 0.00154 | 0.00154 | 0.00379 | 0.00154 | 0.00274 | 0.00154 | 0.6101 | 0.3675 | 0.00153 |
| u | 0.00146 | 0.00145 | 0.00145 | 0.00298 | 0.00146 | 0.00232 | 0.00146 | 0.4493 | 0.2509 | 0.00145 |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq kc:mpp vs kc:R005_sel | 0.859 | [0.802, 0.92] | 8/8 | SUPERIOR_SMALL |
| pq kc:mpp vs kc:R005_bma | 0.984 | [0.972, 0.996] | 7/8 | SUPERIOR_SMALL |
| pq kc:mpp vs kc:best_expert_hindsight | 1 | [0.999, 1] | 3/8 | NONINFERIOR |
| pq kc:pa vs kc:mpp | 0.999 | [0.996, 1] | 5/8 | NONINFERIOR |
| pq all:mpp vs all:e:GRU | 0.0989 | [0.0729, 0.134] | 8/8 | SUPPORT |
| ev@40 alt: kc:mpp vs R005_sel | 0.562 | [0.415, 0.761] | 7/8 | SUPPORT |
| ev@40 alt: kc:mpp vs R005_bma | 1 | [0.996, 1.01] | 4/8 | NONINFERIOR |
| ev@40 alt: kc:mpp vs GRU | 0.0025 | [0.0014, 0.0045] | 8/8 | SUPPORT |
| ev@40 alt: kc:mpp vs LOOM_full | 1 | [0.982, 1.03] | 2/8 | NONINFERIOR |
| ev@40 alt: kc:mpp vs minLOOMGRU | 1 | [0.982, 1.03] | 2/8 | NONINFERIOR |
| ev@40 alt: kc:mpp vs minESNGRU | 0.0044 | [0.0031, 0.0063] | 8/8 | SUPPORT |
| ev@40 alt: all:mpp vs GRU | 0.0025 | [0.0014, 0.0045] | 8/8 | SUPPORT |
| ev@40 alt: all:mpp vs minLOOMGRU | 1 | [0.982, 1.03] | 2/8 | NONINFERIOR |
| ev@40 alt: kc:pa vs kc:mpp | 0.997 | [0.992, 1] | 7/8 | NONINFERIOR |
| ev@40 u: kc:mpp vs R005_sel | 0.627 | [0.484, 0.812] | 8/8 | SUPPORT |
| ev@40 u: kc:mpp vs R005_bma | 0.999 | [0.994, 1] | 4/8 | NONINFERIOR |
| ev@40 u: kc:mpp vs GRU | 0.0032 | [0.0017, 0.0062] | 8/8 | SUPPORT |
| ev@40 u: kc:mpp vs LOOM_full | 1 | [0.984, 1.02] | 4/8 | NONINFERIOR |
| ev@40 u: kc:mpp vs minLOOMGRU | 1 | [0.984, 1.02] | 4/8 | NONINFERIOR |
| ev@40 u: kc:mpp vs minESNGRU | 0.0063 | [0.0041, 0.0096] | 8/8 | SUPPORT |
| ev@40 u: all:mpp vs GRU | 0.0032 | [0.0017, 0.0062] | 8/8 | SUPPORT |
| ev@40 u: all:mpp vs minLOOMGRU | 1 | [0.985, 1.02] | 4/8 | NONINFERIOR |
| ev@40 u: kc:pa vs kc:mpp | 0.999 | [0.996, 1] | 5/8 | NONINFERIOR |

**E1b_pend** (n = 8)

| 평가 | kc:mpp | kc:pa | kc:K | kc:Mfull | all:mpp | R005_sel | R005_bma | GRU | ESN_L | LOOM_full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alt | 0.09246 | 0.1063 | 0.3127 | 0.09262 | 0.08127 | 0.09262 | 0.09268 | 0.1047 | 0.4964 | 0.1005 |
| u | 0.07215 | 0.08782 | 0.3124 | 0.07223 | 0.08599 | 0.07223 | 0.07224 | 0.1064 | 0.3079 | 0.09412 |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq kc:mpp vs kc:R005_sel | 1.08 | [0.957, 1.23] | 1/8 | UNRESOLVED |
| pq kc:mpp vs kc:R005_bma | 1.09 | [0.956, 1.23] | 1/8 | UNRESOLVED |
| pq kc:mpp vs kc:best_expert_hindsight | 1.12 | [1.07, 1.17] | 0/8 | INFERIOR |
| pq kc:pa vs kc:mpp | 1.14 | [1.01, 1.29] | 0/8 | INFERIOR |
| pq all:mpp vs all:e:GRU | 0.976 | [0.853, 1.12] | 4/8 | UNRESOLVED |
| ev@40 alt: kc:mpp vs R005_sel | 0.998 | [0.99, 1.01] | 4/8 | NONINFERIOR |
| ev@40 alt: kc:mpp vs R005_bma | 0.998 | [0.989, 1.01] | 4/8 | NONINFERIOR |
| ev@40 alt: kc:mpp vs GRU | 0.883 | [0.529, 1.47] | 5/8 | UNRESOLVED |
| ev@40 alt: kc:mpp vs LOOM_full | 0.92 | [0.582, 1.46] | 4/8 | UNRESOLVED |
| ev@40 alt: kc:mpp vs minLOOMGRU | 1.19 | [0.763, 1.86] | 3/8 | UNRESOLVED |
| ev@40 alt: kc:mpp vs minESNGRU | 0.883 | [0.529, 1.47] | 5/8 | UNRESOLVED |
| ev@40 alt: all:mpp vs GRU | 0.776 | [0.597, 1.01] | 7/8 | NONINFERIOR |
| ev@40 alt: all:mpp vs minLOOMGRU | 1.05 | [0.818, 1.34] | 5/8 | UNRESOLVED |
| ev@40 alt: kc:pa vs kc:mpp | 1.15 | [0.916, 1.44] | 1/8 | UNRESOLVED |
| ev@40 u: kc:mpp vs R005_sel | 0.999 | [0.989, 1.01] | 4/8 | NONINFERIOR |
| ev@40 u: kc:mpp vs R005_bma | 0.999 | [0.989, 1.01] | 4/8 | NONINFERIOR |
| ev@40 u: kc:mpp vs GRU | 0.678 | [0.371, 1.24] | 6/8 | UNRESOLVED |
| ev@40 u: kc:mpp vs LOOM_full | 0.767 | [0.34, 1.73] | 4/8 | UNRESOLVED |
| ev@40 u: kc:mpp vs minLOOMGRU | 0.889 | [0.457, 1.73] | 4/8 | UNRESOLVED |
| ev@40 u: kc:mpp vs minESNGRU | 0.678 | [0.371, 1.24] | 6/8 | UNRESOLVED |
| ev@40 u: all:mpp vs GRU | 0.809 | [0.633, 1.03] | 8/8 | NONINFERIOR |
| ev@40 u: all:mpp vs minLOOMGRU | 1.06 | [0.838, 1.34] | 6/8 | UNRESOLVED |
| ev@40 u: kc:pa vs kc:mpp | 1.22 | [0.766, 1.93] | 3/8 | UNRESOLVED |

## E3 — 문맥 보존·재활성화 (전향 log MSE의 기하평균 → 비)

**ABA_hidden** (n = 8; 탄생 library 4.00, restart 4.38, 재활성화 6.25)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq B_first5: library:inf vs pool1 | 0.111 | [0.0371, 0.333] | 8/8 | SUPPORT |
| pq B_late: library:inf vs restart | 1.21 | [1.02, 1.44] | 0/8 | INFERIOR |
| pq ret_first5: library:inf vs restart | 0.17 | [0.0694, 0.416] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs pool1 | 0.0742 | [0.0217, 0.254] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs GRU_all | 0.648 | [0.153, 2.74] | 5/8 | UNRESOLVED |
| pq ret_first5: library:inf vs oracle_ctx | 1.55 | [0.872, 2.77] | 4/8 | UNRESOLVED |
| ev@41: library:inf vs restart:active | 0.188 | [0.0381, 0.928] | 8/8 | SUPPORT |
| ev@45: library:inf vs restart:active | 0.957 | [0.178, 5.16] | 4/8 | UNRESOLVED |

**ABA_noncomm** (n = 8; 탄생 library 2.00, restart 3.00, 재활성화 1.00)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq B_first5: library:inf vs pool1 | 0.0331 | [0.0245, 0.0447] | 8/8 | SUPPORT |
| pq B_late: library:inf vs restart | 1 | [1, 1] | 0/8 | NONINFERIOR |
| pq ret_first5: library:inf vs restart | 0.287 | [0.254, 0.323] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs pool1 | 0.0295 | [0.0254, 0.0342] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs GRU_all | 0.123 | [0.0777, 0.196] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs oracle_ctx | 1 | [1, 1] | 0/8 | NONINFERIOR |
| ev@41: library:inf vs restart:active | 0.0858 | [0.0486, 0.151] | 8/8 | SUPPORT |
| ev@45: library:inf vs restart:active | 0.581 | [0.494, 0.683] | 8/8 | SUPPORT |

**ABA_pend** (n = 8; 탄생 library 4.12, restart 4.88, 재활성화 8.62)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq B_first5: library:inf vs pool1 | 0.895 | [0.702, 1.14] | 3/8 | UNRESOLVED |
| pq B_late: library:inf vs restart | 0.656 | [0.442, 0.974] | 7/8 | SUPPORT |
| pq ret_first5: library:inf vs restart | 0.711 | [0.589, 0.859] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs pool1 | 0.843 | [0.74, 0.96] | 7/8 | SUPERIOR_SMALL |
| pq ret_first5: library:inf vs GRU_all | 1.39 | [1.13, 1.72] | 0/8 | INFERIOR |
| pq ret_first5: library:inf vs oracle_ctx | 0.927 | [0.784, 1.1] | 5/8 | NONINFERIOR |
| ev@41: library:inf vs restart:active | 6.63 | [0.466, 94.3] | 3/8 | UNRESOLVED |
| ev@45: library:inf vs restart:active | 7.15 | [0.425, 120] | 2/8 | UNRESOLVED |

**ABA_poly** (n = 8; 탄생 library 2.00, restart 3.00, 재활성화 1.00)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq B_first5: library:inf vs pool1 | 0.0316 | [0.0181, 0.0554] | 8/8 | SUPPORT |
| pq B_late: library:inf vs restart | 1 | [1, 1] | 0/8 | NONINFERIOR |
| pq ret_first5: library:inf vs restart | 0.272 | [0.194, 0.383] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs pool1 | 0.109 | [0.0431, 0.277] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs GRU_all | 0.711 | [0.63, 0.802] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs oracle_ctx | 1 | [1, 1] | 0/8 | NONINFERIOR |
| ev@41: library:inf vs restart:active | 0.0271 | [0.0024, 0.303] | 8/8 | SUPPORT |
| ev@45: library:inf vs restart:active | 0.433 | [0.326, 0.576] | 8/8 | SUPPORT |

**ABC_hidden** (n = 8; 탄생 library 5.12, restart 4.50, 재활성화 4.00)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq B_first5: library:inf vs pool1 | 0.111 | [0.0371, 0.333] | 8/8 | SUPPORT |
| pq B_late: library:inf vs restart | 1.21 | [1.02, 1.44] | 0/8 | INFERIOR |
| pq ret_first5: library:inf vs restart | 1.04 | [0.416, 2.58] | 2/8 | UNRESOLVED |
| pq ret_first5: library:inf vs pool1 | 0.208 | [0.0896, 0.481] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs GRU_all | 0.0974 | [0.0496, 0.191] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs oracle_ctx | 2.96 | [2.11, 4.15] | 0/8 | INFERIOR |
| ev@41: library:inf vs restart:active | 1.43 | [0.757, 2.71] | 1/8 | UNRESOLVED |
| ev@45: library:inf vs restart:active | 1.59 | [0.258, 9.83] | 1/8 | UNRESOLVED |

**ABC_noncomm** (n = 8; 탄생 library 3.00, restart 3.00, 재활성화 0.00)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq B_first5: library:inf vs pool1 | 0.0331 | [0.0245, 0.0447] | 8/8 | SUPPORT |
| pq B_late: library:inf vs restart | 1 | [1, 1] | 0/8 | NONINFERIOR |
| pq ret_first5: library:inf vs restart | 0.986 | [0.926, 1.05] | 3/8 | NONINFERIOR |
| pq ret_first5: library:inf vs pool1 | 0.0424 | [0.0285, 0.0633] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs GRU_all | 0.0342 | [0.0251, 0.0465] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs oracle_ctx | 2.34 | [2.09, 2.63] | 0/8 | INFERIOR |
| ev@41: library:inf vs restart:active | 1 | [1, 1] | 0/8 | NONINFERIOR |
| ev@45: library:inf vs restart:active | 1 | [1, 1] | 0/8 | NONINFERIOR |

**ABC_pend** (n = 8; 탄생 library 3.88, restart 5.25, 재활성화 8.38)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq B_first5: library:inf vs pool1 | 0.895 | [0.702, 1.14] | 3/8 | UNRESOLVED |
| pq B_late: library:inf vs restart | 0.656 | [0.442, 0.974] | 7/8 | SUPPORT |
| pq ret_first5: library:inf vs restart | 0.765 | [0.594, 0.985] | 6/8 | SUPPORT |
| pq ret_first5: library:inf vs pool1 | 0.852 | [0.731, 0.993] | 7/8 | SUPERIOR_SMALL |
| pq ret_first5: library:inf vs GRU_all | 1.23 | [1, 1.51] | 1/8 | INFERIOR |
| pq ret_first5: library:inf vs oracle_ctx | 0.616 | [0.431, 0.879] | 7/8 | SUPPORT |
| ev@41: library:inf vs restart:active | 3.84 | [0.348, 42.3] | 4/8 | UNRESOLVED |
| ev@45: library:inf vs restart:active | 3.12 | [0.432, 22.6] | 4/8 | UNRESOLVED |

**ABC_poly** (n = 8; 탄생 library 3.00, restart 3.00, 재활성화 0.00)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq B_first5: library:inf vs pool1 | 0.0316 | [0.0181, 0.0554] | 8/8 | SUPPORT |
| pq B_late: library:inf vs restart | 1 | [1, 1] | 0/8 | NONINFERIOR |
| pq ret_first5: library:inf vs restart | 0.894 | [0.797, 1] | 4/8 | NONINFERIOR |
| pq ret_first5: library:inf vs pool1 | 0.0432 | [0.0242, 0.0772] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs GRU_all | 0.0358 | [0.0228, 0.0562] | 8/8 | SUPPORT |
| pq ret_first5: library:inf vs oracle_ctx | 2.15 | [1.84, 2.52] | 0/8 | INFERIOR |
| ev@41: library:inf vs restart:active | 1 | [1, 1] | 0/8 | NONINFERIOR |
| ev@45: library:inf vs restart:active | 1 | [1, 1] | 0/8 | NONINFERIOR |

**drift_hidden** (n = 8; 탄생 library 6.62, restart 6.38, 재활성화 9.62)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq drift: library:inf vs restart | 1.21 | [1.07, 1.37] | 0/8 | INFERIOR |
| pq drift: library:inf vs pool1 | 0.341 | [0.209, 0.557] | 8/8 | SUPPORT |
| pq drift: library:inf vs window10 | 0.818 | [0.59, 1.13] | 6/8 | UNRESOLVED |
| pq drift: library:inf vs GRU_all | 0.204 | [0.119, 0.349] | 8/8 | SUPPORT |
| pq post: library:inf vs restart | 1.41 | [1.21, 1.64] | 0/8 | INFERIOR |
| ev@45: library:inf vs restart:active | 1.88 | [1.13, 3.13] | 1/8 | INFERIOR |

**drift_noncomm** (n = 8; 탄생 library 3.12, restart 3.12, 재활성화 0.00)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq drift: library:inf vs restart | 1 | [0.999, 1] | 1/8 | NONINFERIOR |
| pq drift: library:inf vs pool1 | 0.377 | [0.259, 0.549] | 7/8 | SUPPORT |
| pq drift: library:inf vs window10 | 1.16 | [0.814, 1.66] | 3/8 | UNRESOLVED |
| pq drift: library:inf vs GRU_all | 0.206 | [0.139, 0.305] | 8/8 | SUPPORT |
| pq post: library:inf vs restart | 1 | [1, 1] | 0/8 | NONINFERIOR |
| ev@45: library:inf vs restart:active | 1.02 | [0.975, 1.07] | 2/8 | NONINFERIOR |

**drift_pend** (n = 8; 탄생 library 3.12, restart 4.00, 재활성화 8.12)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq drift: library:inf vs restart | 0.755 | [0.608, 0.938] | 5/8 | SUPPORT |
| pq drift: library:inf vs pool1 | 0.938 | [0.843, 1.04] | 5/8 | NONINFERIOR |
| pq drift: library:inf vs window10 | 0.929 | [0.806, 1.07] | 6/8 | NONINFERIOR |
| pq drift: library:inf vs GRU_all | 0.88 | [0.753, 1.03] | 6/8 | NONINFERIOR |
| pq post: library:inf vs restart | 0.661 | [0.391, 1.12] | 7/8 | UNRESOLVED |
| ev@45: library:inf vs restart:active | 0.728 | [0.214, 2.48] | 3/8 | UNRESOLVED |

**drift_poly** (n = 8; 탄생 library 3.00, restart 3.00, 재활성화 0.25)

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq drift: library:inf vs restart | 1.02 | [0.982, 1.05] | 0/8 | NONINFERIOR |
| pq drift: library:inf vs pool1 | 0.445 | [0.296, 0.668] | 7/8 | SUPPORT |
| pq drift: library:inf vs window10 | 0.907 | [0.639, 1.29] | 6/8 | UNRESOLVED |
| pq drift: library:inf vs GRU_all | 0.258 | [0.152, 0.44] | 8/8 | SUPPORT |
| pq post: library:inf vs restart | 1.03 | [0.986, 1.07] | 1/8 | NONINFERIOR |
| ev@45: library:inf vs restart:active | 0.974 | [0.915, 1.04] | 1/8 | NONINFERIOR |

## E2 — 가설 조건 탐구 (행동하는 Core의 풀 mpp, 평가자 NMSE)

**gate** (root 5; 숨은 상태 식별 정확도 KCon: hcd 0.866, hcd_op 0.936, info 0.938, r005 0.952, uniform 0.944)

| 평가 | uniform | info | r005 | hcd_op | hcd | GRUy(uniform) | GRUy(hcd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| u | 0.1442 | 0.1494 | 0.1383 | 0.146 | 0.1158 | 0.151 | 0.1505 |
| shift | 0.298 | 0.2838 | 0.253 | 0.1529 | 0.1299 | 0.2915 | 0.1563 |
| charge | 0.7752 | 0.4848 | 0.4701 | 0.3353 | 0.1904 | 0.8527 | 0.1875 |
| 결정 과제 | 0.09664 | 0.1327 | 0.1087 | 0.119 | 0.09299 | — | — |
| 이후 학습 (전향) | 0.06301 | 0.07821 | 0.07403 | 0.07539 | 0.07386 | — | — |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| u: hcd vs info (KCon mpp) | 0.775 | [0.62, 0.97] | 4/5 | SUPPORT |
| u: hcd vs r005 (KCon mpp) | 0.837 | [0.659, 1.06] | 4/5 | NONINFERIOR |
| u: hcd vs hcd_op (KCon mpp) | 0.793 | [0.73, 0.862] | 5/5 | SUPPORT |
| u: hcd vs uniform (KCon mpp) | 0.803 | [0.517, 1.25] | 4/5 | UNRESOLVED |
| u: A experience hcd (GRUy vs GRUy uniform) | 0.997 | [0.578, 1.72] | 1/5 | UNRESOLVED |
| u: B structure hcd (KCy mpp vs GRUy) | 0.85 | [0.585, 1.24] | 4/5 | UNRESOLVED |
| u: C interaction hcd (KCon vs KCy) | 0.904 | [0.83, 0.985] | 4/5 | SUPERIOR_SMALL |
| shift: hcd vs info (KCon mpp) | 0.458 | [0.303, 0.692] | 5/5 | SUPPORT |
| shift: hcd vs r005 (KCon mpp) | 0.513 | [0.291, 0.904] | 5/5 | SUPPORT |
| shift: hcd vs hcd_op (KCon mpp) | 0.85 | [0.665, 1.09] | 4/5 | NONINFERIOR |
| shift: hcd vs uniform (KCon mpp) | 0.436 | [0.197, 0.964] | 5/5 | SUPPORT |
| shift: A experience hcd (GRUy vs GRUy uniform) | 0.536 | [0.239, 1.2] | 5/5 | UNRESOLVED |
| shift: B structure hcd (KCy mpp vs GRUy) | 0.893 | [0.792, 1.01] | 5/5 | NONINFERIOR |
| shift: C interaction hcd (KCon vs KCy) | 0.931 | [0.794, 1.09] | 3/5 | NONINFERIOR |
| ctrl: hcd vs uniform | 0.962 | [0.531, 1.74] | 3/5 | UNRESOLVED |
| D later pq: hcd KCon vs uniform KCon | 1.17 | [0.917, 1.5] | 2/5 | UNRESOLVED |
| D later pq: hcd KCon vs KCy | 0.948 | [0.829, 1.08] | 3/5 | NONINFERIOR |
| ctrl: hcd_op vs uniform | 1.23 | [0.682, 2.22] | 2/5 | UNRESOLVED |
| D later pq: hcd_op KCon vs uniform KCon | 1.2 | [1.01, 1.42] | 1/5 | INFERIOR |
| D later pq: hcd_op KCon vs KCy | 1.09 | [0.807, 1.46] | 3/5 | UNRESOLVED |
| ctrl: info vs uniform | 1.37 | [0.802, 2.35] | 2/5 | UNRESOLVED |

**modek** (root 5; 숨은 상태 식별 정확도 KCon: hcd 0.728, hcd_op 0.712, info 0.636, r005 0.72, uniform 0.704)

| 평가 | uniform | info | r005 | hcd_op | hcd | GRUy(uniform) | GRUy(hcd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| u | 0.2855 | 0.4577 | 0.339 | 0.2881 | 0.2708 | 0.3639 | 0.4016 |
| shift | 0.4084 | 0.4648 | 0.3988 | 0.3654 | 0.4834 | 0.6714 | 0.6201 |
| 결정 과제 | 0.2581 | 0.6864 | 0.3084 | 0.2062 | 0.248 | — | — |
| 이후 학습 (전향) | 0.3339 | 0.5572 | 0.4529 | 0.3626 | 0.3782 | — | — |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| u: hcd vs info (KCon mpp) | 0.592 | [0.435, 0.805] | 5/5 | SUPPORT |
| u: hcd vs r005 (KCon mpp) | 0.799 | [0.612, 1.04] | 4/5 | NONINFERIOR |
| u: hcd vs hcd_op (KCon mpp) | 0.94 | [0.551, 1.6] | 2/5 | UNRESOLVED |
| u: hcd vs uniform (KCon mpp) | 0.949 | [0.811, 1.11] | 3/5 | UNRESOLVED |
| u: A experience hcd (GRUy vs GRUy uniform) | 1.1 | [0.683, 1.78] | 2/5 | UNRESOLVED |
| u: B structure hcd (KCy mpp vs GRUy) | 0.676 | [0.295, 1.55] | 4/5 | UNRESOLVED |
| u: C interaction hcd (KCon vs KCy) | 0.997 | [0.951, 1.05] | 1/5 | NONINFERIOR |
| shift: hcd vs info (KCon mpp) | 1.04 | [0.541, 2] | 2/5 | UNRESOLVED |
| shift: hcd vs r005 (KCon mpp) | 1.21 | [0.711, 2.07] | 2/5 | UNRESOLVED |
| shift: hcd vs hcd_op (KCon mpp) | 1.32 | [0.742, 2.36] | 2/5 | UNRESOLVED |
| shift: hcd vs uniform (KCon mpp) | 1.18 | [0.567, 2.47] | 2/5 | UNRESOLVED |
| shift: A experience hcd (GRUy vs GRUy uniform) | 0.924 | [0.834, 1.02] | 4/5 | NONINFERIOR |
| shift: B structure hcd (KCy mpp vs GRUy) | 0.811 | [0.212, 3.1] | 2/5 | UNRESOLVED |
| shift: C interaction hcd (KCon vs KCy) | 0.961 | [0.848, 1.09] | 3/5 | NONINFERIOR |
| ctrl: hcd vs uniform | 0.961 | [0.296, 3.11] | 2/5 | UNRESOLVED |
| D later pq: hcd KCon vs uniform KCon | 1.13 | [0.892, 1.44] | 2/5 | UNRESOLVED |
| D later pq: hcd KCon vs KCy | 1 | [0.983, 1.02] | 4/5 | NONINFERIOR |
| ctrl: hcd_op vs uniform | 0.799 | [0.487, 1.31] | 4/5 | UNRESOLVED |
| D later pq: hcd_op KCon vs uniform KCon | 1.09 | [0.737, 1.6] | 4/5 | UNRESOLVED |
| D later pq: hcd_op KCon vs KCy | 1.01 | [0.931, 1.11] | 3/5 | UNRESOLVED |
| ctrl: info vs uniform | 2.66 | [0.648, 10.9] | 1/5 | UNRESOLVED |

**pend** (root 5; 숨은 상태 식별 정확도 KCon: hcd —, hcd_op —, info —, r005 —, uniform —)

| 평가 | uniform | info | r005 | hcd_op | hcd | GRUy(uniform) | GRUy(hcd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| u | 0.075 | 0.07376 | 0.05103 | 0.03269 | 0.02705 | 0.06783 | 0.041 |
| shift | 0.6775 | 0.1343 | 0.1334 | 0.08189 | 0.1641 | 0.3614 | 0.192 |
| 결정 과제 | 0.00802 | 0.01335 | 0.01461 | 0.01144 | 0.01525 | — | — |
| 이후 학습 (전향) | 0.01669 | 0.02467 | 0.02878 | 0.0239 | 0.02486 | — | — |

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| u: hcd vs info (KCon mpp) | 0.367 | [0.178, 0.757] | 5/5 | SUPPORT |
| u: hcd vs r005 (KCon mpp) | 0.53 | [0.176, 1.6] | 4/5 | UNRESOLVED |
| u: hcd vs hcd_op (KCon mpp) | 0.828 | [0.255, 2.69] | 2/5 | UNRESOLVED |
| u: hcd vs uniform (KCon mpp) | 0.361 | [0.0491, 2.65] | 4/5 | UNRESOLVED |
| u: A experience hcd (GRUy vs GRUy uniform) | 0.605 | [0.139, 2.62] | 3/5 | UNRESOLVED |
| u: B structure hcd (KCy mpp vs GRUy) | 0.66 | [0.389, 1.12] | 4/5 | UNRESOLVED |
| u: C interaction hcd (KCon vs KCy) | 0.999 | [0.704, 1.42] | 2/5 | UNRESOLVED |
| shift: hcd vs info (KCon mpp) | 1.22 | [0.555, 2.69] | 1/5 | UNRESOLVED |
| shift: hcd vs r005 (KCon mpp) | 1.23 | [0.432, 3.5] | 2/5 | UNRESOLVED |
| shift: hcd vs hcd_op (KCon mpp) | 2 | [1.11, 3.62] | 0/5 | INFERIOR |
| shift: hcd vs uniform (KCon mpp) | 0.242 | [0.0233, 2.52] | 3/5 | UNRESOLVED |
| shift: A experience hcd (GRUy vs GRUy uniform) | 0.531 | [0.335, 0.844] | 5/5 | SUPPORT |
| shift: B structure hcd (KCy mpp vs GRUy) | 0.844 | [0.329, 2.17] | 2/5 | UNRESOLVED |
| shift: C interaction hcd (KCon vs KCy) | 1.01 | [0.644, 1.59] | 3/5 | UNRESOLVED |
| ctrl: hcd vs uniform | 1.9 | [0.772, 4.68] | 1/5 | UNRESOLVED |
| D later pq: hcd KCon vs uniform KCon | 1.49 | [0.552, 4.02] | 2/5 | UNRESOLVED |
| D later pq: hcd KCon vs KCy | 0.953 | [0.662, 1.37] | 2/5 | UNRESOLVED |
| ctrl: hcd_op vs uniform | 1.43 | [0.496, 4.1] | 2/5 | UNRESOLVED |
| D later pq: hcd_op KCon vs uniform KCon | 1.43 | [0.685, 2.99] | 2/5 | UNRESOLVED |
| D later pq: hcd_op KCon vs KCy | 0.945 | [0.669, 1.33] | 3/5 | UNRESOLVED |
| ctrl: info vs uniform | 1.66 | [0.392, 7.06] | 2/5 | UNRESOLVED |

## E4 — 기능적 재사용

**pendfam** (생애열 8)

| 비교 | 비 | 95% 구간 | 승/단위 | 판정 |
|---|---:|---|---:|---|
| family pq2-5: functional vs fresh | 1.06 | [0.921, 1.23] | 4/8 | UNRESOLVED |
| family pqall: functional vs fresh | 0.799 | [0.617, 1.03] | 7/8 | NONINFERIOR |
| family ev@3: functional vs fresh | 1.05 | [0.879, 1.25] | 3/8 | UNRESOLVED |
| family ev@5: functional vs fresh | 0.702 | [0.431, 1.14] | 7/8 | UNRESOLVED |
| family ev@20: functional vs fresh | 0.684 | [0.476, 0.984] | 7/8 | SUPPORT |
| family pq2-5: functional vs replay | 0.425 | [0.202, 0.892] | 6/8 | SUPPORT |
| family pqall: functional vs replay | 0.305 | [0.193, 0.482] | 8/8 | SUPPORT |
| family ev@3: functional vs replay | 0.675 | [0.459, 0.994] | 6/8 | SUPPORT |
| family ev@5: functional vs replay | 0.451 | [0.25, 0.813] | 8/8 | SUPPORT |
| family ev@20: functional vs replay | 0.409 | [0.197, 0.852] | 7/8 | SUPPORT |
| family pq2-5: functional vs template | 1.06 | [0.921, 1.23] | 4/8 | UNRESOLVED |
| family pqall: functional vs template | 0.98 | [0.908, 1.06] | 4/8 | NONINFERIOR |
| family ev@3: functional vs template | 1.05 | [0.879, 1.25] | 3/8 | UNRESOLVED |
| family ev@5: functional vs template | 1 | [0.957, 1.05] | 4/8 | NONINFERIOR |
| family ev@20: functional vs template | 0.988 | [0.901, 1.08] | 3/8 | NONINFERIOR |
| family pq2-5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family pq2-5: replay vs fresh | 2.5 | [1.17, 5.37] | 1/8 | INFERIOR |
| probe pq2-5: functional vs fresh | 1.27 | [1.01, 1.6] | 0/8 | INFERIOR |
| probe pq2-5: replay vs fresh | 23.7 | [6.14, 91.2] | 0/8 | INFERIOR |
| probe pq2-5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@3: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@3: replay vs fresh | 1.55 | [0.92, 2.61] | 2/8 | UNRESOLVED |
| probe ev@3: functional vs fresh | 1.2 | [0.991, 1.46] | 0/8 | UNRESOLVED |
| probe ev@3: replay vs fresh | 56.1 | [8.47, 372] | 0/8 | INFERIOR |
| probe ev@3: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@5: template vs fresh | 0.7 | [0.426, 1.15] | 4/8 | UNRESOLVED |
| family ev@5: replay vs fresh | 1.56 | [1, 2.42] | 2/8 | INFERIOR |
| probe ev@5: functional vs fresh | 0.696 | [0.2, 2.42] | 5/8 | UNRESOLVED |
| probe ev@5: replay vs fresh | 36.5 | [8.96, 149] | 0/8 | INFERIOR |
| probe ev@5: template vs fresh | 0.494 | [0.159, 1.54] | 3/8 | UNRESOLVED |
| family ev@20: template vs fresh | 0.693 | [0.514, 0.934] | 8/8 | SUPPORT |
| family ev@20: replay vs fresh | 1.67 | [0.999, 2.8] | 2/8 | UNRESOLVED |
| probe ev@20: functional vs fresh | 0.983 | [0.618, 1.56] | 4/8 | UNRESOLVED |
| probe ev@20: replay vs fresh | 531 | [261, 1.08e+03] | 0/8 | INFERIOR |
| probe ev@20: template vs fresh | 0.983 | [0.618, 1.56] | 2/8 | UNRESOLVED |

첫 LIVE 좌표 에피소드 (생애 2–4): fresh: 24/24 형성, 평균 9.0; replay: 24/24 형성, 평균 9.0; template: 23/24 형성, 평균 7.2; functional: 23/24 형성, 평균 7.2; functional_noperm: 23/24 형성, 평균 7.2

**permcomm** (생애열 8)

| 비교 | 비 | 95% 구간 | 승/단위 | 판정 |
|---|---:|---|---:|---|
| family pq2-5: functional vs fresh | 1.03 | [0.961, 1.11] | 3/8 | UNRESOLVED |
| family pqall: functional vs fresh | 1.06 | [1.02, 1.1] | 0/8 | INFERIOR |
| family ev@3: functional vs fresh | 1.42 | [1.12, 1.79] | 0/8 | INFERIOR |
| family ev@5: functional vs fresh | 1.58 | [1.28, 1.95] | 0/8 | INFERIOR |
| family ev@20: functional vs fresh | 1.31 | [1.17, 1.46] | 0/8 | INFERIOR |
| family pq2-5: functional vs replay | 0.0214 | [0.0107, 0.0428] | 8/8 | SUPPORT |
| family pqall: functional vs replay | 0.0261 | [0.0142, 0.048] | 8/8 | SUPPORT |
| family ev@3: functional vs replay | 0.0057 | [0.0025, 0.0131] | 8/8 | SUPPORT |
| family ev@5: functional vs replay | 0.0052 | [0.0023, 0.0115] | 8/8 | SUPPORT |
| family ev@20: functional vs replay | 0.0054 | [0.0026, 0.011] | 8/8 | SUPPORT |
| family pq2-5: functional vs template | 1.03 | [0.961, 1.11] | 3/8 | UNRESOLVED |
| family pqall: functional vs template | 1.06 | [1.02, 1.1] | 0/8 | INFERIOR |
| family ev@3: functional vs template | 1.42 | [1.12, 1.79] | 0/8 | INFERIOR |
| family ev@5: functional vs template | 1.58 | [1.28, 1.95] | 0/8 | INFERIOR |
| family ev@20: functional vs template | 1.31 | [1.17, 1.46] | 0/8 | INFERIOR |
| family pq2-5: functional vs functional_noperm | 1.02 | [0.954, 1.1] | 4/8 | NONINFERIOR |
| family pqall: functional vs functional_noperm | 1.05 | [1.02, 1.09] | 0/8 | INFERIOR |
| family ev@3: functional vs functional_noperm | 1.44 | [1.13, 1.83] | 0/8 | INFERIOR |
| family ev@5: functional vs functional_noperm | 1.55 | [1.27, 1.9] | 0/8 | INFERIOR |
| family ev@20: functional vs functional_noperm | 1.3 | [1.17, 1.45] | 0/8 | INFERIOR |
| family pq2-5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family pq2-5: replay vs fresh | 48.2 | [25.3, 91.8] | 0/8 | INFERIOR |
| probe pq2-5: functional vs fresh | 1 | [1, 1] | 0/8 | INFERIOR |
| probe pq2-5: replay vs fresh | 130 | [103, 163] | 0/8 | INFERIOR |
| probe pq2-5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@3: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@3: replay vs fresh | 250 | [127, 490] | 0/8 | INFERIOR |
| probe ev@3: functional vs fresh | 1 | [1, 1] | 2/8 | INFERIOR |
| probe ev@3: replay vs fresh | 571 | [420, 776] | 0/8 | INFERIOR |
| probe ev@3: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@5: replay vs fresh | 304 | [157, 587] | 0/8 | INFERIOR |
| probe ev@5: functional vs fresh | 1 | [1, 1] | 1/8 | NONINFERIOR |
| probe ev@5: replay vs fresh | 650 | [475, 888] | 0/8 | INFERIOR |
| probe ev@5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@20: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@20: replay vs fresh | 243 | [125, 474] | 0/8 | INFERIOR |
| probe ev@20: functional vs fresh | 1 | [1, 1] | 2/8 | NONINFERIOR |
| probe ev@20: replay vs fresh | 570 | [395, 823] | 0/8 | INFERIOR |
| probe ev@20: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |

첫 LIVE 좌표 에피소드 (생애 2–4): fresh: 2/24 형성, 평균 7.0; replay: 2/24 형성, 평균 7.0; template: 2/24 형성, 평균 7.0; functional: 2/24 형성, 평균 7.0; functional_noperm: 2/24 형성, 평균 7.0

**permpoly** (생애열 8)

| 비교 | 비 | 95% 구간 | 승/단위 | 판정 |
|---|---:|---|---:|---|
| family pq2-5: functional vs fresh | 0.957 | [0.811, 1.13] | 3/8 | UNRESOLVED |
| family pqall: functional vs fresh | 0.947 | [0.899, 0.996] | 7/8 | SUPERIOR_SMALL |
| family ev@3: functional vs fresh | 0.935 | [0.75, 1.17] | 5/8 | UNRESOLVED |
| family ev@5: functional vs fresh | 0.133 | [0.0462, 0.385] | 8/8 | SUPPORT |
| family ev@20: functional vs fresh | 2.21 | [1.57, 3.12] | 0/8 | INFERIOR |
| family pq2-5: functional vs replay | 0.116 | [0.0693, 0.193] | 8/8 | SUPPORT |
| family pqall: functional vs replay | 0.0877 | [0.0632, 0.122] | 8/8 | SUPPORT |
| family ev@3: functional vs replay | 0.159 | [0.0657, 0.386] | 8/8 | SUPPORT |
| family ev@5: functional vs replay | 0.0269 | [0.0114, 0.0636] | 8/8 | SUPPORT |
| family ev@20: functional vs replay | 0.0176 | [0.0108, 0.0287] | 8/8 | SUPPORT |
| family pq2-5: functional vs template | 0.957 | [0.811, 1.13] | 3/8 | UNRESOLVED |
| family pqall: functional vs template | 1.08 | [1.02, 1.15] | 1/8 | INFERIOR |
| family ev@3: functional vs template | 0.935 | [0.75, 1.17] | 5/8 | UNRESOLVED |
| family ev@5: functional vs template | 1.34 | [0.929, 1.94] | 2/8 | UNRESOLVED |
| family ev@20: functional vs template | 2.05 | [1.53, 2.76] | 0/8 | INFERIOR |
| family pq2-5: functional vs functional_noperm | 0.911 | [0.764, 1.09] | 5/8 | NONINFERIOR |
| family pqall: functional vs functional_noperm | 1.06 | [1.01, 1.12] | 1/8 | INFERIOR |
| family ev@3: functional vs functional_noperm | 0.993 | [0.779, 1.27] | 3/8 | UNRESOLVED |
| family ev@5: functional vs functional_noperm | 1.3 | [0.985, 1.7] | 2/8 | UNRESOLVED |
| family ev@20: functional vs functional_noperm | 2 | [1.49, 2.69] | 0/8 | INFERIOR |
| family pq2-5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family pq2-5: replay vs fresh | 8.27 | [5.26, 13] | 0/8 | INFERIOR |
| probe pq2-5: functional vs fresh | 1.03 | [0.976, 1.09] | 2/8 | NONINFERIOR |
| probe pq2-5: replay vs fresh | 9.43 | [2.65, 33.6] | 1/8 | INFERIOR |
| probe pq2-5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@3: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@3: replay vs fresh | 5.87 | [2.69, 12.8] | 0/8 | INFERIOR |
| probe ev@3: functional vs fresh | 1.04 | [0.944, 1.15] | 3/8 | UNRESOLVED |
| probe ev@3: replay vs fresh | 1.71 | [0.859, 3.42] | 1/8 | UNRESOLVED |
| probe ev@3: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@5: template vs fresh | 0.0995 | [0.0293, 0.338] | 8/8 | SUPPORT |
| family ev@5: replay vs fresh | 4.96 | [2.5, 9.85] | 0/8 | INFERIOR |
| probe ev@5: functional vs fresh | 1 | [1, 1] | 3/8 | NONINFERIOR |
| probe ev@5: replay vs fresh | 1.67 | [0.781, 3.59] | 3/8 | UNRESOLVED |
| probe ev@5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@20: template vs fresh | 1.08 | [0.907, 1.28] | 3/8 | UNRESOLVED |
| family ev@20: replay vs fresh | 126 | [75.6, 209] | 0/8 | INFERIOR |
| probe ev@20: functional vs fresh | 1.1 | [0.861, 1.41] | 3/8 | UNRESOLVED |
| probe ev@20: replay vs fresh | 3.55 | [1.7, 7.4] | 0/8 | INFERIOR |
| probe ev@20: template vs fresh | 1.1 | [0.861, 1.41] | 3/8 | UNRESOLVED |

첫 LIVE 좌표 에피소드 (생애 2–4): fresh: 24/24 형성, 평균 7.7; replay: 24/24 형성, 평균 7.7; template: 24/24 형성, 평균 5.6; functional: 24/24 형성, 평균 5.6; functional_noperm: 24/24 형성, 평균 5.6

**polyfam** (생애열 8)

| 비교 | 비 | 95% 구간 | 승/단위 | 판정 |
|---|---:|---|---:|---|
| family pq2-5: functional vs fresh | 1.2 | [0.986, 1.47] | 2/8 | UNRESOLVED |
| family pqall: functional vs fresh | 0.924 | [0.839, 1.02] | 7/8 | NONINFERIOR |
| family ev@3: functional vs fresh | 1.11 | [0.737, 1.68] | 4/8 | UNRESOLVED |
| family ev@5: functional vs fresh | 0.271 | [0.0876, 0.838] | 7/8 | SUPPORT |
| family ev@20: functional vs fresh | 1 | [1, 1] | 4/8 | NONINFERIOR |
| family pq2-5: functional vs replay | 0.043 | [0.0177, 0.104] | 8/8 | SUPPORT |
| family pqall: functional vs replay | 0.0333 | [0.0238, 0.0467] | 8/8 | SUPPORT |
| family ev@3: functional vs replay | 0.0263 | [0.0084, 0.0821] | 8/8 | SUPPORT |
| family ev@5: functional vs replay | 0.008 | [0.0036, 0.0177] | 8/8 | SUPPORT |
| family ev@20: functional vs replay | 0.0024 | [0.0012, 0.0045] | 8/8 | SUPPORT |
| family pq2-5: functional vs template | 1.2 | [0.986, 1.47] | 2/8 | UNRESOLVED |
| family pqall: functional vs template | 1.03 | [0.998, 1.07] | 2/8 | NONINFERIOR |
| family ev@3: functional vs template | 1.11 | [0.737, 1.68] | 4/8 | UNRESOLVED |
| family ev@5: functional vs template | 1.01 | [0.985, 1.04] | 3/8 | NONINFERIOR |
| family ev@20: functional vs template | 1 | [1, 1] | 2/8 | NONINFERIOR |
| family pq2-5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family pq2-5: replay vs fresh | 28 | [10.9, 71.6] | 0/8 | INFERIOR |
| probe pq2-5: functional vs fresh | 1.06 | [0.93, 1.2] | 1/8 | UNRESOLVED |
| probe pq2-5: replay vs fresh | 15.7 | [4.83, 50.9] | 0/8 | INFERIOR |
| probe pq2-5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@3: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@3: replay vs fresh | 42.4 | [11, 164] | 0/8 | INFERIOR |
| probe ev@3: functional vs fresh | 0.998 | [0.994, 1] | 4/8 | NONINFERIOR |
| probe ev@3: replay vs fresh | 2.45 | [1.07, 5.62] | 1/8 | INFERIOR |
| probe ev@3: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@5: template vs fresh | 0.268 | [0.087, 0.827] | 6/8 | SUPPORT |
| family ev@5: replay vs fresh | 34 | [10.6, 109] | 0/8 | INFERIOR |
| probe ev@5: functional vs fresh | 1 | [1, 1] | 5/8 | NONINFERIOR |
| probe ev@5: replay vs fresh | 2.1 | [0.927, 4.77] | 1/8 | UNRESOLVED |
| probe ev@5: template vs fresh | 1 | [1, 1] | 0/8 | NONINFERIOR |
| family ev@20: template vs fresh | 1 | [1, 1] | 4/8 | NONINFERIOR |
| family ev@20: replay vs fresh | 424 | [222, 810] | 0/8 | INFERIOR |
| probe ev@20: functional vs fresh | 1.06 | [0.965, 1.17] | 4/8 | UNRESOLVED |
| probe ev@20: replay vs fresh | 3.12 | [1.63, 5.95] | 0/8 | INFERIOR |
| probe ev@20: template vs fresh | 1.06 | [0.965, 1.17] | 0/8 | UNRESOLVED |

첫 LIVE 좌표 에피소드 (생애 2–4): fresh: 23/24 형성, 평균 8.3; replay: 23/24 형성, 평균 8.3; template: 23/24 형성, 평균 7.0; functional: 23/24 형성, 평균 7.0; functional_noperm: 23/24 형성, 평균 7.0

## E5 — 합성과 법칙

**E5a cubic** (n = 8): LIVE 합성 좌표 root별 [0, 1, 1, 1, 0, 0, 1, 0], 종류 [['cprod([prod(0,0)],x1)'], ['cprod([prod(0,0)],x1)'], ['cprod([prod(0,0)],x1)'], ['cprod([prod(0,0)],x1)']]

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq21-40: compose vs base | 0.925 | [0.8, 1.07] | 3/8 | NONINFERIOR |
| ev@10: compose vs base | 0.945 | [0.825, 1.08] | 1/8 | NONINFERIOR |
| ev@20: compose vs base | 0.752 | [0.46, 1.23] | 3/8 | UNRESOLVED |
| ev@40: compose vs base | 0.728 | [0.452, 1.17] | 4/8 | UNRESOLVED |

**E5a memsq** (n = 8): LIVE 합성 좌표 root별 [0, 0, 0, 0, 1, 1, 0, 0], 종류 [['cmem0.91([prod(0,0)])'], ['cmem0.78([prod(0,0)])']]

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq21-40: compose vs base | 0.915 | [0.785, 1.07] | 4/8 | NONINFERIOR |
| ev@10: compose vs base | 1.04 | [0.766, 1.42] | 1/8 | UNRESOLVED |
| ev@20: compose vs base | 1.06 | [0.685, 1.64] | 1/8 | UNRESOLVED |
| ev@40: compose vs base | 0.609 | [0.281, 1.32] | 4/8 | UNRESOLVED |

**E5a poly** (n = 8): LIVE 합성 좌표 root별 [0, 1, 0, 0, 0, 0, 0, 0], 종류 [['cprod([prod(0,0)],x0)']]

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq21-40: compose vs base | 1 | [0.999, 1] | 0/8 | NONINFERIOR |
| ev@10: compose vs base | 0.898 | [0.696, 1.16] | 1/8 | UNRESOLVED |
| ev@20: compose vs base | 1.05 | [0.932, 1.19] | 0/8 | UNRESOLVED |
| ev@40: compose vs base | 1 | [1, 1] | 0/8 | NONINFERIOR |

| E5b 세계 | 정책 | 정답 조건 집합 | 거짓 공통 법칙 | n |
|---|---|---:|---:|---:|
| condconserve | hcd_law | 0.375 | 0.000 | 8 |
| condconserve | r005_active | 0.625 | 0.000 | 8 |
| condconserve | uniform | 0.125 | 0.000 | 8 |
| conserve | hcd_law | 0.750 | 0.000 | 8 |
| conserve | r005_active | 0.625 | 0.000 | 8 |
| conserve | uniform | 0.375 | 0.000 | 8 |
| nonconserve | hcd_law | 0.875 | 0.125 | 8 |
| nonconserve | r005_active | 0.875 | 0.125 | 8 |
| nonconserve | uniform | 1.000 | 0.000 | 8 |

## E6 — 통합 순환

**hidden** (root 6; 상태 식별 {'full': {}, 'parent_off': {}, 'passive': {}, 'wrong': {}}; 평균 {'full:n_ctx': 2.8333333333333335, 'full:reactivations': 3.3333333333333335, 'full:rounds_conflict': 2.6666666666666665, 'parent_off:n_ctx': 1.0, 'parent_off:reactivations': 0.0, 'parent_off:rounds_conflict': 0.0, 'passive:n_ctx': 2.6666666666666665, 'passive:reactivations': 2.5, 'passive:rounds_conflict': 4.0, 'wrong:n_ctx': 2.1666666666666665, 'wrong:reactivations': 1.6666666666666667, 'wrong:rounds_conflict': 1.8333333333333333})

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq all: full vs parent_off | 0.444 | [0.266, 0.741] | 6/6 | SUPPORT |
| pq A1: full vs parent_off | 0.766 | [0.475, 1.24] | 5/6 | UNRESOLVED |
| pq B_first3: full vs parent_off | 0.931 | [0.564, 1.54] | 3/6 | UNRESOLVED |
| pq B: full vs parent_off | 0.596 | [0.242, 1.47] | 4/6 | UNRESOLVED |
| pq A2_first3: full vs parent_off | 0.347 | [0.121, 0.998] | 5/6 | SUPPORT |
| pq A2: full vs parent_off | 0.167 | [0.0639, 0.438] | 6/6 | SUPPORT |
| ev@13: full vs parent_off | 0.505 | [0.267, 0.955] | 5/6 | SUPPORT |
| ev@23: full vs parent_off | 0.387 | [0.239, 0.627] | 6/6 | SUPPORT |
| ev@30: full vs parent_off | 0.3 | [0.118, 0.759] | 6/6 | SUPPORT |
| pq all: full vs wrong | 0.423 | [0.219, 0.816] | 5/6 | SUPPORT |
| pq A1: full vs wrong | 0.194 | [0.0984, 0.38] | 6/6 | SUPPORT |
| pq B_first3: full vs wrong | 1.06 | [0.613, 1.85] | 2/6 | UNRESOLVED |
| pq B: full vs wrong | 0.815 | [0.364, 1.82] | 3/6 | UNRESOLVED |
| pq A2_first3: full vs wrong | 0.409 | [0.078, 2.14] | 4/6 | UNRESOLVED |
| pq A2: full vs wrong | 0.293 | [0.0889, 0.963] | 5/6 | SUPPORT |
| ev@13: full vs wrong | 0.697 | [0.427, 1.14] | 5/6 | UNRESOLVED |
| ev@23: full vs wrong | 0.344 | [0.143, 0.827] | 5/6 | SUPPORT |
| ev@30: full vs wrong | 0.535 | [0.228, 1.25] | 5/6 | UNRESOLVED |
| pq all: full vs passive | 1.89 | [1.14, 3.15] | 1/6 | INFERIOR |
| pq A1: full vs passive | 1.88 | [1.12, 3.15] | 1/6 | INFERIOR |
| pq B_first3: full vs passive | 1.69 | [0.818, 3.49] | 2/6 | UNRESOLVED |
| pq B: full vs passive | 2.21 | [1.23, 3.97] | 0/6 | INFERIOR |
| pq A2_first3: full vs passive | 2.4 | [0.632, 9.09] | 1/6 | UNRESOLVED |
| pq A2: full vs passive | 1.55 | [0.467, 5.15] | 1/6 | UNRESOLVED |
| ev@13: full vs passive | 0.921 | [0.435, 1.95] | 3/6 | UNRESOLVED |
| ev@23: full vs passive | 0.789 | [0.346, 1.8] | 4/6 | UNRESOLVED |
| ev@30: full vs passive | 0.548 | [0.14, 2.15] | 4/6 | UNRESOLVED |

**modek** (root 6; 상태 식별 {'full': {'10': 0.5966666666666667, '20': 0.7116666666666668, '30': 0.6933333333333334}, 'parent_off': {'10': 0.37333333333333335, '20': 0.3816666666666666, '30': 0.37333333333333335}, 'passive': {'10': 0.59, '20': 0.7399999999999999, '30': 0.6699999999999999}, 'wrong': {'10': 0.5866666666666668, '20': 0.6749999999999999, '30': 0.7199999999999999}}; 평균 {'full:n_ctx': 2.6666666666666665, 'full:reactivations': 9.833333333333334, 'full:rounds_conflict': 9.333333333333334, 'parent_off:n_ctx': 1.0, 'parent_off:reactivations': 0.0, 'parent_off:rounds_conflict': 0.0, 'passive:n_ctx': 2.5, 'passive:reactivations': 3.6666666666666665, 'passive:rounds_conflict': 11.166666666666666, 'wrong:n_ctx': 2.6666666666666665, 'wrong:reactivations': 3.3333333333333335, 'wrong:rounds_conflict': 12.166666666666666})

| 비교 | 비 | 95% 구간 | 승/root | 판정 |
|---|---:|---|---:|---|
| pq all: full vs parent_off | 0.78 | [0.589, 1.03] | 4/6 | NONINFERIOR |
| pq A1: full vs parent_off | 0.705 | [0.494, 1.01] | 4/6 | NONINFERIOR |
| pq B_first3: full vs parent_off | 0.802 | [0.214, 3.01] | 2/6 | UNRESOLVED |
| pq B: full vs parent_off | 0.741 | [0.404, 1.36] | 4/6 | UNRESOLVED |
| pq A2_first3: full vs parent_off | 1.25 | [0.642, 2.43] | 2/6 | UNRESOLVED |
| pq A2: full vs parent_off | 0.723 | [0.508, 1.03] | 5/6 | NONINFERIOR |
| ev@13: full vs parent_off | 0.89 | [0.732, 1.08] | 4/6 | NONINFERIOR |
| ev@23: full vs parent_off | 0.737 | [0.517, 1.05] | 4/6 | NONINFERIOR |
| ev@30: full vs parent_off | 0.619 | [0.377, 1.02] | 5/6 | NONINFERIOR |
| pq all: full vs wrong | 0.714 | [0.519, 0.98] | 5/6 | SUPPORT |
| pq A1: full vs wrong | 0.561 | [0.365, 0.864] | 6/6 | SUPPORT |
| pq B_first3: full vs wrong | 0.559 | [0.23, 1.36] | 5/6 | UNRESOLVED |
| pq B: full vs wrong | 0.817 | [0.271, 2.47] | 5/6 | UNRESOLVED |
| pq A2_first3: full vs wrong | 1.02 | [0.525, 1.99] | 2/6 | UNRESOLVED |
| pq A2: full vs wrong | 0.729 | [0.389, 1.36] | 4/6 | UNRESOLVED |
| ev@13: full vs wrong | 0.68 | [0.525, 0.881] | 6/6 | SUPPORT |
| ev@23: full vs wrong | 0.691 | [0.418, 1.14] | 5/6 | UNRESOLVED |
| ev@30: full vs wrong | 0.75 | [0.513, 1.1] | 4/6 | NONINFERIOR |
| pq all: full vs passive | 1.3 | [0.976, 1.74] | 1/6 | UNRESOLVED |
| pq A1: full vs passive | 1.35 | [0.947, 1.93] | 1/6 | UNRESOLVED |
| pq B_first3: full vs passive | 1.62 | [0.763, 3.44] | 3/6 | UNRESOLVED |
| pq B: full vs passive | 1.3 | [0.773, 2.18] | 1/6 | UNRESOLVED |
| pq A2_first3: full vs passive | 1.68 | [1.29, 2.18] | 0/6 | INFERIOR |
| pq A2: full vs passive | 1.04 | [0.554, 1.95] | 2/6 | UNRESOLVED |
| ev@13: full vs passive | 0.991 | [0.799, 1.23] | 3/6 | UNRESOLVED |
| ev@23: full vs passive | 0.832 | [0.66, 1.05] | 5/6 | NONINFERIOR |
| ev@30: full vs passive | 0.874 | [0.529, 1.44] | 2/6 | UNRESOLVED |

## 가설 판정 요약

| ID | 실험 | 주장 | 요약 판정 |
|---|---|---|---|
| H6-1a | E1 | KC-LOOM-P (pool kc, mpp) has lower prequential loss than R005 sel | PARTIAL |
| H6-1b | E1 | KC-LOOM-P has lower evaluator NMSE than R005 sel (final checkpoint, primary eval set) | PARTIAL |
| H6-1c | E1 | KC-LOOM-P vs R005 bma (evaluator) | MIXED |
| H6-2a | E1 | KC-LOOM-P beats the GRU world model at equal gradient budget (evaluator) | PARTIAL |
| H6-2b | E1 | KC-LOOM-P vs the better of R003 LOOM_full and GRU, and vs the better of ESN-400 and GRU (strong-baseline generality) | MIXED |
| H6-3 | E1 | prequential regret of KC-LOOM-P against the best single expert in hindsight is negligible (non-inferiority) | NOT_NONINFERIOR |
| H6-4 | E1 | per-action functional composite (pa) improves on whole-model mpp | MIXED |
| H6-4b | E1 | pool with a GRU expert (2x gradient budget) vs GRU alone, prequential | PARTIAL |
| H6-5 | E3 | preserved contexts with reactivation (library:inf) beat restart on the return to A (first 5 episodes, prequential) | SUPPORTED |
| H6-5b | E3 | same, evaluator NMSE one episode after the return | PARTIAL |
| H6-6 | E3 | library is not worse than restart when the new context is genuinely new (ABC, first 5 episodes of C) | PARTIAL_NONINFERIOR |
| H6-7 | E3 | library vs restart under gradual drift (prequential, drift window) | MIXED |
| H6-7b | E3 | context structures (library) vs one-world pooling under change (prequential after the change) | PARTIAL |
| H6-8a | E2 | HCD beats Info (acting Core, pool mpp, evaluator u and shift) | PARTIAL |
| H6-8b | E2 | HCD beats the R005 inquiry policy | PARTIAL |
| H6-8c | E2 | the hypothesis term matters: HCD beats HCD without hypotheses (hcd_op) | MIXED |
| H6-8d | E2 | HCD beats uniform behaviour | PARTIAL |
| H6-9 | E2 | decision task: HCD-acquired knowledge plans better than uniform-acquired | NOT_SUPPORTED |
| H6-10a | E2 | A: value of the selected experience (Yoked GRU on HCD experience vs on uniform experience) | PARTIAL |
| H6-10b | E2 | B: knowledge structure on the same experience (Yoked KC vs Yoked GRU, HCD experience) | NOT_SUPPORTED |
| H6-10c | E2 | C: interaction (acting Core with conflict-driven hypothesis formation vs Yoked KC) | PARTIAL |
| H6-10d | E2 | D: later learning on identical experience (HCD Core vs uniform Core) | NOT_SUPPORTED |
| H6-11a | E4 | functional reuse speeds early learning in the same family (prequential episodes 2-5, lives 2-4) | NOT_SUPPORTED |
| H6-11b | E4 | functional reuse vs fresh, evaluator NMSE after 3 and 5 episodes | MIXED |
| H6-11c | E4 | functional reuse vs replay of old experience | SUPPORTED |
| H6-11d | E4 | variable abstraction: functional with action correspondence vs without (relabeled families) | CONTRADICTED |
| H6-12 | E4 | no negative transfer in the structurally different probe life (non-inferiority vs fresh) | NOT_NONINFERIOR |
| H6-13 | E5a | composites of admitted knowledge improve prediction where the world needs them | NOT_SUPPORTED |
| H6-13b | E5a | composition costs nothing where depth 1 suffices (poly, non-inferiority) | NONINFERIOR |
| H6-15 | E6 | knowledge feeds later knowledge formation: full beats Parent-OFF (evaluator @23, @30; declared prequential reported) | PARTIAL |
| H6-16a | E6 | wrong initial knowledge costs early learning: full beats wrong at the start (evaluator @10, @13; prequential A1) | PARTIAL |
| H6-16b | E6 | a Core started with wrong knowledge recovers by the end of the life (non-inferiority of wrong vs full is the claim; evaluator @30) | NO_SIGNIFICANT_REMAINING_COST |
| H6-17 | E6 | inquiry inside the integrated cycle beats passive behaviour (evaluator @23, @30) | NOT_SUPPORTED |
| H6-14 | E5b | hypothesis-driven law experiments identify the correct condition set more often than the R005 active test and uniform behaviour | see counts |
