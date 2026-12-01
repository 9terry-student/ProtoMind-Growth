# 04. 비경사 과학 검증 결과 (Studies M1–M4, 독립 코드 감사 수정 반영판)

기준일: 2026-12-02 KST | 실행 모드: `NON_GRADIENT_DEV_VERIFICATION` (**실측 0 optimizer steps**, **0 보호 시드**)
원시 결과: `records/HYPOTHESES_AND_VERDICTS.json` | 계산 원장: `records/CPU_GPU_LEDGER.jsonl` | 총 실사용: **25.57초 (0.0071 CPU-h)** | 독립 코드 감사: **PASS** (15/15 단위·회귀 테스트)

## 1. 사전 등록 가설 판정 요약 (11 / 12 SUPPORTED, 1 / 12 NOT_SUPPORTED — 기준 완화 없음)

| 가설 ID | 검증 대상 | 핵심 지표 (NOUS-OPERA vs 대조군) | 판정 |
|---|---|---|---|
| `H-M1-1` | 개방형 신규 법칙 누적 성장 ($r=3 \subset \mathbb{R}^{16}$, 24세계×20시대, 프로모션 시대 누출 제거) | OLS 시대당 기울기 **−0.134/era** [−0.147, −0.122]; 후기 vs Fresh **−1.796** ($0.166\times$ MSE, 6배 개선); 후기 vs `FlatPhiMixture` **−1.203** [−1.399, −1.007] | **SUPPORTED** |
| `H-M1-2` | 무구조 세계 강제 성장 차단 ($3.1\times$ 오보정 $J$ + 보정 $J$ 대조 + 고SNR 잡음 SD 0.1 프로브) | `NOUS-OPERA` ever-LIVE: $3.1\times$ 오보정 **0/24**, 고SNR 등방 **0/24**; `EB` 오탐: 오보정 **19/24**, 보정 $J$ 대조 **0/24** | **SUPPORTED** |
| `H-M1-3` | 직교 미경험 신규 법칙 안전 비전이 (24세계, 기준 $\text{CI}_{\text{hi}} \le 1.15$) | `NOUS-OPERA / Fresh` MSE 비 **1.069** [0.977, 1.161] (붕괴 없음, 단 95% CI 상한이 사전 기준 1.15를 0.011 초과 → Rule 9 준수하여 기준 완화 없이 정직 판정) | **NOT_SUPPORTED** (경계 걸침) |
| `H-M1-4` | 깊이-2 합성 승격 vs 닫힌형 대조 vs 강제입소 허위 후보 e-process 기각 (실측 립시츠) | 참 깊이-2 승격 **20/20**; 닫힌형 대조 **0/20**; 강제입소 허위 후보 사후 e-process **0/20** | **SUPPORTED** |
| `H-M2-1` | 폭발적 오염 하 정상 세포 보호 (30루트×3정상+1오염) | `JointPoisonDefender` 오염 제거 **30/30**, 정상 오퇴출 **0/90 (0%)** vs HFC 단일 패스 **90/90 (100%)** | **SUPPORTED** |
| `H-M2-2` | 은밀한 보상 오염 쌍 $(+\delta, -\delta)$ 탐지 (확률적 앵커 + FWER 단계적 국소화 vs 반복 탐욕, 30루트) | `JointPoisonDefender` 쌍 동시 탐지 **30/30**, 정상 오퇴출 **1/30 (3.3%)** vs 반복 탐욕 제거기 **2/30 (6.7%)** | **SUPPORTED** |
| `H-M2-3` | 기본 호출 잡음 기준선($\Delta=0, \sigma=0.10, \varepsilon=0.08$)·동일 귀무가설 LIL(200회)·지지 영역 외 유보($\varepsilon=0.08$) | 기본 호출 잡음 기준선 오경보 **0/30**; 동일 귀무가설 LIL **0/30** (고정-$z$ **11/30**); 지지 영역 외 `DEFER_IMPRECISE` 유보 **30/30** | **SUPPORTED** |
| `H-M3-1` | $GL(d)$ 좌표 변환 불변성 (ContraMamba M8a, 30루트) | 최대 Markov/Hankel 서명 오차 **$1.75\times 10^{-12}$** | **SUPPORTED** |
| `H-M3-2` | 실구현 `core.fom` Poisson 우도 사이트 & $k=5$ Split-CI 95% 타원체 포함률 | 수신자 절대 오차 FOM-v2 **0.3641** vs 사전 감산 **0.9093**; 공유 오차 하 95% 포함률 Split-CI **30/30** vs 독립 곱 **12/30** | **SUPPORTED** |
| `H-M3-3` | 부호 반전 + 직교 섭동 자식 특수화 (30루트) | 부호 불변 계량 사전 MSE **0.074** vs 가산 앵커 **7.342** (로그 비 **−4.65**, 100배 개선) | **SUPPORTED** |
| `H-M3-4` | 무작위 결합·숨은 축 식별성 인증 능동 탐구 (30루트) | 비식별 메뉴 `DEFER_IMPRECISE` **30/30**, 누락 축 특정 **30/30**, 식별 메뉴 최적 개입 **30/30** | **SUPPORTED** |
| `H-M4-1` | 전체 NOUS-OPERA 폐루프 통합 + 음성 대조군 (10루트) | 전 항목 통과 **10/10**, 메타 LIVE **10/10**, 수동 식별성 **10/10**, **구면 스케일 혼합 음성 대조군 오인증 0/10**, 독성 발신자 퇴출 **10/10**, 기본 호출 게이트 정상/손상/중복 통과, 기각·승격 합성 후보 및 `plan_inquiry` 통과 | **SUPPORTED** |

## 2. 독립 코드 감사 적발 결함 및 근본 수정 내역 (P13 정직 기록)
독립 리뷰어(`review-opera-impl`)가 3차에 걸친 적대적 코드·프로브 감사를 수행했고, 모든 P1·P2·P3 결함을 근본 수정하고 회귀 테스트(10개 → **15개**)로 고정해 **최종 PASS (잔여 P1/P2 0건)**를 획득했다.
1. **수동 식별성(P1)**: `rel_tol=1e-3` SVD 랭크(50/50 잡음 오인증) 및 구면 대칭 중꼬리 분포(two-scale 29/50, $t_5$ 14/50) 오인증 결함을 문맥 라벨 순열 검정 + $\chi^2$ 경계와 **문맥별 중심화 + Tyler M-추정량 화이트닝 + 반경 순위 가중 순수 4차 구면 조화 에너지($H_4$, $l=0, 2$ 직교 제거) + 관측 반경 일치 구면 몬테카를로 귀무 검정**으로 전면 교체. 독립 리뷰어 최종 프로브에서 가우시안 `0/50`, 문맥 스케일 `0/50`, $t_5$ `0/50`, $t_{10}$ `0/50`, 타원 $t_5$ `0/50`, $r=3$(1 Laplace + 2 Gaussian) `0/50`, two-scale/`t_2` `1/50`($\alpha=0.005$ 일치), 회전 라플라스 `28/50`, 회전 균등 `48/50` 확인. (단, 평균이 존재하지 않는 코시 $t_1$ 다중 문맥은 비차단 한계로 기록.)
2. **예측 게이트(P1)**: 편향된 RMS 대신 복제 교차곱·분산 보정 제곱 격차와 **추가 인자 없는 기본 호출 시 홀수/짝수 신선 관측 자동 교차 페어링**, SHA-256/ID 중복 차단, 지지 영역 외 `DEFER_IMPRECISE`, `revise_operator` 시 게이트 초기화로 교체하여 기본 호출 $\Delta=0, \sigma=0.10, \varepsilon=0.08$ 오경보 **0/30**, 경계 $\Delta=\varepsilon$ **0/200**, 손상 법칙 탐지 **30/30** 확인.
3. **고SNR 무구조 세계 강제 성장 & 합성 후보(P1)**: 분할-교차공분산 적응 등방 slab + 실제 Leave-One-Law-Out(LOLO) 랭크 선택 + 프로모션 전 상태 고정 평가로 고SNR 프로브 ever-LIVE **0/24** 달성. `CellLifecycle.REJECTED` 추가 및 `CompositionalLibrary.propose_candidate`의 인샘플 OLS 과적합·차원 불일치를 2-fold 교차검증 `_fit_eval_joint`로 수정.
4. **폐루프 인터페이스 및 P2/P3**: `plan_inquiry` `ActionChoice` 로깅 오류 및 `discover_residual_hypotheses`의 `observations` 이중 감산 수정, 반복 탐욕 제거기 일반화, `H-M2-2` FWER 단계적 국소화(정상 오퇴출 1/30), `core.fom` 실제 `poisson_loglinear_site` 및 $k=5$ 포함률 검증, `core.inquiry` 진정한 CRN, `core.neural_jepa` 실측 스텝 카운터·소유권 집합 감사, P0 시드 AST 스캔 `core/` 확장 완료.
5. **남은 한계 (`H-M1-3` 경계 걸침 & 미실행 gradient 경로)**: 직교 신규 법칙 비전이 비의 95% CI 상한(`1.161`)이 사전 기준(`1.15`)을 0.011 초과하여 `NOT_SUPPORTED`로 유지했으며, `G-MIXDOG-01` 신경 gradient 경로는 사용자 승인 대기 상태로 **0 steps 미실행**이다.

