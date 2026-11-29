# NOUS-JEPA R005-03 — ASTRA·OMEGA 실제 계승 내역

연구 ID NOUS-JEPA-FOUNDATION-005 · 2026-11-30 KST · 출처 분류 `EXTERNAL_RESEARCH_AGENT`.
공식 모델·동결 코드·보호 시드·공식 판정은 변경하지 않았다. 공식 코드는 읽기 전용으로만 조사·실행했다.

## 1. 최신 상태 확인 (R004 인계 문서에 의존하지 않고 원천에서 다시 확인)

| 트랙 | 확인한 최신 원천 | 상태 (원 기록 그대로) |
|---|---|---|
| OMEGA | `origin/research/protomind-next`의 `research/omega_v42_rpi_neon` (v4.2 RPI, 2026-11-29), Drive `ProtoMind-Archive/omega_v42_rpi_neon` | 최신. StateIdentifiability·StateCausality·EndogenousStateGrowth·CoordinateTransfer 개발 지지, RecursiveGrowth 개발 반증 |
| ASTRA | `docs/protomind-next/rev4-unified/selective-reuse/nske/*` (NSKE3, Golden Release R4, SRPD V2 QUALIFY 후보 e93048f) | SRPD V2 QUALIFY 후보 게시, Kaggle QUALIFY 미실행 (사용자 승인 대기). 실제 온라인 NSKE 검증 NOT_EXECUTED |
| 공식 헌장 | Drive `ProtoMind-Research/Authority/RESEARCH_CONSTITUTION.md` | P01–P18 (P18 포함). 해시 `registry_r005/AUTHORITY_SNAPSHOT_R005.json` |
| 공식 등록부 | `GRADIENT_OWNERSHIP_REGISTRY.json` | `approved_new_training_paths: []`, `new_gradient: WAIT_AUTHORITY` — 변경하지 않음. R005 경로는 연구별로 등록 |

## 2. 실제로 이식·실행한 것

| 자산 | 원천 | R005에서의 형태 | 검증 |
|---|---|---|---|
| A-2 온라인 RLS / FWL | ASTRA DC-OPL 대수 | `OperatorStats.update_rank1`; `KnowledgeCore.observe`가 매 전이마다 사용 (Info 질문의 공분산 원천) | 배치 대비 3.9e-11 (P0 C1) |
| A-3 NIG 사후·증거 | ASTRA | `OperatorStats.s2/pred_var/log_evidence`, `KCModel._fit_experts` | P1에서 사용 (bma); pend@80 발산으로 단계별 혼합은 불채택 |
| A-13 NSKE 3상태·상대 신용 | ASTRA NSKE3 | `Ledger` (SHADOW/DEFER/LIVE/CERTIFIED/RETIRED, 짝 상대 신용, 증거 부족 보류) | 문법 입장, 재사용, 판독 전문가, 좌표 공급자(G-C3), 모두 같은 원장 |
| O-3 생명주기 | OMEGA v2.3–2.5 | 원장의 CERTIFIED / LOST_SUPPORT | — |
| O-11 적용 범위 | OMEGA v3.4–3.5 | 좌표 `support` 기록, 범위 탐색 질문(Q-SCOPE), 예측분산 기반 게이트 | E1: 게이트는 외삽 문제를 해결하지 못함 |
| O-12 변화 감지 | OMEGA v3.6–3.9 | 정규화 놀람 CUSUM → 결손 시 문법 라운드 (E3), 결손 기반 학습 순환 (E6) | E3·E6 |
| O-13 Info 질문 | OMEGA v3.9 | `info` 정책 $\arg\max_a\psi^\top(G_a+R)^{-1}\psi$, 계획형 Q-ID | E3 |
| O-7 Yoked | OMEGA v2.4–2.6 | E3의 Yoked-KC, Yoked-GRU | E3 |
| O-15 RPI 재귀 상태 (λ 메뉴) | OMEGA v4.2 `state.py` POLES | 문법 `mem/amem` 가족 (λ ∈ {.45,.78,.91,.97}), G-C2b의 필터 은행 좌표 | E1, G-C |
| **OMEGA v4.2 코드 자체** | `research/omega_v42_rpi_neon/{state,world}.py` (읽기 전용 사본, 해시는 G-C 원시 결과에 기록) | G-C0 어댑터: 새 root 952501–952508에서 OMEGA 패킷 생성기와 OMEGA의 모든 arm(`state.run`)을 실행하고, 같은 자료로 KC arm을 비교 | 48/48 job 완료 |

## 3. 계승하지 않은 것과 이유

- ASTRA A-1 Delta 쓰기 행렬: R001에서 폐기 결정 (2차 RLS 대비 열세). R005에서도 사용하지 않음.
- ASTRA EBOF/LC-EBOF K2의 실제 실행 코드: 로컬 Drive에서 실행 가능한 K2 코드를 찾지 못했다 (Research 005 문서와 ZIP만 확인). 대신 K2가 다루는 W2 유형 문제를 `mode` 세계(숨은 모드 전환)로 E1/E3에서 다루었다 — **공식 W2 환경이 아니다**.
- ASTRA SRPD/Golden 실행 인프라: 판정 재현용 인프라이며 R005의 학습 문제와 직접 관련이 없다. QUALIFY 실행은 사용자 승인 사항이라 손대지 않았다.
- OMEGA O-14 행동별 함수 객체: "affine 범위에서 평탄 행렬과 등가" 교훈을 유지. KC의 행동별 닫힌형 연산자는 같은 등가성을 가지며, 이득은 객체성이 아니라 경험 분포 이동 하 합성에서 찾는다 (E1b).

## 4. G-C 단계 결과 요약 (상세는 R005-02)

| 단계 | 결과 |
|---|---|
| G-C0 어댑터·정보 경계 | Core arm은 `masked_inputs` 행과 관측 y만 받음. 평가자 신호는 OMEGA arm의 평가에만 사용. 정적 검사 P0 C3 통과 |
| G-C1 연산자 교차 검증 | OperatorStats = OMEGA ridge, 최대 상대차 0.0 (48/48) |
| G-C2 좌표 공급자 경쟁 | 경사 학습 재귀(KC-AF, OMEGA GRU)는 장기 기억 가족(delay, integrator, variable)에서 실패. RPI 필터 은행 좌표를 Core가 선별해 조건화한 KC-AF-L은 KC-AF 대비 크게 개선(delay risk 3.74 → 0.35)했지만 OMEGA Compact(0.23)보다 열세 |
| G-C3 원장 | 원장이 48/48 root에서 OMEGA Compact를 유지 (실제로도 모든 가족에서 Compact가 최선) — 불필요한 교체 0 |
| G-C4 능동 정책 | OMEGA 패킷은 행동열이 생성기에 고정돼 있어 이 어댑터로는 능동 선택이 불가능하다. 능동 탐구는 합성 세계(E3, `mode` 포함)에서 시험했다 |
