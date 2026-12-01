# 03. 경쟁 아키텍처 비교 및 최종 통합 설계: NOUS-OPERA

기준일: 2026-12-02 KST | 설계 주체: Mixdog Research Team

## 1. 세 가지 독립 경쟁 패러다임 비교
단일 설계 편향을 피하기 위해 Lead 초안(`NOUS-FOK`)과 독립 블라인드 설계자(`arch-competitor`)의 2개 대안(`HANKEL-MDL`, `TILT-MARKET`)을 8대 미해결 문제와 16대 계보 제약에 대해 비교했다.

| 평가 축 | 초안 NOUS-FOK (폐기/수리됨) | 대안 A: HANKEL-MDL | 대안 B: TILT-MARKET | **최종 통합: NOUS-OPERA** |
|---|---|---|---|---|
| 핵심 지식 단위 | 좌표+EIV 연산자 | 관측 테스트 위 Hankel 연산자 대수 | 강기준선 $p_0$ 위 로그-선형 틸트 집합 | **공유 탐침 위 게이지 불변 기능 연산자 + 2계층 메타 부분공간** |
| 개방형 누적 성장(§8.8) | $J$ 의존 EB (오보정 시 붕괴) | 잔차 특이값 > 순열 바닥 + 재현 | 출생 후 베팅 부 $\ge 1/(\alpha\pi)$ | **분할-에피소드 교차공분산 + 순열 바닥 + Slab-Subspace BMA + e-process** |
| 표현 충분성·공존(§8.1) | 직교 $z^K\oplus z^F$ (비정규 반례) | 테스트 공간 행동/수동 칼만 분할 | 가산 지수족 틸트 공존 | **관측 기반 이중 부분공간(행동 대비+수동 잔차) + 예측 공간 가산 틸트 + 증인 버퍼** |
| 좌표 비식별성(§8.2) | 부분 취약 | 완전 불변($b\mapsto Sb$) | 탐침 테스트 함수 비교 | **공유 탐침 서명 $\Sigma_c(\mathcal{P}_{\text{ref}})$ + 자유 초기상태 불변 검정** |
| 이질 협력·소표본 관문(§8.3) | 사전 감산(Poisson 반례) | 암묵 Hankel 정렬 | 승인 전 영향 0 | **FOM-v2 우도 사이트 + 계보 DAG(곱/GLS/임의 $k$ Split-CI) + 루트 ESS + 부호 불변 자식 사전** |
| 성장 vs 최적화 실패(§8.5) | 국소해 취약 | 닫힌형 스펙트럼 판정 | 동등 용량 재최적화 대조 | **닫힌형 스펙트럼/공동 재적합 잔차 검사 + 다중 시작 재시작 산포 유보** |
| 반증·보상 오염 방어(§8.6) | 단일 최악 제거(쌍 반례 실패) | 중앙값-평균 + 단일 여기 단어 | 가드 회의론자 + 2집단 규칙 | **3구역 시간-균일 게이트 + 고유 앵커 결합 불일치·고유벡터 그룹 국소화 + Holm 반복 재적합** |
| 자율 탐구(§8.7) | 가치 인식 | V-최적 도달가능성 0점 | 미결정 회의론자 부 증가 | **KL 식별성 사전검사(`DEFER_IMPRECISE`+누락 개입 질의) + 개방 잔차 가설 생성 + V-최적** |
| 강기준선 대비 최악 보장 | 미보장 | 무한 랭크/혼돈에서 열세 | $L_T \le L_T(p_0)+O(|S|\log T)$ | **Slab-Subspace BMA 및 사전 비승인 시 $p_0$ 바닥 유지** |

## 2. NOUS-OPERA 전체 학습 순환과 모듈 매핑
```
관측·행동 (O_t, A_t)
  ├─▶ WitnessBuffer + GroundedDualRepresentation (core/representation.py)
  │      └─ 행동 대비 부분공간 + 직교 수동 잔차 부분공간 + 가산 기능 틸트 (고유벡터 역전파 0, y-판독 격리)
  ├─▶ FunctionalOperator + RealSchurBeliefFilter (core/operator.py)
  │      └─ 공유 탐침 서명 Sigma_c (GL 불변) + 유한 문맥 법칙 조건부 신념 필터 (m_t, P_t)
  ├─▶ FOM-v2 Exchange & Sign-Invariant Child Prior (core/fom.py)
  │      └─ 우도 사이트/캐비티 + 계보 DAG 융합(Product/GLS/임의-k Split-CI) + 루트 ESS + 소표본 안전 BMA
  ├─▶ Level-2 MetaSubspaceLearner & CompositionalLibrary (core/meta_growth.py)
  │      └─ 분할 교차공분산(J 오보정 무의존) + 순열 바닥 + Slab-Subspace BMA + HOLD→LIVE 출생 후 e-process
  ├─▶ ThreeZonePredictiveGate & JointPoisonDefender (core/falsification.py)
  │      └─ 시간-균일 3구역(REFINE/FALSIFY/DEFER) + 결합 불일치·일반화 고유벡터 그룹 국소화 + Holm 반복 재적합
  ├─▶ IdentifiabilityInquiry (core/inquiry.py)
  │      └─ KL 식별성 사전검사(DEFER_IMPRECISE + 누락 개입 질의) + 잔차 개방 가설 + V-최적 행동 선택
  └─▶ GradientLockedNeuralJEPA (core/neural_jepa.py)  [GRADIENT_EXECUTION_LOCK = True; 승인 대기]
```

## 3. P2'' 무료 지식 불가 원리 탈출 경로 명시
NOUS-OPERA가 강직접 기준선 대비 이득을 창출하는 수학적 탈출 경로는 다음 4가지로 명시·검증된다.
1. **메타-어휘 및 계층 압축(Vocabulary / Level-2 Prior)**: $M$개 선행 법칙에서 추출한 $r$-차원 메타 부분공간 $\hat V_M$을 통해 미경험 $(M+1)$번째 신규 법칙의 소표본 위험을 $\mathcal{O}(D/n)$에서 $\mathcal{O}(r/n)$으로 축소.
2. **합성 어휘 탐색 비용 절감(Compositional Vocabulary / Compute)**: 검증된 깊이-1 연산자를 조합 라이브러리로 승격하여 깊이-2 법칙의 지수 탐색 비용 $\mathcal{O}(B^2)$을 깊이-1 선형 적합으로 단축.
3. **유한 메모리 요약(Memory)**: 예산 제한 증인 버퍼 + Real-Schur 상태 신념으로 전체 이력 보관 불가 제약 하 예측력 유지.
4. **식별성 기반 능동 획득(Data Acquisition)**: `IdentifiabilityInquiry`로 비식별 메뉴에서의 오판 차단 및 고가치 개입 선택.
