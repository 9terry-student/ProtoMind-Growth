# Research 006 고정 체크포인트 진단 규약

2026-11-28 KST. 공식 결과를 본 뒤 작성한 원인 진단 계약이다. 이 계약의 새 분석은 관측 완료 DEV의 탐색적 기제 증거다. 기존 R4-1 판정과 기준은 그대로 적용한다.

| 가설 | 결정 대비 | 반증 또는 약화 조건 |
|---|---|---|
| H1 · 예측 혼합 간섭 | 동일 Unified θ, 동일 지원 및 부모와 질의에서 전체 혼합과 K1/K2 readout 단독 비교. 내부 K2의 K2Only 대비 차이를 별도 항으로 분해 | 분지 제거로 오차가 줄지 않거나 차이가 이미 분지 readout에도 남으면 순수 H1 설명 약화 |
| H2 · 공동 학습 간섭 | Unified 내부 K2와 독립 K2Only. w0/w20/w40/w80 및 같은 θ의 사실 배치에서 공동 손실과 K2 독립 점수의 K2 gradient 비교 | 최종 분지 격차가 없거나 학습 중 변화가 없으면 약화. θ 비교만으로 손실의 인과효과 확정 불가. K2 초기 RNG 소비 차이와 손실이 혼재 |
| H3 · 계승 간섭 | 같은 Unified θ에서 Related, no-parent, Wrong, Unrelated, Sham, OrthRot을 분지별·공동 치환. W2 G2 aligned/opposite 및 C4b를 같은 root에서 별도로 대조 | θ가 다른 Blocked 대비만 악화되거나 단일 분지 개입과 전체 양상이 다르면 단일 계승 원인 설명 약화 |
| H4 · 근거 및 보정 불일치 | 지원 log odds, prefix likelihood update, 분지 점수와 효과오차의 방향 비교. 지원만의 분지 확률, prefix 후 분지 확률, 관측 지원 prequential odds의 비교 | 지지·prefix·holdout에서 확률 방향과 두 목적의 우위가 일치하고 효과 calibration이 개선되지 않으면 약화. 사실 밀도 점수와 효과 위험의 불일치만으로 참 marginal evidence의 calibration 실패를 확정하지 않는다. |

주 추정량은 세대별 All 정규화 사다리꼴 AUC. 효과의 0-대조 분모와 로그밀도는 별도로 기록한다. In/Out, strata, root와 T별 진단을 함께 제공한다. Oracle은 평가자의 기대 행동효과를 보아 두 분지 중 더 낮은 제곱오차를 고르며 달성 가능한 모델이 아니다. 후속 가설 선택 및 모든 교육 입력과 분리한다.

B4의 Blocked는 이름이 같은 경로 개입과 구별한다. 고정 평가에서 raw/snapshot, 모델 파라미터, K2 내부 posterior·승자·basis·봉인과 같은 사실 배치의 gradient를 비교한다. optimizer.step은 0회다. 실패 root를 빼 공식 합격을 주장하지 않는다. seed 범위는 276001..276008의 이미 관측 완료된 자료뿐이다.
